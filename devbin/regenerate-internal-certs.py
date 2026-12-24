#!/usr/bin/env python3
"""Regenerate the internal TLS root certificate and every service certificate signed by it.

Default (regenerate):
  1. Check tools, kubectl context and permissions
  2. Show the current root and service certificates, and the workloads that mount them
  3. Back up every certificate secret inside the cluster  (confirm before)
  4. Freeze CI merges and deploys, generate a new root, re-sign every service certificate, restart every
     workload  (confirm before)
  5. Check every secret against the new root, hit the public healthchecks, unfreeze CI

--rollback restores the newest backup and restarts every workload.
--cleanup-backups deletes the backups once the new certificates are known to be good.

Services cache their TLS config at startup, so nothing breaks until a pod restarts. The outage runs from the
secret swap until every workload has restarted; step 4 does both without pausing in between.
CI is frozen so a deploy's create_certs step can't re-sign certificates against the old root mid-swap; if anything
goes wrong after this script froze CI it is left frozen, to be unfrozen once things are fixed (a deploy would undo a
--rollback). A CI that was already frozen is always left frozen.
Keys are generated in a private temporary directory that is deleted on exit. See dev-docs/services/tls-cookbook.md.
"""

import argparse
import base64
import datetime
import itertools
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from functools import partial
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
TLS_CONFIG = REPO / 'tls' / 'config.yaml'
CREATE_CERTS = REPO / 'tls' / 'create_certs.py'

ROOT_SECRET = 'ssl-config-hail-root'
ROOT_DAYS = 365
REFRESH_EVERY_DAYS = 182
BACKUP_LABEL = 'hail.is/tls-backup'
BACKUP_OF_ANNOTATION = 'hail.is/tls-backup-of'
BACKUP_SET_SIZE_ANNOTATION = 'hail.is/tls-backup-set-size'
HEALTHCHECK_SERVICES = ('auth', 'batch', 'ci')
HEALTHCHECK_ATTEMPTS = 6
HEALTHCHECK_RETRY_DELAY_SECS = 10


def run(args, input=None, cwd=None):  # pylint: disable=redefined-builtin
    result = subprocess.run(args, check=False, capture_output=True, text=True, input=input, cwd=cwd)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f'Command failed: {args}')
    return result.stdout


def spin(name, getter):
    """Run getter() while displaying a spinner, then print the result string it returns."""
    stop = threading.Event()
    value = None
    error: BaseException | None = None
    prefix = f'{name}: '

    def _spin():
        for frame in itertools.cycle('⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏'):
            if stop.is_set():
                break
            print(f'\r{prefix}{frame}', end='', flush=True)
            time.sleep(0.1)

    t = threading.Thread(target=_spin, daemon=True)
    t.start()
    try:
        value = getter()
    except Exception as e:
        error = e
    finally:
        stop.set()
        t.join()

    if error is not None:
        print(f'\r{prefix}FAILED{"":<50}')
        raise error

    line = f'{prefix}{value}'
    print(f'\r{line:<60}')
    return value


def confirm(prompt):
    """Ask for y/N confirmation; exit on anything other than 'y'."""
    try:
        answer = input(f'{prompt} [y/N] ').strip().lower()
    except EOFError:
        answer = ''
    if answer != 'y':
        print('Aborted.')
        sys.exit(0)


def fail(message):
    print(f'\n{message}', file=sys.stderr)
    sys.exit(1)


def save_output(text):
    """Write command output that may contain secret data to a private file kept after exit; return its path."""
    fd, path = tempfile.mkstemp(prefix='hail-certs-error-', suffix='.log')
    with open(fd, 'w', encoding='utf-8') as f:
        f.write(text)
    return path


def output_saved_message(what, text):
    try:
        path = save_output(text)
    except OSError as e:
        return (
            f'{what} failed. Its output may contain secret data, so it is not shown '
            f'(saving it to a file also failed: {e.strerror}).'
        )
    return f'{what} failed. Its output may contain secret data, so it is not shown; see {path} (delete it when done).'


class CiFreeze:
    """Freeze CI merges and deploys around a swap, via the CI API with the caller's Hail credentials."""

    def __init__(self, enabled, cluster):
        self.enabled = enabled
        self.cluster = cluster
        self.froze_it = False
        self.freeze_unknown = False
        hailctl = Path(sys.executable).parent / 'hailctl'
        self.hailctl = str(hailctl) if hailctl.exists() else shutil.which('hailctl')

    def api(self, path, method='GET'):
        if self.hailctl is None:
            raise RuntimeError('hailctl not found (activate the repo venv)')
        args = [self.hailctl, 'curl', 'default', 'ci', path, '-sS', '--fail-with-body', '-X', method]
        return json.loads(run(args) or 'null')

    def status(self):
        """Return (frozen, [running deploy descriptions])."""
        result = self.api('/api/v1alpha/watched_branches')
        running = [
            f'{b["branch_fqn"]} batch {b["deploy_batch_id"]}'
            for b in result['branches']
            if b['deploy_batch_id'] is not None and b['deploy_state'] is None
        ]
        return result['frozen'], running

    def check_same_cluster(self):
        """hailctl reaches CI through the Hail deploy config, kubectl through its context: make sure they agree."""
        try:
            from hailtop.config import get_deploy_config  # pylint: disable=import-outside-toplevel
        except ImportError as e:
            raise RuntimeError(f'hailtop not importable (activate the repo venv): {e}') from e
        ci_host = get_deploy_config().with_default_namespace('default').domain('ci')
        domain = self.cluster.read_secret_file('global-config', 'domain')
        if ci_host != f'ci.{domain}':
            raise RuntimeError(f'the Hail deploy config points CI at {ci_host}, but kubectl\'s cluster is {domain}')
        return f'{ci_host}, matches the kubectl cluster'

    def check(self):
        """Discovery: show CI's state and stop if a deploy is running."""
        if not self.enabled:
            return

        try:
            spin('  CI address', self.check_same_cluster)
        except RuntimeError as e:
            fail(f'CI check failed: {e}\nPoint kubectl and the Hail deploy config at the same deployment.')

        def get():
            frozen, running = self.status()
            if running:
                raise RuntimeError(f'deploy running: {", ".join(running)}')
            return 'frozen' if frozen else 'not frozen, no deploy running'

        try:
            spin('  CI', get)
        except RuntimeError as e:
            fail(f'CI check failed: {e}\nWait for the deploy to finish, or use --no-ci-freeze if CI is unreachable.')

    def freeze(self):
        if not self.enabled:
            return

        def do_freeze():
            frozen, _ = self.status()
            if frozen:
                return 'already frozen (will be left frozen)'
            try:
                self.api('/api/v1alpha/freeze', method='POST')
            except RuntimeError:
                # CI records the freeze before replying, so a lost reply may still have frozen it.
                try:
                    self.froze_it = self.status()[0]
                except RuntimeError:
                    self.freeze_unknown = True
                raise
            self.froze_it = True
            return 'frozen'

        try:
            spin('  freezing CI', do_freeze)
        except RuntimeError as e:
            self.note_left_frozen()
            if self.freeze_unknown:
                print('  CI may have been frozen anyway: check the CI page, and if so unfreeze it with:')
                print('    hailctl curl default ci /api/v1alpha/unfreeze -X POST')
            fail(f'Freezing CI failed: {e}\nNothing in the cluster has changed except the backups.')

        # A deploy may have started between the discovery check and the freeze.
        def recheck():
            _, running = self.status()
            if running:
                raise RuntimeError(f'deploy started: {", ".join(running)}')
            return 'none running'

        try:
            spin('  CI deploys', recheck)
        except RuntimeError as e:
            self.unfreeze()
            fail(f'{e}\nNothing in the cluster has changed except the backups. Rerun once it finishes.')

        # CI only shows a deploy once its batch is submitted, so one that started just before the freeze can be missed.
        print('  A deploy that started just before the freeze may not show up yet. Check on the CI page that nothing')
        print('  merged to main in the last 5 minutes without its deploy showing as started.')
        try:
            confirm('  Confirm nothing merged recently: continue?')
        except SystemExit:
            self.unfreeze()
            raise

    def unfreeze(self):
        """Undo this script's freeze, if any; return False if CI is left frozen when it should not be."""
        if not self.froze_it:
            return True

        def do_unfreeze():
            try:
                self.api('/api/v1alpha/unfreeze', method='POST')
            except RuntimeError:
                # Fine if someone else already unfroze it (or a lost reply hides our success); otherwise stay frozen.
                if self.status()[0]:
                    raise
            self.froze_it = False
            return 'unfrozen'

        try:
            spin('  unfreezing CI', do_unfreeze)
        except RuntimeError as e:
            print(f'    {e}')
            self.note_left_frozen()
            return False
        return True

    def note_left_frozen(self):
        if self.froze_it:
            print('  CI is still FROZEN. Once things are fixed, unfreeze it on the CI page or with:')
            print('    hailctl curl default ci /api/v1alpha/unfreeze -X POST')


class Cluster:
    def __init__(self, namespace):
        self.namespace = namespace

    def q(self, name):
        """Qualify a resource name with the namespace, for display."""
        return f'{self.namespace}/{name}'

    def flag(self):
        """The --namespace flag to rerun this script against the same namespace."""
        return '' if self.namespace == 'default' else f' --namespace {self.namespace}'

    def kubectl(self, *args, input=None):  # pylint: disable=redefined-builtin
        return run(['kubectl', '--namespace', self.namespace, *args], input=input)

    def get_secrets(self, names):
        """Return {name: secret} for the names that exist."""
        out = self.kubectl('get', 'secret', *names, '--ignore-not-found', '-o', 'json')
        if not out.strip():
            return {}
        doc = json.loads(out)
        items = doc['items'] if doc.get('kind') == 'List' else [doc]
        return {s['metadata']['name']: s for s in items}

    def read_secret_file(self, name, key):
        return base64.b64decode(self.get_secrets([name])[name]['data'][key]).decode()

    def write_secret(self, manifest, verb='apply'):
        """Create or apply a secret manifest without printing kubectl's error output, which can include secret data
        (an apply error can include the stored secret, not just the new one)."""
        try:
            self.kubectl(verb, '-f', '-', input=json.dumps(manifest))
        except RuntimeError as e:
            raise RuntimeError(output_saved_message(f'kubectl {verb}', str(e))) from None

    def backups(self):
        """Return {timestamp: [backup secrets]} for every backup set, newest first."""
        out = self.kubectl('get', 'secrets', '-l', BACKUP_LABEL, '-o', 'json')
        sets = {}
        for s in json.loads(out)['items']:
            sets.setdefault(s['metadata']['labels'][BACKUP_LABEL], []).append(s)
        return dict(sorted(sets.items(), reverse=True))


def backup_set_complete(backup_secrets):
    """False for a set whose backup failed partway, so restoring it would mix old and new certificates."""
    sizes = {s['metadata'].get('annotations', {}).get(BACKUP_SET_SIZE_ANNOTATION) for s in backup_secrets}
    return sizes == {str(len(backup_secrets))}


def principals():
    with open(TLS_CONFIG, encoding='utf-8') as f:
        return yaml.safe_load(f)['principals']


def managed_secret_names(namespace):
    """Every secret create_certs.py writes in this namespace, plus the root."""
    names = [f'ssl-config-{p["name"]}' for p in principals() if namespace == 'default' or not p.get('unmanaged', False)]
    return [ROOT_SECRET, *names]


def secret_file(secret, key):
    return base64.b64decode(secret['data'][key]).decode()


def cert_not_after(pem):
    out = run(['openssl', 'x509', '-noout', '-enddate'], input=pem).strip()
    # notAfter=Dec 10 12:00:00 2027 GMT
    when = datetime.datetime.strptime(out.split('=', 1)[1], '%b %d %H:%M:%S %Y %Z')
    return when.replace(tzinfo=datetime.timezone.utc)


def describe_expiry(pem):
    not_after = cert_not_after(pem)
    days = (not_after - datetime.datetime.now(datetime.timezone.utc)).days
    state = 'EXPIRED' if days < 0 else f'{days} days left'
    return f'{not_after:%Y-%m-%d} ({state})'


# ---------------------------------------------------------------------------
# Prerequisites and discovery
# ---------------------------------------------------------------------------


def check_prereqs(cluster):
    print('Checking prerequisites...')

    def openssl_version():
        return run(['openssl', 'version']).strip()

    def keytool():
        # macOS ships a /usr/bin/keytool stub that fails when no JDK is installed.
        result = subprocess.run(['keytool', '-help'], check=False, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or 'keytool -help failed')
        return 'found'

    try:
        spin('  openssl         ', openssl_version)
    except (RuntimeError, FileNotFoundError) as e:
        fail(f'openssl is required: {e}')
    try:
        spin('  keytool         ', keytool)
    except (RuntimeError, FileNotFoundError) as e:
        fail(f'keytool is required (install a JDK): {e}')
    try:
        spin('  kubectl context ', lambda: run(['kubectl', 'config', 'current-context']).strip())
    except (RuntimeError, FileNotFoundError) as e:
        fail(f'kubectl context check failed: {e}')
    print(f'  namespace       : {cluster.namespace}')

    def permissions():
        missing = []
        for verb, resource in [
            ('create', 'secrets'),
            ('patch', 'secrets'),
            ('delete', 'secrets'),
            ('patch', 'deployments'),
            ('patch', 'statefulsets'),
        ]:
            result = subprocess.run(
                ['kubectl', '--namespace', cluster.namespace, 'auth', 'can-i', verb, resource],
                check=False,
                capture_output=True,
                text=True,
            )
            if result.stdout.strip() != 'yes':
                missing.append(f'{verb} {resource}')
        if missing:
            raise RuntimeError(f'not allowed to: {", ".join(missing)}')
        return 'ok'

    try:
        spin('  permissions     ', permissions)
    except RuntimeError as e:
        fail(f'Permission check failed: {e}')
    print()


def find_workloads(cluster, secret_names):
    """Return ['deployment/x', 'statefulset/y', ...] for every workload whose pods mount one of the secrets."""
    out = cluster.kubectl('get', 'deployments,statefulsets', '-o', 'json')
    wanted = set(secret_names)
    workloads = []
    for item in json.loads(out)['items']:
        volumes = item['spec']['template']['spec'].get('volumes') or []
        if any((v.get('secret') or {}).get('secretName') in wanted for v in volumes):
            workloads.append(f'{item["kind"].lower()}/{item["metadata"]["name"]}')
    return sorted(workloads)


def show_certificates(cluster, names):
    found = {}

    def read():
        found.update(cluster.get_secrets(names))
        return f'{len(found)} of {len(names)} found'

    try:
        spin('  reading secrets ', read)
    except RuntimeError as e:
        fail(f'Could not read the certificate secrets: {e}')
    if ROOT_SECRET in found:
        print(
            f'  {cluster.q(ROOT_SECRET):<48} {describe_expiry(secret_file(found[ROOT_SECRET], "hail-root-cert.pem"))}'
        )
    else:
        print(f'  {cluster.q(ROOT_SECRET):<48} MISSING')
    for name in names:
        if name == ROOT_SECRET:
            continue
        principal = name.removeprefix('ssl-config-')
        if name not in found:
            print(f'  {cluster.q(name):<48} MISSING')
            continue
        cert_key = f'{principal}-cert.pem'
        if cert_key not in found[name]['data']:
            print(f'  {cluster.q(name):<48} (no {cert_key})')
            continue
        print(f'  {cluster.q(name):<48} {describe_expiry(secret_file(found[name], cert_key))}')
    return found


def discover(cluster, ci):
    if ci.enabled:
        print('CI...')
        ci.check()
        print()

    print(f'Current certificates in namespace {cluster.namespace}...')
    names = managed_secret_names(cluster.namespace)
    found = show_certificates(cluster, names)
    print()

    print(f'Workloads in namespace {cluster.namespace} that mount them...')
    workloads = []

    def find():
        workloads.extend(find_workloads(cluster, names))
        return f'{len(workloads)} found'

    try:
        spin('  finding workloads', find)
    except RuntimeError as e:
        fail(f'Could not list workloads: {e}')
    for w in workloads:
        print(f'  {cluster.q(w)}')
    if not workloads:
        fail('No workloads mount the certificate secrets. Is this the right cluster and namespace?')
    print()
    return names, found, workloads


def check_existing_backups(cluster):
    """Refuse to start while an earlier run's backups exist: it either still needs cleaning up or went wrong."""
    sets = cluster.backups()
    if not sets:
        return
    print(f'Existing backups in namespace {cluster.namespace}...')
    for stamp, backup_secrets in sets.items():
        incomplete = '' if backup_set_complete(backup_secrets) else ' (incomplete)'
        print(f'  {stamp}: {len(backup_secrets)} secret(s){incomplete}')
    fail(
        'An earlier run left these behind. If it went well, delete them before regenerating:\n'
        f'  {sys.argv[0]} --cleanup-backups{cluster.flag()}\n'
        'If it went wrong, restore the newest complete one instead:\n'
        f'  {sys.argv[0]} --rollback{cluster.flag()}'
    )


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------


def create_backup(cluster, manifest):
    cluster.write_secret(manifest, verb='create')
    return manifest['metadata']['name']


def restore_secret(cluster, manifest):
    cluster.write_secret(manifest)
    return 'restored'


def backup(cluster, found):
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%S')
    for name, secret in found.items():
        manifest = {
            'apiVersion': 'v1',
            'kind': 'Secret',
            'type': secret.get('type', 'Opaque'),
            'metadata': {
                'name': f'{name}-backup-{stamp}',
                'labels': {BACKUP_LABEL: stamp},
                'annotations': {BACKUP_OF_ANNOTATION: name, BACKUP_SET_SIZE_ANNOTATION: str(len(found))},
            },
            'data': secret['data'],
        }

        try:
            spin(f'  {cluster.q(name)}', partial(create_backup, cluster, manifest))
        except RuntimeError as e:
            fail(f'Backing up {cluster.q(name)} failed: {e}\nNothing has been changed except the backups made so far.')
    return stamp


def generate_and_apply(cluster, workdir):
    root_key = workdir / 'hail-root-key.pem'
    root_cert = workdir / 'hail-root-cert.pem'

    def generate_root():
        run(
            [
                'openssl',
                'req',
                '-new',
                '-x509',
                '-subj',
                '/CN=hail-root',
                '-nodes',
                '-newkey',
                'rsa:4096',
                '-keyout',
                str(root_key),
                '-out',
                str(root_cert),
                '-days',
                str(ROOT_DAYS),
                '-sha256',
            ],
            cwd=workdir,
        )
        return describe_expiry(root_cert.read_text())

    def apply_root():
        manifest = json.loads(
            cluster.kubectl(
                'create',
                'secret',
                'generic',
                ROOT_SECRET,
                f'--from-file={root_key}',
                f'--from-file={root_cert}',
                '--save-config',
                '--dry-run=client',
                '-o',
                'json',
            )
        )
        cluster.write_secret(manifest)
        return 'done'

    def create_certs():
        run(
            [
                sys.executable,
                str(CREATE_CERTS),
                cluster.namespace,
                str(TLS_CONFIG),
                str(root_key),
                str(root_cert),
            ],
            cwd=workdir,
        )
        return 'done'

    try:
        spin('  generating root ', generate_root)
    except RuntimeError as e:
        fail(f'Generating the root failed: {e}\nNothing in the cluster has changed.')
    try:
        spin(f'  applying {cluster.q(ROOT_SECRET)}', apply_root)
    except RuntimeError as e:
        fail(f'Applying the root failed: {e}\nRun with --rollback{cluster.flag()} to be safe.')
    try:
        spin(f'  signing service certificates in {cluster.namespace}', create_certs)
    except RuntimeError as e:
        fail(
            f'{output_saved_message("create_certs.py", str(e))}\n'
            f'Some secrets may be new and some old: run with --rollback{cluster.flag()}.'
        )
    return root_cert.read_text()


def restart(cluster, workloads):
    def restart_all():
        cluster.kubectl('rollout', 'restart', *workloads)
        return f'{len(workloads)} workloads in {cluster.namespace}'

    def wait(w):
        cluster.kubectl('rollout', 'status', w, '--timeout=10m')
        return 'ready'

    try:
        spin('  restarting', restart_all)
    except RuntimeError as e:
        fail(f'Restart failed: {e}')

    failed = []
    for w in workloads:
        try:
            spin(f'  {cluster.q(w)}', lambda w=w: wait(w))
        except RuntimeError as e:
            print(f'    {e}')
            failed.append(w)
    if failed:
        print(f'  Not ready: {", ".join(cluster.q(w) for w in failed)}. Check: kubectl -n {cluster.namespace} get pods')
    return not failed


def verify_secrets(cluster, names, root_pem, workdir):
    """Check every service certificate is signed by root_pem and every trust file is exactly root_pem."""
    ca_file = workdir / 'verify-root.pem'
    ca_file.write_text(root_pem)
    found = cluster.get_secrets(names)
    problems = []
    if ROOT_SECRET not in found or secret_file(found[ROOT_SECRET], 'hail-root-cert.pem') != root_pem:
        problems.append(f'{cluster.q(ROOT_SECRET)}: not the expected root')
    for name in names:
        if name == ROOT_SECRET:
            continue
        principal = name.removeprefix('ssl-config-')
        if name not in found:
            problems.append(f'{cluster.q(name)}: missing')
            continue
        data = found[name]['data']
        for trust in ('incoming', 'outgoing'):
            key = f'{principal}-{trust}.pem'
            if key not in data or base64.b64decode(data[key]).decode() != root_pem:
                problems.append(f'{cluster.q(name)}: {key} is not the expected root')
        cert_key = f'{principal}-cert.pem'
        if cert_key not in data:
            problems.append(f'{cluster.q(name)}: no {cert_key}')
            continue
        result = subprocess.run(
            ['openssl', 'verify', '-CAfile', str(ca_file)],
            check=False,
            capture_output=True,
            text=True,
            input=secret_file(found[name], cert_key),
        )
        if result.returncode != 0:
            problems.append(f'{cluster.q(name)}: {cert_key} does not verify against the root')
    return problems


def check_secrets(cluster, names, root_pem, workdir):
    problems = []

    def check():
        problems.extend(verify_secrets(cluster, names, root_pem, workdir))
        return f'{len(names) - 1} certificates OK' if not problems else f'{len(problems)} problem(s)'

    spin(f'  secrets in {cluster.namespace} match the root', check)
    for p in problems:
        print(f'    {p}')
    return not problems


def healthcheck(url):
    with urllib.request.urlopen(url, timeout=10) as response:
        return response.status


def check_health(cluster):
    if cluster.namespace != 'default':
        print('  (public healthchecks only run against default)')
        return True
    domain = cluster.read_secret_file('global-config', 'domain')
    all_ok = True
    for service in HEALTHCHECK_SERVICES:
        url = f'https://{service}.{domain}/healthcheck'

        def check(url=url):
            last = None
            for _ in range(HEALTHCHECK_ATTEMPTS):
                try:
                    status = healthcheck(url)
                    if status == 200:
                        return '200'
                    last = str(status)
                except urllib.error.HTTPError as e:
                    last = str(e.code)
                except (urllib.error.URLError, TimeoutError) as e:
                    last = str(e)
                time.sleep(HEALTHCHECK_RETRY_DELAY_SECS)
            raise RuntimeError(f'still failing: {last}')

        try:
            spin(f'  {url}', check)
        except RuntimeError as e:
            print(f'    {e}')
            all_ok = False
    return all_ok


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------


def regenerate(cluster, ci):
    check_existing_backups(cluster)
    names, found, workloads = discover(cluster, ci)

    print(f'Step 1/3: Back up the certificate secrets in namespace {cluster.namespace}')
    if ROOT_SECRET not in found:
        print(f'  {cluster.q(ROOT_SECRET)} is missing, so this backup cannot be used with --rollback.')
    confirm(f'  Copy {len(found)} secret(s) in {cluster.namespace} to *-backup-<timestamp>?')
    stamp = backup(cluster, found)
    print()

    print(
        f'Step 2/3: Generate a new root, re-sign every service certificate, restart every workload in {cluster.namespace}'
    )
    print('  OUTAGE: from the secret swap until every workload above has restarted, services')
    print('  on the old and new roots cannot talk to each other. There is no pause in between.')
    if ci.enabled:
        print('  CI merges and deploys are frozen first, and unfrozen once everything checks out.')
    else:
        print('  CI is NOT being frozen: make sure no deploy runs, or it could overwrite the new certificates.')
    confirm(f'  Regenerate and restart in namespace {cluster.namespace}?')

    try:
        ci.freeze()
        with tempfile.TemporaryDirectory(prefix='hail-certs-') as d:
            workdir = Path(d)
            root_pem = generate_and_apply(cluster, workdir)
            if not check_secrets(cluster, names, root_pem, workdir):
                fail(
                    'The new secrets do not match the new root, so nothing has been restarted: running pods still'
                    ' use the old certificates in memory, but any pod that restarts gets the broken ones.\n'
                    f'Restore the previous certificates now: run with --rollback{cluster.flag()} (backup {stamp}).'
                )
            restarted = restart(cluster, workloads)
            print()

            print(f'Step 3/3: Verify namespace {cluster.namespace}')
            # Checked again after the restart in case a CI deploy re-signed against the old root meanwhile.
            secrets_ok = check_secrets(cluster, names, root_pem, workdir)
            health_ok = check_health(cluster)
        print('  Temporary key files deleted.')
    except BaseException:
        ci.note_left_frozen()
        raise

    if restarted and secrets_ok and health_ok:
        unfrozen = ci.unfreeze()
        print()
        next_refresh = datetime.date.today() + datetime.timedelta(days=REFRESH_EVERY_DAYS)
        print(f'Done: namespace {cluster.namespace} has new certificates.')
        if not unfrozen:
            print('  But CI could not be unfrozen (see above).')
        print('  Smoke test: run a small batch and check that it succeeds and its log comes back.')
        print(
            f'  Backups in {cluster.namespace} are labelled {BACKUP_LABEL}={stamp}.'
            f' Once satisfied, run with --cleanup-backups{cluster.flag()}.'
        )
        print(
            f'  Next refresh recommended by {next_refresh} (to give buffer between renewal and expiry).'
            f' The root expires on {cert_not_after(root_pem).date()}.'
        )
    else:
        print()
        print('Finished with problems (see above).')
        print(f'  To restore the previous certificates: run with --rollback{cluster.flag()} (backup {stamp}).')
        ci.note_left_frozen()
        sys.exit(1)


def rollback(cluster, ci, stamp):
    if ci.enabled:
        print('CI...')
        ci.check()
        print()

    sets = cluster.backups()
    if not sets:
        fail(f'No backups found in namespace {cluster.namespace}.')
    complete = [st for st, secrets in sets.items() if backup_set_complete(secrets)]
    if not complete:
        fail(f'No complete backups found. Incomplete: {", ".join(sets)}')
    stamp = stamp or complete[0]
    if stamp not in sets:
        fail(f'No backup {stamp}. Available: {", ".join(complete)}')
    if stamp not in complete:
        fail(f'Backup {stamp} is incomplete (its backup failed partway). Available: {", ".join(complete)}')
    backup_secrets = sets[stamp]
    root_backups = [s for s in backup_secrets if s['metadata']['annotations'][BACKUP_OF_ANNOTATION] == ROOT_SECRET]
    if not root_backups:
        fail(
            f'Backup {stamp} has no {cluster.q(ROOT_SECRET)} (it was missing when backed up), so it cannot be restored.'
        )
    root_pem = secret_file(root_backups[0], 'hail-root-cert.pem')

    names = managed_secret_names(cluster.namespace)
    workloads = find_workloads(cluster, names)
    print(f'Backup {stamp} in namespace {cluster.namespace}:')
    for s in backup_secrets:
        print(
            f'  {cluster.q(s["metadata"]["name"])} -> {cluster.q(s["metadata"]["annotations"][BACKUP_OF_ANNOTATION])}'
        )
    print()
    print(f'Workloads in namespace {cluster.namespace} to restart:')
    for w in workloads:
        print(f'  {cluster.q(w)}')
    print()

    print(f'Step 1/2: Restore the backup and restart every workload in {cluster.namespace}')
    print('  OUTAGE: as for a regeneration, until every workload has restarted.')
    if ci.enabled:
        print('  CI merges and deploys are frozen first, and unfrozen once everything checks out.')
    confirm(f'  Restore and restart in namespace {cluster.namespace}?')
    try:
        ci.freeze()
        for s in backup_secrets:
            original = s['metadata']['annotations'][BACKUP_OF_ANNOTATION]
            manifest = {
                'apiVersion': 'v1',
                'kind': 'Secret',
                'type': s.get('type', 'Opaque'),
                'metadata': {'name': original},
                'data': s['data'],
            }

            try:
                spin(f'  {cluster.q(original)}', partial(restore_secret, cluster, manifest))
            except RuntimeError as e:
                fail(f'Restoring {cluster.q(original)} failed: {e}\nRerun --rollback {stamp}{cluster.flag()}.')
        restarted = restart(cluster, workloads)
        print()

        print(f'Step 2/2: Verify namespace {cluster.namespace}')
        with tempfile.TemporaryDirectory(prefix='hail-certs-') as d:
            secrets_ok = check_secrets(cluster, names, root_pem, Path(d))
        health_ok = check_health(cluster)
    except BaseException:
        ci.note_left_frozen()
        raise
    if restarted and secrets_ok and health_ok:
        unfrozen = ci.unfreeze()
        print()
        print(f'Done. The previous certificates are back in namespace {cluster.namespace}.')
        if not unfrozen:
            print('  But CI could not be unfrozen (see above).')
    else:
        print()
        print('Finished with problems (see above).')
        ci.note_left_frozen()
        sys.exit(1)


def cleanup_backups(cluster):
    sets = cluster.backups()
    if not sets:
        print(f'No backups found in namespace {cluster.namespace}.')
        return
    print(f'Backups in namespace {cluster.namespace}:')
    for stamp, backup_secrets in sets.items():
        incomplete = '' if backup_set_complete(backup_secrets) else ' (incomplete)'
        print(f'  {stamp}: {len(backup_secrets)} secret(s){incomplete}')
    print()
    confirm(f'  Delete all {len(sets)} backup set(s) in namespace {cluster.namespace}?')

    def delete():
        cluster.kubectl('delete', 'secrets', '-l', BACKUP_LABEL)
        return 'done'

    try:
        spin(f'  deleting from {cluster.namespace}', delete)
    except RuntimeError as e:
        fail(f'Deleting backups failed: {e}')
    print()
    print('Done.')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--namespace', default='default', help='namespace to act on (default: default)')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        '--rollback',
        nargs='?',
        const='',
        metavar='TIMESTAMP',
        help='restore a backup (default: the newest) and restart every workload',
    )
    mode.add_argument('--cleanup-backups', action='store_true', help='delete every backup')
    parser.add_argument(
        '--no-ci-freeze',
        action='store_true',
        help="don't freeze CI or check for running deploys (e.g. CI is unreachable); outside default this is implied",
    )
    args = parser.parse_args()

    if shutil.which('kubectl') is None:
        fail('kubectl is required.')

    cluster = Cluster(args.namespace)
    # CI only deploys to default; dev namespaces only change when their owner deploys.
    ci = CiFreeze(enabled=args.namespace == 'default' and not args.no_ci_freeze, cluster=cluster)
    if args.rollback is not None:
        print(f'Internal TLS certificates: rollback (namespace {cluster.namespace})')
    elif args.cleanup_backups:
        print(f'Internal TLS certificates: clean up backups (namespace {cluster.namespace})')
    else:
        print(f'Internal TLS certificates: regenerate (namespace {cluster.namespace})')
    print()
    check_prereqs(cluster)

    if args.rollback is not None:
        rollback(cluster, ci, args.rollback or None)
    elif args.cleanup_backups:
        cleanup_backups(cluster)
    else:
        regenerate(cluster, ci)


if __name__ == '__main__':
    main()
