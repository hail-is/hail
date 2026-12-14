"""Check edits to existing migration scripts, for check-sql.sh.

A migration that databases have already run can be edited only if the same change adds the
script's previous sha1 to that migration's `previousSha1s` in build.yaml. create_database.py
accepts a recorded sha1 that is either the script's current sha1 or one of those.

Usage: check_migration_edits.py <target-treeish> <repo-relative path>...
"""

import hashlib
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml


def resolve_script(script: str, inputs: List[dict]) -> Optional[str]:
    """Map a migration's in-container script path back to its repo-relative path via the step's inputs."""
    for i in inputs:
        to = i['to'].rstrip('/') + '/'
        frm = i['from']
        if script.startswith(to) and frm.startswith('/repo/'):
            return frm[len('/repo/') :].rstrip('/') + '/' + script[len(to) :]
    return None


def migrations_by_path(build: dict) -> Dict[str, dict]:
    result = {}
    for step in build['steps']:
        if step.get('kind') != 'createDatabase2':
            continue
        inputs = step.get('inputs') or []
        for m in step['migrations']:
            path = resolve_script(m['script'], inputs)
            if path is not None:
                result[path] = m
    return result


def check_edits(edits: Dict[str, Tuple[str, str]], migrations: Dict[str, dict]) -> List[str]:
    """Return one error per invalid edit. `edits` maps each path to its (old sha1, new sha1)."""
    errors = []
    for path, (old_sha1, new_sha1) in sorted(edits.items()):
        migration = migrations.get(path)
        if migration is None:
            errors.append(f'{path}: modified, but it is not a migration script in build.yaml.')
            continue
        previous = migration.get('previousSha1s', [])
        if not isinstance(previous, list) or not all(isinstance(s, str) for s in previous):
            errors.append(f'{path}: previousSha1s for migration {migration["name"]!r} must be a list of strings.')
            continue
        if new_sha1 in previous:
            errors.append(
                f'{path}: previousSha1s for migration {migration["name"]!r} lists its current sha1 {new_sha1}.'
            )
        if old_sha1 not in previous:
            errors.append(
                f'{path}: an applied migration was edited. Databases that ran it have recorded sha1 {old_sha1}: '
                f'add it to previousSha1s for migration {migration["name"]!r} in build.yaml.'
            )
    return errors


def main(target: str, paths: List[str]) -> int:
    root = Path(subprocess.check_output(['git', 'rev-parse', '--show-toplevel'], text=True).strip())
    with open(root / 'build.yaml', encoding='utf-8') as f:
        build = yaml.safe_load(f)

    edits = {}
    for path in paths:
        old = subprocess.check_output(['git', 'show', f'{target}:{path}'], cwd=root)
        new = (root / path).read_bytes()
        edits[path] = (hashlib.sha1(old).hexdigest(), hashlib.sha1(new).hexdigest())

    errors = check_edits(edits, migrations_by_path(build))
    for e in errors:
        print(e)
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], sys.argv[2:]))
