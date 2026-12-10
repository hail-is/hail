"""Check that a certificate and key are fit for the gateway to serve.

    python3 check-cert.py FULLCHAIN PRIVKEY DOMAINS

DOMAINS is the comma-separated list of names the certificate must cover. Exits 0 when
the certificate and key are fit to serve and not yet due for renewal, and 1 otherwise,
printing each reason. letsencrypt.sh runs this on the certificate in the
letsencrypt-config secret to decide whether to renew, and on a new certificate before it
replaces the secret.

A certificate is due for renewal when less than a third of its lifetime remains, as
certbot decides by default.
"""

import sys
import warnings
from datetime import datetime, timezone

import certifi
from cryptography import x509
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat, load_pem_private_key
from cryptography.utils import CryptographyDeprecationWarning
from cryptography.x509.verification import PolicyBuilder, Store, VerificationError


def problems(fullchain_path: str, privkey_path: str, domains: list[str]) -> list[str]:
    try:
        with open(fullchain_path, 'rb') as f:
            chain = x509.load_pem_x509_certificates(f.read())
    except (OSError, ValueError) as e:
        return [f'cannot read certificate chain {fullchain_path}: {e}']
    leaf, intermediates = chain[0], chain[1:]

    found = []

    try:
        with open(privkey_path, 'rb') as f:
            key = load_pem_private_key(f.read(), password=None)
    except (OSError, ValueError, TypeError) as e:
        found.append(f'cannot read private key {privkey_path}: {e}')
    else:
        spki = (Encoding.DER, PublicFormat.SubjectPublicKeyInfo)
        if key.public_key().public_bytes(*spki) != leaf.public_key().public_bytes(*spki):
            found.append('private key does not match the certificate')

    try:
        sans = set(
            leaf.extensions.get_extension_for_class(x509.SubjectAlternativeName).value.get_values_for_type(x509.DNSName)
        )
    except x509.ExtensionNotFound:
        sans = set()
    if missing := set(domains) - sans:
        found.append(f'certificate does not cover {sorted(missing)}')
    if extra := sans - set(domains):
        found.append(f'certificate covers names no longer requested {sorted(extra)}')

    now = datetime.now(timezone.utc)
    lifetime = leaf.not_valid_after_utc - leaf.not_valid_before_utc
    remaining = leaf.not_valid_after_utc - now
    if remaining < lifetime / 3:
        found.append(
            f'certificate expires {leaf.not_valid_after_utc.isoformat()}, less than a third of its lifetime away'
        )

    # A root in certifi's bundle has a serial number that cryptography warns about.
    with open(certifi.where(), 'rb') as f, warnings.catch_warnings():
        warnings.simplefilter('ignore', CryptographyDeprecationWarning)
        store = Store(x509.load_pem_x509_certificates(f.read()))
    # The names were compared above, so verify the chain for one of them.
    verifier = PolicyBuilder().store(store).time(now).build_server_verifier(x509.DNSName(domains[0]))
    try:
        verifier.verify(leaf, intermediates)
    except VerificationError as e:
        found.append(f'certificate chain does not verify: {e}')

    return found


def main() -> None:
    fullchain_path, privkey_path, domains = sys.argv[1:]
    found = problems(fullchain_path, privkey_path, domains.split(','))
    for problem in found:
        print(problem)
    sys.exit(1 if found else 0)


if __name__ == '__main__':
    main()
