#!/usr/bin/env python3
import json
import re
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
ENVOY_IMAGE_FILES = [
    REPO_ROOT / 'gateway/deployment.yaml',
    REPO_ROOT / 'internal-gateway/deployment.yaml',
    REPO_ROOT / 'batch/deployment.yaml',
    REPO_ROOT / 'grafana/deployment.yaml',
    REPO_ROOT / 'prometheus/prometheus.yaml',
    REPO_ROOT / 'docker/third-party/images.txt',
]
ENVOY_IMAGE_RE = re.compile(r'envoyproxy/envoy:v(?P<series>\d+\.\d+)\.(?P<patch>\d+)')


def current_envoy_version() -> tuple[str, str]:
    """Return (series, full_version) parsed from the first file that contains an envoy image tag."""
    for f in ENVOY_IMAGE_FILES:
        if m := ENVOY_IMAGE_RE.search(f.read_text()):
            return m.group('series'), f"{m.group('series')}.{m.group('patch')}"
    raise SystemExit('ERROR: Could not find envoy version in envoy image files')


def fetch_releases() -> list[dict]:
    """Return all releases from GitHub, following pagination."""
    releases: list[dict] = []
    page = 1
    while True:
        url = f'https://api.github.com/repos/envoyproxy/envoy/releases?per_page=100&page={page}'
        req = urllib.request.Request(
            url,
            headers={'Accept': 'application/vnd.github+json', 'X-GitHub-Api-Version': '2022-11-28'},
        )
        with urllib.request.urlopen(req, timeout=30) as r:  # nosec B310
            batch = json.loads(r.read())
        if not batch:
            return releases
        releases.extend(batch)
        page += 1


def latest_patches_by_series(releases: list[dict]) -> dict[tuple[int, int], int]:
    """Map (major, minor) to the latest non-prerelease patch number in that series."""
    release_re = re.compile(r'^v(\d+)\.(\d+)\.(\d+)$')
    latest: dict[tuple[int, int], int] = {}
    for release in releases:
        if release['prerelease'] or not (m := release_re.match(release['tag_name'])):
            continue
        series = (int(m.group(1)), int(m.group(2)))
        latest[series] = max(latest.get(series, -1), int(m.group(3)))
    return latest


# Envoy supports roughly the four most recent minor series; older ones get no security fixes.
SUPPORTED_SERIES_COUNT = 4


def warn_if_unsupported(series: tuple[int, int], latest: dict[tuple[int, int], int]) -> None:
    newest = sorted(latest, reverse=True)
    if series in newest[:SUPPORTED_SERIES_COUNT]:
        return
    newest_version = f'{newest[0][0]}.{newest[0][1]}.{latest[newest[0]]}'
    print(
        f'WARNING: envoy {series[0]}.{series[1]} is no longer among the {SUPPORTED_SERIES_COUNT} most recent minor '
        f'series and is likely out of support. The newest release is v{newest_version}. Minor upgrades may '
        f'contain breaking changes: update by hand after reading the envoy version history.',
        file=sys.stderr,
    )


def update_files(old_version: str, new_version: str) -> None:
    """Replace the envoy image tag in all envoy image files."""
    old_image = f'envoyproxy/envoy:v{old_version}'
    new_image = f'envoyproxy/envoy:v{new_version}'
    for f in ENVOY_IMAGE_FILES:
        updated = f.read_text().replace(old_image, new_image)
        f.write_text(updated)
        print(f'  Updated {f.relative_to(REPO_ROOT)}')


def main() -> None:
    series_str, current_version = current_envoy_version()
    print(f'Current version: v{current_version} (series {series_str})')
    print('Querying GitHub for envoy releases...')

    latest = latest_patches_by_series(fetch_releases())
    major, minor = series_str.split('.')
    series = (int(major), int(minor))
    warn_if_unsupported(series, latest)

    if series not in latest:
        raise SystemExit(f'ERROR: No releases found for series {series_str}')
    latest_version = f'{series_str}.{latest[series]}'

    if current_version == latest_version:
        print(f'Already up to date: v{current_version}')
        sys.exit(2)

    print(f'Updating v{current_version} -> v{latest_version}')
    update_files(current_version, latest_version)


if __name__ == '__main__':
    main()
