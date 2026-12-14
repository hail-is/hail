import pathlib
import re
import sys

import yaml

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))

from check_migration_edits import check_edits, migrations_by_path, resolve_script

OLD = 'a' * 40
NEW = 'b' * 40

_INPUTS = [{'from': '/repo/batch/sql', 'to': '/io/sql'}]


def test_resolve_script():
    assert resolve_script('/io/sql/001-foo.sql', _INPUTS) == 'batch/sql/001-foo.sql'
    assert resolve_script('/io/other/001-foo.sql', _INPUTS) is None


def test_resolve_script_ignores_trailing_slashes():
    assert resolve_script('/io/sql/001-foo.sql', [{'from': '/repo/batch/sql/', 'to': '/io/sql/'}]) == (
        'batch/sql/001-foo.sql'
    )


def _migrations(**entry):
    return {'batch/sql/001-foo.sql': {'name': 'foo', 'script': '/io/sql/001-foo.sql', **entry}}


def test_edit_with_old_sha1_listed_passes():
    assert not check_edits({'batch/sql/001-foo.sql': (OLD, NEW)}, _migrations(previousSha1s=[OLD]))


def test_edit_without_previous_sha1s_fails():
    errors = check_edits({'batch/sql/001-foo.sql': (OLD, NEW)}, _migrations())
    assert len(errors) == 1
    assert OLD in errors[0]


def test_edit_listing_a_different_sha1_fails():
    errors = check_edits({'batch/sql/001-foo.sql': (OLD, NEW)}, _migrations(previousSha1s=['c' * 40]))
    assert len(errors) == 1
    assert OLD in errors[0]


def test_listing_current_sha1_fails():
    errors = check_edits({'batch/sql/001-foo.sql': (OLD, NEW)}, _migrations(previousSha1s=[OLD, NEW]))
    assert len(errors) == 1
    assert NEW in errors[0]


def test_previous_sha1s_must_be_a_list():
    errors = check_edits({'batch/sql/001-foo.sql': (OLD, NEW)}, _migrations(previousSha1s=OLD))
    assert len(errors) == 1


def test_edit_to_non_migration_fails():
    errors = check_edits({'batch/sql/helper.sql': (OLD, NEW)}, _migrations(previousSha1s=[OLD]))
    assert len(errors) == 1
    assert 'not a migration' in errors[0]


# Against the real build.yaml

_BUILD = yaml.safe_load((pathlib.Path(__file__).parents[2] / 'build.yaml').read_text())


def test_every_migration_resolves_to_a_repo_path():
    for step in _BUILD['steps']:
        if step.get('kind') != 'createDatabase2':
            continue
        for m in step['migrations']:
            assert resolve_script(m['script'], step.get('inputs') or []) is not None, (step['name'], m)


def test_previous_sha1s_are_well_formed():
    for path, m in migrations_by_path(_BUILD).items():
        previous = m.get('previousSha1s', [])
        assert isinstance(previous, list), path
        for sha1 in previous:
            assert re.fullmatch(r'[0-9a-f]{40}', sha1), (path, sha1)
