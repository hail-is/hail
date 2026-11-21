"""Conformance tests for matrix tables written in the columnar format.

These read Hail's output with pyarrow, independently of Hail, and check it against the columnar
format specification (``dev-docs/hail-query/columnar-format-spec.md``).
"""

import re
import secrets

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

import hail as hl
import hailtop.fs as hfs
from hail import ir
from hail.utils import FatalError, new_temp_file
from hail.utils.java import Env
from hail.utils.misc import is_committed

from ..columnar_helpers import (
    CUSTOM_REFERENCE_GENOME,
    FILE_REF,
    MANIFEST_FIELDS,
    TYPE_CASES,
    UUID,
    assert_has_type,
    assert_same_dataset,
    column_file,
    corrupt_column_chunks_except,
    corrupt_pages_except,
    custom_reference_genome,
    data_file_paths,
    data_files,
    decode_schema,
    drop_checksum,
    field,
    file_table,
    file_table_path,
    read_manifest,
    read_parquet_file,
    required_by_index,
    rewrite_file_table,
    rewrite_with_one_row_pages,
    to_python,
)
from ..helpers import resource


def write_columnar(
    mt: hl.MatrixTable,
    path: str,
    overwrite: bool = False,
    leaf_cap: int = ir.MatrixColumnarWriter.LEAF_CAP,
    byte_cap: int = ir.MatrixColumnarWriter.BYTE_CAP,
) -> None:
    Env.backend().execute(ir.MatrixWrite(mt._mir, ir.MatrixColumnarWriter(path, overwrite, leaf_cap, byte_cap)))


def matrix_table(n_rows: int = 6, n_cols: int = 4, n_partitions: int = 2) -> hl.MatrixTable:
    """A matrix table with row, column, entry and global fields, missing entries, and present entries
    with a missing field. The ``missing_entries`` fixture in ``resources/columnar`` holds the default
    matrix table, and must change with it."""
    mt = hl.utils.range_matrix_table(n_rows, n_cols, n_partitions=n_partitions)
    mt = mt.annotate_rows(r=hl.str(mt.row_idx))
    mt = mt.annotate_cols(s=hl.str(mt.col_idx))
    mt = mt.annotate_entries(
        x=mt.row_idx * 10 + mt.col_idx,
        y=hl.or_missing((mt.row_idx + mt.col_idx) % 3 != 0, hl.str(mt.col_idx)),
    )
    mt = mt.filter_entries((mt.row_idx + mt.col_idx) % 4 != 1)
    return mt.annotate_globals(g=5)


def test_manifest_describes_a_matrix_table():
    path = new_temp_file(extension='mt')
    write_columnar(matrix_table(n_cols=4), path)

    manifest = read_manifest(path)
    assert set(manifest) == MANIFEST_FIELDS | {'cols', 'entries'}
    assert manifest['kind'] == 'matrix_table'
    assert manifest['rows']['key'] == ['row_idx']
    assert set(manifest['cols']) == {'schema', 'key', 'distinctly_keyed', 'files'}
    assert manifest['cols']['key'] == ['col_idx']
    assert manifest['cols']['distinctly_keyed'] is True
    assert set(manifest['entries']) == {'schema', 'layout', 'files'}
    assert manifest['entries']['layout'] == 'dense'
    for component in ('rows', 'cols', 'entries'):
        files = manifest[component]['files']
        assert files['container'] == 'parquet'
        assert re.fullmatch(f'{component}/files-{UUID}\\.parquet', files['path']), files
    assert manifest['internal_fields'] == {
        'row_id': '__row_id',
        'col_idx': '__col_idx',
        'entry_valid': '__entry_valid',
    }
    assert decode_schema(manifest['globals']['schema']).names == ['g']


ENTRY_SCHEMA = pa.schema([
    field('__row_id', pa.int64(), 1, nullable=False),
    field('__entry_valid', pa.list_(field('element', pa.bool_(), 3, nullable=False)), 2, nullable=False),
    field('x', pa.list_(field('element', pa.int32(), 5)), 4, nullable=False),
    field('y', pa.list_(field('element', pa.string(), 7)), 6, nullable=False),
])


def test_entry_files_have_the_manifest_schema():
    path = new_temp_file(extension='mt')
    write_columnar(matrix_table(), path)

    schema = decode_schema(read_manifest(path)['entries']['schema'])
    assert schema.equals(ENTRY_SCHEMA, check_metadata=True), schema
    for _, _, entry_files in data_files(path):
        assert len(entry_files) == 1
        assert entry_files[0].schema_arrow.equals(schema, check_metadata=True)


def test_entry_files_hold_each_rows_entries_by_column():
    n_rows, n_cols = 6, 4
    path = new_temp_file(extension='mt')
    write_columnar(matrix_table(n_rows, n_cols), path)

    row_id = read_manifest(path)['internal_fields']['row_id']
    entry_valid = read_manifest(path)['internal_fields']['entry_valid']
    entries = []
    for _, row_file, (entry_file,) in data_files(path):
        rows = row_file.read().to_pylist()
        part_entries = entry_file.read().to_pylist()
        assert [e[row_id] for e in part_entries] == [r[row_id] for r in rows]
        entries.extend(part_entries)

    assert len(entries) == n_rows
    for i, e in enumerate(entries):
        # matrix_table's definition: entry (i, j) is missing when (i + j) % 4 == 1, and its field y
        # is missing when (i + j) % 3 == 0.
        valid = [(i + j) % 4 != 1 for j in range(n_cols)]
        assert e[entry_valid] == valid
        assert e['x'] == [i * 10 + j if valid[j] else None for j in range(n_cols)]
        assert e['y'] == [str(j) if valid[j] and (i + j) % 3 != 0 else None for j in range(n_cols)]
    # Both kinds of missing value occur.
    assert any(not v for e in entries for v in e[entry_valid])
    assert any(v and y is None for e in entries for v, y in zip(e[entry_valid], e['y']))


def test_column_file_holds_each_columns_index_and_fields():
    path = new_temp_file(extension='mt')
    write_columnar(matrix_table(n_cols=4), path)

    schema = decode_schema(read_manifest(path)['cols']['schema'])
    expected = pa.schema([
        field('__col_idx', pa.int32(), 1, nullable=False),
        field('col_idx', pa.int32(), 2, nullable=False),
        field('s', pa.string(), 3, nullable=False),
    ])
    assert schema.equals(expected, check_metadata=True), schema
    file = column_file(path)
    assert file.schema_arrow.equals(schema, check_metadata=True)
    assert file.read().to_pylist() == [{'__col_idx': j, 'col_idx': j, 's': str(j)} for j in range(4)]


def file_table_schema(*fields: tuple) -> pa.Schema:
    """The schema of a file table whose fields before ``file`` are ``fields``, each a name and a type."""
    n = len(fields)
    file_ref = pa.struct([
        field('path', pa.string(), n + 2, nullable=False),
        field('container', pa.string(), n + 3, nullable=False),
    ])
    return pa.schema([
        *[field(name, typ, i, nullable=False) for i, (name, typ) in enumerate(fields, start=1)],
        field('file', file_ref, n + 1, nullable=False),
    ])


def test_columns_file_table_lists_one_column_block_that_holds_every_column():
    path = new_temp_file(extension='mt')
    write_columnar(matrix_table(n_cols=4), path)

    table = file_table(path, 'cols')
    expected = file_table_schema(('block_index', pa.int32()), ('col_start', pa.int32()), ('col_count', pa.int32()))
    assert table.schema_arrow.equals(expected, check_metadata=True), table.schema_arrow
    (block,) = table.read().to_pylist()
    assert (block['block_index'], block['col_start'], block['col_count']) == (0, 0, 4)
    assert block['file']['container'] == 'parquet'
    assert re.fullmatch(f'cols/block-0-{UUID}\\.parquet', block['file']['path']), block


def test_entries_file_table_lists_the_entry_file_of_each_row_partition():
    path = new_temp_file(extension='mt')
    write_columnar(matrix_table(), path)

    table = file_table(path, 'entries')
    expected = file_table_schema(('partition_index', pa.int32()), ('block_index', pa.int32()))
    assert table.schema_arrow.equals(expected, check_metadata=True), table.schema_arrow
    entries = table.read().to_pylist()
    partitions = data_files(path)
    assert [(e['partition_index'], e['block_index']) for e in entries] == [(i, 0) for i in range(len(partitions))]
    for e, (partition, row_file, (entry_file,)) in zip(entries, partitions):
        assert e['file']['container'] == 'parquet'
        assert e['file']['path'].startswith(f'entries/part-{e["partition_index"]}-block-0-')
        # A row file and its entry file share a UUID.
        assert e['file']['path'][-len('.parquet') - 36 :] == partition['file']['path'][-len('.parquet') - 36 :]
        assert entry_file.metadata.num_rows == row_file.metadata.num_rows == partition['row_count']

    # The rows file table of a matrix table is a table's: it doesn't list entry files.
    rows = file_table(path, 'rows').schema_arrow
    assert rows.names == ['partition_index', 'start', 'end', 'row_count', 'file']
    assert rows.field('file').type.equals(FILE_REF)


@pytest.mark.parametrize(
    'key_cols, distinctly_keyed',
    [
        (lambda mt: mt, True),
        (lambda mt: mt.key_cols_by(k=mt.col_idx // 2), False),
        # Unkeyed columns are never distinctly keyed, as unkeyed rows aren't.
        (lambda mt: mt.key_cols_by(), False),
    ],
)
def test_manifest_records_whether_columns_are_distinctly_keyed(key_cols, distinctly_keyed):
    mt = key_cols(matrix_table(n_cols=4))
    path = new_temp_file(extension='mt')
    write_columnar(mt, path)

    manifest = read_manifest(path)
    assert manifest['cols']['key'] == list(mt.col_key)
    assert manifest['cols']['distinctly_keyed'] is distinctly_keyed
    assert_reads_as(path, mt)


def row_group_sizes(file) -> list:
    return [file.metadata.row_group(i).num_rows for i in range(file.metadata.num_row_groups)]


def max_leaf_values(file) -> int:
    """The most values any leaf field of ``file`` holds in one row group."""
    metadata = file.metadata
    return max(
        metadata.row_group(i).column(j).num_values
        for i in range(metadata.num_row_groups)
        for j in range(metadata.num_columns)
    )


def test_row_groups_end_at_the_leaf_cap_in_row_and_entry_files_alike():
    # 5 rows per partition, and 5 values per row in each leaf of the entry file, so a leaf cap of 12
    # fits 2 rows in a row group.
    path = new_temp_file(extension='mt')
    write_columnar(matrix_table(n_rows=10, n_cols=5, n_partitions=2), path, leaf_cap=12)

    for _, row_file, (entry_file,) in data_files(path):
        assert row_group_sizes(row_file) == row_group_sizes(entry_file) == [2, 2, 1]
        assert max_leaf_values(entry_file) <= 12
        for i in range(entry_file.metadata.num_row_groups):
            entry_file.read_row_group(i)


def test_row_groups_end_at_the_leaf_cap_of_a_nested_entry_field():
    # Row i has 2 entries holding arrays of length i, so the array's leaf holds 2 * max(i, 1) values
    # for row i: 2, 2, 4, 6 and 8 for rows 0 to 4. A leaf cap of 8 groups them as [0, 1, 2], [3], [4].
    mt = hl.utils.range_matrix_table(5, 2, n_partitions=1)
    mt = mt.annotate_entries(a=hl.range(mt.row_idx))
    path = new_temp_file(extension='mt')
    write_columnar(mt, path, leaf_cap=8)

    ((_, row_file, (entry_file,)),) = data_files(path)
    assert row_group_sizes(row_file) == row_group_sizes(entry_file) == [3, 1, 1]
    assert max_leaf_values(entry_file) == 8
    entries = [e for i in range(entry_file.metadata.num_row_groups) for e in entry_file.read_row_group(i).to_pylist()]
    assert [e['a'] for e in entries] == [[list(range(i))] * 2 for i in range(5)]


def test_row_groups_end_at_the_byte_cap_of_a_string_entry_field():
    # Each row has 2 entries holding the same 4-byte string, which dictionary encoding stores in far
    # fewer bytes, so the target size never ends a row group. The string's leaf holds 8 bytes per
    # row, and a byte cap of 20 fits 2 rows in a row group.
    mt = hl.utils.range_matrix_table(5, 2, n_partitions=1)
    mt = mt.annotate_entries(s='PASS')
    path = new_temp_file(extension='mt')
    write_columnar(mt, path, byte_cap=20)

    ((_, row_file, (entry_file,)),) = data_files(path)
    assert row_group_sizes(row_file) == row_group_sizes(entry_file) == [2, 2, 1]
    assert [e['s'] for e in read_row_groups(entry_file).to_pylist()] == [['PASS'] * 2] * 5


def test_the_byte_cap_counts_each_string_leaf_of_a_struct_entry_field_on_its_own():
    # Each row has 3 entries of a struct of 2 strings of 2 bytes each: 6 bytes per row in each
    # string's leaf, so a byte cap of 12 fits 2 rows in a row group, though the struct holds 12
    # bytes per row in all.
    mt = hl.utils.range_matrix_table(3, 3, n_partitions=1)
    mt = mt.select_entries(t=hl.struct(u='ab', v='cd'))
    path = new_temp_file(extension='mt')
    write_columnar(mt, path, byte_cap=12)

    ((_, row_file, (entry_file,)),) = data_files(path)
    assert row_group_sizes(row_file) == row_group_sizes(entry_file) == [2, 1]
    assert [e['t'] for e in read_row_groups(entry_file).to_pylist()] == [[{'u': 'ab', 'v': 'cd'}] * 3] * 3


@pytest.mark.parametrize(
    'n_cols, entry, caps, message',
    [
        # 4 values per row in every leaf.
        (
            4,
            lambda mt: hl.struct(x=mt.col_idx),
            {'leaf_cap': 3},
            "more than 3 values in each entry field.*there are 4 columns",
        ),
        # Row 2 has 2 arrays of length 2, which is 4 values in the array's leaf.
        (2, lambda mt: hl.struct(a=hl.range(mt.row_idx)), {'leaf_cap': 3}, "more than 3 values in entry field 'a'"),
        # 3 entries of a struct whose first string has 4 bytes, which is 12 bytes in its leaf.
        (
            3,
            lambda mt: hl.struct(t=hl.struct(u='abcd', v='x')),
            {'byte_cap': 10},
            "more than 10 bytes of strings or binaries in entry field 't'",
        ),
    ],
)
def test_a_row_whose_entries_exceed_a_cap_fails_the_write(n_cols, entry, caps, message):
    mt = hl.utils.range_matrix_table(3, n_cols, n_partitions=1)
    mt = mt.select_entries(**entry(mt))
    path = new_temp_file(extension='mt')
    with pytest.raises(FatalError, match=message):
        write_columnar(mt, path, **caps)
    assert not is_committed(path)


@pytest.mark.parametrize(
    'annotate, message',
    [
        (lambda mt: mt.annotate_rows(**{'__row_uid': mt.row_idx}), "row field '__row_uid' can't be stored"),
        (lambda mt: mt.annotate_cols(**{'__col_uid': mt.col_idx}), "column field '__col_uid' can't be stored"),
    ],
)
def test_a_field_named_like_a_uid_fails_the_write(annotate, message):
    mt = annotate(hl.utils.range_matrix_table(2, 2, n_partitions=1))
    path = new_temp_file(extension='mt')
    with pytest.raises(FatalError, match=message):
        write_columnar(mt, path)
    assert not is_committed(path)


def hail_entries(mt: hl.MatrixTable) -> list:
    """The present entries of ``mt``, each with its row's and its column's fields, as Hail gives them."""
    return [to_python(e) for e in mt.entries().collect()]


def read_row_groups(file) -> pa.Table:
    """Reads ``file`` one whole row group at a time."""
    return pa.concat_tables([file.read_row_group(i) for i in range(file.metadata.num_row_groups)])


def joined_entries(path: str) -> list:
    """The present entries of the columnar matrix table at ``path``, each with its row's and its
    column's fields, read with pyarrow alone. Entries are joined to columns by column index and to
    rows by Row ID, as a generic engine would."""
    manifest = read_manifest(path)
    internal = manifest['internal_fields']
    row_id, col_idx, entry_valid = internal['row_id'], internal['col_idx'], internal['entry_valid']
    (block,) = file_table(path, 'cols').read().to_pylist()
    width = block['col_count']

    files = data_files(path)
    rows = pa.concat_tables([read_row_groups(row_file) for _, row_file, _ in files])
    entries = pa.concat_tables([read_row_groups(entry_file) for _, _, (entry_file,) in files]).combine_chunks()
    entry_fields = [n for n in entries.column_names if n not in (row_id, entry_valid)]

    # One row per (row, column), at list position j of its row's lists.
    valid = entries[entry_valid].chunk(0)
    assert pc.all(pc.equal(pc.list_value_length(valid), width)).as_py()
    parents = pc.list_parent_indices(valid)
    positions = pc.subtract(pa.array(np.arange(len(parents))), pc.multiply(parents, width))
    exploded = pa.table({
        row_id: pc.take(entries[row_id], parents),
        col_idx: pc.cast(pc.add(positions, block['col_start']), pa.int32()),
        entry_valid: pc.list_flatten(valid),
        **{f: pc.list_flatten(entries[f].chunk(0)) for f in entry_fields},
    })
    present = exploded.filter(exploded[entry_valid]).drop_columns([entry_valid])

    cols = read_row_groups(read_parquet_file(f'{path}/{block["file"]["path"]}'))
    joined = present.join(rows, row_id).join(cols, col_idx)
    return joined.sort_by([(row_id, 'ascending'), (col_idx, 'ascending')]).drop_columns([row_id, col_idx]).to_pylist()


def test_joining_entries_to_rows_and_columns_gives_the_matrix_tables_entries():
    mt = matrix_table(n_rows=12, n_cols=5, n_partitions=3)
    path = new_temp_file(extension='mt')
    # A small leaf cap, so that files have several row groups.
    write_columnar(mt, path, leaf_cap=10)

    assert joined_entries(path) == hail_entries(mt)


MISSING_ENTRIES_FIXTURE = 'columnar/0.1/matrix_table/missing_entries'


def test_output_matches_the_missing_entries_fixture():
    path = new_temp_file(extension='mt')
    write_columnar(matrix_table(), path)

    assert_same_dataset(path, resource(MISSING_ENTRIES_FIXTURE))


def test_missing_entries_fixture_holds_the_matrix_tables_entries():
    assert joined_entries(resource(MISSING_ENTRIES_FIXTURE)) == [
        to_python(e) for e in matrix_table().entries().collect()
    ]


def test_internal_field_names_do_not_collide_with_user_fields():
    mt = hl.utils.range_matrix_table(2, 2, n_partitions=1)
    mt = mt.annotate_rows(__row_id=1)
    # The Row ID field is in entry files too, so it must not collide with entry fields either.
    mt = mt.annotate_entries(__row_id1=2, __entry_valid=True)
    mt = mt.annotate_cols(__col_idx=3)
    path = new_temp_file(extension='mt')
    write_columnar(mt, path)

    assert read_manifest(path)['internal_fields'] == {
        'row_id': '__row_id2',
        'col_idx': '__col_idx1',
        'entry_valid': '__entry_valid1',
    }
    assert joined_entries(path) == hail_entries(mt)


def test_manifest_defines_the_reference_genomes_of_column_and_entry_fields():
    rg = custom_reference_genome()
    mt = hl.utils.range_matrix_table(2, 2, n_partitions=1)
    mt = mt.annotate_cols(l=hl.locus('1', mt.col_idx + 1, reference_genome='GRCh37'))
    mt = mt.annotate_entries(l2=hl.locus('chr1', mt.row_idx + 1, reference_genome=rg))
    path = new_temp_file(extension='mt')
    write_columnar(mt, path)

    assert read_manifest(path)['reference_genomes'] == [CUSTOM_REFERENCE_GENOME]


def test_an_interpreted_write_records_the_row_key():
    mt = matrix_table(n_rows=9, n_cols=2, n_partitions=3)
    mt = mt.annotate_rows(a=mt.row_idx // 4).key_rows_by('a', 'row_idx')
    # A shuffle has no lowered implementation, so the write is interpreted rather than lowered.
    mt = mt.repartition(3).key_rows_by('a')
    path = new_temp_file(extension='mt')
    write_columnar(mt, path)

    manifest = read_manifest(path)
    assert manifest['rows']['key'] == ['a']
    assert manifest['rows']['distinctly_keyed'] is False
    partitions = [p for p, _, _ in data_files(path) if p['row_count'] > 0]
    assert [(p['start'], p['end']) for p in partitions] == [({'a': a}, {'a': a}) for a in range(3)]

    # entries() orders entries by row key and then column key, so rows sharing a key interleave.
    def by_position(entries: list) -> list:
        return sorted(entries, key=lambda e: (e['row_idx'], e['col_idx']))

    assert by_position(joined_entries(path)) == by_position(hail_entries(mt))


def test_a_matrix_table_with_no_columns_has_one_empty_column_block():
    mt = hl.utils.range_matrix_table(3, 0, n_partitions=1)
    mt = mt.annotate_entries(x=mt.row_idx)
    path = new_temp_file(extension='mt')
    write_columnar(mt, path)

    manifest = read_manifest(path)
    (block,) = file_table(path, 'cols').read().to_pylist()
    assert (block['col_start'], block['col_count']) == (0, 0)
    assert column_file(path).read().num_rows == 0
    ((_, _, (entry_file,)),) = data_files(path)
    entry_valid = manifest['internal_fields']['entry_valid']
    assert [(e[entry_valid], e['x']) for e in entry_file.read().to_pylist()] == [([], [])] * 3


@pytest.mark.parametrize('case', TYPE_CASES.keys())
def test_column_and_entry_fields_have_the_specified_extension_and_encoding(case):
    c = TYPE_CASES[case]()
    # Column j, and every entry in it, holds c.values[j].
    mt = hl.utils.range_matrix_table(2, len(c.values), n_partitions=1)
    mt = mt.annotate_cols(cx=required_by_index(mt.col_idx, c.values, c.typ))
    mt = mt.annotate_entries(x=mt.cx)
    path = new_temp_file(extension='mt')
    write_columnar(mt, path)

    # The manifest schemas, which equal the files' ARROW:schema. pyarrow's Parquet reader drops the
    # extension type of a required ndarray from a file's schema_arrow.
    manifest = read_manifest(path)
    assert_has_type(decode_schema(manifest['cols']['schema']).field('cx'), c)
    element = decode_schema(manifest['entries']['schema']).field('x').type.value_field
    assert element.nullable
    assert_has_type(element, c)

    assert [r['cx'] for r in column_file(path).read().to_pylist()] == c.stored
    ((_, _, (entry_file,)),) = data_files(path)
    assert [e['x'] for e in entry_file.read().to_pylist()] == [c.stored] * 2


def read_columnar(path: str) -> hl.MatrixTable:
    return hl.MatrixTable(ir.MatrixRead(ir.MatrixColumnarReader(path)))


def assert_reads_as(path: str, expected: hl.MatrixTable) -> None:
    """The columnar matrix table at ``path`` reads as ``expected``: the same keys, types and values, with
    rows and columns in the same order."""
    actual = read_columnar(path)
    assert list(actual.row_key) == list(expected.row_key)
    assert list(actual.col_key) == list(expected.col_key)
    assert actual._same(expected)

    def keys(mt: hl.MatrixTable) -> tuple:
        return mt.aggregate_rows(hl.agg.collect(mt.row_key)), mt.aggregate_cols(hl.agg.collect(mt.col_key))

    assert keys(actual) == keys(expected)


def test_missing_entries_fixture_reads_as_the_matrix_table_it_holds():
    assert_reads_as(resource(MISSING_ENTRIES_FIXTURE), matrix_table())


def test_round_trip_preserves_values():
    mt = matrix_table(n_rows=12, n_cols=5, n_partitions=3)
    path = new_temp_file(extension='mt')
    # A small leaf cap, so that files have several row groups.
    write_columnar(mt, path, leaf_cap=10)

    assert_reads_as(path, mt)


@pytest.mark.parametrize('case', TYPE_CASES.keys())
def test_round_trip_of_column_and_entry_fields_preserves_values(case):
    c = TYPE_CASES[case]()
    # Column j, and every entry in it, holds c.values[j]. Entry (i, j) is missing when i + j is odd,
    # and its field x_opt when i + j is a multiple of 3.
    mt = hl.utils.range_matrix_table(3, len(c.values), n_partitions=2)
    mt = mt.annotate_cols(cx=required_by_index(mt.col_idx, c.values, c.typ))
    mt = mt.annotate_entries(
        x=mt.cx,
        x_opt=hl.or_missing((mt.row_idx + mt.col_idx) % 3 != 0, mt.cx),
        x_arr=hl.array([mt.cx, hl.missing(c.typ)]),
    )
    mt = mt.filter_entries((mt.row_idx + mt.col_idx) % 2 == 0)
    path = new_temp_file(extension='mt')
    write_columnar(mt, path)

    assert_reads_as(path, mt)


def localized_entries(mt: hl.MatrixTable) -> list:
    """Each row's entries, with ``None`` for a missing entry."""
    return [[None if e is None else dict(e) for e in r.es] for r in mt.localize_entries('es').collect()]


def test_missing_entries_stay_distinct_from_present_entries_with_missing_fields():
    n_rows, n_cols = 6, 4
    mt = read_columnar(resource(MISSING_ENTRIES_FIXTURE))

    # matrix_table's definition: entry (i, j) is missing when (i + j) % 4 == 1, and its field y is
    # missing when (i + j) % 3 == 0.
    assert localized_entries(mt) == [
        [
            None if (i + j) % 4 == 1 else {'x': i * 10 + j, 'y': None if (i + j) % 3 == 0 else str(j)}
            for j in range(n_cols)
        ]
        for i in range(n_rows)
    ]


def test_columns_come_from_the_column_file_and_globals_from_the_globals_file():
    mt = read_columnar(resource(MISSING_ENTRIES_FIXTURE))

    assert mt.cols().collect() == [hl.Struct(col_idx=j, s=str(j)) for j in range(4)]
    assert hl.eval(mt.globals) == hl.Struct(g=5)
    assert mt.count_cols() == 4


def entry_file_paths(path: str) -> list:
    return [f for _, entry_files in data_file_paths(path) for f in entry_files]


def test_entry_files_and_their_file_table_are_not_opened_when_no_entry_fields_are_requested():
    mt = matrix_table()
    path = new_temp_file(extension='mt')
    write_columnar(mt, path)
    for file_path in [*entry_file_paths(path), file_table_path(path, 'entries')]:
        hfs.remove(file_path)
        drop_checksum(file_path)

    actual = read_columnar(path)
    assert actual.rows().collect() == mt.rows().collect()
    assert actual.cols().collect() == mt.cols().collect()
    assert actual.count() == (6, 4)
    with pytest.raises(FatalError):
        actual.entries().collect()


def test_projecting_entry_fields_reads_only_those_fields_lists():
    mt = matrix_table()
    path = new_temp_file(extension='mt')
    write_columnar(mt, path)
    internal = read_manifest(path)['internal_fields']
    for file_path in entry_file_paths(path):
        corrupt_column_chunks_except(
            file_path, {internal['row_id'], f'{internal["entry_valid"]}.list.element', 'x.list.element'}
        )

    def project(m: hl.MatrixTable) -> list:
        return localized_entries(m.select_entries('x'))

    assert project(read_columnar(path)) == project(mt)
    # Reading any other entry field reads a zeroed chunk.
    with pytest.raises(FatalError):
        read_columnar(path).select_entries('y').entries().collect()


def test_reading_only_whether_entries_are_missing_reads_only_the_entry_validity_list():
    mt = matrix_table()
    path = new_temp_file(extension='mt')
    write_columnar(mt, path)
    internal = read_manifest(path)['internal_fields']
    for file_path in entry_file_paths(path):
        corrupt_column_chunks_except(file_path, {internal['row_id'], f'{internal["entry_valid"]}.list.element'})

    def project(m: hl.MatrixTable) -> list:
        return localized_entries(m.select_entries())

    assert project(read_columnar(path)) == project(mt)


def test_an_entry_field_named_like_the_row_uid_round_trips():
    mt = hl.utils.range_matrix_table(3, 2, n_partitions=1)
    mt = mt.annotate_entries(__row_uid=mt.row_idx * 10 + mt.col_idx)
    path = new_temp_file(extension='mt')
    write_columnar(mt, path)

    assert_reads_as(path, mt)


def rewrite_entry_file(path: str, f) -> None:
    """Rewrites the matrix table's first entry file with pyarrow, replacing its table ``t`` with ``f(t)``.
    The file keeps its Arrow schema."""
    file_path = entry_file_paths(path)[0]
    table = read_parquet_file(file_path).read()
    with hfs.open(file_path, 'wb') as out:
        pq.write_table(f(table), out, store_schema=True)
    drop_checksum(file_path)


def test_a_row_id_mismatch_fails_the_read():
    path = new_temp_file(extension='mt')
    write_columnar(matrix_table(), path)
    row_id = read_manifest(path)['internal_fields']['row_id']

    def shift_row_ids(t: pa.Table) -> pa.Table:
        i = t.schema.get_field_index(row_id)
        return t.set_column(i, t.schema.field(i), pc.add(t[row_id], 1))

    rewrite_entry_file(path, shift_row_ids)
    with pytest.raises(FatalError, match='Row ID'):
        read_columnar(path).entries().collect()


def test_an_entry_file_with_fewer_rows_than_its_row_file_fails_the_read():
    path = new_temp_file(extension='mt')
    write_columnar(matrix_table(), path)

    rewrite_entry_file(path, lambda t: t.slice(0, t.num_rows - 1))
    with pytest.raises(FatalError, match='length mismatch'):
        read_columnar(path).entries().collect()


def test_an_entry_list_of_the_wrong_length_fails_the_read():
    path = new_temp_file(extension='mt')
    write_columnar(matrix_table(), path)

    def drop_last_x(t: pa.Table) -> pa.Table:
        i = t.schema.get_field_index('x')
        x = pa.array([v[:-1] for v in t['x'].to_pylist()], t.schema.field(i).type)
        return t.set_column(i, t.schema.field(i), x)

    rewrite_entry_file(path, drop_last_x)
    with pytest.raises(FatalError, match='4 columns'):
        read_columnar(path).entries().collect()


def two_column_blocks(blocks: list) -> list:
    (block,) = blocks
    return [{**block, 'col_count': 2}, {**block, 'block_index': 1, 'col_start': 2, 'col_count': 2}]


FILE_TABLE_EDITS = {
    'more than one column block': ('cols', two_column_blocks, 'only one column block'),
    'a column block that does not start at column 0': (
        'cols',
        lambda blocks: [{**b, 'col_start': 1} for b in blocks],
        'column block 0 has col_start 1',
    ),
    'a block_index that is not the position of its column block': (
        'cols',
        lambda blocks: [{**b, 'block_index': 1} for b in blocks],
        'columns file table row 0 has block_index 1',
    ),
    'a col_count that is not the number of columns in the column file': (
        'cols',
        lambda blocks: [{**b, 'col_count': 3} for b in blocks],
        'the column file has 4 columns, but the columns file table has 3',
    ),
    'no entry file for a row partition': (
        'entries',
        lambda entries: entries[:-1],
        'the entries file table has 1 rows, but the matrix table has 2 row partitions',
    ),
    'entry files out of row partition order': (
        'entries',
        lambda entries: entries[::-1],
        'entries file table row 0 has partition_index 1',
    ),
    'a partition_index that is not the position of its row partition': (
        'rows',
        lambda partitions: [{**p, 'partition_index': p['partition_index'] + 1} for p in partitions],
        'rows file table row 0 has partition_index 1',
    ),
}


@pytest.mark.parametrize('component, edit, message', FILE_TABLE_EDITS.values(), ids=FILE_TABLE_EDITS.keys())
def test_a_file_table_that_breaks_the_spec_fails_the_read(component, edit, message):
    path = new_temp_file(extension='mt')
    write_columnar(matrix_table(n_cols=4, n_partitions=2), path)

    rewrite_file_table(path, component, edit)
    with pytest.raises(FatalError, match=message):
        mt = read_columnar(path)
        mt.cols().collect()
        mt.entries().collect()


def test_round_trip_of_a_matrix_table_with_no_columns():
    mt = hl.utils.range_matrix_table(3, 0, n_partitions=1)
    mt = mt.annotate_entries(x=mt.row_idx)
    path = new_temp_file(extension='mt')
    write_columnar(mt, path)

    assert_reads_as(path, mt)


def test_reading_defines_the_matrix_tables_reference_genomes():
    name = f'ColumnarMatrixRead{secrets.token_hex(4)}'
    rg = hl.ReferenceGenome(name, ['b', 'a'], {'b': 100, 'a': 50})
    mt = hl.utils.range_matrix_table(2, 2, n_partitions=1)
    mt = mt.annotate_entries(l=hl.locus(hl.literal(['a', 'b'])[mt.col_idx], mt.row_idx + 1, reference_genome=rg))
    path = new_temp_file(extension='mt')
    write_columnar(mt, path)
    Env.backend().remove_reference(name)

    try:
        actual = read_columnar(path)
        assert hl.get_reference(name).contigs == ['b', 'a']
        assert [(e.l.contig, e.l.position) for e in actual.entries().collect()] == [
            ('a', 1),
            ('b', 1),
            ('a', 2),
            ('b', 2),
        ]
    finally:
        Env.backend().remove_reference(name)


def test_a_table_is_not_a_matrix_table():
    with pytest.raises(FatalError, match='is a table, not a matrix table'):
        read_columnar(resource('columnar/0.1/table/keyed')).count()


def test_a_matrix_table_is_not_a_table():
    with pytest.raises(FatalError, match='is a matrix table, not a table'):
        hl.Table(ir.TableRead(ir.TableColumnarReader(resource(MISSING_ENTRIES_FIXTURE)))).count()


# Key-range reads


def read_columnar_intervals(path: str, intervals: list, filter_intervals: bool = False) -> hl.MatrixTable:
    return hl.MatrixTable(ir.MatrixRead(ir.MatrixColumnarReader(path, intervals, filter_intervals)))


def row_partitions(mt: hl.MatrixTable) -> list:
    """The ``row_idx`` of each row of each partition of ``mt``."""
    rows = (
        mt.rows()
        .key_by()
        ._map_partitions(lambda p: hl.array([hl.struct(idx=p.map(lambda r: r.row_idx).to_array())])._to_stream())
    )
    return [r.idx for r in rows.collect()]


def assert_same_rows_and_entries(actual: hl.MatrixTable, expected: hl.MatrixTable) -> None:
    assert actual.rows().collect() == expected.rows().collect()
    assert localized_entries(actual) == localized_entries(expected)


INTERVALS = {
    'within a row partition': [hl.Interval(1, 3)],
    'spanning row partitions, exclusive start': [hl.Interval(1, 8, includes_start=False, includes_end=True)],
    'several': [hl.Interval(0, 1), hl.Interval(5, 9)],
}


@pytest.mark.parametrize('intervals', INTERVALS.values(), ids=INTERVALS.keys())
def test_an_interval_read_gives_the_rows_in_the_intervals_and_their_entries(intervals):
    mt = matrix_table(n_rows=12, n_partitions=3)
    path = new_temp_file(extension='mt')
    write_columnar(mt, path)

    assert_same_rows_and_entries(read_columnar_intervals(path, intervals), hl.filter_intervals(mt, intervals))


def matrix_table_with_rows_4_to_7_only() -> tuple:
    """A matrix table of rows 0 to 11 in one row partition, of which only rows 4 to 7 can be read from
    the row file and the entry file. Their row groups hold rows 0-3, 4-7 and 8-11, and their pages one
    row each."""
    mt = matrix_table(n_rows=12, n_partitions=1)
    path = new_temp_file(extension='mt')
    write_columnar(mt, path)
    [(row_file, entry_files)] = data_file_paths(path)
    for file_path in [row_file, *entry_files]:
        rewrite_with_one_row_pages(file_path, 4)
        corrupt_pages_except(file_path, {4, 5, 6, 7})
    return mt, path


def test_row_groups_outside_the_intervals_are_not_read_from_row_or_entry_files():
    mt, path = matrix_table_with_rows_4_to_7_only()
    intervals = [hl.Interval(5, 6, includes_end=True)]

    assert_same_rows_and_entries(read_columnar_intervals(path, intervals), hl.filter_intervals(mt, intervals))
    # Reading any other row reads a zeroed page.
    with pytest.raises(FatalError):
        localized_entries(read_columnar_intervals(path, [hl.Interval(3, 4, includes_end=True)]))


def test_filter_intervals_on_the_row_key_reads_only_the_row_groups_in_the_intervals():
    mt, path = matrix_table_with_rows_4_to_7_only()
    intervals = [hl.Interval(5, 6, includes_end=True)]

    assert_same_rows_and_entries(
        hl.filter_intervals(read_columnar(path), intervals), hl.filter_intervals(mt, intervals)
    )


def test_row_key_filters_that_hail_pushes_down_read_only_the_row_groups_they_keep():
    mt, path = matrix_table_with_rows_4_to_7_only()

    def keep(m: hl.MatrixTable) -> hl.MatrixTable:
        return m.filter_rows((m.row_idx == 5) | (m.row_idx == 6))

    assert_same_rows_and_entries(keep(read_columnar(path)), keep(mt))


def test_an_entry_file_whose_row_groups_differ_from_its_row_files_fails_an_interval_read():
    mt = matrix_table(n_rows=12, n_partitions=1)
    path = new_temp_file(extension='mt')
    write_columnar(mt, path)
    [(row_file, (entry_file,))] = data_file_paths(path)
    rewrite_with_one_row_pages(row_file, 4)
    rewrite_with_one_row_pages(entry_file, 6)

    with pytest.raises(FatalError, match='row groups'):
        localized_entries(read_columnar_intervals(path, [hl.Interval(5, 6)]))


@pytest.mark.parametrize('filter_intervals', [False, True])
@pytest.mark.parametrize('intervals', INTERVALS.values(), ids=INTERVALS.keys())
def test_an_interval_read_partitions_its_rows_as_a_native_read_does(intervals, filter_intervals):
    mt = matrix_table(n_rows=12, n_partitions=3)
    path = new_temp_file(extension='mt')
    write_columnar(mt, path)
    native_path = new_temp_file(extension='mt')
    mt.write(native_path)

    actual = read_columnar_intervals(path, intervals, filter_intervals)
    expected = hl.read_matrix_table(native_path, _intervals=intervals, _filter_intervals=filter_intervals)
    assert row_partitions(actual) == row_partitions(expected)
    assert_same_rows_and_entries(actual, expected)


def missing_row_keys_case() -> tuple:
    """Row keys 0 to 7, then four missing row keys, which sort last."""
    mt = matrix_table(n_rows=12, n_partitions=3)
    mt = mt.key_rows_by(k=hl.or_missing(mt.row_idx < 8, mt.row_idx))
    point = hl.tstruct(k=hl.tint32)
    return mt, [hl.Interval(hl.Struct(k=5), hl.Struct(k=None), includes_end=True, point_type=point)]


def locus_row_keys_case() -> tuple:
    """Loci on a genome whose contig order, chr2, chr10, chr1, chrX, is not lexicographic."""
    rg = custom_reference_genome()
    contigs = ['chr1', 'chr10', 'chr2', 'chrX']
    mt = matrix_table(n_rows=12, n_partitions=3)
    mt = mt.key_rows_by(locus=hl.locus(hl.literal(contigs)[mt.row_idx % 4], mt.row_idx // 4 + 1, reference_genome=rg))
    return mt, [hl.Interval(hl.Locus('chr10', 2, rg), hl.Locus('chr1', 2, rg), includes_end=True)]


ROW_KEY_CASES = {
    'up to and including missing row keys': missing_row_keys_case,
    'locus row keys in contig order': locus_row_keys_case,
}


@pytest.mark.parametrize('case', ROW_KEY_CASES.values(), ids=ROW_KEY_CASES.keys())
def test_an_interval_read_of_one_row_pages_gives_the_rows_whose_row_keys_are_in_the_intervals(case):
    mt, intervals = case()
    path = new_temp_file(extension='mt')
    write_columnar(mt, path)
    for row_file, entry_files in data_file_paths(path):
        for file_path in [row_file, *entry_files]:
            rewrite_with_one_row_pages(file_path, 2)

    expected = hl.filter_intervals(mt, intervals)
    assert expected.count_rows() > 0
    assert_same_rows_and_entries(read_columnar_intervals(path, intervals), expected)


def test_read_matrix_table_reads_a_matrix_table_written_in_the_columnar_format():
    mt = matrix_table()
    path = new_temp_file(extension='mt')
    mt.write(path, format='columnar')

    assert hfs.exists(f'{path}/manifest.json')
    actual = hl.read_matrix_table(path)
    assert list(actual.row_key) == list(mt.row_key)
    assert list(actual.col_key) == list(mt.col_key)
    assert actual._same(mt)


@pytest.mark.parametrize('format', ['native', 'columnar'])
def test_checkpoint_writes_the_matrix_table_in_the_format_and_reads_it_back(format):
    mt = matrix_table()
    path = new_temp_file(extension='mt')
    actual = mt.checkpoint(path, format=format)

    assert hfs.exists(f'{path}/manifest.json') == (format == 'columnar')
    assert actual._same(mt)


@pytest.mark.parametrize('format', ['native', 'columnar'])
def test_checkpoint_reads_committed_output_instead_of_writing_it(format):
    path = new_temp_file(extension='mt')
    matrix_table().checkpoint(path, format=format)

    changed = matrix_table()
    changed = changed.annotate_entries(x=changed.x + 1)
    actual = changed.checkpoint(path, format=format, _read_if_exists=True)
    assert actual._same(matrix_table())


def write_both_formats(mt: hl.MatrixTable) -> tuple:
    path = new_temp_file(extension='mt')
    mt.write(path, format='columnar')
    native_path = new_temp_file(extension='mt')
    mt.write(native_path)
    return path, native_path


@pytest.mark.parametrize('filter_intervals', [False, True])
def test_read_matrix_table_with_intervals_partitions_columnar_rows_as_native_rows(filter_intervals):
    mt = matrix_table(n_rows=20, n_partitions=4)
    path, native_path = write_both_formats(mt)
    intervals = [hl.Interval(0, 8), hl.Interval(10, 15)]

    actual = hl.read_matrix_table(path, _intervals=intervals, _filter_intervals=filter_intervals)
    expected = hl.read_matrix_table(native_path, _intervals=intervals, _filter_intervals=filter_intervals)
    assert row_partitions(actual) == row_partitions(expected)
    assert actual._same(expected)


def test_read_matrix_table_with_n_partitions_repartitions_columnar_rows_as_native_rows():
    mt = matrix_table(n_rows=20, n_partitions=2)
    path, native_path = write_both_formats(mt)

    actual = hl.read_matrix_table(path, _n_partitions=5)
    expected = hl.read_matrix_table(native_path, _n_partitions=5)
    assert actual.n_partitions() == 5
    assert row_partitions(actual) == row_partitions(expected)
    assert actual._same(expected)
