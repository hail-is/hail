# Hail columnar format

- **Format identifier:** `hail-columnar`
- **Spec version:** `0.1` (draft)
- **Status:** experimental. Versions `0.x` make no compatibility guarantee. At
  `1.0` the spec freezes, and every `1.x` reader must read all `1.x` data.

The keywords MUST, MUST NOT, SHOULD and MAY are used as in RFC 2119. Terms in
**bold** are defined in [Terminology](#terminology).

## Background and rationale

Hail 3 moves to columnar storage and processing, and Hail 2 must be able to write
data that Hail 3 can process. Hail 2's **native format** is undocumented and
row-oriented, so only Hail can read Hail data, and projecting one field still
decodes every byte.

**The contract is an Arrow schema.** The columnar format is defined by an Arrow
schema, with Hail-specific types expressed as Arrow extension types. It is not
defined by any one file format. Every likely consumer of the data speaks Arrow
natively: DataFusion (the most likely Hail 3 engine), DuckDB, Polars and PyArrow.
This is what lets analyses written outside Hail operate on Hail data. The manifest
records the container of each data file, so other containers can be added without
changing the logical contract.

**The data files are Parquet first.** Vortex was the fastest container on a
DataFusion prototype's workload, but Parquet was chosen for Hail 2's writer:

- Vortex's peak memory was 3-7x Parquet's in the same benchmarks.
- On the JVM, Vortex is a large JNI jar that requires a newer Arrow than Spark
  ships. parquet-java is already on Hail 2's runtime classpath.
- Vortex has no columnar list layout yet, so projecting one field out of a
  list-typed entry field reads the whole list.
- Vortex only guarantees that new readers can read old files, so each writer has
  to pin a format version for its target readers.
- Every external tool reads Parquet.

None of this rules Vortex out for Hail 3, which can read Parquet written by Hail 2
and write Vortex itself.

**Alternatives considered:**

- *Extending the native format* with a new codec. This is the least Hail 2 work,
  but Hail 3 would then have to parse Hail 2's internal specs, type strings and
  byte-offset indexes forever, and the format would stay undocumented.
- *An open table format as the manifest* (Iceberg, Delta, DuckLake). These are
  built for mutable, catalogued tables. Hail's range partitioning on struct keys,
  its structured globals, the columns table and reference genomes would all become
  side metadata. Instead, data files carry Parquet field IDs and standard types,
  and the manifest carries what such a format would need, so conversion stays
  possible later.

**Consequences:**

- Parquet has no columnar layout for a second axis. Reading a subset of a matrix
  table's columns cheaply needs **column blocks**, which sit above the container.
- The format has no separate index. Key-range reads rely on the partition bounds
  in the manifest and on Parquet statistics. This is why loci are stored as
  order-preserving packed integers (section 5.2).

## Terminology

- **Hail 2**: the current release line of Hail (versions 0.2.x).
- **Hail 3**: the planned successor to Hail 2, which moves to columnar storage and
  processing.
- **Native format**: the row-oriented on-disk encoding Hail 2 uses for tables and
  matrix tables.
- **Columnar format**: the format this document specifies.
- **Manifest**: the metadata describing a stored table or matrix table: its schema,
  key, row partitions, and the data files that hold them.
- **Component**: one of the parts a stored table or matrix table is made of: its
  globals, its rows and, for a matrix table, its columns and its entries.
- **File table**: the part of the manifest that lists the data files of one
  component, one row per file, with the facts a reader uses to choose among
  them, such as a row file's key bounds and row count. The rows, columns and
  entries components each have one.
- **Row partition**: a contiguous, key-ordered range of a table's rows that is
  stored and processed as a unit.
- **Row file**: a data file holding the row fields of one row partition.
- **Column file**: a data file holding the column fields of one column block.
- **Entry file**: a data file holding the entries of one row partition for one
  column block.
- **Column block**: a contiguous range of a matrix table's columns that is stored
  as a unit, so that a subset of columns can be read without reading every
  entry.
- **Row ID**: a dataset-unique, order-preserving identifier for a stored row,
  derived from its row partition and its position within that partition.
- **Key**: the ordered list of a table's or matrix table's row fields by which
  its rows are sorted and partitioned. A matrix table also has a column key, an
  ordered list of its column fields. Its columns are not sorted by it.
- **Field**: a named member of a stored schema, such as an Arrow or Parquet schema.
- **Arrow schema**: an [Apache Arrow](https://arrow.apache.org/docs/format/Columnar.html)
  schema, including field metadata.

## 1. Overview

A stored table or matrix table in the **columnar format** is a directory holding:

- a **manifest**, made up of a JSON root (`manifest.json`) and one **file table**
  for the rows **component** and, for matrix tables, one each for the columns and
  entries components;
- one **row file** per **row partition**;
- for matrix tables, one **column file** per **column block** and one **entry
  file** per (row partition, column block);
- a globals file, unless the global struct has no fields.

The JSON root holds each component's schema, the row and column keys, and the
path of the globals file. The file tables list the data files of the other
components, with the key bounds and row count of each row partition and the
column range of each column block.

The logical contract is an **Arrow schema**. Every data file is a Parquet file
whose schema is the Parquet translation of that Arrow schema. Hail-specific types
are expressed as Arrow extension types (section 5). A reader recovers every Hail
type from the Arrow schema. The one thing it looks up elsewhere is the
definition of a locus type's reference genome: `reference_genomes` (section 3)
for a non-builtin genome, and the reader's own definition for a builtin one. The
manifest stores no Hail type strings.

## 2. Directory layout

```
<path>/
  manifest.json                                  JSON root; written last
  globals-<uuid>.parquet                         globals file (omitted if globals has no fields)
  rows/files-<uuid>.parquet                      rows file table
  rows/part-<i>-<uuid>.parquet                   row files
  cols/files-<uuid>.parquet                      columns file table (matrix tables only)
  cols/block-<c>-<uuid>.parquet                  column files (matrix tables only)
  entries/files-<uuid>.parquet                   entries file table (matrix tables only)
  entries/part-<i>-block-<c>-<uuid>.parquet      entry files (matrix tables only)
```

- `<i>` is the row partition index and `<c>` the column block index. Both are
  zero-padded decimal.
- `<uuid>` is a random UUID4. It makes a retried task's output distinct from a
  failed attempt's, and one write's files distinct from another write's.
- `manifest.json` is the only fixed name. Writers MUST give every other file a
  name that no other write to `<path>` produces, as the UUID in the pattern above
  does.
- All paths stored in the manifest are relative to `<path>`. Readers MUST NOT
  derive file names from the pattern above; they MUST use the paths in the
  manifest.
- Files under `<path>` that the manifest doesn't reference (orphans from failed
  tasks) MUST be ignored by readers.

### 2.1 Commit protocol

`manifest.json` MUST be the last file written. A dataset is committed if and only
if `manifest.json` exists. Writers MUST NOT write `_SUCCESS` files.

A writer that replaces a committed dataset MUST delete its `manifest.json` before
deleting or replacing any other file. A failed replacement then leaves `<path>`
uncommitted, never committed with missing files.

Because every other file's name is unique to its write (section 2), a
`manifest.json` only ever references files of the write that committed it, and
a second writer to the same `<path>` never overwrites a file that a committed
`manifest.json` references.

## 3. Manifest root (`manifest.json`)

UTF-8 JSON. Fields not listed here MUST be rejected by `0.x` readers.

```json
{
  "format": "hail-columnar",
  "version": "0.1",
  "kind": "table",
  "rows": {
    "schema": "<base64 Arrow IPC schema>",
    "key": ["locus", "alleles"],
    "distinctly_keyed": false,
    "files": { "path": "rows/files-<uuid>.parquet", "container": "parquet" }
  },
  "globals": {
    "schema": "<base64 Arrow IPC schema>",
    "file": { "path": "globals-<uuid>.parquet", "container": "parquet" }
  },
  "internal_fields": { "row_id": "__row_id" },
  "reference_genomes": []
}
```

A matrix table (`"kind": "matrix_table"`) also has:

```json
{
  "cols": {
    "schema": "<base64 Arrow IPC schema>",
    "key": ["s"],
    "distinctly_keyed": true,
    "files": { "path": "cols/files-<uuid>.parquet", "container": "parquet" }
  },
  "entries": {
    "schema": "<base64 Arrow IPC schema>",
    "layout": "dense",
    "files": { "path": "entries/files-<uuid>.parquet", "container": "parquet" }
  },
  "internal_fields": {
    "row_id": "__row_id",
    "col_idx": "__col_idx",
    "entry_valid": "__entry_valid"
  }
}
```

Field rules:

- **`format`**: `"hail-columnar"`. Readers MUST reject any other value.
- **`version`**: the version of this spec that the writer followed, as
  `"<major>.<minor>"`. Readers MUST reject a version they don't implement.
  Versions `0.x` make no compatibility guarantee, so a reader that implements
  `0.1` MUST reject every other version, including other `0.x` versions.
- **`kind`**: `"table"` or `"matrix_table"`. Readers MUST reject any other value.
  The first example above lists every field of a table's JSON root. A matrix
  table's JSON root has those fields and `cols` and `entries`, and its
  `internal_fields` has the three names shown in the second example.
- Readers MUST check `format` and `version` before any other field, so that a
  manifest written to another version is rejected for its version and not for
  the fields that version added or removed.
- **`schema`**: the Arrow schema of that component's data files, including the
  internal fields. It is serialized as an encapsulated Arrow IPC `Schema` message
  and base64-encoded (RFC 4648 section 4: standard alphabet, with padding). The
  encapsulated message is the `0xFFFFFFFF` continuation marker, the little-endian
  `int32` metadata length, and the flatbuffer `Message` padded to a multiple of 8
  bytes. It has no body. See [Encapsulated message
  format](https://arrow.apache.org/docs/format/Columnar.html#encapsulated-message-format).
  This is the same encoding Arrow uses for the `ARROW:schema` key in Parquet
  footers (section 4.6). The JSON root holds each component's schema so that a
  reader can resolve the type of a table or matrix table from `manifest.json`
  alone, and so that a table with zero row partitions still has a schema.
- **Schema consistency:** `schema` is the authoritative copy of a component's
  schema. The `ARROW:schema` in each data file's footer MUST describe the same
  schema: the same fields in the same order, with the same types, nullability and
  field metadata, including the `PARQUET:field_id` keys (section 4.6). Readers
  MAY check this, and MUST reject the dataset if they find a mismatch.
- **`key`**: the names of the key fields, in key order. An empty list means the
  rows, or for `cols` the columns, are unkeyed. Rows are stored in key order
  (section 4.1.1). Columns are stored in column-index order, which need not be key
  order.
- **`distinctly_keyed`**: `true` if no two rows share a key or, for `cols`, no two
  columns do. It is always `false` when `key` is empty, even with zero or one rows
  or columns, where no two share the (empty) key. This matches Hail's native
  format, which never marks an unkeyed table distinctly keyed.
- **`files`**: the component's file table (section 4.1).
- **`globals.file`**: `null` if the global struct has no fields. Parquet can't
  represent a file with no fields. `globals.schema` is always present, and is the
  empty schema in that case.
- **`layout`**: `"dense"` (section 4.3). The value `"long"` is reserved for a
  future sparse layout and MUST be rejected by `0.x` readers.
- **`container`**: `"parquet"`. This is the only value defined in `0.x`.
- **`internal_fields`**: the names of the fields this spec adds (sections 4.2 to
  4.4). Top-level user field names starting with `__` are reserved for internal
  fields across every component (`rows`, `cols`, `entries`, and `globals`);
  writers MUST reject any top-level user field whose name starts with `__`.
  Fields nested inside a user struct are not affected and MAY start with `__`.
  In version `0.1`, the internal field names are fixed to `"__row_id"`,
  `"__col_idx"` and `"__entry_valid"` as shown above, and `internal_fields`
  records the roles of the internal fields present in the dataset. Readers MUST
  reject a manifest whose `internal_fields` values differ from these names.
- **`reference_genomes`**: full definitions of every non-builtin reference genome
  used by any locus or interval-of-locus field (section 3.1). Builtin genomes
  (`GRCh37`, `GRCh38`, `GRCm38`, `CanFam3`) MUST NOT be listed. Readers know a
  builtin genome by its name alone, so a non-builtin genome MUST NOT have a
  builtin's name, and writers MUST fail on one.

### 3.1 Reference genome definitions

Each entry has the same shape as Hail's reference genome JSON
(`hail/hail/resources/reference/grch38.json` is an example):

```json
{
  "name": "MyGenome",
  "contigs": [ { "name": "1", "length": 248956422 } ],
  "xContigs": ["X"], "yContigs": ["Y"], "mtContigs": ["MT"],
  "par": [ { "start": { "contig": "X", "position": 10001 },
             "end":   { "contig": "X", "position": 2781480 } } ]
}
```

The order of `contigs` is the genome's contig order.

## 4. File tables and data files

### 4.1 File tables

The rows, columns and entries components each have a file table: a Parquet file
with one row per data file of the component. The JSON root points at it (`files`
in section 3). A matrix table has all three, and a table has only the rows file
table.

Every file table has a `file` field, which names a data file. A data file is
part of the dataset if and only if a file table lists it, or it is the globals
file.

The sections below list each file table's fields. The rows file table has its
`start` and `end` fields only for a keyed table, and every other field of the
three file tables is required. Writers MUST write exactly these fields, and
readers MUST reject a file table that lacks one of them or has any other field.

Row counts, the number of columns and the column blocks are recorded in the
file tables.

#### 4.1.1 Rows file table

One row per row partition, ordered by `partition_index`.

| Field | Arrow type | Present when | Notes |
|---|---|---|---|
| `partition_index` | `int32`, non-null | always | 0, 1, 2, ...; less than 2^23 (section 4.2) |
| `start` | struct of the key fields, nullable | `rows.key` is non-empty | key of the partition's first row |
| `end` | struct of the key fields, nullable | `rows.key` is non-empty | key of the partition's last row |
| `row_count` | `int64`, non-null | always | at most 2^40 (section 4.2) |
| `file` | `struct<path: utf8, container: utf8>`, non-null | always | the partition's row file |

`start` and `end` are absent for an unkeyed table, rather than empty, because
Parquet can't store a struct with no fields.

The `start` and `end` structs use exactly the Arrow types of the key fields in the
row schema, including extension types. Bounds are therefore stored in the same
value encoding as the data. Both are `null` for partitions with `row_count = 0`.

**Key invariants** (keyed tables):

- Within a row partition, rows are sorted by key. Missing values sort after all
  non-missing values, field by field, as in Hail.
- In a non-empty partition, `start` is the full key of its first row and `end` the
  full key of its last row. Both bounds are inclusive.
- No two row partitions hold rows with equal keys. For non-empty partitions *i* <
  *j*, `end` of *i* is strictly less than `start` of *j*.

Because of the last invariant, all rows that share a key are in one row partition,
so a heavily repeated key can make one partition arbitrarily large, and a writer
may have to repartition its input to satisfy these invariants. In exchange,
full-key joins, aggregations and deduplication stay partition-local without
cross-partition boundary merging, and readers can prune partitions with plain
inclusive `(start, end)` bounds.

#### 4.1.2 Columns file table

Matrix tables only. One row per column block, ordered by `block_index`. It has
no key bounds, because columns are not stored in key order.

| Field | Arrow type | Notes |
|---|---|---|
| `block_index` | `int32`, non-null | 0, 1, 2, ... |
| `col_start` | `int32`, non-null | column index of the block's first column |
| `col_count` | `int32`, non-null | number of columns in the block |
| `file` | `struct<path: utf8, container: utf8>`, non-null | the block's column file |

Column block *c* holds the columns with indices in `[col_start, col_start +
col_count)`. `col_start` is 0 for block 0, and for every later block it is the
previous block's `col_start + col_count`, so the blocks are in ascending order
and contiguous. The number of columns is the sum of `col_count`.

Writers of version `0.1` MUST write exactly one column block, and `0.x` readers
MAY reject a matrix table that has more than one. For a matrix table with no
columns, that block has `col_count` 0 and its column file has no rows.

#### 4.1.3 Entries file table

Matrix tables only. One row per (row partition, column block), ordered by
`partition_index` and then `block_index`.

| Field | Arrow type | Notes |
|---|---|---|
| `partition_index` | `int32`, non-null | a `partition_index` of the rows file table |
| `block_index` | `int32`, non-null | a `block_index` of the columns file table |
| `file` | `struct<path: utf8, container: utf8>`, non-null | the entry file |

In the dense layout there is exactly one row for every pair of a row partition
and a column block. This file table has no row count, because an entry file has
the same rows as its partition's row file (section 4.3).

### 4.2 Row files

One per row partition. Every row file has the schema `rows.schema` (section 3).
Its fields are:

1. the **Row ID** field (`internal_fields.row_id`): `int64`, non-null;
2. the table's or matrix table's row fields, in order. These include the key
   fields.

**Row ID**: `(partition_index << 40) | position_in_partition`, where
`position_in_partition` starts at 0. Row IDs are unique within the dataset and
increase in dataset order. They identify a row within one write only; rewriting
the data with different partitioning changes them. This limits a dataset to
2^23 row partitions and 2^40 rows per row partition.

### 4.3 Entry files (dense layout)

One per (row partition, column block). An entry file MUST contain exactly the same
rows, in the same order, as its partition's row file. Every entry file has the
schema `entries.schema` (section 3). Let *n* be the column block's `col_count`
(section 4.1.2). The schema's fields are:

1. the **Row ID** field: `int64`, non-null, equal to the row file's Row ID for the
   same row;
2. the entry validity field (`internal_fields.entry_valid`): `list<bool>`. The
   list is non-null and has exactly *n* elements, each non-null;
3. one field per entry field of the matrix table, in order. Each is a `list<T>`,
   where `T` is the entry field's Arrow type (section 5). The list is non-null and
   has exactly *n* elements. The elements are nullable.

A reader recovers the type of each entry field from the element type of its
list. Storing each entry field as its own list (rather than a single
`list<struct<...>>`) keeps field projection independent of whether the
container supports columnar projection inside lists.

The element at list position *j* belongs to column `col_start + j`.

- **Missing entry:** `entry_valid[j] = false`, and every entry field's element *j*
  is null.
- **Entry present with a missing field:** `entry_valid[j] = true`, and that field's
  element *j* is null.

### 4.4 Column files

One per column block. A column file has one row per column of its block, in
column-index order. Every column file has the schema `cols.schema` (section 3).
Its fields are:

1. the column index field (`internal_fields.col_idx`): `int32`, non-null, equal to
   the column's index, which is the block's `col_start` plus the row's position;
2. the matrix table's column fields, in order.

The column index field lets generic engines join an entry's list position, plus
its column block's `col_start`, to the column's fields. It also guarantees that
the file has at least one field.

### 4.5 Globals file

The globals file has the schema `globals.schema` (section 3) and exactly one row,
holding the global fields. It is omitted when the global struct has no fields
(see `globals.file` in section 3).

### 4.6 Parquet requirements

These apply to every data file and every file table:

- **Nested types:** standard three-level `LIST` and standard `MAP` encodings.
  Strings use the `STRING` logical type. No Hail-private physical encodings.
- **Field IDs:** IDs are assigned depth-first (pre-order) to every Arrow field,
  starting at 1, except a map's `entries` field. Each Arrow field records its ID
  in the field metadata key `PARQUET:field_id`, as a decimal string, and the
  corresponding Parquet schema node carries the same `field_id`. The Parquet root
  and the repeated groups of the `LIST` and `MAP` encodings have no field ID. This
  is the convention Arrow's Parquet readers and writers use. The manifest's
  `schema` (section 3) carries the same keys.
- **Arrow schema:** the footer's key-value metadata MUST include `ARROW:schema`,
  holding the file's Arrow schema in the encoding described under `schema` in
  section 3, so Arrow readers recover extension types.
- **Statistics and page index:** writers MUST write column statistics for every
  primitive leaf, and MUST write the ColumnIndex and OffsetIndex.
- **Compression:** zstd. The compression level is not fixed by this spec.

#### 4.6.1 Row groups

- Within a row partition, the row file and all of its entry files MUST have
  identical row-group boundaries: the same number of row groups, with the same row
  count in each.
- **Leaf cap:** within any row group, a leaf field of an entry file MUST NOT
  hold more than 2^30 values. Leaf values for an entry field are counted as rows ×
  *n* for a primitive `T`, and more for nested `T` such as `list<int32>`. This
  keeps every row group readable by Arrow readers that use 32-bit list offsets.
- **Byte cap:** within any row group, no single `utf8` or `binary` leaf field of
  an entry file may hold more than 2^31 − 1 bytes. This keeps every row group
  readable by Arrow readers that use 32-bit binary offsets, which Arrow's Parquet
  reader (pyarrow 26) can't split for nested fields. Without it, a
  dictionary-encoded string field could stay well under the target byte size
  below while its values add up to more than 2 GiB.
- Subject to the leaf and byte caps, writers SHOULD aim for a target row-group byte size. The
  target is not fixed by this spec.

## 5. Type mapping

Nullability: a Hail field or element is non-null in Arrow if and only if it is
required in Hail. The exceptions are fields that the storage of a type adds:
dict keys, an interval's `includes_start` and `includes_end`, and an ndarray's
`data` are always non-null, and an ndarray's `shape` is always nullable (section
5.4). Note that 'required in Hail' refers to the PType/EmitType
level, not the virtual types/python types where there is no notion of true
nullability and, to the user, everything appears nullable.

Extension types use the standard Arrow keys `ARROW:extension:name` and
`ARROW:extension:metadata`. Extension metadata is a UTF-8 JSON object, and is `{}`
when there are no parameters.

| Hail type | Arrow storage type | Extension name | Extension metadata |
|---|---|---|---|
| `int32` | `int32` | | |
| `int64` | `int64` | | |
| `float32` | `float32` | | |
| `float64` | `float64` | | |
| `bool` | `bool` | | |
| `str` | `utf8` | | |
| `binary` | `binary` | | |
| `struct{...}` | `struct<...>` | | |
| `struct{}` | `bool` | `hail.empty_struct` | `{"tuple": false}` |
| `tuple(...)` | `struct<"0": ..., "1": ..., ...>` | `hail.tuple` | `{}` |
| `tuple()` | `bool` | `hail.empty_struct` | `{"tuple": true}` |
| `array<T>` | `list<T>` | | |
| `set<T>` | `list<T>`, sorted, distinct | `hail.set` | `{}` |
| `dict<K, V>` | `map<K, V>`, `keysSorted = true`, non-null keys | | |
| `locus<RG>` | `int64` | `hail.locus` | `{"reference_genome": RG, "contigs": [...]}` |
| `interval<T>` | `struct<start: T, end: T, includes_start: bool, includes_end: bool>` | `hail.interval` | `{}` |
| `call` | `int32` | `hail.call` | `{"encoding": 1}` |
| `ndarray<T, N>`, `T` numeric or `bool` (section 5.4) | `struct<data: list<T>, shape: fixed_size_list<int32>[N]>` | `arrow.variable_shape_tensor` | per the Arrow canonical extension spec |
| RNG state | not storable | | |

### 5.1 Dicts

Writers MUST fail when they encounter a missing dict key. The write then never
commits (section 2.1). Missing dict values are allowed.

### 5.2 Locus

A locus is stored as `(contig_index << 32) | position`, a signed `int64`:

- `contig_index` is the contig's position in `contigs`, which lists the reference
  genome's contigs in genome order.
- `position` is Hail's 1-based position.

The `contigs` list in the extension metadata is required even for builtin
genomes, so each file can decode its loci on its own. Because of this encoding,
integer order equals Hail's locus order, which makes Parquet min/max statistics
valid for key-range pruning.

### 5.3 Call (`encoding: 1`)

Hail's packed call representation, transcribed from
`hail/hail/src/is/hail/variant/Call.scala`:

| Bits | Meaning |
|---|---|
| 0 | phased flag |
| 1-2 | ploidy (0, 1 or 2; the value 3 is reserved) |
| 3-31 | allele representation (29 bits) |

The allele representation depends on ploidy:

- **Ploidy 0:** 0.
- **Ploidy 1:** the allele index.
- **Ploidy 2, unphased:** for alleles *j* ≤ *k*, `k(k+1)/2 + j`.
- **Ploidy 2, phased:** for alleles *a*|*b*, the same formula with *j* = *a* and
  *k* = *a* + *b*.

### 5.4 NDArray

Data is stored row-major. `shape` has length *N*, the number of dimensions.

`T` MUST be `int32`, `int64`, `float32`, `float64` or `bool`, and writers MUST
fail on an ndarray of any other element type. Arrow's tensor extension types
require a fixed-width value type with no extension type, and Arrow's readers
(pyarrow 26) refuse to read a file whose tensor holds structs, tuples,
intervals or calls.
Each dimension MUST fit in an `int32`; writers MUST fail on an ndarray with a
longer dimension.

`shape` is nullable, but writers MUST NOT write a null `shape` in a present
ndarray, and `0.x` readers MUST reject one. Arrow's Parquet reader (pyarrow 26)
can't read a non-nullable `fixed_size_list` that has a null ancestor, so a
non-nullable `shape` would make every missing ndarray, and every ndarray under a
missing value, unreadable by pyarrow.

### 5.5 Empty structs and tuples

Parquet records whether a value is missing only in the definition levels of leaf
columns, so it can't store a group with no fields. A struct or tuple with no
fields is therefore stored as `hail.empty_struct`, with `bool` storage:

- A present value is `true`, and a missing value is `null`. Writers MUST write
  only `true`, and `0.x` readers MUST reject `false`.
- Nullability follows the rule at the start of section 5, so a required empty
  struct is a non-null field that is always `true`.
- `tuple` is `true` for an empty tuple and `false` for an empty struct. It is
  required.

Storing missing values as `null` means engines that don't know the extension
still evaluate `IS NULL` as Hail does.

This applies to every empty struct or tuple nested in a component's schema: as a
field of a struct or tuple, as an element of an array or set, as a dict key or
value, or as an interval's point type. It doesn't apply to the top-level struct
of a component, which never needs it: empty globals have no file (section 3),
row and entry files always have a Row ID field (sections 4.2 and 4.3), column
files always have their column index field (section 4.4), and an unkeyed table's
rows file table has no key bounds (section 4.1.1).

## 6. Conformance

A set of fixture datasets is kept with Hail's tests. They are compared by value,
not by bytes. At minimum the fixtures cover:

- a keyed table and an unkeyed table;
- a table with no globals;
- a matrix table that has missing entries and present entries with missing fields;
- every type in section 5, as both required and nullable fields where Hail allows
  it;
- a non-builtin reference genome.

Hail 2's tests MUST read every fixture. Hail 2's writer output MUST pass the
pyarrow conformance tests: schema, extension metadata, field IDs, and reading each
row group whole.

## 7. Implementation status

This section is informative. It records where Hail 2's implementation falls short
of this spec. Update it as the gaps close.

Hail 2 has a table writer, `TableColumnarWriter`, a matrix table writer,
`MatrixColumnarWriter`, a table reader, `TableColumnarReader`, and a matrix table
reader, `MatrixColumnarReader` (`is.hail.io.columnar`). They are a lowered
`TableWriter`, a lowered `MatrixWriter`, a lowered `TableReader` and a lowered
`MatrixReader`, so they run on every backend. They are private: Python reaches them
only through `hail.ir.TableColumnarWriter`, `hail.ir.MatrixColumnarWriter`,
`hail.ir.TableColumnarReader` and `hail.ir.MatrixColumnarReader`, for tests.

### 7.1 Implemented

For tables, apart from the differences listed in section 7.2.4:

- the directory layout, file naming and commit protocol (sections 2 and 2.1);
- the manifest root for `"kind": "table"` (section 3), including the base64 IPC
  schemas, `distinctly_keyed`, a `null` `globals.file` for empty globals,
  reserved `__`-prefixed internal field names, and `reference_genomes`, which
  lists every non-builtin reference genome of a row or global field (section
  3.1);
- the rows file table (section 4.1.1). Partitioners that aren't strict for the
  table key are strictified before the write, so the key invariants hold;
- row files with Row IDs (section 4.2), and the globals file (section 4.5);
- the Parquet requirements (section 4.6): three-level `LIST` and standard `MAP`
  encodings, `STRING` annotation, field IDs on both the Arrow fields and the
  Parquet nodes, `ARROW:schema` in the footer, statistics, the page index, and
  zstd;
- every type in section 5, with its encoding and extension metadata, including
  the missing dict key check (section 5.1). A field holding RNG state, or an
  ndarray of an element type section 5.4 excludes, fails the write with an error
  naming the field;
- fixtures for a keyed table, an unkeyed table, a table with no globals, and a
  table with every type that Hail's Python API can create, as required and
  nullable fields and nested in structs and arrays, with loci on a non-builtin
  reference genome. They are generated with pyarrow alone, and pyarrow
  conformance tests read Hail's output without Hail.

For writing matrix tables, apart from the differences listed in section 7.2.4,
all of the above, and:

- the manifest root for `"kind": "matrix_table"` (section 3): `cols`, `entries`
  with the `dense` layout, and the `col_idx` and `entry_valid` internal fields.
  The Row ID field's name doesn't collide with an entry field's either, since
  entry files have it too. `reference_genomes` also lists those of column and
  entry fields;
- entry files with the entry validity list (section 4.3), and one column block,
  whose column file holds every column (sections 4.1.2 and 4.4);
- row groups (section 4.6.1). A row partition's row file and entry file end each
  row group together, once the larger of the two buffers 128 MiB, parquet-java's
  default target size, or before a row whose entries would exceed the leaf cap
  or the byte cap. A row whose entries alone exceed either cap fails the write.
  An entry field with a list, set, dict or ndarray inside is counted with an
  upper bound on its leaf values, and an entry field with several string or
  binary leaves with an upper bound on the bytes of each, so its row groups may
  end before it reaches a cap. A row is rejected by the same bounds, so a row
  that exceeds the bound without exceeding a cap also fails the write;
- a fixture for a matrix table with missing entries and present entries with
  missing fields (section 6).

For reading tables, apart from the differences listed in section 7.2.4:

- the manifest root, rejecting another format, version, kind or container, and
  missing or unknown fields (section 3). The table reader rejects a matrix
  table. A directory without `manifest.json` is not a table, and files the
  manifest doesn't reference are never opened (sections 2 and 2.1);
- `reference_genomes`: the Python reader defines each non-builtin reference
  genome in the session, and fails on one that differs from a reference genome
  of the same name already defined (section 3.1);
- the rows file table, rejecting fields that don't match `rows.key`, and bounds
  whose types differ from the key fields' (section 4.1.1). The key, the
  partitioning from the bounds, and `distinctly_keyed` are read from the
  manifest, so the table is never re-sorted. Row partitions with no rows are
  dropped;
- row files and the globals file, checking each file's `ARROW:schema` against
  its component's `schema` (section 3). Only the column chunks of the requested
  fields are read, at any depth of nesting, except that a struct none of whose
  fields is requested reads its first leaf, to tell whether it is missing. The
  row's UID is its Row ID;
- every type in section 5, rejecting a null ndarray `shape` (section 5.4) and an
  empty struct stored as `false` (section 5.5);
- reading every table fixture (section 6).

For reading matrix tables, apart from the differences listed in section 7.2.4,
all of the above, and:

- the manifest root for `"kind": "matrix_table"` (section 3), rejecting the
  `"long"` layout and column blocks that aren't ascending, contiguous ranges
  covering every column, and checking the internal fields against the `cols` and
  `entries` schemas. The matrix table reader rejects a table;
- each row partition's entry files, from the `entry_files` field of the rows
  file table (section 7.2.4);
- entry files (section 4.3). Each row file is zipped by position with its entry
  file, and the read fails if the two hold different numbers of rows, if a Row ID
  differs from the row file's at the same position, or if a list doesn't have one
  element per column. An entry is missing where the entry validity list is
  false, so a present entry with a missing field stays distinct from a missing
  entry. Entry files are opened only when the entries are requested, and then
  only the entry validity list and the requested entry fields' lists are read;
- the column file (section 4.4), checking its row count against `cols.count`
  (section 7.2.4).
  The column's UID is its position in the file, which is its column index, and
  the column index field itself is never read;
- reading the matrix table fixture (section 6).

For key-range reads of tables and matrix tables:

- the readers take key intervals and read only the rows whose key is in them. As
  with `read_table(_intervals=...)`, each interval is then a partition of the
  read. With `filter_intervals`, the row partitions that overlap the intervals
  are kept instead, narrowed to them. Interval filters and key filters on a
  read become key-range reads with `filter_intervals`, as they do for native
  reads;
- row partitions are chosen from the rows file table's bounds (section 4.1.1).
  Within them, row groups are chosen from the first key field's column
  statistics and page index (section 4.6), and read in full. The rows read are
  then filtered to the intervals. An entry file reads the same row groups as its
  row file, chosen from the row file's statistics and page index, and the read
  fails if the two files' row groups differ (section 4.6.1).

### 7.2 Gaps

#### 7.2.1 Reading

Tables and matrix tables are read only through the private readers.
`hl.read_table`, `hl.read_matrix_table`, `TableIR.read` and `MatrixIR.read` still
fail on a directory that has a `manifest.json`. The readers don't report partition
row counts to the optimizer, so counting rows iterates over the row files'
footers. The matrix table reader supports one column block, which is all a `0.1`
writer writes (section 4.1.2), and fails on more. It assembles each row's entries from
the lists it reads, so it holds each requested entry field's list for a row in
memory alongside the entries built from it.

Key-range reads choose row groups only from the first key field's statistics and
page index, and only when it is an `int32`, `int64`, call, locus or string. String
keys are pruned only when no interval bound's first key field has a character at
or above U+D800. Parquet orders strings by their UTF-8 bytes and Hail by their
UTF-16 code units, and the two orders agree whenever one of the two strings
compared has no such character. Other key types read every row group of the row
partitions chosen. An entry file's read reads its row file's footer and page index
again to choose its row groups.

Key-range reads read every page of the row groups they choose. parquet-java 1.16,
reading only some pages of two columns whose pages end at different rows, can pair
one column's value with another row's (apache/parquet-java#3747), and no release
has the fix yet.

#### 7.2.2 Row groups

The leaf and byte caps (section 4.6.1) apply only to entry files, and the writer
enforces them only there. Row files and the column file end row groups only at
the target size, so a nested field whose values encode compactly, such as a list
of long repeated strings under dictionary encoding, could hold more than 2^30
values or 2^31 − 1 bytes in one leaf of a row group. Arrow readers with 32-bit
offsets couldn't read such a row group whole (section 6).

#### 7.2.3 Conformance fixtures

Section 6 lists a fixture that doesn't exist yet: `binary`. Hail's Python API has
no binary type, so the fixtures, which Hail's tests write from Python, can't
include it.

#### 7.2.4 File tables

The writers and readers don't follow sections 2, 3 and 4.1 for the file tables,
the globals file and the column file. For tables and matrix tables alike:

- the rows file table is written to `partitions.parquet` at the root of
  `<path>`, where section 2 has `rows/files-<uuid>.parquet`;
- the JSON root points at it from a top-level `partitions` field, where section
  3 has `rows.files`;
- its data file field is named `row_file`, where section 4.1.1 has `file`. The
  field's type is the same;
- the globals file is written to `globals.parquet`, with no UUID.

For matrix tables:

- there is no entries file table. The rows file table has an `entry_files`
  field, a non-null list of file references with one element per column block,
  where section 4.1.3 has one row per row partition and column block;
- there is no columns file table. The column file is written to `cols.parquet`
  at the root of `<path>`, and the JSON root points at it from `cols.file`,
  where section 3 has `cols.files`. The number of columns is in `cols.count`,
  and the column blocks are in `entries.column_blocks`, a list of `{start, end}`
  ranges of column indices, where section 4.1.2 has both in the columns file
  table;
- `cols.distinctly_keyed` is not written.

The readers expect what the writers write: the top-level `partitions` field, the
`row_file` and `entry_files` fields, `cols.file`, `cols.count` and
`entries.column_blocks`, and no `cols.distinctly_keyed`. They take every file's
path from the JSON root or the rows file table, so they don't depend on the
files' names.

`partitions.parquet`, `globals.parquet` and `cols.parquet` are fixed names, so
`manifest.json` is not the only one (section 2), and a second write to the same
`<path>` can overwrite files that a committed `manifest.json` references
(section 2.1).

The writers stamp this output with version `0.1`. A reader that follows this
spec rejects it, because the JSON root has a `partitions` field that section 3
doesn't list. Hail's readers reject a table or matrix table that follows this
spec, because its JSON root has no `partitions` field. The fixtures and the
conformance tests have the same differences as the writers.
