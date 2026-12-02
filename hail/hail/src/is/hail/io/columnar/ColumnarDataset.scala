package is.hail.io.columnar

import is.hail.collection.FastSeq
import is.hail.expr.ir._
import is.hail.expr.ir.defs.{
  Atom, Literal, MakeStruct, ReadPartition, SelectFields, Str, ToArray, ToStream,
}
import is.hail.expr.ir.lowering.{TableStage, TableStageDependency}
import is.hail.io.fs.FS
import is.hail.rvd.RVDPartitioner
import is.hail.types.arrow.ArrowSchemaConversion
import is.hail.types.physical._
import is.hail.types.virtual._
import is.hail.utils.{fatal, Interval}
import is.hail.variant.ReferenceGenomeEnv

import scala.collection.immutable.ArraySeq
import scala.jdk.CollectionConverters._

import org.apache.arrow.vector.types.pojo.{ArrowType, Field, FieldType, Schema}
import org.apache.spark.sql.Row

/** Rules for the file tables (spec section 4.1). */
object ColumnarFileTables {

  /** `f` without field IDs, at any depth. */
  private def withoutFieldIds(f: Field): Field = {
    val metadata = new java.util.LinkedHashMap[String, String]()
    if (f.getMetadata != null) metadata.putAll(f.getMetadata)
    metadata.remove(ColumnarSchema.FieldIdKey)
    new Field(
      f.getName,
      new FieldType(f.isNullable, f.getType, f.getDictionary, metadata),
      f.getChildren.asScala.map(withoutFieldIds).asJava,
    )
  }

  private def isUtf8(f: Field): Boolean =
    f.getType == ArrowType.Utf8.INSTANCE && f.getChildren.isEmpty

  private def isInt(bits: Int)(f: Field): Boolean =
    !f.isNullable && f.getType == new ArrowType.Int(bits, true)

  /** Whether `f` is a non-null `{path, container}` file reference. */
  private def isFileRef(f: Field): Boolean =
    !f.isNullable && f.getType == ArrowType.Struct.INSTANCE &&
      f.getChildren.asScala.map(_.getName) == Seq("path", "container") &&
      f.getChildren.asScala.forall(isUtf8)

  /** Fails unless `table`, the file table of `what`, has exactly the fields `expected`, each with a
    * type its check accepts.
    */
  private def check(table: Schema, what: String, expected: Seq[(String, Field => Boolean)])
    : Unit = {
    def reject(msg: String): Nothing = fatal(s"columnar reader: $what file table: $msg")
    val fields = table.getFields.asScala.map(f => f.getName -> f).toMap
    table.getFields.asScala.map(_.getName).find(n => !expected.exists(_._1 == n)).foreach { n =>
      reject(s"unexpected field '$n'")
    }
    expected.foreach { case (name, ok) =>
      fields.get(name) match {
        case None => reject(s"missing field '$name'")
        case Some(f) if !ok(f) => reject(s"field '$name' has the wrong type: $f")
        case _ =>
      }
    }
  }

  /** Fails unless `table` has exactly the fields of the rows file table of a table or matrix table
    * whose row schema is `rows` and whose key is `key`, with their types (spec section 4.1.1). The
    * bounds must have exactly the Arrow types of the key fields, apart from field IDs.
    */
  def checkRows(table: Schema, rows: Schema, key: IndexedSeq[String]): Unit = {
    val keyFields = key.map(k => withoutFieldIds(rows.findField(k)))
    def isBound(f: Field): Boolean =
      f.isNullable && f.getType == ArrowType.Struct.INSTANCE &&
        f.getChildren.asScala.map(withoutFieldIds) == keyFields
    check(
      table,
      if (key.isEmpty) "unkeyed rows" else "keyed rows",
      Seq[(String, Field => Boolean)](
        "partition_index" -> isInt(32),
        "row_count" -> isInt(64),
        "file" -> isFileRef,
      ) ++ (if (key.nonEmpty) Seq("start" -> isBound _, "end" -> isBound _) else Seq()),
    )
  }

  /** Fails unless `table` has exactly the fields of a columns file table, with their types (spec
    * section 4.1.2).
    */
  def checkCols(table: Schema): Unit =
    check(
      table,
      "columns",
      Seq[(String, Field => Boolean)](
        "block_index" -> isInt(32),
        "col_start" -> isInt(32),
        "col_count" -> isInt(32),
        "file" -> isFileRef,
      ),
    )

  /** Fails unless `table` has exactly the fields of an entries file table, with their types (spec
    * section 4.1.3).
    */
  def checkEntries(table: Schema): Unit =
    check(
      table,
      "entries",
      Seq[(String, Field => Boolean)](
        "partition_index" -> isInt(32),
        "block_index" -> isInt(32),
        "file" -> isFileRef,
      ),
    )
}

/** A row partition, as listed in the rows file table. `start` and `end` are missing for an unkeyed
  * table or an empty partition. `entryFiles` holds a matrix table's entry files, one per column
  * block, from the entries file table. It is empty for a table, and when the entries aren't read.
  */
private case class ColumnarPartition(
  rowFile: String,
  rowCount: Long,
  start: Row,
  end: Row,
  entryFiles: IndexedSeq[String],
) {

  /** The keys of a keyed table's non-empty row partition. */
  def bounds: Interval = Interval(start, end, includesStart = true, includesEnd = true)
}

/** A column block, as listed in the columns file table: the columns with indices in `[colStart,
  * colStart + colCount)`, whose column file is `file`.
  */
private case class ColumnarColumnBlock(colStart: Int, colCount: Int, file: String)

/** A row partition to read, and in a key-range read, the parts of the key intervals within its
  * bounds: sorted, disjoint and never empty.
  */
private case class ColumnarPartitionRead(
  partition: ColumnarPartition,
  intervals: Option[IndexedSeq[Interval]],
)

/** How a read partitions its rows: its partitioner, and for each of its partitions, the row
  * partition reads whose rows it holds, in order.
  */
private case class ColumnarPartitioning(
  partitioner: RVDPartitioner,
  reads: IndexedSeq[IndexedSeq[ColumnarPartitionRead]],
)

private object ColumnarDataset {
  def apply(
    fs: FS,
    path: String,
    manifest: ColumnarManifest,
    references: ReferenceGenomeEnv,
    rowUIDField: String,
  ): ColumnarDataset = {
    val rowFilePType = ArrowSchemaConversion.fromArrowSchema(manifest.rowsSchema, references)
    val rowsReader = ColumnarPartitionReader(
      rowFilePType,
      ColumnarSchema.serialize(manifest.rowsSchema),
      Some(manifest.rowIdField),
      rowUIDField,
    )
    val rowType = rowFilePType.virtualType.deleteKey(manifest.rowIdField)
    val globalsReader = manifest.globalsFile.map { file =>
      val globalsPType = ArrowSchemaConversion.fromArrowSchema(manifest.globalsSchema, references)
      (
        file,
        ColumnarPartitionReader(
          globalsPType,
          ColumnarSchema.serialize(manifest.globalsSchema),
          None,
          rowUIDField,
        ),
      )
    }
    val rowPartitions = readRowPartitions(fs, path, manifest, references)
    val nonEmptyRowPartitions = rowPartitions.filter(_.rowCount > 0)
    val entriesFileTable = manifest.matrix.map(m => (fs, m.entriesFileTable, rowPartitions))
    new ColumnarDataset(
      path,
      manifest.key,
      manifest.distinctlyKeyed,
      rowType,
      rowsReader,
      globalsReader,
      nonEmptyRowPartitions,
      entriesFileTable,
    )
  }

  /** The rows of the file table at `filePath`, with their type. A file table is read directly on
    * the driver. Its schema isn't in the manifest, so it is taken from the file's footer, and
    * `check` is given it to validate.
    */
  private def readFileTable(
    fs: FS,
    filePath: String,
    references: ReferenceGenomeEnv,
  )(
    check: Schema => Unit
  ): (TStruct, IndexedSeq[Row]) = {
    val schema = ColumnarFileSource.readArrowSchema(fs, filePath)
    check(schema)
    val pt = ArrowSchemaConversion.fromArrowSchema(schema, references)
    (pt.virtualType, ColumnarRowReader.read(fs, filePath, schema, pt))
  }

  /** The path of the `{path, container}` file reference `ref`, which is `what`. */
  private def fileRef(ref: Row, what: String): String = ref match {
    case Row(path: String, RelationalColumnarWriter.Container) => path
    case Row(_: String, container: String) =>
      fatal(s"columnar reader: $what has unsupported container '$container'")
    case _ => fatal(s"columnar reader: $what is missing")
  }

  private def readRowPartitions(
    fs: FS,
    path: String,
    manifest: ColumnarManifest,
    references: ReferenceGenomeEnv,
  ): IndexedSeq[ColumnarPartition] = {
    val (t, rows) = readFileTable(fs, s"$path/${manifest.rowsFileTable}", references)(
      ColumnarFileTables.checkRows(_, manifest.rowsSchema, manifest.key)
    )
    val keyed = manifest.key.nonEmpty
    rows.zipWithIndex.map { case (r, i) =>
      def field[T](name: String): T = r.getAs[T](t.fieldIdx(name))
      if (field[Int]("partition_index") != i)
        fatal(s"columnar reader: rows file table row $i has partition_index " +
          s"${field[Int]("partition_index")}")
      ColumnarPartition(
        fileRef(field[Row]("file"), s"the row file of partition $i"),
        field[Long]("row_count"),
        if (keyed) field[Row]("start") else null,
        if (keyed) field[Row]("end") else null,
        FastSeq(),
      )
    }
  }

  /** The entry file of each row partition of a matrix table with `partitionCount` row partitions,
    * from the entries file table. This reader supports one column block, so the table must have one
    * row per row partition, in order (spec section 4.1.3).
    */
  private def readEntryFiles(
    fs: FS,
    path: String,
    entriesFileTable: String,
    partitionCount: Int,
  ): IndexedSeq[String] = {
    val (t, rows) =
      readFileTable(fs, s"$path/$entriesFileTable", ReferenceGenomeEnv.empty)(
        ColumnarFileTables.checkEntries
      )
    if (rows.length != partitionCount)
      fatal(s"columnar reader: the entries file table has ${rows.length} rows, but the matrix " +
        s"table has $partitionCount row partitions and 1 column block")
    rows.zipWithIndex.map { case (r, i) =>
      def field[T](name: String): T = r.getAs[T](t.fieldIdx(name))
      if (field[Int]("partition_index") != i || field[Int]("block_index") != 0)
        fatal(s"columnar reader: entries file table row $i has partition_index " +
          s"${field[Int]("partition_index")} and block_index ${field[Int]("block_index")}, " +
          s"expected $i and 0")
      fileRef(field[Row]("file"), s"the entry file of partition $i")
    }
  }

  /** The column block of a matrix table, from the columns file table. Fails unless the table lists
    * column blocks in order, each starting where the one before it ends (spec section 4.1.2), and
    * unless it has exactly one: a `0.1` writer writes one column block, and this reader supports no
    * more.
    */
  def readColumnBlock(fs: FS, path: String, colsFileTable: String): ColumnarColumnBlock = {
    val (t, rows) =
      readFileTable(fs, s"$path/$colsFileTable", ReferenceGenomeEnv.empty)(
        ColumnarFileTables.checkCols
      )
    val blocks = rows.zipWithIndex.map { case (r, i) =>
      def field[T](name: String): T = r.getAs[T](t.fieldIdx(name))
      if (field[Int]("block_index") != i)
        fatal(s"columnar reader: columns file table row $i has block_index " +
          s"${field[Int]("block_index")}")
      ColumnarColumnBlock(
        field[Int]("col_start"),
        field[Int]("col_count"),
        fileRef(field[Row]("file"), s"the column file of column block $i"),
      )
    }
    val colsBefore = blocks.scanLeft(0L)(_ + _.colCount)
    blocks.zipWithIndex.foreach { case (b, i) =>
      if (b.colStart != colsBefore(i) || b.colCount < 0)
        fatal(s"columnar reader: column block $i has col_start ${b.colStart} and col_count " +
          s"${b.colCount}, but the column blocks before it hold ${colsBefore(i)} columns")
    }
    if (blocks.length != 1)
      fatal(s"columnar reader: this reader supports only one column block, found ${blocks.length}")
    blocks.head
  }
}

/** What the table and matrix table readers read from the columnar dataset at `path`: the file
  * tables, the row files and the globals file.
  */
private class ColumnarDataset private (
  val path: String,
  val key: IndexedSeq[String],
  val distinctlyKeyed: Boolean,
  val rowType: TStruct,
  val rowsReader: ColumnarPartitionReader,
  globalsReader: Option[(String, ColumnarPartitionReader)],
  nonEmptyRowPartitions: IndexedSeq[ColumnarPartition],
  entriesFileTable: Option[(FS, String, IndexedSeq[ColumnarPartition])],
) {
  def globalsPType: PStruct =
    globalsReader.fold[PStruct](PCanonicalStruct(required = true))(_._2.fileType)

  def absolute(relPath: String): String = s"$path/$relPath"

  /** The rows of type `requestedType` of the file at `relPath`, read with `reader`. */
  def readWholeFile(relPath: String, reader: ColumnarPartitionReader, requestedType: TStruct): IR =
    ToArray(ReadPartition(
      MakeStruct(FastSeq("path" -> Str(absolute(relPath)))),
      requestedType,
      reader,
    ))

  /** The globals of type `requestedType`. */
  def globals(requestedType: TStruct): IR =
    globalsReader match {
      case None => MakeStruct(FastSeq())
      case Some((file, reader)) => readWholeFile(file, reader, requestedType).at(0)
    }

  def globalsRequiredness(requestedType: TStruct): PType =
    ColumnarReadPlan.subset(globalsPType, requestedType)

  def partitionCounts: Option[IndexedSeq[Long]] = Some(nonEmptyRowPartitions.map(_.rowCount))

  /** The row partitions that have rows, from the rows file table, with their entry files from the
    * entries file table if `withEntryFiles`. The entries file table isn't read otherwise.
    */
  def nonEmptyPartitions(withEntryFiles: Boolean): IndexedSeq[ColumnarPartition] =
    entriesFileTable.filter(_ => withEntryFiles) match {
      case None => nonEmptyRowPartitions
      case Some((fs, relPath, rowPartitions)) =>
        val entries = ColumnarDataset.readEntryFiles(fs, path, relPath, rowPartitions.length)
        rowPartitions.zip(entries).collect {
          case (p, entryFile) if p.rowCount > 0 => p.copy(entryFiles = FastSeq(entryFile))
        }
    }

  def keyType: TStruct = rowType.typeAfterSelectNames(key)

  /** How a read of `intervals` partitions the rows of the row partitions that have rows:
    *   - with no intervals, each row partition is a partition;
    *   - with `filterIntervals`, each row partition that overlaps the intervals is a partition,
    *     narrowed to them;
    *   - otherwise each interval is a partition, of its rows from every row partition it overlaps.
    */
  def partitioning(
    intervals: Option[ColumnarReadIntervals],
    withEntryFiles: Boolean,
  ): ColumnarPartitioning = {
    val parts = nonEmptyPartitions(withEntryFiles)
    if (intervals.isDefined && key.isEmpty)
      fatal(s"columnar reader '$path': a key-range read of an unkeyed table")
    intervals match {
      case None =>
        ColumnarPartitioning(
          if (key.isEmpty) RVDPartitioner.unkeyed(parts.length)
          else new RVDPartitioner(keyType, parts.map(_.bounds)),
          parts.map(p => FastSeq(ColumnarPartitionRead(p, None))),
        )
      case Some(ColumnarReadIntervals(intervals, true)) =>
        val query = new RVDPartitioner(keyType, intervals)
        val reads = parts.flatMap { p =>
          val within = query.queryInterval(p.bounds)
            .flatMap(i => intervals(i).intersect(query.kord, p.bounds))
          if (within.isEmpty) None else Some(ColumnarPartitionRead(p, Some(within)))
        }
        ColumnarPartitioning(
          new RVDPartitioner(
            keyType,
            reads.map { r =>
              val within = r.intervals.get
              Interval(within.head.left, within.last.right)
            },
          ),
          reads.map(FastSeq(_)),
        )
      case Some(ColumnarReadIntervals(intervals, false)) =>
        val stored = new RVDPartitioner(keyType, parts.map(_.bounds))
        ColumnarPartitioning(
          new RVDPartitioner(keyType, intervals),
          intervals.map { i =>
            stored.queryInterval(i).flatMap { j =>
              val p = parts(j)
              i.intersect(stored.kord, p.bounds).map(w =>
                ColumnarPartitionRead(p, Some(FastSeq(w)))
              )
            }
          },
        )
    }
  }

  /** `reader`, a reader of this dataset's row or entry files, for a read of `intervals`: in a
    * key-range read, one that reads only the row groups and pages that may hold keys in them.
    */
  def forRead(reader: ColumnarPartitionReader, intervals: Option[ColumnarReadIntervals])
    : ColumnarPartitionReader =
    if (intervals.isEmpty) reader else reader.copy(keyRange = Some(ColumnarKeyRange(keyType)))

  /** The context of a reader from [[forRead]] of `file`, a row or entry file of `read`'s row
    * partition.
    */
  def readerContext(file: String, read: ColumnarPartitionRead): Row =
    read.intervals match {
      case None => Row(absolute(file))
      case Some(intervals) =>
        Row(
          absolute(file),
          absolute(read.partition.rowFile),
          intervals.map(RVDPartitioner.intervalToIRRepresentation(_, keyType.size)),
        )
    }

  /** The stage that reads rows of type `rowType` with key-range read `intervals`, if any. The row
    * partition reads have their entry files only if `withEntryFiles`.
    *
    * Each row partition read has a context of type `contextType`, given by `context`, from which
    * `read` reads rows of a given type, which includes the key in a key-range read. In a key-range
    * read, `keyIntervals` gets the key intervals of a context from [[readerContext]], and the rows
    * read are filtered to them.
    */
  def lower(
    globals: IR,
    intervals: Option[ColumnarReadIntervals],
    rowType: TStruct,
    contextType: TStruct,
    context: ColumnarPartitionRead => Row,
    keyIntervals: Atom => IR,
    withEntryFiles: Boolean = false,
  )(
    read: (Atom, TStruct) => IR
  ): TableStage = {
    val ColumnarPartitioning(partitioner, reads) = partitioning(intervals, withEntryFiles)
    TableStage(
      globals,
      partitioner,
      TableStageDependency.none,
      ToStream(Literal(
        TArray(TArray(contextType)),
        ArraySeq.from(reads.map(rs => ArraySeq.from(rs.map(context)))),
      )),
      contexts =>
        flatMapIR(ToStream(contexts, true)) { c =>
          filterToKeyIntervals(rowType, intervals.map(_ => keyIntervals(c)))(read(c, _))
        },
    )
  }

  /** The rows of type `rowType` that `read` gives, filtered in a key-range read to those whose key
    * is in `intervals`. `read` takes the row type to read, which then includes the key.
    */
  private def filterToKeyIntervals(rowType: TStruct, intervals: Option[IR])(read: TStruct => IR)
    : IR =
    intervals match {
      case None => read(rowType)
      case Some(intervals) =>
        val missingKey = key.filterNot(rowType.hasField)
        val readType = TStruct(
          rowType.fields.map(f => f.name -> f.typ) ++
            missingKey.map(k => k -> this.rowType.fieldType(k)): _*
        )
        val rows = filterIR(read(readType)) { row =>
          invoke("partitionerContains", TBoolean, intervals, SelectFields(row, key))
        }
        if (missingKey.isEmpty) rows
        else mapIR(rows)(row => SelectFields(row, rowType.fieldNames))
    }
}
