package is.hail.io.columnar

import is.hail.collection.FastSeq
import is.hail.expr.ir._
import is.hail.expr.ir.defs.{MakeStruct, ReadPartition, Str, ToArray}
import is.hail.io.fs.FS
import is.hail.rvd.RVDPartitioner
import is.hail.types.arrow.ArrowSchemaConversion
import is.hail.types.physical._
import is.hail.types.virtual._
import is.hail.utils.{fatal, Interval}
import is.hail.variant.ReferenceGenomeEnv

import scala.jdk.CollectionConverters._

import org.apache.arrow.vector.types.pojo.{ArrowType, Field, FieldType, Schema}
import org.apache.spark.sql.Row

/** Rules for the partitions table (spec section 4.1). */
object ColumnarPartitionsTable {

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

  /** Fails unless `partitions` has exactly the fields of the partitions table of a table, or of a
    * matrix table if `matrix`, whose row schema is `rows` and whose key is `key`, with their types.
    * The bounds must have exactly the Arrow types of the key fields, apart from field IDs.
    */
  def checkSchema(
    partitions: Schema,
    rows: Schema,
    key: IndexedSeq[String],
    matrix: Boolean = false,
  ): Unit = {
    def reject(msg: String): Nothing = fatal(s"columnar reader: partitions table: $msg")

    val keyFields = key.map(k => withoutFieldIds(rows.findField(k)))
    def isBound(f: Field): Boolean =
      f.isNullable && f.getType == ArrowType.Struct.INSTANCE &&
        f.getChildren.asScala.map(withoutFieldIds) == keyFields
    def isFileRef(f: Field): Boolean =
      f.getType == ArrowType.Struct.INSTANCE &&
        f.getChildren.asScala.map(_.getName) == Seq("path", "container") &&
        f.getChildren.asScala.forall(isUtf8)

    val expected: Seq[(String, Field => Boolean)] =
      Seq[(String, Field => Boolean)](
        "partition_index" -> (f => !f.isNullable && f.getType == new ArrowType.Int(32, true)),
        "row_count" -> (f => !f.isNullable && f.getType == new ArrowType.Int(64, true)),
        "row_file" -> (f => !f.isNullable && isFileRef(f)),
      ) ++ (if (key.nonEmpty) Seq("start" -> isBound _, "end" -> isBound _) else Seq()) ++
        (if (matrix)
           Seq[(String, Field => Boolean)](
             "entry_files" -> (f =>
               !f.isNullable && f.getType == ArrowType.List.INSTANCE &&
                 f.getChildren.size == 1 && isFileRef(f.getChildren.get(0))
             )
           )
         else Seq())

    val kind = (if (key.isEmpty) "an unkeyed " else "a keyed ") +
      (if (matrix) "matrix table" else "table")
    val fields = partitions.getFields.asScala.map(f => f.getName -> f).toMap
    partitions.getFields.asScala.map(_.getName).find(n => !expected.exists(_._1 == n)).foreach {
      n => reject(s"unexpected field '$n' for $kind")
    }
    expected.foreach { case (name, ok) =>
      fields.get(name) match {
        case None => reject(s"missing field '$name'")
        case Some(f) if !ok(f) => reject(s"field '$name' has the wrong type: $f")
        case _ =>
      }
    }
  }
}

/** A row partition, as listed in the partitions table. `start` and `end` are missing for an unkeyed
  * table or an empty partition. `entryFiles` holds a matrix table's entry files, one per column
  * block, and is empty for a table.
  */
private case class ColumnarPartition(
  rowFile: String,
  rowCount: Long,
  start: Row,
  end: Row,
  entryFiles: IndexedSeq[String],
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
    val nonEmptyPartitions = readPartitions(fs, path, manifest, references).filter(_.rowCount > 0)
    new ColumnarDataset(
      path,
      manifest.key,
      manifest.distinctlyKeyed,
      rowType,
      rowsReader,
      globalsReader,
      nonEmptyPartitions,
    )
  }

  private def readPartitions(
    fs: FS,
    path: String,
    manifest: ColumnarManifest,
    references: ReferenceGenomeEnv,
  ): IndexedSeq[ColumnarPartition] = {
    val filePath = s"$path/${manifest.partitionsFile}"
    val schema = ColumnarFileSource.readArrowSchema(fs, filePath)
    val matrix = manifest.matrix.isDefined
    ColumnarPartitionsTable.checkSchema(schema, manifest.rowsSchema, manifest.key, matrix)
    val pt = ArrowSchemaConversion.fromArrowSchema(schema, references)
    val t = pt.virtualType
    val rows = ColumnarRowReader.read(fs, filePath, schema, pt)
    val keyed = manifest.key.nonEmpty
    rows.zipWithIndex.map { case (r, i) =>
      def field[T](name: String): T = r.getAs[T](t.fieldIdx(name))
      if (field[Int]("partition_index") != i)
        fatal(s"columnar reader: partitions table row $i has partition_index " +
          s"${field[Int]("partition_index")}")
      def fileRef(r: Row, what: String): String = r match {
        case Row(path: String, RelationalColumnarWriter.Container) => path
        case Row(_: String, container: String) =>
          fatal(s"columnar reader: $what of partition $i has unsupported container '$container'")
        case _ => fatal(s"columnar reader: $what of partition $i is missing")
      }
      val entryFiles =
        if (!matrix) FastSeq()
        else {
          val files = field[IndexedSeq[Row]]("entry_files")
          // A 0.1 matrix table has one column block (see ColumnarManifest).
          if (files.length != 1)
            fatal(s"columnar reader: partition $i has ${files.length} entry files, but the " +
              "matrix table has 1 column block")
          files.map(fileRef(_, "an entry file"))
        }
      ColumnarPartition(
        fileRef(field[Row]("row_file"), "the row file"),
        field[Long]("row_count"),
        if (keyed) field[Row]("start") else null,
        if (keyed) field[Row]("end") else null,
        entryFiles,
      )
    }
  }
}

/** What the table and matrix table readers read alike, from the columnar dataset at `path`: the
  * partitions table, the row files and the globals file.
  */
private class ColumnarDataset private (
  val path: String,
  val key: IndexedSeq[String],
  val distinctlyKeyed: Boolean,
  val rowType: TStruct,
  val rowsReader: ColumnarPartitionReader,
  globalsReader: Option[(String, ColumnarPartitionReader)],
  val nonEmptyPartitions: IndexedSeq[ColumnarPartition],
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

  def partitionCounts: Option[IndexedSeq[Long]] = Some(nonEmptyPartitions.map(_.rowCount))

  /** The partitioner of `parts`, given the type of the key, from their bounds. */
  def partitioner(keyType: TStruct, parts: IndexedSeq[ColumnarPartition]): RVDPartitioner =
    if (key.isEmpty) RVDPartitioner.unkeyed(parts.length)
    else
      new RVDPartitioner(
        keyType,
        parts.map(p => Interval(p.start, p.end, includesStart = true, includesEnd = true)),
      )
}
