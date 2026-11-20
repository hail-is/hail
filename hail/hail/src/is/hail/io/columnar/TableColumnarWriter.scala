package is.hail.io.columnar

import is.hail.annotations.Region
import is.hail.asm4s._
import is.hail.backend.ExecuteContext
import is.hail.collection.FastSeq
import is.hail.expr.ir._
import is.hail.expr.ir.defs._
import is.hail.expr.ir.lowering.TableStage
import is.hail.io.fs.FS
import is.hail.types.RTable
import is.hail.types.physical._
import is.hail.types.physical.stypes.SValue
import is.hail.types.virtual._
import is.hail.utils._
import is.hail.variant.ReferenceGenome

import scala.collection.immutable.ArraySeq

import java.io.OutputStreamWriter
import java.nio.charset.StandardCharsets

import org.apache.spark.sql.Row
import org.json4s.{JArray, JBool, JInt, JNull, JObject, JString, JValue}
import org.json4s.jackson.JsonMethods

object TableColumnarWriter {
  val FormatName: String = "hail-columnar"
  val FormatVersion: String = "0.1"
  val Container: String = "parquet"
  val ManifestFile: String = "manifest.json"
  val PartitionsFile: String = "partitions.parquet"
  val GlobalsFile: String = "globals.parquet"
  val ColsFile: String = "cols.parquet"
  val RowsDirectory: String = "rows"
  val EntriesDirectory: String = "entries"
  val RowIdField: String = "__row_id"
  val ColIdxField: String = "__col_idx"
  val EntryValidField: String = "__entry_valid"

  /** The low bits of a Row ID, which hold the row's position within its row partition. The bits
    * above them, up to the sign bit, hold the row partition index (spec section 4.2).
    */
  val RowIdPositionBits: Int = 40

  val MaxRowsPerPartition: Long = 1L << RowIdPositionBits

  val MaxPartitions: Int = 1 << (63 - RowIdPositionBits)

  /** A field of the partitions table: its type, and its value given one row file's write result
    * (see [[ColumnarPartitionWriter]]) and its partition index.
    */
  private case class PartitionsField(name: String, typ: PType, value: (Atom, Atom) => IR)

  /** The `start` and `end` fields of a keyed table's partitions table. */
  private def boundFields(rowPType: PStruct, key: IndexedSeq[String])
    : IndexedSeq[PartitionsField] = {
    val boundPType = rowPType.selectFields(key).setRequired(false)
    def bound(name: String, resultField: String) =
      PartitionsField(
        name,
        boundPType,
        (part, _) =>
          If(
            GetField(part, "rowCount") > I64(0),
            GetField(part, resultField),
            NA(boundPType.virtualType),
          ),
      )
    FastSeq(bound("start", "firstKey"), bound("end", "lastKey"))
  }

  private val fileRefPType: PStruct = PCanonicalStruct(
    true,
    "path" -> PCanonicalString(true),
    "container" -> PCanonicalString(true),
  )

  private def fileRef(path: IR): IR =
    MakeStruct(FastSeq("path" -> path, "container" -> Str(Container)))

  /** What a matrix table adds to a table: its columns, which the stage holds in the global field
    * `colsField`, and its entries, which each row holds in the field `entriesField`. `leafCap` is
    * the most values a leaf field of an entry file may hold in one row group.
    */
  case class MatrixParts(
    colsField: String,
    colKey: IndexedSeq[String],
    colPType: PStruct,
    entriesField: String,
    entryPType: PStruct,
    leafCap: Long,
  )

  /** Writes `stage` in the columnar format, as a table keyed by `key`, or as a matrix table given
    * `matrix`. `rowPType` and `globalPType` are the row and global types, without a matrix table's
    * entries and columns.
    *
    * Rows with equal keys never span row partitions in this format, so a stage whose partitioner
    * isn't strict for the key is strictified first. `manifest.json` is written last and is the
    * commit point.
    */
  def lower(
    ctx: ExecuteContext,
    stage: TableStage,
    key: IndexedSeq[String],
    rowPType: PStruct,
    globalPType: PStruct,
    path: String,
    overwrite: Boolean,
    matrix: Option[MatrixParts],
  ): IR = {
    assert(stage.key.startsWith(key), s"table key $key is not a prefix of ${stage.key}")
    ColumnarSchema.checkSupported("row", rowPType.virtualType)
    ColumnarSchema.checkSupported("global", globalPType.virtualType)
    matrix.foreach { m =>
      ColumnarSchema.checkSupported("column", m.colPType.virtualType)
      ColumnarSchema.checkSupported("entry", m.entryPType.virtualType)
    }

    // Only a keyed table needs a strict partitioner and has partition bounds.
    val (ts, bounds) =
      if (key.isEmpty) (stage, FastSeq())
      else (stage.strictify(ctx, key.length - 1), boundFields(rowPType, key))
    if (ts.numPartitions > MaxPartitions)
      fatal(
        s"columnar writer: at most $MaxPartitions row partitions are " +
          s"supported, found ${ts.numPartitions}"
      )

    val rowFilePType = PCanonicalStruct(
      rowPType.required,
      (RowIdField -> PInt64(true)) +: rowPType.fields.map(f => f.name -> f.typ): _*
    )
    val entries = matrix.map { m =>
      ColumnarEntries(m.entriesField, m.entryPType, m.leafCap)
    }
    val rowWriter = ColumnarPartitionWriter(rowFilePType, key, entries)

    val partitionsFields =
      (PartitionsField("partition_index", PInt32(true), (_, idx) => idx) +: bounds) ++ FastSeq(
        PartitionsField("row_count", PInt64(true), (part, _) => GetField(part, "rowCount")),
        PartitionsField("row_file", fileRefPType, (part, _) => fileRef(GetField(part, "path"))),
      ) ++ matrix.map { _ =>
        // One entry file per column block, and there is one column block.
        PartitionsField(
          "entry_files",
          PCanonicalArray(fileRefPType, true),
          (part, _) => MakeArray(fileRef(GetField(part, "entryPath"))),
        )
      }
    val partitionsWriter = ColumnarPartitionWriter(
      PCanonicalStruct(true, partitionsFields.map(f => f.name -> f.typ): _*),
      FastSeq(),
    )

    def fileContext(relPath: IR): IR =
      MakeStruct(FastSeq("root" -> Str(path), "path" -> relPath))

    def partitionsTable(parts: IR): IR =
      mapIR(zipWithIndex(ToStream(parts))) { elt =>
        bindIRs(GetField(elt, "elt"), GetField(elt, "idx")) { case Seq(part, idx) =>
          MakeStruct(partitionsFields.map(f => f.name -> f.value(part, idx)))
        }
      }

    val globalsWriter =
      if (globalPType.size == 0) None
      else Some(ColumnarPartitionWriter(globalPType, FastSeq()))

    // The columns file holds each column's index, then its fields (spec section 4.4).
    val cols = matrix.map { m =>
      val writer = ColumnarPartitionWriter(
        PCanonicalStruct(
          true,
          (ColIdxField -> PInt32(true)) +: m.colPType.fields.map(f => f.name -> f.typ): _*
        ),
        FastSeq(),
      )
      def write(globals: IR): IR =
        WritePartition(
          mapIR(zipWithIndex(ToStream(GetField(globals, m.colsField)))) { elt =>
            bindIR(GetField(elt, "elt")) { col =>
              MakeStruct(
                (ColIdxField -> GetField(elt, "idx")) +:
                  m.colPType.fieldNames.map(n => n -> GetField(col, n))
              )
            }
          },
          fileContext(Str(ColsFile)),
          writer,
        )
      (writer, write _)
    }

    def columnCount(globals: IR): Option[IR] =
      matrix.map(m => ArrayLen(GetField(globals, m.colsField)))

    val d = digitsNeeded(ts.numPartitions)
    val writeContexts = Literal(
      TArray(TStruct(
        FastSeq("prefix" -> TString, "baseRowId" -> TInt64) ++
          matrix.map(_ => "entryPrefix" -> TString): _*
      )),
      ArraySeq.tabulate(ts.numPartitions) { i =>
        val entryPrefix = matrix.map(_ => s"$EntriesDirectory/${partFile(d, i)}-block-0-")
        Row(
          (s"$RowsDirectory/${partFile(d, i)}-" +: (i.toLong << RowIdPositionBits) +: entryPrefix.toSeq): _*
        )
      },
    )

    val rowFileFieldOrder = Some(RowIdField +: ts.rowType.fieldNames)

    val job = ts.mapContexts { oldCtx =>
      zip2(oldCtx, ToStream(writeContexts), ArrayZipBehavior.AssertSameLength) { (ctx, w) =>
        MakeStruct(FastSeq("oldCtx" -> ctx, "writeCtx" -> w))
      }
    }(GetField(_, "oldCtx")).mapCollectWithContextsAndGlobals("table_columnar_writer") {
      (rows, ctxRef) =>
        bindIRs(GetField(ctxRef, "writeCtx"), UUID4()) { case Seq(w, uuid) =>
          bindIR(GetField(w, "baseRowId")) { baseRowId =>
            // The row file and its entry files share a UUID.
            def file(prefixField: String): IR = GetField(w, prefixField) + uuid + Str(".parquet")
            val rowsWithId =
              zip2(rows, StreamIota(I64(0L), I64(1L)), ArrayZipBehavior.TakeMinLength) {
                (row, pos) =>
                  val rowId = If(
                    pos >= I64(MaxRowsPerPartition),
                    Die(
                      s"columnar writer: a row partition has more than 2^$RowIdPositionBits rows",
                      TInt64,
                    ),
                    ApplyBinaryPrimOp(BitOr(), baseRowId, pos),
                  )
                  InsertFields(row, FastSeq(RowIdField -> rowId), rowFileFieldOrder)
              }
            WritePartition(
              rowsWithId,
              MakeStruct(
                FastSeq("root" -> Str(path), "path" -> file("prefix")) ++
                  columnCount(ts.globals).toSeq.flatMap { n =>
                    FastSeq("entryPath" -> file("entryPrefix"), "columnCount" -> n)
                  }
              ),
              rowWriter,
            )
          }
        }
    } { (parts, globals) =>
      // An unkeyed table is never distinctly keyed, as in the native format.
      val distinctlyKeyed = foldIR(ToStream(parts), Literal.coerce(TBoolean, key.nonEmpty)) {
        (acc, part) => acc && GetField(part, "distinct")
      }
      MakeStruct(
        FastSeq(
          "partitions" -> WritePartition(
            partitionsTable(parts),
            fileContext(Str(PartitionsFile)),
            partitionsWriter,
          ),
          "distinctlyKeyed" -> distinctlyKeyed,
          "columnCount" -> columnCount(globals).getOrElse(I32(0)),
        ) ++ globalsWriter.map { w =>
          "globals" -> WritePartition(
            MakeStream(FastSeq[IR](globals), TStream(globals.typ)),
            fileContext(Str(GlobalsFile)),
            w,
          )
        } ++ cols.map { case (_, write) => "cols" -> write(globals) }
      )
    }

    val manifest = ColumnarManifestWriter(
      rowsSchema = rowWriter.arrowSchema,
      key = key,
      globalsSchema = ColumnarSchema.serialize(ColumnarSchema.fileSchema(globalPType)),
      hasGlobalsFile = globalsWriter.isDefined,
      referenceGenomes = ColumnarSchema.nonBuiltinReferenceGenomes(
        FastSeq(rowPType, globalPType).map(_.virtualType) ++
          matrix.toSeq.flatMap(m => FastSeq(m.colPType, m.entryPType).map(_.virtualType)): _*
      ),
      matrix = matrix.zip(cols).map { case (m, (colsWriter, _)) =>
        ColumnarMatrixManifest(
          colsSchema = colsWriter.arrowSchema,
          colKey = m.colKey,
          entriesSchema = rowWriter.entriesArrowSchema.get,
        )
      },
    )
    WriteMetadata(job, ColumnarCommit(path, overwrite, manifest, job.typ))
  }
}

/** Writes a table in the columnar format (`dev-docs/hail-query/columnar-format-spec.md`). */
case class TableColumnarWriter(path: String, overwrite: Boolean = false) extends TableWriter {

  // TableWriter.apply builds the RTable from the stage, so its key would be the partitioner key,
  // which may extend the table key. Give it the table key, as lowering a TableWrite does.
  override def apply(ctx: ExecuteContext, tv: TableValue): Unit = {
    val stage = TableValueIntermediate(tv).asTableStage(ctx)
    val r = RTable.fromTableStage(ctx, stage)
    CompileAndEvaluate(ctx, lower(ctx, stage, RTable(r.rowFields, r.globalFields, tv.typ.key)))
  }

  // `r.key` is the table key: when lowering a TableWrite, `r` is the requiredness of the child
  // TableIR.
  override def lower(ctx: ExecuteContext, stage: TableStage, r: RTable): IR =
    TableColumnarWriter.lower(
      ctx,
      stage,
      r.key.toIndexedSeq,
      r.rowType.canonicalPType(stage.rowType).asInstanceOf[PStruct],
      r.globalType.canonicalPType(stage.globalType).asInstanceOf[PStruct],
      path,
      overwrite,
      None,
    )
}

/** What a matrix table's `manifest.json` adds to a table's, apart from the column count. */
case class ColumnarMatrixManifest(
  colsSchema: String,
  colKey: IndexedSeq[String],
  entriesSchema: String,
)

/** Writes the `manifest.json` of a table, or of a matrix table given `matrix`, once the write is
  * done.
  */
case class ColumnarManifestWriter(
  rowsSchema: String,
  key: IndexedSeq[String],
  globalsSchema: String,
  hasGlobalsFile: Boolean,
  referenceGenomes: IndexedSeq[ReferenceGenome],
  matrix: Option[ColumnarMatrixManifest],
) {
  import TableColumnarWriter._

  private def fileRef(path: String): JValue =
    JObject("path" -> JString(path), "container" -> JString(Container))

  private def strings(xs: IndexedSeq[String]): JValue = JArray(xs.map(JString(_)).toList)

  /** The manifest, given what is only known after the write. `columnCount` is ignored for a table.
    */
  def toJson(distinctlyKeyed: Boolean, columnCount: Int): JValue = {
    val matrixFields = matrix.toList.flatMap { m =>
      List(
        "cols" -> JObject(
          "schema" -> JString(m.colsSchema),
          "key" -> strings(m.colKey),
          "count" -> JInt(columnCount),
          "file" -> fileRef(ColsFile),
        ),
        "entries" -> JObject(
          "schema" -> JString(m.entriesSchema),
          "layout" -> JString("dense"),
          "column_blocks" -> JArray(List(JObject("start" -> JInt(0), "end" -> JInt(columnCount)))),
        ),
      )
    }
    val internalFields = ("row_id" -> JString(RowIdField)) :: matrix.toList.flatMap { _ =>
      List("col_idx" -> JString(ColIdxField), "entry_valid" -> JString(EntryValidField))
    }
    JObject(
      List(
        "format" -> JString(FormatName),
        "version" -> JString(FormatVersion),
        "kind" -> JString(if (matrix.isDefined) "matrix_table" else "table"),
        "rows" -> JObject(
          "schema" -> JString(rowsSchema),
          "key" -> strings(key),
          "distinctly_keyed" -> JBool(distinctlyKeyed),
        ),
        "globals" -> JObject(
          "schema" -> JString(globalsSchema),
          "file" -> (if (hasGlobalsFile) fileRef(GlobalsFile) else JNull),
        ),
        "partitions" -> fileRef(PartitionsFile),
        "internal_fields" -> JObject(internalFields),
        "reference_genomes" -> JArray(referenceGenomes.map(_.toJSON).toList),
      ) ++ matrixFields
    )
  }

  def write(fs: FS, path: String, distinctlyKeyed: Boolean, columnCount: Int): Unit =
    using(new OutputStreamWriter(fs.create(s"$path/$ManifestFile"), StandardCharsets.UTF_8)) {
      out => out.write(JsonMethods.compact(toJson(distinctlyKeyed, columnCount)))
    }
}

/** Prepares the output directory, runs the write, and then commits it by writing `manifest.json`.
  * The annotation is the write's result, a struct with a boolean `distinctlyKeyed` field and an
  * int32 `columnCount` field.
  */
case class ColumnarCommit(
  path: String,
  overwrite: Boolean,
  manifest: ColumnarManifestWriter,
  annotationType: Type,
) extends MetadataWriter {
  import TableColumnarWriter._

  override def writeMetadata(
    writeAnnotations: => IEmitCode,
    cb: EmitCodeBuilder,
    region: Value[Region],
  ): Unit = {
    val fs = cb.emb.getFS
    if (overwrite) {
      // Uncommit any existing dataset first, so a delete that fails partway never leaves a
      // manifest whose files are gone (spec section 2.1).
      cb += fs.invoke[String, Boolean, Unit]("delete", s"$path/$ManifestFile", false)
      cb += fs.invoke[String, Boolean, Unit]("delete", path, true)
    } else
      cb.if_(
        fs.invoke[String, Boolean]("exists", path),
        cb._fatal(s"columnar writer: file already exists: $path"),
      )
    cb += fs.invoke[String, Unit]("mkDir", path)
    cb += fs.invoke[String, Unit]("mkDir", s"$path/$RowsDirectory")
    if (manifest.matrix.isDefined)
      cb += fs.invoke[String, Unit]("mkDir", s"$path/$EntriesDirectory")

    val result = writeAnnotations.getOrAssert(cb).asBaseStruct
    def field(name: String): SValue = result.loadField(cb, name).getOrAssert(cb)
    cb += cb.emb.getObject(manifest).invoke[FS, String, Boolean, Int, Unit](
      "write",
      fs,
      path,
      field("distinctlyKeyed").asBoolean.value,
      field("columnCount").asInt.value,
    )
  }
}
