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
import is.hail.types.virtual._
import is.hail.utils._
import is.hail.variant.ReferenceGenome

import scala.collection.immutable.ArraySeq

import java.io.OutputStreamWriter
import java.nio.charset.StandardCharsets

import org.apache.spark.sql.Row
import org.json4s.{JArray, JBool, JNull, JObject, JString, JValue}
import org.json4s.jackson.JsonMethods

object TableColumnarWriter {
  val FormatName: String = "hail-columnar"
  val FormatVersion: String = "0.1"
  val Container: String = "parquet"
  val ManifestFile: String = "manifest.json"
  val PartitionsFile: String = "partitions.parquet"
  val GlobalsFile: String = "globals.parquet"
  val RowsDirectory: String = "rows"
  val RowIdField: String = "__row_id"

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
}

/** Writes a table in the columnar format (`dev-docs/hail-query/columnar-format-spec.md`).
  *
  * Rows with equal keys never span row partitions in this format, so a stage whose partitioner
  * isn't strict for the table key is strictified first. `manifest.json` is written last and is the
  * commit point.
  */
case class TableColumnarWriter(path: String, overwrite: Boolean = false) extends TableWriter {
  import TableColumnarWriter._

  // The stage's partitioner key may extend the table key, and an RTable built from the stage
  // carries the partitioner key, so pass the table key explicitly.
  override def apply(ctx: ExecuteContext, tv: TableValue): Unit = {
    val stage = TableValueIntermediate(tv).asTableStage(ctx)
    CompileAndEvaluate(ctx, lower(ctx, stage, RTable.fromTableStage(ctx, stage), tv.typ.key))
  }

  // When lowering a TableWrite, `r` is the requiredness of the child TableIR, whose key is the
  // table key.
  override def lower(ctx: ExecuteContext, stage: TableStage, r: RTable): IR =
    lower(ctx, stage, r, r.key.toIndexedSeq)

  private def lower(ctx: ExecuteContext, stage: TableStage, r: RTable, key: IndexedSeq[String])
    : IR = {
    assert(stage.key.startsWith(key), s"table key $key is not a prefix of ${stage.key}")
    ColumnarSchema.checkSupported("row", stage.rowType)
    ColumnarSchema.checkSupported("global", stage.globalType)
    // The reader adds a row UID field under this name, so a table with such a field can't be read.
    if (stage.rowType.hasField(TableReader.uidFieldName))
      fatal(
        s"columnar writer: row field '${TableReader.uidFieldName}' can't be stored, " +
          "as table readers reserve that name for row UIDs"
      )

    val rowPType = r.rowType.canonicalPType(stage.rowType).asInstanceOf[PStruct]
    val globalPType = r.globalType.canonicalPType(stage.globalType).asInstanceOf[PStruct]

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
    val rowWriter = ColumnarPartitionWriter(rowFilePType, key)

    val partitionsFields =
      (PartitionsField("partition_index", PInt32(true), (_, idx) => idx) +: bounds) ++ FastSeq(
        PartitionsField("row_count", PInt64(true), (part, _) => GetField(part, "rowCount")),
        PartitionsField(
          "row_file",
          PCanonicalStruct(
            true,
            "path" -> PCanonicalString(true),
            "container" -> PCanonicalString(true),
          ),
          (part, _) =>
            MakeStruct(FastSeq("path" -> GetField(part, "path"), "container" -> Str(Container))),
        ),
      )
    val partitionsWriter = ColumnarPartitionWriter(
      PCanonicalStruct(true, partitionsFields.map(f => f.name -> f.typ): _*),
      FastSeq(),
    )

    def partitionsTable(parts: IR): IR =
      mapIR(zipWithIndex(ToStream(parts))) { elt =>
        bindIRs(GetField(elt, "elt"), GetField(elt, "idx")) { case Seq(part, idx) =>
          MakeStruct(partitionsFields.map(f => f.name -> f.value(part, idx)))
        }
      }

    val globalsWriter =
      if (globalPType.size == 0) None
      else Some(ColumnarPartitionWriter(globalPType, FastSeq()))

    def fileContext(relPath: IR): IR =
      MakeStruct(FastSeq("root" -> Str(path), "path" -> relPath))

    val d = digitsNeeded(ts.numPartitions)
    val writeContexts = Literal(
      TArray(TStruct("prefix" -> TString, "baseRowId" -> TInt64)),
      ArraySeq.tabulate(ts.numPartitions)(i =>
        Row(s"$RowsDirectory/${partFile(d, i)}-", i.toLong << RowIdPositionBits)
      ),
    )

    val rowFileFieldOrder = Some(RowIdField +: ts.rowType.fieldNames)

    val job = ts.mapContexts { oldCtx =>
      zip2(oldCtx, ToStream(writeContexts), ArrayZipBehavior.AssertSameLength) { (ctx, w) =>
        MakeStruct(FastSeq("oldCtx" -> ctx, "writeCtx" -> w))
      }
    }(GetField(_, "oldCtx")).mapCollectWithContextsAndGlobals("table_columnar_writer") {
      (rows, ctxRef) =>
        bindIR(GetField(ctxRef, "writeCtx")) { w =>
          bindIR(GetField(w, "baseRowId")) { baseRowId =>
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
              fileContext(GetField(w, "prefix") + UUID4() + Str(".parquet")),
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
        ) ++ globalsWriter.map { w =>
          "globals" -> WritePartition(
            MakeStream(FastSeq[IR](globals), TStream(globals.typ)),
            fileContext(Str(GlobalsFile)),
            w,
          )
        }
      )
    }

    val manifest = ColumnarTableManifest(
      rowsSchema = rowWriter.arrowSchema,
      key = key,
      globalsSchema = ColumnarSchema.serialize(ColumnarSchema.fileSchema(globalPType)),
      hasGlobalsFile = globalsWriter.isDefined,
      referenceGenomes = ColumnarSchema.nonBuiltinReferenceGenomes(ts.rowType, ts.globalType),
    )
    WriteMetadata(job, ColumnarTableCommit(path, overwrite, manifest, job.typ))
  }
}

/** The contents of a table's `manifest.json`, apart from what is only known after the write. */
case class ColumnarTableManifest(
  rowsSchema: String,
  key: IndexedSeq[String],
  globalsSchema: String,
  hasGlobalsFile: Boolean,
  referenceGenomes: IndexedSeq[ReferenceGenome],
) {
  import TableColumnarWriter._

  private def fileRef(path: String): JValue =
    JObject("path" -> JString(path), "container" -> JString(Container))

  def toJson(distinctlyKeyed: Boolean): JValue =
    JObject(
      "format" -> JString(FormatName),
      "version" -> JString(FormatVersion),
      "kind" -> JString("table"),
      "rows" -> JObject(
        "schema" -> JString(rowsSchema),
        "key" -> JArray(key.map(JString(_)).toList),
        "distinctly_keyed" -> JBool(distinctlyKeyed),
      ),
      "globals" -> JObject(
        "schema" -> JString(globalsSchema),
        "file" -> (if (hasGlobalsFile) fileRef(GlobalsFile) else JNull),
      ),
      "partitions" -> fileRef(PartitionsFile),
      "internal_fields" -> JObject("row_id" -> JString(RowIdField)),
      "reference_genomes" -> JArray(referenceGenomes.map(_.toJSON).toList),
    )

  def write(fs: FS, path: String, distinctlyKeyed: Boolean): Unit =
    using(new OutputStreamWriter(fs.create(s"$path/$ManifestFile"), StandardCharsets.UTF_8)) {
      out => out.write(JsonMethods.compact(toJson(distinctlyKeyed)))
    }
}

/** Prepares the output directory, runs the write, and then commits it by writing `manifest.json`.
  * The annotation is the write's result, a struct with a boolean `distinctlyKeyed` field.
  */
case class ColumnarTableCommit(
  path: String,
  overwrite: Boolean,
  manifest: ColumnarTableManifest,
  annotationType: Type,
) extends MetadataWriter {

  override def writeMetadata(
    writeAnnotations: => IEmitCode,
    cb: EmitCodeBuilder,
    region: Value[Region],
  ): Unit = {
    val fs = cb.emb.getFS
    if (overwrite) {
      // Uncommit any existing dataset first, so a delete that fails partway never leaves a
      // manifest whose files are gone (spec section 2.1).
      cb += fs.invoke[String, Boolean, Unit](
        "delete",
        s"$path/${TableColumnarWriter.ManifestFile}",
        false,
      )
      cb += fs.invoke[String, Boolean, Unit]("delete", path, true)
    } else
      cb.if_(
        fs.invoke[String, Boolean]("exists", path),
        cb._fatal(s"columnar writer: file already exists: $path"),
      )
    cb += fs.invoke[String, Unit]("mkDir", path)
    cb += fs.invoke[String, Unit]("mkDir", s"$path/${TableColumnarWriter.RowsDirectory}")

    val result = writeAnnotations.getOrAssert(cb).asBaseStruct
    val distinctlyKeyed = result.loadField(cb, "distinctlyKeyed").getOrAssert(cb).asBoolean.value
    cb += cb.emb.getObject(manifest)
      .invoke[FS, String, Boolean, Unit]("write", fs, path, distinctlyKeyed)
  }
}
