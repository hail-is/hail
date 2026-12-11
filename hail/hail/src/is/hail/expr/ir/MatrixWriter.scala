package is.hail.expr.ir

import is.hail.annotations.{Region, RowSeq}
import is.hail.asm4s._
import is.hail.backend.ExecuteContext
import is.hail.collection.{ByteArrayBuilder, FastSeq}
import is.hail.expr.{JSONAnnotationImpex, Nat}
import is.hail.expr.ir.{Memoized => M}
import is.hail.expr.ir.defs._
import is.hail.expr.ir.lowering.TableStage
import is.hail.expr.ir.streams.StreamProducer
import is.hail.io._
import is.hail.io.bgen.BgenSettings
import is.hail.io.columnar.MatrixColumnarWriter
import is.hail.io.fs.FS
import is.hail.io.gen.{BgenWriter, ExportGen}
import is.hail.io.index.IndexType
import is.hail.io.plink.{BitPacker, ExportPlink}
import is.hail.io.vcf.{ExportVCF, TabixVCF}
import is.hail.linalg.{BlockMatrix, MatrixSparsity}
import is.hail.rvd.{IndexSpec, RVDPartitioner, RVDSpecMaker}
import is.hail.types._
import is.hail.types.encoded.{EBaseStruct, EBlockMatrixNDArray, EType}
import is.hail.types.physical._
import is.hail.types.physical.stypes.SValue
import is.hail.types.physical.stypes.concrete.{
  SJavaArrayString, SJavaArrayStringValue, SJavaString, SStackStruct,
}
import is.hail.types.physical.stypes.interfaces._
import is.hail.types.physical.stypes.primitives._
import is.hail.types.virtual._
import is.hail.utils._
import is.hail.variant.{Call, ReferenceGenome}

import scala.collection.immutable.ArraySeq

import java.io.{InputStream, OutputStream}

import org.json4s.{DefaultFormats, Formats, ShortTypeHints}
import org.json4s.jackson.JsonMethods

object MatrixWriter {
  implicit val formats: Formats = new DefaultFormats() {
    override val typeHints = ShortTypeHints(
      List(
        classOf[MatrixNativeWriter],
        classOf[MatrixNativePartitionedColumnsWriter],
        classOf[MatrixColumnarWriter],
        classOf[MatrixVCFWriter],
        classOf[MatrixGENWriter],
        classOf[MatrixBGENWriter],
        classOf[MatrixPLINKWriter],
        classOf[WrappedMatrixWriter],
        classOf[MatrixBlockMatrixWriter],
      ),
      typeHintFieldName = "name",
    )
  }
}

case class WrappedMatrixWriter(
  writer: MatrixWriter,
  colsFieldName: String,
  entriesFieldName: String,
  colKey: IndexedSeq[String],
) extends TableWriter {
  override def path: String = writer.path

  // TableWriter.apply builds the RTable from the stage, so its key would be the partitioner key,
  // which may extend the table key. Give the matrix writer the matrix table's row key, as lowering
  // a TableWrite does.
  override def apply(ctx: ExecuteContext, tv: TableValue): Unit = {
    val ts = TableValueIntermediate(tv).asTableStage(ctx)
    val r = RTable.fromTableStage(ctx, ts)
    CompileAndEvaluate(ctx, lower(ctx, ts, RTable(r.rowFields, r.globalFields, tv.typ.key)))
  }

  override def lower(ctx: ExecuteContext, ts: TableStage, r: RTable): IR =
    writer.lower(colsFieldName, entriesFieldName, colKey, ctx, ts, r)
}

abstract class MatrixWriter {
  def path: String

  def lower(
    colsFieldName: String,
    entriesFieldName: String,
    colKey: IndexedSeq[String],
    ctx: ExecuteContext,
    ts: TableStage,
    r: RTable,
  ): IR
}

sealed trait MatrixWriterComponents {
  def stage: TableStage
  def setup: IR
  def rowSpec: TypedCodecSpec
  def entrySpec: TypedCodecSpec
  def indexType: IndexType
  def writePartitionType: Type
  def writePartition(rows: Atom, ctx: Atom): IR
  def finalizeWrite(parts: Atom, globals: Atom): IR

  final def keyType: TStruct = tcoerce[TStruct](indexType.key.virtualType)
}

object MatrixNativeWriter {
  def generateComponentFunctions(
    colsFieldName: String,
    entriesFieldName: String,
    colKey: IndexedSeq[String],
    ctx: ExecuteContext,
    tablestage: TableStage,
    r: RTable,
    path: String,
    overwrite: Boolean = false,
    codecSpecJSONStr: String = null,
    partitions: String = null,
    partitionsTypeStr: String = null,
  ): MatrixWriterComponents = {
    val bufferSpec: BufferSpec = BufferSpec.parseOrDefault(codecSpecJSONStr)
    val tm = MatrixType.fromTableType(tablestage.tableType, colsFieldName, entriesFieldName, colKey)
    val rm = r.asMatrixType(colsFieldName, entriesFieldName)

    val lowered =
      if (partitions != null) {
        val partitionsType = IRParser.parseType(partitionsTypeStr, ctx.references)
        val jv = JsonMethods.parse(partitions)
        val rangeBounds = JSONAnnotationImpex.importAnnotation(jv, partitionsType)
          .asInstanceOf[IndexedSeq[Interval]]
        tablestage.repartitionNoShuffle(
          ctx,
          new RVDPartitioner(tm.rowKey.toArray, tm.rowKeyStruct, rangeBounds),
        )
      } else tablestage

    val rowCodec =
      TypedCodecSpec(EType.fromTypeAndAnalysis(ctx, tm.rowType, rm.rowType), tm.rowType, bufferSpec)
    val entryCodec = TypedCodecSpec(
      EType.fromTypeAndAnalysis(ctx, tm.entriesRVType, rm.entriesRVType),
      tm.entriesRVType,
      bufferSpec,
    )
    val colSpec =
      TypedCodecSpec(EType.fromTypeAndAnalysis(ctx, tm.colType, rm.colType), tm.colType, bufferSpec)
    val globalSpec = TypedCodecSpec(
      EType.fromTypeAndAnalysis(ctx, tm.globalType, rm.globalType),
      tm.globalType,
      bufferSpec,
    )
    val emptySpec =
      TypedCodecSpec(EBaseStruct(FastSeq(), required = true), TStruct.empty, bufferSpec)

    // write out partitioner key, which may be stricter than table key
    val partitioner = lowered.partitioner
    val pKey: PStruct = tcoerce[PStruct](rowCodec.decodedPType(partitioner.kType))

    val rowIndexType = IndexType(
      pKey,
      PCanonicalStruct(required = true, "entries_offset" -> PInt64()),
    )

    new MatrixWriterComponents {

      override val rowSpec: TypedCodecSpec = rowCodec
      override val entrySpec: TypedCodecSpec = entryCodec
      override val indexType: IndexType = rowIndexType

      override val stage: TableStage =
        lowered.mapContexts { oldCtx =>
          val d = digitsNeeded(lowered.numPartitions)
          val partFiles = ArraySeq.tabulate(lowered.numPartitions)(i => s"${partFile(d, i)}-")

          zip2(
            oldCtx,
            ToStream(Literal(TArray(TString), partFiles)),
            ArrayZipBehavior.AssertSameLength,
          )((ctxElt, pf) => makestruct("oldCtx" -> ctxElt, "writeCtx" -> pf))
        }(GetField(_, "oldCtx"))

      override val setup: IR =
        Begin(FastSeq(
          WriteMetadata(
            Void(),
            RelationalSetup(path, overwrite = overwrite, Some(tablestage.tableType)),
          ),
          WriteMetadata(Void(), RelationalSetup(s"$path/globals", overwrite = false, None)),
          WriteMetadata(Void(), RelationalSetup(s"$path/cols", overwrite = false, None)),
          WriteMetadata(Void(), RelationalSetup(s"$path/rows", overwrite = false, None)),
          WriteMetadata(Void(), RelationalSetup(s"$path/entries", overwrite = false, None)),
        ))

      override def writePartitionType: Type = TStruct(
        "filePath" -> TString,
        "partitionCounts" -> TInt64,
        "distinctlyKeyed" -> TBoolean,
        "firstKey" -> pKey.virtualType,
        "lastKey" -> pKey.virtualType,
      )

      override def writePartition(rows: Atom, ctx: Atom): IR = M.eval {
        for {
          partFile <- GetField(ctx, "writeCtx") + UUID4()
          partResult <- streamAggIR(rows) { row =>
            assert(row.typ.isInstanceOf[TStruct])
            val rowPartsRoot = Str(s"$path/rows/rows/parts/")
            val entryPartsRoot = Str(s"$path/entries/rows/parts/")
            val indexRoot = Str(s"$path/index/")
            val args =
              (
                "partpath",
                ApplyAggOp(
                  WriteRows(FastSeq(rowSpec, entrySpec), Some(indexType)),
                  partFile,
                  indexRoot,
                  rowPartsRoot,
                  entryPartsRoot,
                )(row.drop(entriesFieldName), row.select(entriesFieldName)),
              ) +: NativeWriter.metaInfoAggs(row, pKey.virtualType)
            makestruct(args: _*)
          }
        } yield NativeWriter.transformResult(partResult)
      }

      override def finalizeWrite(parts: Atom, globals: Atom): IR =
        M.eval {
          for {
            partFile <- Str(partFile(1, 0))
            // parts is array<struct> of partition results
            writeEmpty <- TableNativeWriter.writePartition(
              emptySpec,
              MakeStream(makestruct()),
              partFile,
              Str(s"$path/globals/globals/parts/"),
            )

            colInfo <- TableNativeWriter.writePartition(
              colSpec,
              ToStream(GetField(globals, colsFieldName)),
              partFile,
              Str(s"$path/cols/rows/parts/"),
            )

            writeGlobals <- TableNativeWriter.writePartition(
              globalSpec,
              MakeStream(SelectFields(globals, tm.globalType.fieldNames)),
              partFile,
              Str(s"$path/globals/rows/parts/"),
            )

            _ <- WriteMetadata(
              MakeArray(GetField(writeEmpty, "filePath")),
              RVDSpecWriter(
                s"$path/globals/globals",
                RVDSpecMaker(emptySpec, RVDPartitioner.unkeyed(1)),
              ),
            )

            _ <- WriteMetadata(
              MakeArray(GetField(writeGlobals, "filePath")),
              RVDSpecWriter(
                s"$path/globals/rows",
                RVDSpecMaker(globalSpec, RVDPartitioner.unkeyed(1)),
              ),
            )

            _ <- WriteMetadata(
              MakeArray(makestruct(
                "partitionCounts" -> I64(1),
                "distinctlyKeyed" -> True(),
                "firstKey" -> makestruct(),
                "lastKey" -> makestruct(),
              )),
              TableSpecWriter(
                s"$path/globals",
                TableType(tm.globalType, FastSeq(), TStruct.empty),
                "rows",
                "globals",
                "../references",
                log = false,
              ),
            )

            _ <- WriteMetadata(
              MakeArray(GetField(colInfo, "filePath")),
              RVDSpecWriter(
                s"$path/cols/rows",
                RVDSpecMaker(colSpec, RVDPartitioner.unkeyed(1)),
              ),
            )

            _ <- WriteMetadata(
              MakeArray(
                selectIR(colInfo, "partitionCounts", "distinctlyKeyed", "firstKey", "lastKey")
              ),
              TableSpecWriter(
                s"$path/cols",
                tm.colsTableType.copy(key = FastSeq[String]()),
                "rows",
                "../globals/rows",
                "../references",
                log = false,
              ),
            )

            files <- mapArray(parts)(GetField(_, "filePath"))

            rowsIndexSpec = IndexSpec.defaultAnnotation(ctx, "../../index", pKey)
            _ <- WriteMetadata(
              files,
              RVDSpecWriter(
                s"$path/rows/rows",
                RVDSpecMaker(rowSpec, lowered.partitioner, rowsIndexSpec),
              ),
            )

            entriesIndexSpec =
              IndexSpec.defaultAnnotation(ctx, "../../index", pKey, withOffsetField = true)

            _ <- WriteMetadata(
              files,
              RVDSpecWriter(
                s"$path/entries/rows",
                RVDSpecMaker(
                  entrySpec,
                  RVDPartitioner.unkeyed(lowered.numPartitions),
                  entriesIndexSpec,
                ),
              ),
            )

            _ <- WriteMetadata(
              mapArray(parts) { part =>
                selectIR(part, "partitionCounts", "distinctlyKeyed", "firstKey", "lastKey")
              },
              TableSpecWriter(
                s"$path/rows",
                tm.rowsTableType,
                "rows",
                "../globals/rows",
                "../references",
                log = false,
              ),
            )

            _ <- WriteMetadata(
              mapArray(parts) { part =>
                insertIR(
                  selectIR(part, "partitionCounts", "distinctlyKeyed"),
                  "firstKey" -> makestruct(),
                  "lastKey" -> makestruct(),
                )
              },
              TableSpecWriter(
                s"$path/entries",
                TableType(tm.entriesRVType, FastSeq(), tm.globalType),
                "rows",
                "../globals/rows",
                "../references",
                log = false,
              ),
            )

            _ <- WriteMetadata(
              makestruct(
                "cols" -> GetField(colInfo, "partitionCounts"),
                "rows" -> mapArray(parts)(part => GetField(part, "partitionCounts")),
              ),
              MatrixSpecWriter(path, tm, "rows/rows", "globals/rows", "cols/rows", "entries/rows"),
            )

            _ <- WriteMetadata(makestruct(), RelationalCommit(path))
            _ <- WriteMetadata(makestruct(), RelationalCommit(s"$path/globals"))
            _ <- WriteMetadata(makestruct(), RelationalCommit(s"$path/cols"))
            _ <- WriteMetadata(makestruct(), RelationalCommit(s"$path/rows"))
            _ <- WriteMetadata(makestruct(), RelationalCommit(s"$path/entries"))
          } yield Void()
        }
    }
  }
}

case class MatrixNativeWriter(
  path: String,
  overwrite: Boolean = false,
  codecSpecJSONStr: String = null,
  partitions: String = null,
  partitionsTypeStr: String = null,
) extends MatrixWriter {

  override def lower(
    colsFieldName: String,
    entriesFieldName: String,
    colKey: IndexedSeq[String],
    ctx: ExecuteContext,
    tablestage: TableStage,
    r: RTable,
  ): IR = {

    val components = MatrixNativeWriter.generateComponentFunctions(
      colsFieldName, entriesFieldName, colKey, ctx, tablestage, r,
      path, overwrite, codecSpecJSONStr, partitions, partitionsTypeStr)

    Begin(FastSeq(
      components.setup,
      components.stage.mapCollectWithContextsAndGlobals("matrix_native_writer")(
        components.writePartition
      )(components.finalizeWrite),
    ))
  }
}

class MatrixSpecHelper(
  path: String,
  rowRelPath: String,
  globalRelPath: String,
  colRelPath: String,
  entryRelPath: String,
  typ: MatrixType,
) extends Logging with Serializable {
  def write(fs: FS, nCols: Long, partCounts: Array[Long]): Unit = {
    val spec = MatrixTableSpecParameters(
      FileFormat.version.rep,
      is.hail.PrettyVersion,
      "references",
      typ,
      Map(
        "globals" -> RVDComponentSpec(globalRelPath),
        "cols" -> RVDComponentSpec(colRelPath),
        "rows" -> RVDComponentSpec(rowRelPath),
        "entries" -> RVDComponentSpec(entryRelPath),
        "partition_counts" -> PartitionCountsComponentSpec(ArraySeq.unsafeWrapArray(partCounts)),
      ),
    )

    spec.write(fs, path)

    val nRows = partCounts.sum
    logger.info(s"wrote matrix table with $nRows ${plural(nRows, "row")} " +
      s"and $nCols ${plural(nCols, "column")} " +
      s"in ${partCounts.length} ${plural(partCounts.length, "partition")} " +
      s"to $path")
  }
}

case class MatrixSpecWriter(
  path: String,
  typ: MatrixType,
  rowRelPath: String,
  globalRelPath: String,
  colRelPath: String,
  entryRelPath: String,
) extends MetadataWriter {
  override def annotationType: Type = TStruct("cols" -> TInt64, "rows" -> TArray(TInt64))

  override def writeMetadata(
    writeAnnotations: => IEmitCode,
    cb: EmitCodeBuilder,
    region: Value[Region],
  ): Unit = {
    cb += cb.emb.getFS.invoke[String, Unit]("mkDir", path)
    val c = writeAnnotations.getOrFatal(cb, "write annotations can't be missing!").asBaseStruct
    val partCounts = cb.newLocal[Array[Long]]("partCounts")
    val a = c.loadField(cb, "rows").getOrAssert(cb).asIndexable

    val n = cb.newLocal[Int]("n", a.loadLength)
    val i = cb.newLocal[Int]("i", 0)
    cb.assign(partCounts, Code.newArray[Long](n))
    cb.while_(
      i < n, {
        val count = a.loadElement(cb, i).getOrFatal(cb, "part count can't be missing!")
        cb += partCounts.update(i, count.asInt64.value)
        cb.assign(i, i + 1)
      },
    )
    cb += cb.emb.getObject(new MatrixSpecHelper(path, rowRelPath, globalRelPath, colRelPath,
      entryRelPath, typ))
      .invoke[FS, Long, Array[Long], Unit](
        "write",
        cb.emb.getFS,
        c.loadField(cb, "cols").getOrAssert(cb).asInt64.value,
        partCounts,
      )
  }
}

case class MatrixVCFWriter(
  path: String,
  append: Option[String] = None,
  exportType: String = ExportType.CONCATENATED,
  metadata: Option[VCFMetadata] = None,
  tabix: Boolean = false,
) extends MatrixWriter with Logging {
  override def lower(
    colsFieldName: String,
    entriesFieldName: String,
    colKey: IndexedSeq[String],
    ctx: ExecuteContext,
    ts: TableStage,
    r: RTable,
  ): IR = {
    require(exportType != ExportType.PARALLEL_COMPOSABLE)

    val tm = MatrixType.fromTableType(ts.tableType, colsFieldName, entriesFieldName, colKey)
    tm.requireRowKeyVariant()
    tm.requireColKeyString()

    if (tm.rowType.hasField("info")) {
      tm.rowType.field("info").typ match {
        case tinfo: TStruct =>
          ExportVCF.checkInfoSignature(tinfo)
        case t =>
          logger.warn(
            s"export_vcf found row field 'info' of type $t, but expected type 'tstruct'. Emitting no INFO fields."
          )
      }
    } else {
      logger.warn(s"export_vcf found no row field 'info'. Emitting no INFO fields.")
    }

    ExportVCF.checkFormatSignature(tm.entryType)

    val ext = ctx.fs.getCodecExtension(path)

    val folder = if (exportType == ExportType.CONCATENATED)
      ctx.createTmpPath("write-vcf-concatenated")
    else
      path

    val appendStr = getAppendHeaderValue(ctx.fs)

    val writeHeader = exportType == ExportType.PARALLEL_HEADER_IN_SHARD
    val partAppend = appendStr.filter(_ => writeHeader)
    val partMetadata = metadata.filter(_ => writeHeader)
    val lineWriter = VCFPartitionWriter(
      tm,
      entriesFieldName,
      writeHeader = exportType == ExportType.PARALLEL_HEADER_IN_SHARD,
      partAppend,
      partMetadata,
      tabix && exportType != ExportType.CONCATENATED,
    )

    ts.mapContexts { oldCtx =>
      val d = digitsNeeded(ts.numPartitions)
      val partFiles = Literal(
        TArray(TString),
        ArraySeq.tabulate(ts.numPartitions)(i => s"$folder/${partFile(d, i)}-"),
      )

      zip2(oldCtx, ToStream(partFiles), ArrayZipBehavior.AssertSameLength) { (ctxElt, pf) =>
        makestruct("__old_ctx" -> ctxElt, "__part_file" -> pf)
      }
    }(GetField(_, "__old_ctx"))
      .mapCollectWithContextsAndGlobals("matrix_vcf_writer") { (rows, ctxRef) =>
        val partFile = GetField(ctxRef, "__part_file") + UUID4() + Str(ext)
        val ctx = makestruct("cols" -> GetField(ts.globals, colsFieldName), "partFile" -> partFile)
        WritePartition(rows, ctx, lineWriter)
      } { (parts, globals) =>
        val ctx = makestruct("cols" -> GetField(globals, colsFieldName), "partFiles" -> parts)
        val commit = VCFExportFinalizer(tm, path, appendStr, metadata, exportType, tabix)
        WriteMetadata(ctx, commit)
      }
  }

  private def getAppendHeaderValue(fs: FS): Option[String] = append.map { f =>
    using(fs.open(f)) { s =>
      val sb = new StringBuilder
      scala.io.Source.fromInputStream(s)
        .getLines()
        .filterNot(_.isEmpty)
        .foreach { line =>
          sb.append(line)
          sb += '\n'
        }
      sb.result()
    }
  }
}

case class VCFPartitionWriter(
  typ: MatrixType,
  entriesFieldName: String,
  writeHeader: Boolean,
  append: Option[String],
  metadata: Option[VCFMetadata],
  tabix: Boolean,
) extends PartitionWriter {
  val ctxType: Type = TStruct("cols" -> TArray(typ.colType), "partFile" -> TString)

  val formatFieldOrder: Array[Int] = typ.entryType.fieldIdx.get("GT") match {
    case Some(i) => (i +: typ.entryType.fields.filter(fd => fd.name != "GT").map(_.index)).toArray
    case None => typ.entryType.fields.indices.toArray
  }

  val formatFieldStr = formatFieldOrder.map(i => typ.entryType.fields(i).name).mkString(":")

  val locusIdx = typ.rowType.fieldIdx("locus")
  val allelesIdx = typ.rowType.fieldIdx("alleles")
  val (idExists, idIdx) = ExportVCF.lookupVAField(typ.rowType, "rsid", "ID", Some(TString))
  val (qualExists, qualIdx) = ExportVCF.lookupVAField(typ.rowType, "qual", "QUAL", Some(TFloat64))

  val (filtersExists, filtersIdx) =
    ExportVCF.lookupVAField(typ.rowType, "filters", "FILTERS", Some(TSet(TString)))

  val (infoExists, infoIdx) = ExportVCF.lookupVAField(typ.rowType, "info", "INFO", None)

  override def returnType: Type = TString

  override def unionTypeRequiredness(
    r: TypeWithRequiredness,
    ctxType: TypeWithRequiredness,
    streamType: RIterable,
  ): Unit = {
    r.union(ctxType.required)
    r.union(streamType.required)
  }

  final override def consumeStream(
    ctx: ExecuteContext,
    cb: EmitCodeBuilder,
    stream: StreamProducer,
    context: EmitCode,
    region: Value[Region],
  ): IEmitCode = {
    val mb = cb.emb
    context.toI(cb).map(cb) { case ctx: SBaseStructValue =>
      val formatFieldUTF8 = cb.memoize(const(formatFieldStr).invoke[Array[Byte]]("getBytes"))
      val filename =
        ctx.loadField(cb, "partFile").getOrFatal(
          cb,
          "partFile can't be missing",
        ).asString.loadString(cb)

      val os = cb.memoize(cb.emb.create(filename))
      if (writeHeader) {
        val sampleIds = ctx.loadField(cb, "cols").getOrAssert(cb).asIndexable
        val stringSampleIds = cb.memoize(Code.newArray[String](sampleIds.loadLength))
        sampleIds.forEachDefined(cb) { case (cb, i, colv: SBaseStructValue) =>
          val s = colv.subset(typ.colKey: _*).loadField(cb, 0).getOrAssert(cb).asString
          cb += (stringSampleIds(i) = s.loadString(cb))
        }

        val headerStr = Code.invokeScalaObject6[
          TStruct,
          TStruct,
          ReferenceGenome,
          Option[String],
          Option[VCFMetadata],
          Array[String],
          String,
        ](
          ExportVCF.getClass,
          "makeHeader",
          mb.getType[TStruct](typ.rowType),
          mb.getType[TStruct](typ.entryType),
          mb.getReferenceGenome(typ.referenceGenome),
          mb.getObject(append),
          mb.getObject(metadata),
          stringSampleIds,
        )
        cb += os.invoke[Array[Byte], Unit]("write", headerStr.invoke[Array[Byte]]("getBytes"))
        cb += os.invoke[Int, Unit]("write", '\n')
      }

      val missingUnphasedDiploidGTUTF8Value = cb.memoize(
        Code.getStatic[MatrixWriterConstants, Array[Byte]]("missingUnphasedDiploidGTUTF8")
      )
      val missingFormatUTF8Value =
        if (typ.entryType.size > 0 && typ.entryType.types(formatFieldOrder(0)) == TCall)
          missingUnphasedDiploidGTUTF8Value
        else
          cb.memoize(Code.getStatic[MatrixWriterConstants, Array[Byte]]("dotUTF8"))
      val passUTF8Value = cb.memoize(Code.getStatic[MatrixWriterConstants, Array[Byte]]("passUTF8"))
      stream.memoryManagedConsume(region, cb) { cb =>
        consumeElement(
          cb,
          stream.element,
          os,
          stream.elementRegion,
          formatFieldUTF8,
          missingUnphasedDiploidGTUTF8Value,
          missingFormatUTF8Value,
          passUTF8Value,
        )
      }

      cb += os.invoke[Unit]("flush")
      cb += os.invoke[Unit]("close")

      if (tabix) {
        cb += Code.invokeScalaObject2[FS, String, Unit](
          TabixVCF.getClass,
          "apply",
          cb.emb.getFS,
          filename,
        )
      }

      SJavaString.construct(cb, filename)
    }
  }

  def consumeElement(
    cb: EmitCodeBuilder,
    element: EmitCode,
    os: Value[OutputStream],
    region: Value[Region],
    formatFieldUTF8: Value[Array[Byte]],
    missingUnphasedDiploidGTUTF8Value: Value[Array[Byte]],
    missingFormatUTF8Value: Value[Array[Byte]],
    passUTF8Value: Value[Array[Byte]],
  ): Unit = {
    def _writeC(cb: EmitCodeBuilder, code: Code[Int]) = cb += os.invoke[Int, Unit]("write", code)
    def _writeB(cb: EmitCodeBuilder, code: Code[Array[Byte]]) =
      cb += os.invoke[Array[Byte], Unit]("write", code)
    def _writeS(cb: EmitCodeBuilder, code: Code[String]) =
      _writeB(cb, code.invoke[Array[Byte]]("getBytes"))
    def writeValue(cb: EmitCodeBuilder, value: SValue) = value match {
      case v: SInt32Value => _writeS(cb, v.value.toS)
      case v: SInt64Value =>
        cb.if_(
          v.value > Int.MaxValue || v.value < Int.MinValue,
          cb._fatal(
            "Cannot convert Long to Int if value is greater than Int.MaxValue (2^31 - 1) ",
            "or less than Int.MinValue (-2^31). Found ",
            v.value.toS,
          ),
        )
        _writeS(cb, v.value.toS)
      case v: SFloat32Value =>
        cb.if_(
          Code.invokeStatic1[java.lang.Float, Float, Boolean]("isNaN", v.value),
          _writeC(cb, '.'),
          _writeS(
            cb,
            Code.invokeScalaObject2[String, Float, String](
              ExportVCF.getClass,
              "fmtFloat",
              "%.6g",
              v.value,
            ),
          ),
        )
      case v: SFloat64Value =>
        cb.if_(
          Code.invokeStatic1[java.lang.Double, Double, Boolean]("isNaN", v.value),
          _writeC(cb, '.'),
          _writeS(
            cb,
            Code.invokeScalaObject2[String, Double, String](
              ExportVCF.getClass,
              "fmtDouble",
              "%.6g",
              v.value,
            ),
          ),
        )
      case v: SStringValue =>
        _writeB(cb, v.toBytes(cb).loadBytes(cb))
      case v: SCallValue =>
        val ploidy = v.ploidy(cb)
        cb.if_(ploidy.ceq(0), cb._fatal("VCF does not support 0-ploid calls."))
        cb.if_(
          ploidy.ceq(1) && v.isPhased(cb),
          /* FIXME: VCFv4.4 released Jan. 2023, supports phased haploid calls, when support is
           * better and we update the version of vcf that we output to 4.5 to account for SVCR
           * additions, we'll want to change this */
          cb._fatal("VCFv4.2 does not support phased haploid calls."),
        )
        val c = v.canonicalCall(cb)
        _writeB(cb, Code.invokeScalaObject1[Int, Array[Byte]](Call.getClass, "toUTF8", c))
    }

    def writeIterable(cb: EmitCodeBuilder, it: SIndexableValue, delim: Int) =
      it.forEachDefinedOrMissing(cb)(
        { (cb, i) =>
          cb.if_(i.cne(0), _writeC(cb, delim))
          _writeC(cb, '.')
        },
        { (cb, i, value) =>
          cb.if_(i.cne(0), _writeC(cb, delim))
          writeValue(cb, value)
        },
      )

    def writeGenotype(cb: EmitCodeBuilder, gt: SBaseStructValue) = {
      val end = cb.newLocal[Int]("lastDefined", -1)
      val Lend = CodeLabel()
      formatFieldOrder.zipWithIndex.reverse.foreach { case (idx, pos) =>
        cb.if_(
          !gt.isFieldMissing(cb, idx), {
            cb.assign(end, pos)
            cb.goto(Lend)
          },
        )
      }

      cb.define(Lend)

      val Lout = CodeLabel()

      cb.if_(
        end < 0, {
          _writeB(cb, missingFormatUTF8Value)
          cb.goto(Lout)
        },
      )

      formatFieldOrder.zipWithIndex.foreach { case (idx, pos) =>
        if (pos != 0)
          _writeC(cb, ':')

        gt.loadField(cb, idx).consume(
          cb,
          if (gt.st.fieldTypes(idx).virtualType == TCall)
            _writeB(cb, missingUnphasedDiploidGTUTF8Value)
          else
            _writeC(cb, '.'),
          {
            case value: SIndexableValue =>
              writeIterable(cb, value, ',')
            case value =>
              writeValue(cb, value)
          },
        )

        cb.if_(end.ceq(pos), cb.goto(Lout))
      }

      cb.define(Lout)
    }

    def writeC(code: Code[Int]) = _writeC(cb, code)
    def writeB(code: Code[Array[Byte]]) = _writeB(cb, code)
    def writeS(code: Code[String]) = _writeS(cb, code)

    val elt = element.toI(cb).getOrAssert(cb).asBaseStruct
    val locus = elt.loadField(cb, locusIdx).getOrAssert(cb).asLocus
    // CHROM
    writeB(locus.contig(cb).toBytes(cb).loadBytes(cb))
    // POS
    writeC('\t')
    writeS(locus.position(cb).toS)

    // ID
    writeC('\t')
    if (idExists)
      elt.loadField(cb, idIdx).consume(
        cb,
        writeC('.'),
        { case id: SStringValue =>
          writeB(id.toBytes(cb).loadBytes(cb))
        },
      )
    else
      writeC('.')

    // REF
    writeC('\t')
    val alleles = elt.loadField(cb, allelesIdx).getOrAssert(cb).asIndexable
    writeB(alleles.loadElement(cb, 0).getOrAssert(cb).asString.toBytes(cb).loadBytes(cb))

    // ALT
    writeC('\t')
    cb.if_(
      alleles.loadLength > 1, {
        val i = cb.newLocal[Int]("i")
        cb.for_(
          cb.assign(i, 1),
          i < alleles.loadLength,
          cb.assign(i, i + 1), {
            cb.if_(i.cne(1), writeC(','))
            writeB(alleles.loadElement(cb, i).getOrAssert(cb).asString.toBytes(cb).loadBytes(cb))
          },
        )
      },
      writeC('.'),
    )

    // QUAL
    writeC('\t')
    if (qualExists)
      elt.loadField(cb, qualIdx).consume(
        cb,
        writeC('.'),
        qual =>
          writeS(Code.invokeScalaObject2[String, Double, String](
            ExportVCF.getClass,
            "fmtDouble",
            "%.2f",
            qual.asDouble.value,
          )),
      )
    else
      writeC('.')

    // FILTER
    writeC('\t')
    if (filtersExists)
      elt.loadField(cb, filtersIdx).consume(
        cb,
        writeC('.'),
        { case filters: SIndexableValue =>
          cb.if_(
            filters.loadLength.ceq(0),
            writeB(passUTF8Value),
            writeIterable(cb, filters, ';'),
          )
        },
      )
    else
      writeC('.')

    // INFO
    writeC('\t')
    if (infoExists) {
      val wroteInfo = cb.newLocal[Boolean]("wroteInfo", false)

      elt.loadField(cb, infoIdx).consume(
        cb,
        { /* do nothing */ },
        { case info: SBaseStructValue =>
          var idx = 0
          while (idx < info.st.size) {
            val field = info.st.virtualType.fields(idx)
            info.loadField(cb, idx).consume(
              cb,
              { /* do nothing */ },
              {
                case infoArray: SIndexableValue
                    if infoArray.st.elementType.virtualType != TBoolean =>
                  cb.if_(
                    infoArray.loadLength > 0, {
                      cb.if_(wroteInfo, writeC(';'))
                      writeS(field.name)
                      writeC('=')
                      writeIterable(cb, infoArray, ',')
                      cb.assign(wroteInfo, true)
                    },
                  )
                case infoFlag: SBooleanValue =>
                  cb.if_(
                    infoFlag.value, {
                      cb.if_(wroteInfo, writeC(';'))
                      writeS(field.name)
                      cb.assign(wroteInfo, true)
                    },
                  )
                case info =>
                  cb.if_(wroteInfo, writeC(';'))
                  writeS(field.name)
                  writeC('=')
                  writeValue(cb, info)
                  cb.assign(wroteInfo, true)
              },
            )
            idx += 1
          }
        },
      )

      cb.if_(!wroteInfo, writeC('.'))
    } else {
      writeC('.')
    }

    // FORMAT
    val genotypes = elt.loadField(cb, entriesFieldName).getOrAssert(cb).asIndexable
    cb.if_(
      genotypes.loadLength > 0, {
        writeC('\t')
        writeB(formatFieldUTF8)
        genotypes.forEachDefinedOrMissing(cb)(
          { (cb, _) =>
            _writeC(cb, '\t')
            _writeB(cb, missingFormatUTF8Value)
          },
          { case (cb, _, gt: SBaseStructValue) =>
            _writeC(cb, '\t')
            writeGenotype(cb, gt)
          },
        )
      },
    )

    writeC('\n')
  }
}

case class VCFExportFinalizer(
  typ: MatrixType,
  outputPath: String,
  append: Option[String],
  metadata: Option[VCFMetadata],
  exportType: String,
  tabix: Boolean,
) extends MetadataWriter {
  override def annotationType: Type =
    TStruct("cols" -> TArray(typ.colType), "partFiles" -> TArray(TString))

  private def header(cb: EmitCodeBuilder, annotations: SBaseStructValue): Code[String] = {
    val mb = cb.emb
    val sampleIds = annotations.loadField(cb, "cols").getOrAssert(cb).asIndexable
    val stringSampleIds = cb.memoize(Code.newArray[String](sampleIds.loadLength))
    sampleIds.forEachDefined(cb) { case (cb, i, colv: SBaseStructValue) =>
      val s = colv.subset(typ.colKey: _*).loadField(cb, 0).getOrAssert(cb).asString
      cb += (stringSampleIds(i) = s.loadString(cb))
    }
    Code.invokeScalaObject6[
      TStruct,
      TStruct,
      ReferenceGenome,
      Option[String],
      Option[VCFMetadata],
      Array[String],
      String,
    ](
      ExportVCF.getClass,
      "makeHeader",
      mb.getType[TStruct](typ.rowType),
      mb.getType[TStruct](typ.entryType),
      mb.getReferenceGenome(typ.referenceGenome),
      mb.getObject(append),
      mb.getObject(metadata),
      stringSampleIds,
    )
  }

  override def writeMetadata(
    writeAnnotations: => IEmitCode,
    cb: EmitCodeBuilder,
    region: Value[Region],
  ): Unit = {
    val ctx: ExecuteContext = cb.emb.ctx
    val ext = ctx.fs.getCodecExtension(outputPath)

    val annotations = writeAnnotations.getOrAssert(cb).asBaseStruct

    val partPaths = annotations.loadField(cb, "partFiles").getOrAssert(cb).asIndexable
    val partFiles = partPaths.castTo(cb, region, SJavaArrayString(true), false).asInstanceOf[
      SJavaArrayStringValue
    ].array
    cb.if_(
      partPaths.hasMissingValues(cb),
      cb._fatal("matrixwriter part paths contains missing values"),
    )

    val allFiles = if (tabix && exportType != ExportType.CONCATENATED) {
      val len = partPaths.loadLength
      val files = cb.memoize(Code.newArray[String](len * 2))
      val i = cb.newLocal[Int]("i", 0)
      cb.while_(
        i < len, {
          val path = cb.memoize(partFiles(i))
          cb += files.update(i, path)
          /* FIXME(chrisvittal): this will put the string ".tbi" in generated code, we should just
           * access the htsjdk value */
          cb += files.update(
            cb.memoize(i + len),
            Code.invokeStatic2[htsjdk.tribble.util.ParsingUtils, String, String, String](
              "appendToPath",
              path,
              htsjdk.samtools.util.FileExtensions.TABIX_INDEX,
            ),
          )
          cb.assign(i, i + 1)
        },
      )
      files
    } else {
      partFiles
    }
    exportType match {
      case ExportType.CONCATENATED =>
        val headerStr = header(cb, annotations)

        val headerFilePath = ctx.createTmpPath("header", ext)
        val os = cb.memoize(cb.emb.create(const(headerFilePath)))
        cb += os.invoke[Array[Byte], Unit]("write", headerStr.invoke[Array[Byte]]("getBytes"))
        cb += os.invoke[Int, Unit]("write", '\n')
        cb += os.invoke[Unit]("close")

        val jFiles = cb.memoize(Code.newArray[String](partFiles.length() + 1))
        cb += (jFiles(0) = const(headerFilePath))
        cb += Code.invokeStatic5[System, Any, Int, Any, Int, Int, Unit](
          "arraycopy",
          partFiles /*src*/,
          0 /*srcPos*/,
          jFiles /*dest*/,
          1 /*destPos*/,
          partFiles.length(), /*len*/
        )

        cb += cb.emb.getFS.invoke[Array[String], String, Unit](
          "concatenateFiles",
          jFiles,
          const(outputPath),
        )

        val i = cb.newLocal[Int]("i")
        cb.for_(
          cb.assign(i, 0),
          i < jFiles.length(),
          cb.assign(i, i + 1),
          cb += cb.emb.getFS.invoke[String, Boolean, Unit]("delete", jFiles(i), const(false)),
        )

        if (tabix) {
          cb += Code.invokeScalaObject2[FS, String, Unit](
            TabixVCF.getClass,
            "apply",
            cb.emb.getFS,
            const(outputPath),
          )
        }

      case ExportType.PARALLEL_HEADER_IN_SHARD =>
        cb += Code.invokeScalaObject3[FS, String, Array[String], Unit](
          TableTextFinalizer.getClass,
          "cleanup",
          cb.emb.getFS,
          outputPath,
          allFiles,
        )
        cb += Code.invokeScalaObject4[FS, String, Array[String], String, Unit](
          TableTextFinalizer.getClass,
          "writeManifest",
          cb.emb.getFS,
          outputPath,
          partFiles,
          Code._null[String],
        )
        cb += cb.emb.getFS.invoke[String, Unit]("touch", const(outputPath).concat("/_SUCCESS"))

      case ExportType.PARALLEL_SEPARATE_HEADER =>
        cb += Code.invokeScalaObject3[FS, String, Array[String], Unit](
          TableTextFinalizer.getClass,
          "cleanup",
          cb.emb.getFS,
          outputPath,
          allFiles,
        )
        val headerFilePath = s"$outputPath/header$ext"
        val headerStr = header(cb, annotations)

        val os = cb.memoize(cb.emb.create(const(headerFilePath)))
        cb += os.invoke[Array[Byte], Unit]("write", headerStr.invoke[Array[Byte]]("getBytes"))
        cb += os.invoke[Int, Unit]("write", '\n')
        cb += os.invoke[Unit]("close")
        cb += Code.invokeScalaObject4[FS, String, Array[String], String, Unit](
          TableTextFinalizer.getClass,
          "writeManifest",
          cb.emb.getFS,
          outputPath,
          partFiles,
          headerFilePath,
        )

        cb += cb.emb.getFS.invoke[String, Unit]("touch", const(outputPath).concat("/_SUCCESS"))
    }
  }
}

case class MatrixGENWriter(
  path: String,
  precision: Int = 4,
) extends MatrixWriter {

  override def lower(
    colsFieldName: String,
    entriesFieldName: String,
    colKey: IndexedSeq[String],
    ctx: ExecuteContext,
    ts: TableStage,
    r: RTable,
  ): IR = {
    val tm = MatrixType.fromTableType(ts.tableType, colsFieldName, entriesFieldName, colKey)
    val folder = ctx.createTmpPath("export-gen")

    ts.mapContexts { oldCtx =>
      val d = digitsNeeded(ts.numPartitions)
      val partFiles = Literal(
        TArray(TString),
        ArraySeq.tabulate(ts.numPartitions)(i => s"$folder/${partFile(d, i)}-"),
      )

      zip2(oldCtx, ToStream(partFiles), ArrayZipBehavior.AssertSameLength) { (ctx, pf) =>
        makestruct("__old_ctx" -> ctx, "__part_file" -> pf)
      }
    }(GetField(_, "__old_ctx"))
      .mapCollectWithContextsAndGlobals("matrix_gen_writer") { (rows, ctxRef) =>
        val ctx = GetField(ctxRef, "__part_file") + UUID4()
        WritePartition(rows, ctx, GenVariantWriter(tm, entriesFieldName, precision))
      } { (parts, globals) =>
        val cols = ToStream(GetField(globals, colsFieldName))
        val sampleFileName = Str(s"$path.sample")
        val writeSamples = WritePartition(cols, sampleFileName, new GenSampleWriter)
        val commitSamples = SimpleMetadataWriter(TString)

        val commit = TableTextFinalizer(s"$path.gen", ts.rowType, " ", header = false)
        Begin(FastSeq(WriteMetadata(writeSamples, commitSamples), WriteMetadata(parts, commit)))
      }
  }
}

final case class GenVariantWriter(typ: MatrixType, entriesFieldName: String, precision: Int)
    extends SimplePartitionWriter {
  override def consumeElement(
    cb: EmitCodeBuilder,
    element: EmitCode,
    os: Value[OutputStream],
    region: Value[Region],
  ): Unit = {
    def _writeC(cb: EmitCodeBuilder, code: Code[Int]) = cb += os.invoke[Int, Unit]("write", code)
    def _writeB(cb: EmitCodeBuilder, code: Code[Array[Byte]]) =
      cb += os.invoke[Array[Byte], Unit]("write", code)
    def _writeS(cb: EmitCodeBuilder, code: Code[String]) =
      _writeB(cb, code.invoke[Array[Byte]]("getBytes"))
    def writeC(code: Code[Int]) = _writeC(cb, code)
    def writeS(code: Code[String]) = _writeS(cb, code)

    require(typ.entryType.hasField("GP") && typ.entryType.fieldType("GP") == TArray(TFloat64))

    element.toI(cb).consume(
      cb,
      cb._fatal("stream element cannot be missing!"),
      { case sv: SBaseStructValue =>
        val locus = sv.loadField(cb, "locus").getOrAssert(cb).asLocus
        val contig = locus.contig(cb).loadString(cb)
        val alleles = sv.loadField(cb, "alleles").getOrAssert(cb).asIndexable
        val rsid = sv.loadField(cb, "rsid").getOrAssert(cb).asString.loadString(cb)
        val varid = sv.loadField(cb, "varid").getOrAssert(cb).asString.loadString(cb)
        val a0 = alleles.loadElement(cb, 0).getOrAssert(cb).asString.loadString(cb)
        val a1 = alleles.loadElement(cb, 1).getOrAssert(cb).asString.loadString(cb)

        cb += Code.invokeScalaObject6[String, Int, String, String, String, String, Unit](
          ExportGen.getClass,
          "checkVariant",
          contig,
          locus.position(cb),
          a0,
          a1,
          varid,
          rsid,
        )

        writeS(contig)
        writeC(' ')
        writeS(varid)
        writeC(' ')
        writeS(rsid)
        writeC(' ')
        writeS(locus.position(cb).toS)
        writeC(' ')
        writeS(a0)
        writeC(' ')
        writeS(a1)

        sv.loadField(cb, entriesFieldName).getOrAssert(cb).asIndexable.forEachDefinedOrMissing(cb)(
          (cb, i) => _writeS(cb, " 0 0 0"),
          { (cb, i, va) =>
            va.asBaseStruct.loadField(cb, "GP").consume(
              cb,
              _writeS(cb, " 0 0 0"),
              { case gp: SIndexableValue =>
                cb.if_(
                  gp.loadLength.cne(3),
                  cb._fatal(
                    "Invalid 'gp' at variant '",
                    locus.contig(cb).loadString(cb),
                    ":",
                    locus.position(cb).toS,
                    ":",
                    a0,
                    ":",
                    a1,
                    "' and sample index ",
                    i.toS,
                    ". The array must have length equal to 3.",
                  ),
                )
                gp.forEachDefinedOrMissing(cb)(
                  (cb, _) => cb._fatal("GP cannot be missing"),
                  { (cb, _, gp) =>
                    _writeC(cb, ' ')
                    _writeS(
                      cb,
                      Code.invokeScalaObject2[Double, Int, String](
                        utilsPackageClass,
                        "formatDouble",
                        gp.asDouble.value,
                        precision,
                      ),
                    )
                  },
                )
              },
            )
          },
        )
        writeC('\n')
      },
    )
  }
}

final class GenSampleWriter extends SimplePartitionWriter {
  override def consumeElement(
    cb: EmitCodeBuilder,
    element: EmitCode,
    os: Value[OutputStream],
    region: Value[Region],
  ): Unit = {
    element.toI(cb).consume(
      cb,
      cb._fatal("stream element cannot be missing!"),
      { case sv: SBaseStructValue =>
        val id1 = sv.loadField(cb, 0).getOrAssert(cb).asString.loadString(cb)
        val id2 = sv.loadField(cb, 1).getOrAssert(cb).asString.loadString(cb)
        val missing = sv.loadField(cb, 2).getOrAssert(cb).asDouble.value

        cb += Code.invokeScalaObject3[String, String, Double, Unit](
          ExportGen.getClass,
          "checkSample",
          id1,
          id2,
          missing,
        )

        cb += os.invoke[Array[Byte], Unit]("write", id1.invoke[Array[Byte]]("getBytes"))
        cb += os.invoke[Int, Unit]("write", ' ')
        cb += os.invoke[Array[Byte], Unit]("write", id2.invoke[Array[Byte]]("getBytes"))
        cb += os.invoke[Int, Unit]("write", ' ')
        cb += os.invoke[Array[Byte], Unit]("write", missing.toS.invoke[Array[Byte]]("getBytes"))
        cb += os.invoke[Int, Unit]("write", '\n')
      },
    )
  }

  override def preConsume(cb: EmitCodeBuilder, os: Value[OutputStream]): Unit =
    cb += os.invoke[Array[Byte], Unit](
      "write",
      const("ID_1 ID_2 ID_3\n0 0 0\n").invoke[Array[Byte]]("getBytes"),
    )
}

case class MatrixBGENWriter(
  path: String,
  exportType: String,
  compressionCodec: String,
) extends MatrixWriter {

  override def lower(
    colsFieldName: String,
    entriesFieldName: String,
    colKey: IndexedSeq[String],
    ctx: ExecuteContext,
    ts: TableStage,
    r: RTable,
  ): IR = {

    val tm = MatrixType.fromTableType(
      TableType(ts.rowType, ts.key, ts.globalType),
      colsFieldName,
      entriesFieldName,
      colKey,
    )
    val folder = if (exportType == ExportType.CONCATENATED)
      ctx.createTmpPath("export-bgen-concatenated")
    else
      path + ".bgen"

    assert(compressionCodec == "zlib" || compressionCodec == "zstd")
    val writeHeader = exportType == ExportType.PARALLEL_HEADER_IN_SHARD
    val compressionInt = compressionCodec match {
      case "zlib" => BgenSettings.ZLIB_COMPRESSION
      case "zstd" => BgenSettings.ZSTD_COMPRESSION
    }
    val partWriter = BGENPartitionWriter(tm, entriesFieldName, writeHeader, compressionInt)

    ts.mapContexts { oldCtx =>
      val d = digitsNeeded(ts.numPartitions)

      // hint: don't writeHeader
      val variantCounts =
        if (writeHeader) ToStream(ts.countPerPartition().deepCopy)
        else mapIR(rangeIR(ts.numPartitions))(_ => NA(TInt64))

      val partFiles = ToStream(Literal(
        TArray(TString),
        ArraySeq.tabulate(ts.numPartitions)(i => s"$folder/${partFile(d, i)}-"),
      ))

      zipIR(FastSeq(oldCtx, variantCounts, partFiles), ArrayZipBehavior.AssertSameLength) {
        case Seq(ctx, vc, pf) =>
          makestruct("__old_ctx" -> ctx, "__num_variants" -> vc, "__part_file" -> pf)
      }
    }(GetField(_, "__old_ctx"))
      .mapCollectWithContextsAndGlobals("matrix_vcf_writer") { (rows, ctx) =>
        val writeCtx = makestruct(
          "cols" -> GetField(ts.globals, colsFieldName),
          "numVariants" -> GetField(ctx, "__num_variants"),
          "partFile" -> (GetField(ctx, "__part_file") + UUID4()),
        )
        WritePartition(rows, writeCtx, partWriter)
      } { (results, globals) =>
        val ctx = makestruct("cols" -> GetField(globals, colsFieldName), "results" -> results)
        val commit = BGENExportFinalizer(tm, path, exportType, compressionInt)
        WriteMetadata(ctx, commit)
      }
  }
}

case class BGENPartitionWriter(
  typ: MatrixType,
  entriesFieldName: String,
  writeHeader: Boolean,
  compression: Int,
) extends PartitionWriter {
  require(typ.entryType.hasField("GP") && typ.entryType.fieldType("GP") == TArray(TFloat64))

  override val ctxType: Type =
    TStruct("cols" -> TArray(typ.colType), "numVariants" -> TInt64, "partFile" -> TString)

  override def returnType: TStruct =
    TStruct("partFile" -> TString, "numVariants" -> TInt64, "dropped" -> TInt64)

  override def unionTypeRequiredness(
    r: TypeWithRequiredness,
    ctxType: TypeWithRequiredness,
    streamType: RIterable,
  ): Unit = {
    r.union(ctxType.required)
    r.union(streamType.required)
  }

  final override def consumeStream(
    ctx: ExecuteContext,
    cb: EmitCodeBuilder,
    stream: StreamProducer,
    context: EmitCode,
    region: Value[Region],
  ): IEmitCode = {

    context.toI(cb).map(cb) { case ctx: SBaseStructValue =>
      val filename =
        ctx.loadField(cb, "partFile").getOrFatal(
          cb,
          "partFile can't be missing",
        ).asString.loadString(cb)

      val os = cb.memoize(cb.emb.create(filename))
      val colValues = ctx.loadField(cb, "cols").getOrAssert(cb).asIndexable
      val nSamples = colValues.loadLength

      if (writeHeader) {
        val sampleIds = cb.memoize(Code.newArray[String](colValues.loadLength))
        colValues.forEachDefined(cb) { case (cb, i, colv: SBaseStructValue) =>
          val s = colv.subset(typ.colKey: _*).loadField(cb, 0).getOrAssert(cb).asString
          cb += (sampleIds(i) = s.loadString(cb))
        }
        val numVariants = ctx.loadField(cb, "numVariants").getOrAssert(cb).asInt64.value
        val header = Code.invokeScalaObject3[Array[String], Long, Int, Array[Byte]](
          BgenWriter.getClass,
          "headerBlock",
          sampleIds,
          numVariants,
          compression,
        )
        cb += os.invoke[Array[Byte], Unit]("write", header)
      }

      val dropped = cb.newLocal[Long]("dropped", 0L)
      val buf = cb.memoize(Code.newInstance[ByteArrayBuilder, Int](16))
      val uncompBuf = cb.memoize(Code.newInstance[ByteArrayBuilder, Int](16))

      val slowCount = if (writeHeader || stream.length.isDefined) None
      else Some(cb.newLocal[Long]("num_variants", 0))
      val fastCount = if (writeHeader)
        Some(ctx.loadField(cb, "numVariants").getOrAssert(cb).asInt64.value)
      else stream.length.map(len => cb.memoize(len(cb).toL))
      stream.memoryManagedConsume(region, cb) { cb =>
        slowCount.foreach(nv => cb.assign(nv, nv + 1L))
        consumeElement(
          cb,
          stream.element,
          buf,
          uncompBuf,
          os,
          stream.elementRegion,
          dropped,
          nSamples,
        )
      }

      cb += os.invoke[Unit]("flush")
      cb += os.invoke[Unit]("close")

      val numVariants = fastCount.getOrElse(slowCount.get)
      SStackStruct.constructFromArgs(
        cb,
        region,
        returnType,
        EmitCode.present(cb.emb, SJavaString.construct(cb, filename)),
        EmitCode.present(cb.emb, new SInt64Value(numVariants)),
        EmitCode.present(cb.emb, new SInt64Value(dropped)),
      )
    }
  }

  private def consumeElement(
    cb: EmitCodeBuilder,
    element: EmitCode,
    buf: Value[ByteArrayBuilder],
    uncompBuf: Value[ByteArrayBuilder],
    os: Value[OutputStream],
    region: Value[Region],
    dropped: Settable[Long],
    nSamples: Value[Int],
  ): Unit = {

    def stringToBytesWithShortLength(
      cb: EmitCodeBuilder,
      bb: Value[ByteArrayBuilder],
      str: Value[String],
    ) =
      cb += Code.toUnit(Code.invokeScalaObject2[ByteArrayBuilder, String, Int](
        BgenWriter.getClass,
        "stringToBytesWithShortLength",
        bb,
        str,
      ))
    def stringToBytesWithIntLength(
      cb: EmitCodeBuilder,
      bb: Value[ByteArrayBuilder],
      str: Value[String],
    ) =
      cb += Code.toUnit(Code.invokeScalaObject2[ByteArrayBuilder, String, Int](
        BgenWriter.getClass,
        "stringToBytesWithIntLength",
        bb,
        str,
      ))
    def intToBytesLE(cb: EmitCodeBuilder, bb: Value[ByteArrayBuilder], i: Value[Int]) =
      cb += Code.invokeScalaObject2[ByteArrayBuilder, Int, Unit](
        BgenWriter.getClass,
        "intToBytesLE",
        bb,
        i,
      )
    def shortToBytesLE(cb: EmitCodeBuilder, bb: Value[ByteArrayBuilder], i: Value[Int]) =
      cb += Code.invokeScalaObject2[ByteArrayBuilder, Int, Unit](
        BgenWriter.getClass,
        "shortToBytesLE",
        bb,
        i,
      )
    def updateIntToBytesLE(
      cb: EmitCodeBuilder,
      bb: Value[ByteArrayBuilder],
      i: Value[Int],
      pos: Value[Int],
    ) =
      cb += Code.invokeScalaObject3[ByteArrayBuilder, Int, Int, Unit](
        BgenWriter.getClass,
        "updateIntToBytesLE",
        bb,
        i,
        pos,
      )

    def add(cb: EmitCodeBuilder, bb: Value[ByteArrayBuilder], i: Value[Int]) =
      cb += bb.invoke[Byte, Unit]("add", i.toB)

    val elt = element.toI(cb).getOrAssert(cb).asBaseStruct
    val locus = elt.loadField(cb, "locus").getOrAssert(cb).asLocus
    val chr = locus.contig(cb).loadString(cb)
    val pos = locus.position(cb)
    val varid = elt.loadField(cb, "varid").getOrAssert(cb).asString.loadString(cb)
    val rsid = elt.loadField(cb, "rsid").getOrAssert(cb).asString.loadString(cb)
    val alleles = elt.loadField(cb, "alleles").getOrAssert(cb).asIndexable

    cb.if_(
      alleles.loadLength >= 0xffff,
      cb._fatal("Maximum number of alleles per variant is 65536. Found ", alleles.loadLength.toS),
    )

    cb += buf.invoke[Unit]("clear")
    cb += uncompBuf.invoke[Unit]("clear")
    stringToBytesWithShortLength(cb, buf, varid)
    stringToBytesWithShortLength(cb, buf, rsid)
    stringToBytesWithShortLength(cb, buf, chr)
    intToBytesLE(cb, buf, pos)
    shortToBytesLE(cb, buf, alleles.loadLength)
    alleles.forEachDefined(cb) { (cb, i, allele) =>
      stringToBytesWithIntLength(cb, buf, allele.asString.loadString(cb))
    }

    val gtDataBlockStart = cb.memoize(buf.invoke[Int]("size"))
    intToBytesLE(cb, buf, 0) // placeholder for length of compressed data
    intToBytesLE(cb, buf, 0) // placeholder for length of uncompressed data

    // begin emitGPData
    val nGenotypes = cb.memoize(((alleles.loadLength + 1) * alleles.loadLength) / 2)
    intToBytesLE(cb, uncompBuf, nSamples)
    shortToBytesLE(cb, uncompBuf, alleles.loadLength)
    add(cb, uncompBuf, BgenWriter.ploidy)
    add(cb, uncompBuf, BgenWriter.ploidy)

    val gpResized = cb.memoize(Code.newArray[Double](nGenotypes))
    val index = cb.memoize(Code.newArray[Int](nGenotypes))
    val indexInverse = cb.memoize(Code.newArray[Int](nGenotypes))
    val fractional = cb.memoize(Code.newArray[Double](nGenotypes))

    val samplePloidyStart = cb.memoize(uncompBuf.invoke[Int]("size"))
    val i = cb.newLocal[Int]("i")
    cb.for_(
      cb.assign(i, 0),
      i < nSamples,
      cb.assign(i, i + 1),
      add(cb, uncompBuf, 0x82), // placeholder for sample ploidy - default is missing
    )

    add(cb, uncompBuf, BgenWriter.phased)
    add(cb, uncompBuf, 8)

    def emitNullGP(cb: EmitCodeBuilder): Unit =
      cb.for_(cb.assign(i, 0), i < nGenotypes - 1, cb.assign(i, i + 1), add(cb, uncompBuf, 0))

    val entries = elt.loadField(cb, entriesFieldName).getOrAssert(cb).asIndexable
    entries.forEachDefinedOrMissing(cb)(
      (cb, j) => emitNullGP(cb),
      { case (cb, j, entry: SBaseStructValue) =>
        entry.loadField(cb, "GP").consume(
          cb,
          emitNullGP(cb),
          { gp =>
            val gpSum = cb.newLocal[Double]("gpSum", 0d)
            gp.asIndexable.forEachDefined(cb) { (cb, idx, x) =>
              val gpv = x.asDouble.value
              cb.if_(
                gpv < 0d,
                cb._fatal(
                  "found GP value less than 0: ",
                  gpv.toS,
                  ", at sample ",
                  j.toS,
                  " of variant",
                  chr,
                  ":",
                  pos.toS,
                ),
              )
              cb.assign(gpSum, gpSum + gpv)
              cb += (gpResized(idx) = gpv * BgenWriter.totalProb.toDouble)
            }
            cb.if_(
              gpSum >= 0.999 && gpSum <= 1.001, {
                cb += uncompBuf.invoke[Int, Byte, Unit](
                  "update",
                  samplePloidyStart + j,
                  BgenWriter.ploidy,
                )
                cb += Code.invokeScalaObject6[
                  Array[Double],
                  Array[Double],
                  Array[Int],
                  Array[Int],
                  ByteArrayBuilder,
                  Long,
                  Unit,
                ](
                  BgenWriter.getClass,
                  "roundWithConstantSum",
                  gpResized,
                  fractional,
                  index,
                  indexInverse,
                  uncompBuf,
                  BgenWriter.totalProb.toLong,
                )
              }, {
                cb.assign(dropped, dropped + 1L)
                emitNullGP(cb)
              },
            )
          },
        )
      },
    )
    // end emitGPData

    val uncompLen = cb.memoize(uncompBuf.invoke[Int]("size"))

    val compMethod = compression match {
      case 1 => "compressZlib"
      case 2 => "compressZstd"
    }
    val compLen = cb.memoize(Code.invokeScalaObject2[ByteArrayBuilder, Array[Byte], Int](
      CompressionUtils.getClass,
      compMethod,
      buf,
      uncompBuf.invoke[Array[Byte]]("result"),
    ))

    updateIntToBytesLE(cb, buf, cb.memoize(compLen + 4), gtDataBlockStart)
    updateIntToBytesLE(cb, buf, uncompLen, cb.memoize(gtDataBlockStart + 4))

    cb += os.invoke[Array[Byte], Unit]("write", buf.invoke[Array[Byte]]("result"))
  }
}

case class BGENExportFinalizer(typ: MatrixType, path: String, exportType: String, compression: Int)
    extends MetadataWriter {
  override def annotationType: Type = TStruct(
    "cols" -> TArray(typ.colType),
    "results" -> TArray(TStruct(
      "partFile" -> TString,
      "numVariants" -> TInt64,
      "dropped" -> TInt64,
    )),
  )

  override def writeMetadata(
    writeAnnotations: => IEmitCode,
    cb: EmitCodeBuilder,
    region: Value[Region],
  ): Unit = {
    val annotations = writeAnnotations.getOrAssert(cb).asBaseStruct
    val colValues = annotations.loadField(cb, "cols").getOrAssert(cb).asIndexable
    val sampleIds = cb.memoize(Code.newArray[String](colValues.loadLength))
    colValues.forEachDefined(cb) { case (cb, i, colv: SBaseStructValue) =>
      val s = colv.subset(typ.colKey: _*).loadField(cb, 0).getOrAssert(cb).asString
      cb += (sampleIds(i) = s.loadString(cb))
    }

    val results = annotations.loadField(cb, "results").getOrAssert(cb).asIndexable
    val dropped = cb.newLocal[Long]("dropped", 0L)
    results.forEachDefined(cb) { (cb, i, res) =>
      res.asBaseStruct.loadField(cb, "dropped").consume(
        cb,
        { /* do nothing */ },
        d => cb.assign(dropped, dropped + d.asInt64.value),
      )
    }
    cb.if_(
      dropped.cne(0L),
      cb.warning(
        "Set ",
        dropped.toS,
        " genotypes to missing: total GP probability did not lie in [0.999, 1.001].",
      ),
    )

    val numVariants = cb.newLocal[Long]("num_variants", 0L)
    if (exportType != ExportType.PARALLEL_HEADER_IN_SHARD) {
      results.forEachDefined(cb) { (cb, i, res) =>
        res.asBaseStruct.loadField(cb, "numVariants").consume(
          cb,
          { /* do nothing */ },
          nv => cb.assign(numVariants, numVariants + nv.asInt64.value),
        )
      }
    }

    if (
      exportType == ExportType.PARALLEL_SEPARATE_HEADER || exportType == ExportType.PARALLEL_HEADER_IN_SHARD
    ) {
      val files = cb.memoize(Code.newArray[String](results.loadLength))
      results.forEachDefined(cb) { (cb, i, res) =>
        cb += files.update(
          i,
          res.asBaseStruct.loadField(cb, "partFile").getOrAssert(cb).asString.loadString(cb),
        )
      }

      val headerStr = if (exportType == ExportType.PARALLEL_SEPARATE_HEADER) {
        val headerStr = cb.memoize(const(path + ".bgen").concat("/header"))
        val os = cb.memoize(cb.emb.create(headerStr))
        val header = Code.invokeScalaObject3[Array[String], Long, Int, Array[Byte]](
          BgenWriter.getClass,
          "headerBlock",
          sampleIds,
          numVariants,
          compression,
        )
        cb += os.invoke[Array[Byte], Unit]("write", header)
        cb += os.invoke[Unit]("close")
        headerStr
      } else Code._null[String]
      cb += Code.invokeScalaObject3[FS, String, Array[String], Unit](
        TableTextFinalizer.getClass,
        "cleanup",
        cb.emb.getFS,
        path + ".bgen",
        files,
      )
      cb += Code.invokeScalaObject4[FS, String, Array[String], String, Unit](
        TableTextFinalizer.getClass,
        "writeManifest",
        cb.emb.getFS,
        path + ".bgen",
        files,
        headerStr,
      )

    }

    if (exportType == ExportType.CONCATENATED) {
      val os = cb.memoize(cb.emb.create(const(path + ".bgen")))
      val header = Code.invokeScalaObject3[Array[String], Long, Int, Array[Byte]](
        BgenWriter.getClass,
        "headerBlock",
        sampleIds,
        numVariants,
        compression,
      )
      cb += os.invoke[Array[Byte], Unit]("write", header)

      annotations.loadField(cb, "results").getOrAssert(cb).asIndexable.forEachDefined(cb) {
        (cb, i, res) =>
          res.asBaseStruct.loadField(cb, "partFile").consume(
            cb,
            { /* do nothing */ },
            { case pf: SStringValue =>
              val f = cb.memoize(cb.emb.open(pf.loadString(cb), false))
              cb += Code.invokeStatic3[
                org.apache.hadoop.io.IOUtils,
                InputStream,
                OutputStream,
                Int,
                Unit,
              ]("copyBytes", f, os, 4096)
              cb += f.invoke[Unit]("close")
            },
          )
      }

      cb += os.invoke[Unit]("flush")
      cb += os.invoke[Unit]("close")
    }

    cb += Code.invokeScalaObject3[FS, String, Array[String], Unit](
      BgenWriter.getClass,
      "writeSampleFile",
      cb.emb.getFS,
      path,
      sampleIds,
    )
  }
}

case class MatrixPLINKWriter(
  path: String
) extends MatrixWriter {

  override def lower(
    colsFieldName: String,
    entriesFieldName: String,
    colKey: IndexedSeq[String],
    ctx: ExecuteContext,
    ts: TableStage,
    r: RTable,
  ): IR = {
    val tm = MatrixType.fromTableType(ts.tableType, colsFieldName, entriesFieldName, colKey)
    val tmpBedDir = ctx.createTmpPath("export-plink", "bed")
    val tmpBimDir = ctx.createTmpPath("export-plink", "bim")

    val lineWriter = PLINKPartitionWriter(tm, entriesFieldName)
    ts.mapContexts { oldCtx =>
      val d = digitsNeeded(ts.numPartitions)
      val files = Literal(
        TArray(TTuple(TString, TString)),
        ArraySeq.tabulate(ts.numPartitions)(i =>
          RowSeq(s"$tmpBedDir/${partFile(d, i)}-", s"$tmpBimDir/${partFile(d, i)}-")
        ),
      )

      zip2(oldCtx, ToStream(files), ArrayZipBehavior.AssertSameLength) { (ctxElt, pf) =>
        makestruct("__old_ctx" -> ctxElt, "__files" -> pf)
      }
    }(GetField(_, "__old_ctx"))
      .mapCollectWithContextsAndGlobals("matrix_plink_writer") { (rows, ctxRef) =>
        bindIRs(UUID4(), GetField(ctxRef, "__files")) { case Seq(id, files) =>
          val bedFile = GetTupleElement(files, 0) + id
          val bimFile = GetTupleElement(files, 1) + id
          val ctx = makestruct("bedFile" -> bedFile, "bimFile" -> bimFile)
          WritePartition(rows, ctx, lineWriter)
        }
      } { (parts, globals) =>
        val commit = PLINKExportFinalizer(tm, path, tmpBedDir + "/header")
        val famWriter =
          TableTextPartitionWriter(tm.colsTableType.rowType, "\t", writeHeader = false)
        val cols = ToStream(GetField(globals, colsFieldName))
        val fpath = WritePartition(cols, Str(path + ".fam"), famWriter)
        Begin(FastSeq(
          WriteMetadata(parts, commit),
          WriteMetadata(fpath, SimpleMetadataWriter(fpath.typ)),
        ))
      }
  }
}

case class PLINKPartitionWriter(typ: MatrixType, entriesFieldName: String) extends PartitionWriter {
  val ctxType = TStruct("bedFile" -> TString, "bimFile" -> TString)
  override def returnType = TStruct("bedFile" -> TString, "bimFile" -> TString)

  private[this] val locusIdx = typ.rowType.fieldIdx("locus")
  private[this] val allelesIdx = typ.rowType.fieldIdx("alleles")
  private[this] val varidIdx = typ.rowType.fieldIdx("varid")
  private[this] val cmPosIdx = typ.rowType.fieldIdx("cm_position")

  override def unionTypeRequiredness(
    r: TypeWithRequiredness,
    ctxType: TypeWithRequiredness,
    streamType: RIterable,
  ): Unit = {
    r.union(ctxType.required)
    r.union(streamType.required)
  }

  final override def consumeStream(
    ctx: ExecuteContext,
    cb: EmitCodeBuilder,
    stream: StreamProducer,
    context: EmitCode,
    region: Value[Region],
  ): IEmitCode = {
    context.toI(cb).map(cb) { case context: SBaseStructValue =>
      val bedFile = context.loadField(cb, "bedFile").getOrAssert(cb).asString.loadString(cb)
      val bimFile = context.loadField(cb, "bimFile").getOrAssert(cb).asString.loadString(cb)

      val bedOs = cb.memoize(cb.emb.create(bedFile))
      val bimOs = cb.memoize(cb.emb.create(bimFile))
      val bp = cb.memoize(Code.newInstance[BitPacker, Int, OutputStream](2, bedOs))

      stream.memoryManagedConsume(region, cb) { cb =>
        consumeElement(cb, stream.element, bimOs, bp, region)
      }

      cb += bedOs.invoke[Unit]("flush")
      cb += bedOs.invoke[Unit]("close")

      cb += bimOs.invoke[Unit]("flush")
      cb += bimOs.invoke[Unit]("close")

      context
    }
  }

  private def consumeElement(
    cb: EmitCodeBuilder,
    element: EmitCode,
    bimOs: Value[OutputStream],
    bp: Value[BitPacker],
    region: Value[Region],
  ): Unit = {
    def _writeC(cb: EmitCodeBuilder, code: Code[Int]) = cb += bimOs.invoke[Int, Unit]("write", code)
    def _writeB(cb: EmitCodeBuilder, code: Code[Array[Byte]]) =
      cb += bimOs.invoke[Array[Byte], Unit]("write", code)
    def _writeS(cb: EmitCodeBuilder, code: Code[String]) =
      _writeB(cb, code.invoke[Array[Byte]]("getBytes"))
    def writeC(code: Code[Int]) = _writeC(cb, code)
    def writeS(code: Code[String]) = _writeS(cb, code)

    val elt = element.toI(cb).getOrAssert(cb).asBaseStruct

    val (contig, position) = elt.loadField(cb, locusIdx).getOrAssert(cb) match {
      case locus: SLocusValue =>
        locus.contig(cb).loadString(cb) -> locus.position(cb)
      case locus: SBaseStructValue =>
        locus.loadField(cb, 0).getOrAssert(cb).asString.loadString(cb) -> locus.loadField(
          cb,
          1,
        ).getOrAssert(
          cb
        ).asInt.value
    }
    val cmPosition = elt.loadField(cb, cmPosIdx).getOrAssert(cb).asDouble
    val varid = elt.loadField(cb, varidIdx).getOrAssert(cb).asString.loadString(cb)
    val alleles = elt.loadField(cb, allelesIdx).getOrAssert(cb).asIndexable
    val a0 = alleles.loadElement(cb, 0).getOrAssert(cb).asString.loadString(cb)
    val a1 = alleles.loadElement(cb, 1).getOrAssert(cb).asString.loadString(cb)

    cb += Code.invokeScalaObject5[String, String, Int, String, String, Unit](
      ExportPlink.getClass,
      "checkVariant",
      contig,
      varid,
      position,
      a0,
      a1,
    )
    writeS(contig)
    writeC('\t')
    writeS(varid)
    writeC('\t')
    writeS(cmPosition.value.toS)
    writeC('\t')
    writeS(position.toS)
    writeC('\t')
    writeS(a1)
    writeC('\t')
    writeS(a0)
    writeC('\n')

    elt.loadField(cb, entriesFieldName).getOrAssert(cb).asIndexable.forEachDefinedOrMissing(cb)(
      (cb, i) => cb += bp.invoke[Int, Unit]("add", 1),
      { (cb, i, va) =>
        va.asBaseStruct.loadField(cb, "GT").consume(
          cb,
          cb += bp.invoke[Int, Unit]("add", 1),
          { case call: SCallValue =>
            val gtIx = cb.memoize(Code.invokeScalaObject1[Call, Int](
              Call.getClass,
              "unphasedDiploidGtIndex",
              call.canonicalCall(cb),
            ))
            val gt = (gtIx ceq 0).mux(3, (gtIx ceq 1).mux(2, 0))
            cb += bp.invoke[Int, Unit]("add", gt)
          },
        )
      },
    )
    cb += bp.invoke[Unit]("flush")
  }
}

object PLINKExportFinalizer {
  def finalize(
    fs: FS,
    path: String,
    headerPath: String,
    bedFiles: Array[String],
    bimFiles: Array[String],
  ): Unit = {
    using(fs.create(headerPath))(out => out.write(ExportPlink.bedHeader))
    bedFiles(0) = headerPath
    fs.concatenateFiles(bedFiles, path + ".bed")
    fs.concatenateFiles(bimFiles, path + ".bim")
  }
}

case class PLINKExportFinalizer(typ: MatrixType, path: String, headerPath: String)
    extends MetadataWriter {
  override def annotationType: Type = TArray(TStruct("bedFile" -> TString, "bimFile" -> TString))

  override def writeMetadata(
    writeAnnotations: => IEmitCode,
    cb: EmitCodeBuilder,
    region: Value[Region],
  ): Unit = {
    val paths = writeAnnotations.getOrAssert(cb).asIndexable
    val bedFiles = cb.memoize(Code.newArray[String](paths.loadLength + 1)) // room for header
    val bimFiles = cb.memoize(Code.newArray[String](paths.loadLength))
    paths.forEachDefined(cb) { case (cb, i, elt: SBaseStructValue) =>
      val bed = elt.loadField(cb, "bedFile").getOrAssert(cb).asString.loadString(cb)
      val bim = elt.loadField(cb, "bimFile").getOrAssert(cb).asString.loadString(cb)
      cb += (bedFiles(cb.memoize(i + 1)) = bed)
      cb += (bimFiles(i) = bim)
    }
    cb += Code.invokeScalaObject5[FS, String, String, Array[String], Array[String], Unit](
      PLINKExportFinalizer.getClass,
      "finalize",
      cb.emb.getFS,
      path,
      headerPath,
      bedFiles,
      bimFiles,
    )
  }
}

case class MatrixBlockMatrixWriter(
  path: String,
  overwrite: Boolean,
  entryField: String,
  blockSize: Int,
) extends MatrixWriter {

  override def lower(
    colsFieldName: String,
    entriesFieldName: String,
    colKey: IndexedSeq[String],
    ctx: ExecuteContext,
    ts0: TableStage,
    r: RTable,
  ): IR = {

    val ts = ts0.evalLets(ctx)
    val tm = MatrixType.fromTableType(ts.tableType, colsFieldName, entriesFieldName, colKey)
    val rm = r.asMatrixType(colsFieldName, entriesFieldName)

    val countColumnsIR = ArrayLen(GetField(ts.getGlobals(), colsFieldName))
    val numCols: Int = CompileAndEvaluate[Int](ctx, countColumnsIR)
    val numBlockCols: Int = BlockMatrixType.numBlocks(numCols.toLong, blockSize)
    val lastBlockNumCols = (numCols - 1) % blockSize + 1

    val rowCountIR = ts.mapCollect("matrix_block_matrix_writer_partition_counts")(StreamLen(_))
    val inputRowCountPerPartition: IndexedSeq[Int] =
      CompileAndEvaluate[IndexedSeq[Int]](ctx, rowCountIR)
    val inputPartStartsPlusLast = inputRowCountPerPartition.scanLeft(0L)(_ + _)
    val inputPartStarts = inputPartStartsPlusLast.dropRight(1)
    val inputPartStops = inputPartStartsPlusLast.tail

    val numRows = inputPartStartsPlusLast.last
    val numBlockRows: Int = BlockMatrixType.numBlocks(numRows, blockSize)

    // Zip contexts with partition starts and ends
    val zippedWithStarts =
      ts.mapContexts { oldContextsStream =>
        zipIR(
          FastSeq(
            oldContextsStream,
            ToStream(Literal(TArray(TInt64), inputPartStarts)),
            ToStream(Literal(TArray(TInt64), inputPartStops)),
          ),
          ArrayZipBehavior.AssertSameLength,
        ) { case Seq(oldCtx, partStart, partStop) =>
          makestruct(
            "__mw_old_ctx" -> oldCtx,
            "__mw_start_idx" -> partStart.toI,
            "__mw_stop_idx" -> partStop.toI,
          )
        }
      }(GetField(_, "__mw_old_ctx"))

    // Now label each row with its idx.
    val partsZippedWithIdx =
      zippedWithStarts.mapPartitionWithContext { (part, ctx) =>
        zip2(
          part,
          rangeIR(GetField(ctx, "__mw_start_idx"), GetField(ctx, "__mw_stop_idx")),
          ArrayZipBehavior.AssertSameLength,
        )((partRow, idx) => insertIR(partRow, "__per_row_idx" -> idx))
      }

    /* Two steps, make a partitioner that works currently based on row_idx splits, then resplit
     * accordingly. */
    val inputRowIntervals =
      inputPartStarts.zip(inputPartStops).map { case (intervalStart, intervalEnd) =>
        Interval(RowSeq(intervalStart.toInt), RowSeq(intervalEnd.toInt), true, false)
      }

    val rowIdxPartitioner =
      new RVDPartitioner(TStruct("__per_row_idx" -> TInt32), inputRowIntervals)
    val keyedByRowIdx = partsZippedWithIdx.changePartitionerNoRepartition(rowIdxPartitioner)

    // Now create a partitioner that makes appropriately sized blocks
    val desiredRowStarts = ArraySeq.tabulate(numBlockRows)(_ * blockSize)
    val desiredRowStops = desiredRowStarts.drop(1) :+ numRows.toInt
    val desiredRowIntervals =
      desiredRowStarts
        .view
        .zip(desiredRowStops)
        .map { case (start, end) => Interval(RowSeq(start), RowSeq(end), true, false) }
        .to(ArraySeq)

    val blockSizeGroupsPartitioner =
      RVDPartitioner.generate(
        TStruct("__per_row_idx" -> TInt32),
        desiredRowIntervals,
      )
    val rowsInBlockSizeGroups: TableStage =
      keyedByRowIdx.repartitionNoShuffle(ctx, blockSizeGroupsPartitioner)

    def createBlockMakingContexts(tablePartsStreamIR: Atom): IR =
      flatten(zip2(tablePartsStreamIR, rangeIR(numBlockRows), ArrayZipBehavior.AssertSameLength) {
        (tableSinglePartCtx, blockRowIdx) =>
          mapIR(rangeIR(numBlockCols)) { blockColIdx =>
            makestruct(
              "__old_table_ctx" -> tableSinglePartCtx,
              "__block_start" -> (blockColIdx * I32(blockSize)),
              "__block_size" -> If(
                blockColIdx ceq I32(numBlockCols - 1),
                lastBlockNumCols,
                blockSize,
              ),
              "__block_col_idx" -> blockColIdx,
              "__block_row_idx" -> blockRowIdx,
            )
          }
      })

    val tableOfNDArrays =
      rowsInBlockSizeGroups
        .mapContexts(createBlockMakingContexts)(GetField(_, "__old_table_ctx"))
        .mapPartitionWithContext { (part, ctx) =>
          M.eval {
            for {
              blockStart <- GetField(ctx, "__block_start")
              blockSize <- GetField(ctx, "__block_size")
              blockEnd <- blockStart + blockSize

              data <- streamAggIR(part) { row =>
                makestruct(
                  "__num_rows" ->
                    ApplyAggOp(Count())(),
                  "__result_idx" ->
                    ArrayRef(
                      ApplyAggOp(
                        FastSeq(I32(1)),
                        FastSeq(GetField(row, "__per_row_idx")),
                        Take(),
                      ),
                      I32(0),
                    ),
                  "__block_data" -> {
                    val slices = sliceArrayIR(GetField(row, entriesFieldName), blockStart, blockEnd)
                    val elem = Ref(Name("__elem"), TIterable.elementType(slices.typ))
                    val collect = ApplyAggOp(Collect())(GetField(elem, entryField))
                    AggExplode(ToStream(slices), elem.name, collect, isScan = false)
                  },
                )
              }

              numRowsOfBlock <- GetField(data, "__num_rows")
              idxOfResult <- GetField(data, "__result_idx")
              ndarrayData <- GetField(data, "__block_data")
              shape <- maketuple(numRowsOfBlock, blockSize.toL)
              ndarray <- MakeNDArray(ndarrayData, shape, True(), ErrorIDs.NO_ERROR)
            } yield MakeStream(
              makestruct(
                "__per_row_idx" -> idxOfResult,
                "__block_row_idx" -> GetField(ctx, "__block_row_idx"),
                "__block_col_idx" -> GetField(ctx, "__block_col_idx"),
                "__block" -> ndarray,
              )
            )
          }
        }

    val elementType = tm.entryType.fieldType(entryField)
    val etype = EBlockMatrixNDArray(
      EType.fromTypeAndAnalysis(ctx, elementType, rm.entryType.field(entryField)),
      encodeRowMajor = true,
      required = true,
    )
    val spec = TypedCodecSpec(
      etype,
      TNDArray(tm.entryType.fieldType(entryField), Nat(2)),
      BlockMatrix.bufferSpec,
    )
    val writer = ETypeValueWriter(spec)

    val pathsWithColMajorIndices =
      tableOfNDArrays.mapCollect("matrix_block_matrix_writer") { partition =>
        ToArray(mapIR(partition) { singleNDArrayTuple =>
          M.eval {
            for {
              rowIdx <- GetField(singleNDArrayTuple, "__block_row_idx")
              colIdx <- GetField(singleNDArrayTuple, "__block_col_idx")
              colMajorIndex <- rowIdx + (colIdx * numBlockRows)
              blockPath <- strConcat(s"$path/parts/part-", colMajorIndex, "-", UUID4())
              ndarray <- GetField(singleNDArrayTuple, "__block")
            } yield maketuple(colMajorIndex, WriteValue(ndarray, blockPath, writer))
          }
        })
      }

    val sortedColMajorPairs =
      sortIR(flatten(pathsWithColMajorIndices)) { (l, r) =>
        GetTupleElement(l, 0) < GetTupleElement(r, 0)
      }

    val flatPaths = mapArray(sortedColMajorPairs)(GetTupleElement(_, 1))
    val bmt = BlockMatrixType(
      elementType,
      numRows,
      numCols.toLong,
      blockSize,
      MatrixSparsity.dense(numBlockRows, numBlockCols),
    )
    RelationalWriter.scoped(path, overwrite, None)(WriteMetadata(
      flatPaths,
      BlockMatrixNativeMetadataWriter(path, bmt),
    ))
  }
}

object MatrixNativePartitionedColumnsWriter {
  def targetPaths(prefix: String, nFanoutTargets: Int): IndexedSeq[String] =
    ArraySeq.tabulate(nFanoutTargets)(i => f"$prefix/$i%02d.mt")
}

/** Writes `nFanoutTargets` native matrix tables, each holding every row of the input but an evenly
  * sized contiguous slice of its columns, in a single pass over the rows.
  *
  * The outputs live at `$path/00.mt`, `$path/01.mt`, ... `$path` itself is treated as a container:
  * it is created by this writer, and `overwrite` clears it wholesale, so re-running with a smaller
  * `nFanoutTargets` cannot leave stale slices behind.
  */
case class MatrixNativePartitionedColumnsWriter(
  prefix: String,
  nFanoutTargets: Int = 50,
  overwrite: Boolean = false,
  codecSpecJSONStr: String = null,
) extends MatrixWriter {
  override def path = prefix

  // min, max is checked in python
  require(nFanoutTargets > 1, s"must write at least two matrix tables, found $nFanoutTargets")

  override def lower(
    colsFieldName: String,
    entriesFieldName: String,
    colKey: IndexedSeq[String],
    ctx: ExecuteContext,
    tablestage: TableStage,
    r: RTable,
  ): IR = {
    val paths = MatrixNativePartitionedColumnsWriter.targetPaths(prefix, nFanoutTargets)

    // FIXME path should be an argument to matrix writer components, until then, we use this hack.
    /* One set of components per output. All of them share the input's rows, key, partitioner and
     * partition count -- only the entries and cols slices differ -- so a single stage drives the
     * one collect, and each component contributes only its own metadata tree. */
    val components = paths.map { target =>
      MatrixNativeWriter.generateComponentFunctions(
        colsFieldName,
        entriesFieldName,
        colKey,
        ctx,
        tablestage,
        r,
        target,
        // `overwrite` is handled once, on the container, before any of these run.
        overwrite = false,
        codecSpecJSONStr,
      )
    }

    val stage = components.head.stage
    val rowSpec = components.head.rowSpec
    val entrySpec = components.head.entrySpec
    val indexType = components.head.indexType
    val keyType = components.head.keyType

    /* The entries value handed to `entrySpec` must be typed exactly as the spec's encoded type,
     * whose sole field is `MatrixType.entriesIdentifier`. That happens to equal the table's
     * `entriesFieldName`, but read it off the spec rather than relying on the coincidence. */
    val entriesRVFieldName = tcoerce[TStruct](entrySpec.encodedVirtualType).fieldNames.head

    // Slice `i` of `nCols` columns is [bounds(i), bounds(i + 1)), where
    //   bounds(i) = i * (nCols / n) + min(i, nCols % n)
    // The slices are contiguous, cover every column, and their sizes differ by at most one.
    // Phrased this way rather than as `nCols * i / n` so no intermediate overflows an Int, and
    // bound eagerly, once per scope, so the per-row slices reference plain refs.
    //
    // The column count is only known at run time, but the number of outputs is baked into this
    // IR, so too few columns to go around has to fail rather than write degenerate tables. The
    // check is folded into the count itself: a void `If` cannot be bound in a value-typed block.
    def sliceBounds(b: IRBuilder, globals: IR): Atom = {
      val counted = b.memoize(ArrayLen(GetField(globals, colsFieldName)))
      val nCols = b.memoize(If(
        counted < I32(nFanoutTargets),
        Die(
          s"MatrixNativePartitionedColumnsWriter: cannot split fewer than $nFanoutTargets " +
            s"columns into $nFanoutTargets matrix tables",
          TInt32,
        ),
        counted,
      ))
      val base = b.memoize(nCols.floorDiv(I32(nFanoutTargets)))
      val rem = b.memoize(nCols - (base * I32(nFanoutTargets)))
      b.memoize(mapIR(rangeIR(nFanoutTargets + 1))(i => (i * base) + minIR(i, rem)).toArray)
    }

    Begin(FastSeq(
      WriteMetadata(Void(), RelationalSetup(path, overwrite = overwrite, None)),
      Begin(components.map(_.setup)),
      stage.mapCollectWithContextsAndGlobals("matrix_native_partitioned_columns_writer") {
        (rows, ctx) =>
          IRBuilder.scoped { b =>
            val partFile = b.memoize(GetField(ctx, "writeCtx") + UUID4())
            val bounds = sliceBounds(b, stage.globals)

            val partResult = b.memoize(streamAggIR(rows) { row =>
              assert(row.typ.isInstanceOf[TStruct])
              aggBindIR(row.drop(entriesFieldName)) { rowWithoutEntries =>
                aggBindIR(GetField(row, entriesFieldName)) { entries =>
                  /* FIXME rewrite this to be an agg array per element over some kind of zip or
                   * something. */
                  val writes = ArraySeq.tabulate(nFanoutTargets) { i =>
                    ApplyAggOp(
                      WriteRows(FastSeq(rowSpec, entrySpec), Some(indexType)),
                      partFile,
                      Str(s"${paths(i)}/index/"),
                      Str(s"${paths(i)}/rows/rows/parts/"),
                      Str(s"${paths(i)}/entries/rows/parts/"),
                    )(
                      rowWithoutEntries,
                      makestruct(entriesRVFieldName ->
                        sliceArrayIR(entries, bounds.at(i), bounds.at(i + 1))),
                    )
                  }
                  val args = ("filePaths" -> MakeArray(writes: _*)) +:
                    NativeWriter.metaInfoAggs(row, keyType)
                  makestruct(args: _*)
                }
              }
            })

            /* Every element of `filePaths` is the same basename, but the array has to stay whole:
             * `Simplify` rewrites `ArrayRef(MakeArray(args, _), i)` to `args(i)`, so projecting out
             * one element here would delete the other write aggregators -- along with the flush and
             * close of their output buffers. Index only on the driver, where the collected results
             * are opaque. */
            val keyMeta = b.memoize(GetField(partResult, "keyMeta"))
            makestruct(
              "filePaths" -> GetField(partResult, "filePaths"),
              "partitionCounts" -> GetField(partResult, "partitionCounts"),
              "distinctlyKeyed" -> GetField(keyMeta, "distinct"),
              "firstKey" -> GetField(keyMeta, "firstKey"),
              "lastKey" -> GetField(keyMeta, "lastKey"),
            )
          }
      } { (parts, globals) =>
        IRBuilder.scoped { b =>
          // Recomputed here, so that an input with no partitions is checked too.
          val bounds = sliceBounds(b, globals)

          components.zipWithIndex.foreach { case (component, i) =>
            val targetParts = b.memoize(mapArray(parts) { part =>
              insertIR(
                selectIR(part, "partitionCounts", "distinctlyKeyed", "firstKey", "lastKey"),
                "filePath" -> GetField(part, "filePaths").at(i),
              )
            })
            /* Handing `finalizeWrite` the sliced cols is what makes it write this output's cols
             * table and column count, with no changes to it. */
            val targetGlobals = b.memoize(globals.update(colsFieldName) { cols =>
              sliceArrayIR(cols, bounds.at(i), bounds.at(i + 1))
            })
            b.memoize(component.finalizeWrite(targetParts, targetGlobals))
          }

          Void()
        }
      },
    ))
  }
}

object MatrixNativeMultiWriter {
  implicit val formats: Formats = new DefaultFormats() {
    override val typeHints =
      ShortTypeHints(List(classOf[MatrixNativeMultiWriter]), typeHintFieldName = "name")
  }
}

case class MatrixNativeMultiWriter(
  paths: IndexedSeq[String],
  overwrite: Boolean = false,
  codecSpecJSONStr: String = null,
) {
  val bufferSpec: BufferSpec = BufferSpec.parseOrDefault(codecSpecJSONStr)

  def apply(ctx: ExecuteContext, mvs: IndexedSeq[MatrixValue]): Unit =
    MatrixValue.writeMultiple(ctx, mvs, paths, overwrite, bufferSpec)

  def lower(
    ctx: ExecuteContext,
    tables: IndexedSeq[(String, String, IndexedSeq[String], TableStage, RTable)],
  ): IR = {
    val components =
      paths.zip(tables).map { case (path, (colsFieldName, entriesFieldName, colKey, ts, rt)) =>
        MatrixNativeWriter.generateComponentFunctions(colsFieldName, entriesFieldName, colKey,
          ctx, ts, rt, path, overwrite, codecSpecJSONStr)
      }

    require(tables.map(_._4.tableType.keyType).distinct.length == 1)
    val unionType = TTuple(components.map(c => TIterable.elementType(c.stage.contexts.typ)): _*)

    val contextUnionType = TStruct("__matrix_id" -> TInt32, "__options" -> unionType)

    val concatenatedContexts =
      flatten(
        MakeArray(
          components.zipWithIndex.map { case (c, matrixId) =>
            ToArray(c.stage.contexts.streamMap { ctx =>
              makestruct(
                "__matrix_id" -> I32(matrixId),
                "__options" -> MakeTuple(ArraySeq.tabulate(unionType.size) { i =>
                  i -> (if (i == matrixId) ctx.ir else NA(unionType.types(i)))
                }),
              )
            })
          },
          TArray(TArray(contextUnionType)),
        )
      )

    val allBroadcasts = MakeStruct(components.flatMap(_.stage.broadcastVals).map { case (n, ir) =>
      n.str -> ir
    })

    M.eval {
      for {
        _ <- M.defer { b =>
          components.foreach(c => b.memoize(c.setup))
          components.foreach(_.stage.letBindings.foreach { case (name, value) =>
            b.strictMemoize(value, name)
          })
          Void()
        }

        result <- cdaIR(concatenatedContexts, allBroadcasts, "matrix_multi_writer") {
          (ctx, globals) =>
            ctx.get("__options").bind { options =>
              Switch(
                ctx.get("__matrix_id"),
                default = Die("MatrixId exceeds matrix count", components.head.writePartitionType),
                cases = components.zipWithIndex.map { case (component, i) =>
                  IRBuilder.scoped { b =>
                    for ((name, _) <- component.stage.broadcastVals)
                      b.strictMemoize(globals.get(name.str), name)

                    val ctxRef = b.memoize(options.get(i))
                    val rows = b.memoize(component.stage.partition(ctxRef))
                    component.writePartition(rows, ctxRef)
                  }
                },
              )
            }
        }

        partCounts = components.map(_.stage.numPartitions).scanLeft(0)(_ + _)

        _ <- M.defer { b =>
          components.zipWithIndex.foreach { case (c, i) =>
            val part = b.memoize(sliceArrayIR(result, partCounts(i), partCounts(i + 1)))
            b.memoize(c.finalizeWrite(part, c.stage.globals))
          }
          Void()
        }
      } yield Void()
    }
  }
}
