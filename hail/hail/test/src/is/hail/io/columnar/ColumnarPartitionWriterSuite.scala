package is.hail.io.columnar

import is.hail.ExecStrategy
import is.hail.TestUtils._
import is.hail.annotations.Region
import is.hail.backend.ExecuteContext
import is.hail.collection.FastSeq
import is.hail.expr.ir.defs.{MakeStruct, NA, Str, WritePartition}
import is.hail.types.physical.{PCanonicalBinary, PCanonicalString, PCanonicalStruct, PInt32}
import is.hail.types.virtual.{TInt32, TStream, TStruct}

import java.io.ByteArrayOutputStream
import java.nio.charset.StandardCharsets

import org.apache.parquet.example.data.simple.convert.GroupRecordConverter
import org.apache.parquet.hadoop.ParquetFileReader
import org.apache.parquet.io.{ColumnIOFactory, InputFile, SeekableInputStream}
import org.junit.jupiter.api.Test

class ColumnarPartitionWriterSuite {

  private class InMemoryInputFile(bytes: Array[Byte]) extends InputFile {
    override def getLength: Long = bytes.length.toLong

    override def newStream(): SeekableInputStream = new SeekableInputStream {
      private var pos: Int = 0

      override def getPos: Long = pos.toLong

      override def seek(newPos: Long): Unit = pos = newPos.toInt

      override def read(): Int =
        if (pos >= bytes.length) -1
        else { val b = bytes(pos) & 0xff; pos += 1; b }

      override def readFully(b: Array[Byte]): Unit = readFully(b, 0, b.length)

      override def readFully(b: Array[Byte], start: Int, len: Int): Unit = {
        System.arraycopy(bytes, pos, b, start, len)
        pos += len
      }

      override def read(buf: java.nio.ByteBuffer): Int = {
        val n = math.min(buf.remaining(), bytes.length - pos)
        if (n <= 0) -1
        else { buf.put(bytes, pos, n); pos += n; n }
      }

      override def readFully(buf: java.nio.ByteBuffer): Unit = {
        val n = buf.remaining()
        buf.put(bytes, pos, n)
        pos += n
      }
    }
  }

  // Emit makes a write missing when its stream is missing, so the requiredness analysis must too.
  @Test def testWriteOfMissingStreamIsMissing(implicit ctx: ExecuteContext): Unit = {
    implicit val execStrats = ExecStrategy.compileOnly
    val writer = ColumnarPartitionWriter(
      PCanonicalStruct(true, "x" -> PInt32(true)),
      FastSeq(),
    )
    val write = WritePartition(
      NA(TStream(TStruct("x" -> TInt32))),
      MakeStruct(FastSeq(
        "root" -> Str(ctx.createTmpPath("columnar-partition-writer")),
        "path" -> Str("part.parquet"),
      )),
      writer,
    )
    assertEvalsTo(write, null)
  }

  @Test def testFileSinkInMemoryAndReusedBinaryBuffer(implicit ctx: ExecuteContext): Unit = {
    val schema = PCanonicalStruct(
      true,
      "s" -> PCanonicalString(true),
      "b" -> PCanonicalBinary(true),
    )
    val arrowSchema = ColumnarSchema.serialize(ColumnarSchema.fileSchema(schema))
    val buf = new ByteArrayOutputStream()
    val sink = ColumnarFileSink(new ColumnarFileSink.OutputStreamFile(() => buf), arrowSchema)

    val payloads = Seq(
      ("", Array.emptyByteArray),
      ("short", Array[Byte](1, 2, 3)),
      ("x" * 1024, Array.tabulate[Byte](700)(i => (i & 0xff).toByte)),
      ("after-grow", Array[Byte](9, 8)),
    )

    ctx.r.pool.scopedRegion { r =>
      payloads.foreach { case (s, b) =>
        val sBytes = s.getBytes(StandardCharsets.UTF_8)
        val sAddr = r.allocate(1L, sBytes.length.toLong)
        if (sBytes.nonEmpty) Region.storeBytes(sAddr, sBytes)
        val bAddr = r.allocate(1L, b.length.toLong)
        if (b.nonEmpty) Region.storeBytes(bAddr, b)

        sink.startRecord()
        sink.startField("s", 0)
        sink.addBinary(sAddr, sBytes.length)
        sink.endField("s", 0)
        sink.startField("b", 1)
        sink.addBinary(bAddr, b.length)
        sink.endField("b", 1)
        sink.endRecord()
      }
    }
    sink.close()

    val reader = ParquetFileReader.open(new InMemoryInputFile(buf.toByteArray))
    try {
      assertEq(reader.getRecordCount, payloads.length.toLong)
      assertEq(
        reader.getFileMetaData.getKeyValueMetaData.get(ColumnarFileSink.ArrowSchemaKey),
        arrowSchema,
      )

      val fileSchema = reader.getFooter.getFileMetaData.getSchema
      val columnIO = new ColumnIOFactory().getColumnIO(fileSchema)
      val readBack = Seq.newBuilder[(String, Seq[Byte])]
      var pages = reader.readNextRowGroup()
      while (pages != null) {
        val recordReader = columnIO.getRecordReader(pages, new GroupRecordConverter(fileSchema))
        for (_ <- 0L until pages.getRowCount) {
          val group = recordReader.read()
          readBack += ((group.getString("s", 0), group.getBinary("b", 0).getBytes.toSeq))
        }
        pages = reader.readNextRowGroup()
      }
      assertEq(
        readBack.result(),
        payloads.map { case (s, b) => (s, b.toSeq) },
      )
    } finally reader.close()
  }
}
