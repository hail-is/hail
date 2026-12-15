package is.hail.io.columnar

import is.hail.annotations.Region
import is.hail.io.fs.{FS, SeekableDataInputStream}
import is.hail.utils.fatal

import scala.jdk.CollectionConverters._

import org.apache.arrow.vector.types.pojo.Schema
import org.apache.parquet.{ParquetReadOptions, VersionParser}
import org.apache.parquet.column.{ColumnDescriptor, ColumnReader}
import org.apache.parquet.column.impl.ColumnReaderImpl
import org.apache.parquet.column.page.PageReadStore
import org.apache.parquet.conf.PlainParquetConfiguration
import org.apache.parquet.hadoop.ParquetFileReader
import org.apache.parquet.io.{DelegatingSeekableInputStream, InputFile, SeekableInputStream}
import org.apache.parquet.io.api.PrimitiveConverter
import org.apache.parquet.schema.PrimitiveType.PrimitiveTypeName

/** What a task needs to open a [[ColumnarFileSource]]: the Arrow schema the file must have, as a
  * base64 encapsulated IPC message, and the Parquet paths of the leaf columns to read.
  *
  * Arrow schemas aren't serializable, so this carries the encoded form to workers.
  */
case class ColumnarSourceSpec(arrowSchema: String, leaves: IndexedSeq[IndexedSeq[String]]) {
  def open(fs: FS, path: String): ColumnarFileSource = ColumnarFileSource.open(fs, path, this)
}

object ColumnarFileSource {
  private class HailInputFile(fs: FS, path: String) extends InputFile {
    override def getLength: Long = fs.getFileSize(path)

    override def newStream(): SeekableInputStream = {
      val is: SeekableDataInputStream = fs.openNoCompression(path)
      new DelegatingSeekableInputStream(is) {
        override def getPos: Long = is.getPosition

        override def seek(newPos: Long): Unit = is.seek(newPos)
      }
    }
  }

  private object NoConverter extends PrimitiveConverter

  /** Opens the Parquet file at `path`, reading only its footer. */
  def openFile(fs: FS, path: String): ParquetFileReader =
    ParquetFileReader.open(
      new HailInputFile(fs, path),
      ParquetReadOptions.builder(new PlainParquetConfiguration()).build(),
    )

  /** The Arrow schema in the footer of an open file (spec section 4.6). */
  def arrowSchema(reader: ParquetFileReader, path: String): Schema =
    Option(reader.getFileMetaData.getKeyValueMetaData.get(ColumnarFileSink.ArrowSchemaKey)) match {
      case Some(s) => ColumnarFileSink.decodeSchema(s)
      case None => fatal(s"columnar reader: '$path' has no ${ColumnarFileSink.ArrowSchemaKey}")
    }

  /** The Arrow schema in the footer of the Parquet file at `path`. */
  def readArrowSchema(fs: FS, path: String): Schema = {
    val reader = openFile(fs, path)
    try arrowSchema(reader, path)
    finally reader.close()
  }

  /** Opens the Parquet file at `path` for reading the leaves in `spec`, verifying its Arrow schema.
    */
  def open(fs: FS, path: String, spec: ColumnarSourceSpec): ColumnarFileSource = {
    val reader = openFile(fs, path)
    try {
      if (arrowSchema(reader, path) != ColumnarFileSink.decodeSchema(spec.arrowSchema))
        fatal(s"columnar reader: the Arrow schema of '$path' differs from its manifest's")
      val schema = reader.getFileMetaData.getSchema
      val descriptors = spec.leaves.map { p =>
        if (!schema.containsPath(p.toArray))
          fatal(s"columnar reader: '$path' has no Parquet column ${p.mkString(".")}")
        schema.getColumnDescription(p.toArray)
      }
      reader.setRequestedSchema(descriptors.asJava)
      val writerVersion =
        try VersionParser.parse(reader.getFileMetaData.getCreatedBy)
        catch { case _: Exception => null }
      val leaves: Array[ColumnarLeaf] =
        descriptors.map { d =>
          if (d.getMaxRepetitionLevel == 0)
            new DirectLeaf()
          else
            new BufferedLeaf(d.getMaxDefinitionLevel, d.getPrimitiveType.getPrimitiveTypeName)
        }.toArray
      val bufferedLeaves: Array[BufferedLeaf] =
        leaves.collect { case b: BufferedLeaf => b }
      /* parquet-java's readNextRowGroup skips row groups with no rows, so they are left out here
       * too. */
      val rowGroupSizes: Array[Long] =
        reader.getRowGroups.asScala.map(_.getRowCount).filter(_ > 0).toArray
      new ColumnarFileSource(
        reader,
        descriptors,
        writerVersion,
        leaves,
        bufferedLeaves,
        rowGroupSizes,
      )
    } catch {
      case e: Throwable =>
        reader.close()
        throw e
    }
  }
}

/** Reads the leaf columns of one Parquet data file a record at a time, for emitted code to assemble
  * into Hail values.
  *
  * Only the column chunks of the requested leaves are read. `nextRecord` buffers each leaf's
  * repetition levels, definition levels and values for the next record in a [[ColumnarLeaf]], so
  * emitted code can look ahead within a record, for example to find a list's length.
  */
final class ColumnarFileSource private[columnar] (
  private[this] val reader: ParquetFileReader,
  private[this] val descriptors: IndexedSeq[ColumnDescriptor],
  private[this] val writerVersion: VersionParser.ParsedVersion,
  private[this] val leaves: Array[ColumnarLeaf],
  private[this] val bufferedLeaves: Array[BufferedLeaf],
  private[this] val rowGroupSizes: Array[Long],
) {
  import ColumnarFileSource.NoConverter

  private[this] var nextRowGroup: Int = 0
  private[this] var recordsLeft: Long = 0

  def leaf(i: Int): ColumnarLeaf = leaves(i)

  /** Advances to the next record, buffering any repeated leaves. False at the end of the file. */
  def nextRecord(): Boolean = {
    while (recordsLeft == 0) {
      if (nextRowGroup == rowGroupSizes.length) return false
      recordsLeft = rowGroupSizes(nextRowGroup)
      nextRowGroup += 1
      // With no leaves requested, records are only counted, and no column chunk is read.
      if (leaves.nonEmpty) {
        val pages: PageReadStore = reader.readNextRowGroup()
        descriptors.indices.foreach { i =>
          val pageReader = pages.getPageReader(descriptors(i))
          leaves(i).reset(
            new ColumnReaderImpl(descriptors(i), pageReader, NoConverter, writerVersion),
            pageReader.getTotalValueCount,
          )
        }
      }
    }
    var i = 0
    while (i < bufferedLeaves.length) {
      bufferedLeaves(i).fill()
      i += 1
    }
    recordsLeft -= 1
    true
  }

  def close(): Unit = reader.close()
}

/** Cursor over a leaf column for the current record.
  *
  * Unrepeated leaves (`maxRepetitionLevel == 0`) read straight from Parquet's [[ColumnReader]];
  * repeated leaves buffer one record's triples so `countElements` can look ahead for list lengths.
  */
sealed abstract class ColumnarLeaf {
  private[columnar] def reset(column: ColumnReader, values: Long): Unit

  /** The definition level at the cursor. */
  def definitionLevel(): Int

  def getBoolean(): Boolean

  def getInt(): Int

  def getLong(): Long

  def getFloat(): Float

  def getDouble(): Double

  def getBinary(): Array[Byte]

  /** Copies the current binary/string value directly into `region` as a canonical Hail binary
    * (4-byte length prefix followed by the bytes) and returns its address.
    */
  def copyBinaryToRegion(region: Region): Long

  /** Moves the cursor past one value of a node at repetition level `repetitionLevel`: the triple at
    * the cursor and every following one that repeats a node nested inside it.
    */
  def skip(repetitionLevel: Int): Unit

  /** The number of elements of the non-empty list starting at the cursor, whose elements have
    * repetition level `repetitionLevel`.
    */
  def countElements(repetitionLevel: Int): Int
}

/** Unbuffered leaf for columns with `maxRepetitionLevel == 0` (exactly one triple per record). */
final private[columnar] class DirectLeaf extends ColumnarLeaf {
  private[this] var column: ColumnReader = _

  override private[columnar] def reset(column: ColumnReader, values: Long): Unit =
    this.column = column

  override def definitionLevel(): Int = column.getCurrentDefinitionLevel

  override def getBoolean(): Boolean = column.getBoolean

  override def getInt(): Int = column.getInteger

  override def getLong(): Long = column.getLong

  override def getFloat(): Float = column.getFloat

  override def getDouble(): Double = column.getDouble

  override def getBinary(): Array[Byte] = column.getBinary.getBytes

  override def copyBinaryToRegion(region: Region): Long = {
    val bin = column.getBinary
    val len = bin.length()
    val addr = region.allocate(4L, 4L + len.toLong)
    Region.storeInt(addr, len)
    if (len > 0) {
      val bb = bin.toByteBuffer
      if (bb.hasArray)
        Region.storeBytes(
          addr + 4L,
          bb.array(),
          (bb.arrayOffset() + bb.position()).toLong,
          len.toLong,
        )
      else {
        val arr = new Array[Byte](len)
        bb.get(arr)
        Region.storeBytes(addr + 4L, arr, 0L, len.toLong)
      }
    }
    addr
  }

  override def skip(repetitionLevel: Int): Unit = column.consume()

  override def countElements(repetitionLevel: Int): Int =
    throw new UnsupportedOperationException("countElements on unrepeated leaf")
}

/** Buffered leaf for repeated columns (`maxRepetitionLevel > 0`).
  *
  * Primitive values are held as longs: integers and booleans by value, floats and doubles by their
  * bits. Binary/string payloads for the current record are packed into a single grow-only byte
  * array, with `(offset << 32) | len` stored in `values`.
  */
final private[columnar] class BufferedLeaf(maxDefinitionLevel: Int, typeName: PrimitiveTypeName)
    extends ColumnarLeaf {
  private[this] var column: ColumnReader = _
  private[this] var columnValuesLeft: Long = 0

  private[this] var reps: Array[Int] = new Array[Int](8)
  private[this] var defs: Array[Int] = new Array[Int](8)
  private[this] var values: Array[Long] = new Array[Long](8)

  private[this] var binData: Array[Byte] =
    if (typeName == PrimitiveTypeName.BINARY) new Array[Byte](256) else null

  private[this] var binSize: Int = 0
  private[this] var size: Int = 0
  private[this] var pos: Int = 0

  override private[columnar] def reset(column: ColumnReader, values: Long): Unit = {
    this.column = column
    columnValuesLeft = values
  }

  private[this] def grow(): Unit = {
    val n = reps.length * 2
    reps = java.util.Arrays.copyOf(reps, n)
    defs = java.util.Arrays.copyOf(defs, n)
    values = java.util.Arrays.copyOf(values, n)
  }

  private[columnar] def fill(): Unit = {
    binSize = 0
    size = 0
    pos = 0
    do {
      if (size == reps.length) grow()
      val d = column.getCurrentDefinitionLevel
      reps(size) = column.getCurrentRepetitionLevel
      defs(size) = d
      if (d == maxDefinitionLevel) typeName match {
        case PrimitiveTypeName.BOOLEAN => values(size) = if (column.getBoolean) 1L else 0L
        case PrimitiveTypeName.INT32 => values(size) = column.getInteger.toLong
        case PrimitiveTypeName.INT64 => values(size) = column.getLong
        case PrimitiveTypeName.FLOAT =>
          values(size) = java.lang.Float.floatToRawIntBits(column.getFloat).toLong
        case PrimitiveTypeName.DOUBLE =>
          values(size) = java.lang.Double.doubleToRawLongBits(column.getDouble)
        case PrimitiveTypeName.BINARY =>
          val bin = column.getBinary
          val len = bin.length()
          val needed = binSize.toLong + len.toLong
          if (needed > ColumnarFileSink.MaxBinaryBufSize.toLong)
            fatal(s"columnar reader: repeated binary values in one record exceed maximum size")
          if (needed > binData.length.toLong) {
            val doubled = (binData.length.toLong << 1).min(ColumnarFileSink.MaxBinaryBufSize.toLong)
            binData = java.util.Arrays.copyOf(binData, math.max(doubled, needed).toInt)
          }
          if (len > 0) {
            val bb = bin.toByteBuffer
            if (bb.hasArray)
              System.arraycopy(bb.array(), bb.arrayOffset() + bb.position(), binData, binSize, len)
            else
              bb.get(binData, binSize, len)
          }
          values(size) = (binSize.toLong << 32) | (len.toLong & 0xffffffffL)
          binSize += len
        case t => fatal(s"columnar reader: unsupported Parquet type $t")
      }
      size += 1
      column.consume()
      columnValuesLeft -= 1
    } while (columnValuesLeft > 0 && column.getCurrentRepetitionLevel != 0)
  }

  override def definitionLevel(): Int = defs(pos)

  override def getBoolean(): Boolean = values(pos) != 0

  override def getInt(): Int = values(pos).toInt

  override def getLong(): Long = values(pos)

  override def getFloat(): Float = java.lang.Float.intBitsToFloat(values(pos).toInt)

  override def getDouble(): Double = java.lang.Double.longBitsToDouble(values(pos))

  override def getBinary(): Array[Byte] = {
    val packed = values(pos)
    val off = (packed >>> 32).toInt
    val len = packed.toInt
    java.util.Arrays.copyOfRange(binData, off, off + len)
  }

  override def copyBinaryToRegion(region: Region): Long = {
    val packed = values(pos)
    val off = (packed >>> 32).toInt
    val len = packed.toInt
    val addr = region.allocate(4L, 4L + len.toLong)
    Region.storeInt(addr, len)
    if (len > 0) Region.storeBytes(addr + 4L, binData, off.toLong, len.toLong)
    addr
  }

  override def skip(repetitionLevel: Int): Unit = {
    pos += 1
    while (pos < size && reps(pos) > repetitionLevel) pos += 1
  }

  override def countElements(repetitionLevel: Int): Int = {
    var n = 1
    var i = pos + 1
    while (i < size && reps(i) >= repetitionLevel) {
      if (reps(i) == repetitionLevel) n += 1
      i += 1
    }
    n
  }
}
