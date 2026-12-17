package is.hail.io.columnar

import is.hail.annotations.Region
import is.hail.io.fs.{FS, SeekableDataInputStream}
import is.hail.utils.{fatal, Interval}

import scala.jdk.CollectionConverters._

import org.apache.arrow.vector.types.pojo.Schema
import org.apache.parquet.ParquetReadOptions
import org.apache.parquet.column.{ColumnDescriptor, ColumnReader}
import org.apache.parquet.column.impl.ColumnReadStoreImpl
import org.apache.parquet.conf.PlainParquetConfiguration
import org.apache.parquet.hadoop.ParquetFileReader
import org.apache.parquet.internal.filter2.columnindex.RowRanges
import org.apache.parquet.io.{DelegatingSeekableInputStream, InputFile, SeekableInputStream}
import org.apache.parquet.io.api.{Converter, GroupConverter, PrimitiveConverter}
import org.apache.parquet.schema.{GroupType, MessageType}
import org.apache.parquet.schema.PrimitiveType.PrimitiveTypeName
import org.apache.spark.sql.Row

/** What a task needs to open a [[ColumnarFileSource]]: the Arrow schema the file must have, as a
  * base64 encapsulated IPC message, the Parquet paths of the leaf columns to read, and for a
  * key-range read, the key.
  *
  * Arrow schemas aren't serializable, so this carries the encoded form to workers.
  */
case class ColumnarSourceSpec(
  arrowSchema: String,
  leaves: IndexedSeq[IndexedSeq[String]],
  keyRange: Option[ColumnarKeyRange],
) {
  def open(fs: FS, path: String): ColumnarFileSource =
    ColumnarFileSource.open(fs, path, this, None)

  /** Opens the file at `path` for a key-range read. `context` is the partition reader's context, a
    * row of the file's path and [[ColumnarKeyRange.contextFields]].
    */
  def openKeyRange(fs: FS, context: AnyRef): ColumnarFileSource = {
    val Row(path: String, rowFile: String, intervals: IndexedSeq[Interval @unchecked]) = context
    ColumnarFileSource.open(fs, path, this, Some((rowFile, intervals)))
  }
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

  /** Converts the record of `t` to nothing: column readers need a converter for each leaf. */
  private class NoGroupConverter(t: GroupType) extends GroupConverter {
    private[this] val children: Array[Converter] = t.getFields.asScala.map { f =>
      if (f.isPrimitive) NoConverter else new NoGroupConverter(f.asGroupType): Converter
    }.toArray

    override def getConverter(i: Int): Converter = children(i)

    override def start(): Unit = {}

    override def end(): Unit = {}
  }

  /** `interval` in the representation `partitionerContains` takes, as an interval of key prefixes.
    */
  private def fromIRRepresentation(interval: Interval): Interval = {
    def prefix(p: Any): Row = {
      val Row(key: Row, length: Int) = p
      Row.fromSeq(key.toSeq.take(length))
    }
    Interval(
      prefix(interval.start),
      prefix(interval.end),
      interval.includesStart,
      interval.includesEnd,
    )
  }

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
    *
    * In a key-range read, `keyRange` is the row partition's row file and its key intervals, in the
    * representation `partitionerContains` takes.
    */
  def open(
    fs: FS,
    path: String,
    spec: ColumnarSourceSpec,
    keyRange: Option[(String, IndexedSeq[Interval])] = None,
  ): ColumnarFileSource = {
    val reader = openFile(fs, path)
    try {
      if (arrowSchema(reader, path) != ColumnarFileSink.decodeSchema(spec.arrowSchema))
        fatal(s"columnar reader: the Arrow schema of '$path' differs from its manifest's")
      def pickRows(rowFileReader: ParquetFileReader, intervals: IndexedSeq[Interval])
        : IndexedSeq[RowRanges] =
        spec.keyRange.get.rowRanges(rowFileReader, intervals.map(fromIRRepresentation))
      val rowRanges: IndexedSeq[RowRanges] = keyRange match {
        case None => reader.getRowGroups.asScala.toIndexedSeq.map(ColumnarKeyRange.allRows)
        case Some((rowFile, intervals)) if rowFile == path => pickRows(reader, intervals)
        case Some((rowFile, intervals)) =>
          val rowFileReader = openFile(fs, rowFile)
          try {
            def rowCounts(r: ParquetFileReader) = r.getRowGroups.asScala.map(_.getRowCount)
            if (rowCounts(rowFileReader) != rowCounts(reader))
              fatal(s"columnar reader: the row groups of '$path' differ from those of its row " +
                s"file '$rowFile'")
            pickRows(rowFileReader, intervals)
          } finally rowFileReader.close()
      }
      val schema = reader.getFileMetaData.getSchema
      val descriptors = spec.leaves.map { p =>
        if (!schema.containsPath(p.toArray))
          fatal(s"columnar reader: '$path' has no Parquet column ${p.mkString(".")}")
        schema.getColumnDescription(p.toArray)
      }
      reader.setRequestedSchema(descriptors.asJava)
      val converter: GroupConverter = new NoGroupConverter(schema)
      val leaves: Array[ColumnarLeaf] =
        descriptors.map { d =>
          if (d.getMaxRepetitionLevel == 0)
            new DirectLeaf()
          else
            new BufferedLeaf(d.getMaxDefinitionLevel, d.getPrimitiveType.getPrimitiveTypeName)
        }.toArray
      val bufferedLeaves: Array[BufferedLeaf] =
        leaves.collect { case b: BufferedLeaf => b }
      new ColumnarFileSource(
        reader,
        rowRanges,
        descriptors,
        schema,
        converter,
        leaves,
        bufferedLeaves,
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
  *
  * In a key-range read, `keyRange` is the row partition's row file and its key intervals, in the
  * representation `partitionerContains` takes. Only the row groups in which
  * [[ColumnarKeyRange.rowRanges]] picks rows are read, each in full, and the caller filters their
  * rows to the intervals.
  *
  * Row groups are read in full, not just the pages that hold the rows picked, because parquet-java
  * 1.16's `SynchronizingColumnReader` can pair one column's value with another row's when the
  * picked rows' pages of two columns end at different rows (apache/parquet-java#3747). TODO: once
  * Hail depends on a parquet-java release with the fix (1.19), read only the pages that hold the
  * rows picked, with `readFilteredRowGroup`.
  */
final class ColumnarFileSource private[columnar] (
  private[this] val reader: ParquetFileReader,
  private[this] val rowRanges: IndexedSeq[RowRanges],
  private[this] val descriptors: IndexedSeq[ColumnDescriptor],
  private[this] val schema: MessageType,
  private[this] val converter: GroupConverter,
  private[this] val leaves: Array[ColumnarLeaf],
  private[this] val bufferedLeaves: Array[BufferedLeaf],
) {

  private[this] var nextRowGroup: Int = 0
  private[this] var recordsLeft: Long = 0

  def leaf(i: Int): ColumnarLeaf = leaves(i)

  /** Advances to the next record, buffering any repeated leaves. False at the end of the file. */
  def nextRecord(): Boolean = {
    while (recordsLeft == 0) {
      if (nextRowGroup == rowRanges.length) return false
      val i = nextRowGroup
      nextRowGroup += 1
      recordsLeft =
        if (rowRanges(i).rowCount == 0) 0L else reader.getRowGroups.get(i).getRowCount
      // With no leaves requested, records are only counted, and no column chunk is read.
      if (recordsLeft > 0 && leaves.nonEmpty) {
        val columns = new ColumnReadStoreImpl(
          reader.readRowGroup(i),
          converter,
          schema,
          reader.getFileMetaData.getCreatedBy,
        )
        descriptors.indices.foreach(j => leaves(j).reset(columns.getColumnReader(descriptors(j))))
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
  private[columnar] def reset(column: ColumnReader): Unit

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

  override private[columnar] def reset(column: ColumnReader): Unit =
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

  private[this] var reps: Array[Int] = new Array[Int](8)
  private[this] var defs: Array[Int] = new Array[Int](8)
  private[this] var values: Array[Long] = new Array[Long](8)

  private[this] var binData: Array[Byte] =
    if (typeName == PrimitiveTypeName.BINARY) new Array[Byte](256) else null

  private[this] var binSize: Int = 0
  private[this] var size: Int = 0
  private[this] var pos: Int = 0

  override private[columnar] def reset(column: ColumnReader): Unit =
    this.column = column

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
      // At the end of the column chunk, the repetition level is 0.
    } while (column.getCurrentRepetitionLevel != 0)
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
