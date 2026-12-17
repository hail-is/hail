package is.hail.io.columnar

import is.hail.TestUtils._
import is.hail.backend.ExecuteContext
import is.hail.collection.FastSeq
import is.hail.types.virtual._
import is.hail.utils.Interval

import scala.jdk.CollectionConverters._

import java.util.regex.Pattern

import org.apache.arrow.vector.types.pojo.{ArrowType, Field, FieldType, Schema}
import org.apache.spark.sql.Row
import org.junit.jupiter.api.Test

class ColumnarFileTablesSuite {

  private def fixture(name: String): String = getTestResource(s"columnar/0.1/table/$name")

  private def manifest(name: String)(implicit ctx: ExecuteContext): ColumnarManifest =
    ColumnarManifest.read(ctx.fs, fixture(name))

  private def rowsFileTable(name: String)(implicit ctx: ExecuteContext): Schema =
    ColumnarFileSource.readArrowSchema(ctx.fs, s"${fixture(name)}/${manifest(name).rowsFileTable}")

  private def rowsSchema(name: String)(implicit ctx: ExecuteContext): Schema =
    manifest(name).rowsSchema

  private val mtFixture: String = getTestResource("columnar/0.1/matrix_table/missing_entries")

  private def mtManifest(implicit ctx: ExecuteContext): ColumnarManifest =
    ColumnarManifest.read(ctx.fs, mtFixture)

  private def mtFileTable(relPath: String)(implicit ctx: ExecuteContext): Schema =
    ColumnarFileSource.readArrowSchema(ctx.fs, s"$mtFixture/$relPath")

  private def colsFileTable(implicit ctx: ExecuteContext): Schema =
    mtFileTable(mtManifest.matrix.get.colsFileTable)

  private def entriesFileTable(implicit ctx: ExecuteContext): Schema =
    mtFileTable(mtManifest.matrix.get.entriesFileTable)

  private def withFields(schema: Schema)(f: Seq[Field] => Seq[Field]): Schema =
    new Schema(f(schema.getFields.asScala.toSeq).asJava)

  /** `schema` with field `name` replaced by one of the same name with `fieldType` and `children`.
    */
  private def retyped(
    schema: Schema,
    name: String,
    fieldType: FieldType,
    children: java.util.List[Field] = null,
  ): Schema =
    withFields(schema)(_.map(f =>
      if (f.getName == name) new Field(name, fieldType, children) else f
    ))

  private def without(schema: Schema, name: String): Schema =
    withFields(schema)(_.filter(_.getName != name))

  private val extra = new Field("extra", FieldType.nullable(new ArrowType.Int(32, true)), null)

  private def int(bits: Int): FieldType = FieldType.notNullable(new ArrowType.Int(bits, true))

  private def assertRejected(message: String)(check: => Unit): Unit =
    interceptFatal(Pattern.quote(message))(check)

  private def assertRowsRejected(
    table: Schema,
    rows: Schema,
    key: IndexedSeq[String],
    message: String,
  ): Unit =
    assertRejected(message)(ColumnarFileTables.checkRows(table, rows, key))

  @Test def testAcceptsTheFixturesRowsFileTables(implicit ctx: ExecuteContext): Unit = {
    ColumnarFileTables.checkRows(rowsFileTable("keyed"), rowsSchema("keyed"), FastSeq("idx"))
    ColumnarFileTables.checkRows(rowsFileTable("unkeyed"), rowsSchema("unkeyed"), FastSeq())
    ColumnarFileTables.checkRows(
      mtFileTable(mtManifest.rowsFileTable),
      mtManifest.rowsSchema,
      FastSeq("row_idx"),
    )
  }

  @Test def testRejectsBoundsInAnUnkeyedTable(implicit ctx: ExecuteContext): Unit =
    assertRowsRejected(
      rowsFileTable("keyed"),
      rowsSchema("keyed"),
      FastSeq(),
      "unkeyed rows file table: unexpected field 'start'",
    )

  @Test def testRejectsMissingBoundsInAKeyedTable(implicit ctx: ExecuteContext): Unit =
    assertRowsRejected(
      rowsFileTable("unkeyed"),
      rowsSchema("unkeyed"),
      FastSeq("idx"),
      "keyed rows file table: missing field 'start'",
    )

  @Test def testRejectsUnknownFields(implicit ctx: ExecuteContext): Unit = {
    assertRowsRejected(
      withFields(rowsFileTable("keyed"))(_ :+ extra),
      rowsSchema("keyed"),
      FastSeq("idx"),
      "unexpected field 'extra'",
    )
    assertRejected("columns file table: unexpected field 'extra'") {
      ColumnarFileTables.checkCols(withFields(colsFileTable)(_ :+ extra))
    }
    assertRejected("entries file table: unexpected field 'extra'") {
      ColumnarFileTables.checkEntries(withFields(entriesFileTable)(_ :+ extra))
    }
  }

  @Test def testRejectsBoundsOfAnotherTypeThanTheKey(implicit ctx: ExecuteContext): Unit = {
    // The `s` field of the keyed fixture is a string, and the bounds hold `idx`, an int32.
    val rows = withFields(rowsSchema("keyed"))(_.map { f =>
      if (f.getName == "s") new Field("idx", f.getFieldType, f.getChildren)
      else if (f.getName == "idx") new Field("s", f.getFieldType, f.getChildren)
      else f
    })
    assertRowsRejected(rowsFileTable("keyed"), rows, FastSeq("idx"), "field 'start'")
  }

  @Test def testRejectsAMistypedRowCount(implicit ctx: ExecuteContext): Unit =
    assertRowsRejected(
      retyped(rowsFileTable("keyed"), "row_count", int(32)),
      rowsSchema("keyed"),
      FastSeq("idx"),
      "field 'row_count' has the wrong type",
    )

  @Test def testRejectsARowsFileTableWithoutItsFile(implicit ctx: ExecuteContext): Unit =
    assertRowsRejected(
      without(rowsFileTable("keyed"), "file"),
      rowsSchema("keyed"),
      FastSeq("idx"),
      "missing field 'file'",
    )

  @Test def testAcceptsTheFixturesColumnsFileTable(implicit ctx: ExecuteContext): Unit =
    ColumnarFileTables.checkCols(colsFileTable)

  @Test def testRejectsAColumnsFileTableWithoutAField(implicit ctx: ExecuteContext): Unit =
    for (name <- Seq("block_index", "col_start", "col_count", "file"))
      assertRejected(s"columns file table: missing field '$name'") {
        ColumnarFileTables.checkCols(without(colsFileTable, name))
      }

  @Test def testRejectsAMistypedColumnCount(implicit ctx: ExecuteContext): Unit =
    assertRejected("field 'col_count' has the wrong type") {
      ColumnarFileTables.checkCols(retyped(colsFileTable, "col_count", int(64)))
    }

  @Test def testRejectsANullableColumnStart(implicit ctx: ExecuteContext): Unit =
    assertRejected("field 'col_start' has the wrong type") {
      ColumnarFileTables.checkCols(
        retyped(colsFileTable, "col_start", FieldType.nullable(new ArrowType.Int(32, true)))
      )
    }

  @Test def testAcceptsTheFixturesEntriesFileTable(implicit ctx: ExecuteContext): Unit =
    ColumnarFileTables.checkEntries(entriesFileTable)

  @Test def testRejectsAnEntriesFileTableWithoutAField(implicit ctx: ExecuteContext): Unit =
    for (name <- Seq("partition_index", "block_index", "file"))
      assertRejected(s"entries file table: missing field '$name'") {
        ColumnarFileTables.checkEntries(without(entriesFileTable, name))
      }

  @Test def testRejectsAnEntriesFileTableWithARowCount(implicit ctx: ExecuteContext): Unit =
    assertRejected("entries file table: unexpected field 'row_count'") {
      ColumnarFileTables.checkEntries(
        withFields(entriesFileTable)(_ :+ new Field("row_count", int(64), null))
      )
    }

  @Test def testRejectsANullableFile(implicit ctx: ExecuteContext): Unit = {
    val file = entriesFileTable.findField("file")
    assertRejected("field 'file' has the wrong type") {
      ColumnarFileTables.checkEntries(
        retyped(entriesFileTable, "file", FieldType.nullable(file.getType), file.getChildren)
      )
    }
  }

  @Test def testRejectsAFileThatIsNotAFileReference(implicit ctx: ExecuteContext): Unit =
    assertRejected("field 'file' has the wrong type") {
      ColumnarFileTables.checkEntries(
        retyped(entriesFileTable, "file", FieldType.notNullable(ArrowType.Utf8.INSTANCE))
      )
    }

  @Test def testKeyedPartitionerComesFromTheBounds(implicit ctx: ExecuteContext): Unit = {
    val reader = TableColumnarReader(ctx.fs, ctx.references, fixture("keyed"))
    assertEq(reader.partitionCounts, Some(FastSeq(3L, 3L)))
    val stage = reader.lower(ctx, reader.fullType)
    assertEq(stage.partitioner.kType, TStruct("idx" -> TInt32))
    assertEq(
      stage.partitioner.rangeBounds,
      FastSeq(
        Interval(Row(0), Row(2), includesStart = true, includesEnd = true),
        Interval(Row(3), Row(5), includesStart = true, includesEnd = true),
      ),
    )
    assertEq(stage.key, FastSeq("idx"))
    assert(reader.isDistinctlyKeyed)
  }

  @Test def testUnkeyedPartitionerHasOnePartitionPerRowFile(implicit ctx: ExecuteContext): Unit = {
    val reader = TableColumnarReader(ctx.fs, ctx.references, fixture("unkeyed"))
    assertEq(reader.partitionCounts, Some(FastSeq(3L, 3L)))
    val stage = reader.lower(ctx, reader.fullType)
    assertEq(stage.partitioner.kType, TStruct.empty)
    assertEq(stage.numPartitions, 2)
    assert(!reader.isDistinctlyKeyed)
  }

  @Test def testMatrixReaderReportsPartitionAndColumnCounts(implicit ctx: ExecuteContext): Unit = {
    val reader = MatrixColumnarReader(ctx.fs, ctx.references, mtFixture)
    assertEq(reader.partitionCounts, Some(FastSeq(3L, 3L)))
    assertEq(reader.columnCount, Some(4))
  }
}
