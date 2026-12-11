package is.hail.expr.ir

import is.hail.{ExecStrategy, HailFeatureFlags, ParameterizedTest}
import is.hail.ExecStrategy.ExecStrategy
import is.hail.TestUtils._
import is.hail.annotations.{RowSeq, SafeNDArray}
import is.hail.backend.ExecuteContext
import is.hail.collection.FastSeq
import is.hail.collection.implicits.toRichIterable
import is.hail.expr.Nat
import is.hail.expr.ir.TestUtils._
import is.hail.expr.ir.analyses.PartitionCounts
import is.hail.expr.ir.defs._
import is.hail.expr.ir.lowering.{
  DArrayLowering, ExecuteRelational, LowerTableIR, LoweringContext, Optimize,
}
import is.hail.methods.{ForceCountTable, NPartitionsTable}
import is.hail.rvd.RVDPartitioner
import is.hail.types.physical.{PCanonicalLocus, PInterval}
import is.hail.types.physical.LocusRepresentations.{references, withReference}
import is.hail.types.virtual._
import is.hail.utils._
import is.hail.variant.BuiltinLoci.tlocus
import is.hail.variant.Locus

import scala.collection.immutable.ArraySeq

import org.apache.spark.sql.Row
import org.junit.jupiter.api.Test
import org.scalatest.{Failed, Succeeded}

class TableIRSuite {

  implicit val execStrats: Set[ExecStrategy] =
    Set(ExecStrategy.Interpret, ExecStrategy.InterpretUnoptimized, ExecStrategy.LoweredJVMCompile)

  @Test def testRangeCount(implicit ctx: ExecuteContext): Unit = {
    val node1 = TableCount(TableRange(10, 2))
    val node2 = TableCount(TableRange(15, 5))
    val node = ApplyBinaryPrimOp(Add(), node1, node2)
    assertEvalsTo(node1, 10L)
    assertEvalsTo(node2, 15L)
    assertEvalsTo(node, 25L)
  }

  @Test def testForceCount(implicit ctx: ExecuteContext): Unit = {
    implicit val execStrats = ExecStrategy.interpretOnly
    val tableRangeSize = Int.MaxValue / 20
    val forceCountRange = TableToValueApply(TableRange(tableRangeSize, 2), ForceCountTable())
    assertEvalsTo(forceCountRange, tableRangeSize.toLong)
  }

  @Test def testRangeRead(implicit ctx: ExecuteContext): Unit = {
    implicit val execStrats = ExecStrategy.lowering
    val original = TableKeyBy(
      TableMapGlobals(TableRange(10, 3), MakeStruct(FastSeq("foo" -> I32(57)))),
      FastSeq(),
    )

    val path = ctx.createTmpPath("test-range-read", "ht")
    val write = TableWrite(original, TableNativeWriter(path, overwrite = true))
    assertEvalsTo(write, ())
    val read = TableIR.read(ctx.fs, ctx.references, path, false, None)
    val droppedRows = TableIR.read(ctx.fs, ctx.references, path, true, None)

    val uids = for {
      (partSize, partIndex) <- partition(10, 3).zipWithIndex
      i <- 0 until partSize
    } yield RowSeq(partIndex.toLong, i.toLong)
    val expectedRows = (0 until 10).lazyZip(uids).map((i, uid) => RowSeq(i, uid))
    val expectedGlobals = RowSeq(57)

    assertEvalsTo(TableCollect(read), RowSeq(expectedRows, expectedGlobals))
    assertEvalsTo(TableCollect(droppedRows), RowSeq(FastSeq(), expectedGlobals))
  }

  @Test def testReadOfUncommittedPathFails(implicit ctx: ExecuteContext): Unit = {
    val path = ctx.createTmpPath("test-read-uncommitted", "ht")
    ctx.fs.mkDir(path)
    ctx.fs.touch(s"$path/metadata.json.gz")

    interceptFatal("write failed: file not found: .*/_SUCCESS") {
      TableIR.read(ctx.fs, ctx.references, path)
    }
  }

  @Test def testReadOfManifestRootPassesCommitCheck(implicit ctx: ExecuteContext): Unit = {
    val path = ctx.createTmpPath("test-read-manifest-root", "ht")
    ctx.fs.mkDir(path)
    ctx.fs.touch(s"$path/manifest.json")

    // The native reader cannot read this stub, but it must not be reported as a failed write.
    val failure = intercept[Exception](TableIR.read(ctx.fs, ctx.references, path))
    assert(!failure.getMessage.contains("write failed"), failure.getMessage)
  }

  @Test def testCountRead(implicit ctx: ExecuteContext): Unit = {
    implicit val execStrats = ExecStrategy.lowering
    val tir: TableIR =
      TableRead.native(ctx.fs, ctx.references, getTestResource("three_key.ht"))
    assertEvalsTo(TableCount(tir), 120L)
  }

  @Test def testRangeCollect(implicit ctx: ExecuteContext): Unit = {
    implicit val execStrats = Set(ExecStrategy.Interpret, ExecStrategy.InterpretUnoptimized)
    val t = TableRange(10, 2)
    val row = Ref(TableIR.rowName, t.typ.rowType)
    val node = collect(TableMapRows(t, InsertFields(row, FastSeq("x" -> GetField(row, "idx")))))
    assertEvalsTo(collect(t), RowSeq(ArraySeq.tabulate(10)(RowSeq(_)), RowSeq()))
    assertEvalsTo(node, RowSeq(ArraySeq.tabulate(10)(i => RowSeq(i, i)), RowSeq()))
  }

  @Test def testNestedRangeCollect(implicit ctx: ExecuteContext): Unit = {
    implicit val execStrats = ExecStrategy.allRelational

    val r = TableRange(2, 2)

    val tc = GetField(collect(TableRange(2, 2)), "rows")
    val m = TableMapRows(
      TableRange(2, 2),
      InsertFields(Ref(TableIR.rowName, r.typ.rowType), FastSeq("collected" -> tc)),
    )
    assertEvalsTo(
      collect(m),
      RowSeq(
        FastSeq(
          RowSeq(0, FastSeq(RowSeq(0), RowSeq(1))),
          RowSeq(1, FastSeq(RowSeq(0), RowSeq(1))),
        ),
        RowSeq(),
      ),
    )
  }

  @Test def testRangeSum(implicit ctx: ExecuteContext): Unit = {
    implicit val execStrats = ExecStrategy.interpretOnly
    val t = TableRange(10, 2)
    val row = Ref(TableIR.rowName, t.typ.rowType)
    val node = collect(TableMapRows(
      t,
      InsertFields(
        row,
        FastSeq("sum" -> ApplyScanOp(Sum())(Cast(GetField(row, "idx"), TInt64))),
      ),
    ))
    assertEvalsTo(
      node,
      RowSeq(ArraySeq.tabulate(10)(i => RowSeq(i, ArraySeq.range(0, i).sum.toLong)), RowSeq()),
    )
  }

  @Test def testGetGlobals(implicit ctx: ExecuteContext): Unit = {
    implicit val execStrats = Set(ExecStrategy.Interpret, ExecStrategy.InterpretUnoptimized)
    val t = TableRange(10, 2)
    val newGlobals =
      InsertFields(Ref(TableIR.globalName, t.typ.globalType), FastSeq("x" -> collect(t)))
    val node = TableGetGlobals(TableMapGlobals(t, newGlobals))
    assertEvalsTo(node, RowSeq(RowSeq(ArraySeq.tabulate(10)(i => RowSeq(i)), RowSeq())))
  }

  @Test def testCollectGlobals(implicit ctx: ExecuteContext): Unit = {
    implicit val execStrats = Set(ExecStrategy.Interpret, ExecStrategy.InterpretUnoptimized)
    val t = TableRange(10, 2)
    val newGlobals =
      InsertFields(Ref(TableIR.globalName, t.typ.globalType), FastSeq("x" -> collect(t)))
    val node = TableMapRows(
      TableMapGlobals(t, newGlobals),
      InsertFields(
        Ref(TableIR.rowName, t.typ.rowType),
        FastSeq("x" -> GetField(Ref(TableIR.globalName, newGlobals.typ), "x")),
      ),
    )

    val collectedT = RowSeq(ArraySeq.tabulate(10)(i => RowSeq(i)), RowSeq())
    val expected = ArraySeq.tabulate(10)(i => RowSeq(i, collectedT))

    assertEvalsTo(collect(node), RowSeq(expected, RowSeq(collectedT)))
  }

  @Test def testRangeExplode(implicit ctx: ExecuteContext): Unit = {
    implicit val execStrats = Set(ExecStrategy.Interpret, ExecStrategy.InterpretUnoptimized)
    val t = TableRange(10, 2)
    val row = Ref(TableIR.rowName, t.typ.rowType)

    val t2 = TableMapRows(
      t,
      InsertFields(row, FastSeq("x" -> ToArray(StreamRange(0, GetField(row, "idx"), 1)))),
    )
    val node = TableExplode(t2, FastSeq("x"))
    val expected = ArraySeq.range(0, 10).flatMap(i => ArraySeq.range(0, i).map(RowSeq(i, _)))
    assertEvalsTo(collect(node), RowSeq(expected, RowSeq()))

    val t3 = TableMapRows(
      t,
      InsertFields(
        row,
        FastSeq("x" ->
          MakeStruct(FastSeq("y" -> ToArray(StreamRange(0, GetField(row, "idx"), 1))))),
      ),
    )
    val node2 = TableExplode(t3, FastSeq("x", "y"))
    val expected2 =
      ArraySeq.range(0, 10).flatMap(i => ArraySeq.range(0, i).map(j => RowSeq(i, RowSeq(j))))
    assertEvalsTo(collect(node2), RowSeq(expected2, RowSeq()))
  }

  @Test def testFilter(implicit ctx: ExecuteContext): Unit = {
    implicit val execStrats = Set(ExecStrategy.Interpret, ExecStrategy.InterpretUnoptimized)
    val t = TableRange(10, 2)
    val node = TableFilter(
      TableMapGlobals(
        t,
        MakeStruct(FastSeq("x" -> GetField(ArrayRef(GetField(collect(t), "rows"), 4), "idx"))),
      ),
      ApplyComparisonOp(
        EQ,
        GetField(Ref(TableIR.rowName, t.typ.rowType), "idx"),
        GetField(Ref(TableIR.globalName, TStruct("x" -> TInt32)), "x"),
      ),
    )

    val expected = ArraySeq.tabulate(10)(RowSeq(_)).filter(_.get(0) == 4)

    assertEvalsTo(collect(node), RowSeq(expected, RowSeq(4)))
  }

  @Test def testFilterIntervals(implicit ctx: ExecuteContext): Unit = {
    implicit val execStrats = ExecStrategy.allRelational

    def assertFilterIntervals(
      intervals: IndexedSeq[Interval],
      keep: Boolean,
      expected: IndexedSeq[Int],
    ): Unit = {
      var t: TableIR = TableRange(10, 5)
      t = TableFilterIntervals(
        t,
        intervals.map(i =>
          Interval(RowSeq(i.start), RowSeq(i.end), i.includesStart, i.includesEnd)
        ),
        keep,
      )
      assertEvalsTo(GetField(collect(t), "rows"), expected.map(RowSeq(_)))
    }

    assertFilterIntervals(
      FastSeq(Interval(0, 5, true, false)),
      true,
      FastSeq(0, 1, 2, 3, 4),
    )

    assertFilterIntervals(
      FastSeq(Interval(0, 5, true, false)),
      false,
      FastSeq(5, 6, 7, 8, 9),
    )

    assertFilterIntervals(
      FastSeq(),
      true,
      FastSeq(),
    )

    assertFilterIntervals(
      FastSeq(),
      false,
      FastSeq(0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    )

    assertFilterIntervals(
      FastSeq(),
      true,
      FastSeq(),
    )

    assertFilterIntervals(
      FastSeq(
        Interval(0, 5, true, false),
        Interval(1, 6, false, true),
        Interval(8, 9, true, false),
      ),
      false,
      FastSeq(7, 9),
    )

    assertFilterIntervals(
      FastSeq(
        Interval(0, 5, true, false),
        Interval(1, 6, false, true),
        Interval(8, 9, true, false),
      ),
      true,
      FastSeq(0, 1, 2, 3, 4, 5, 6, 8),
    )
  }

  @Test def testTableMapWithLiterals(implicit ctx: ExecuteContext): Unit = {
    implicit val execStrats = Set(ExecStrategy.Interpret, ExecStrategy.InterpretUnoptimized)
    val t = TableRange(10, 2)
    val node = TableMapRows(
      t,
      InsertFields(
        Ref(TableIR.rowName, t.typ.rowType),
        FastSeq(
          "a" -> Str("foo"),
          "b" -> Literal(TTuple(TInt32, TString), RowSeq(1, "hello")),
        ),
      ),
    )

    val expected = ArraySeq.tabulate(10)(RowSeq(_, "foo", RowSeq(1, "hello")))
    assertEvalsTo(collect(node), RowSeq(expected, RowSeq()))
  }

  @Test def testScanCountBehavesLikeIndex(implicit ctx: ExecuteContext): Unit = {
    implicit val execStrats = ExecStrategy.interpretOnly
    val t = rangeKT
    val oldRow = Ref(TableIR.rowName, t.typ.rowType)

    val newRow = InsertFields(oldRow, FastSeq("idx2" -> IRScanCount))
    val newTable = TableMapRows(t, newRow)
    val expected = ArraySeq.tabulate(20)(i => RowSeq(i, i.toLong))
    assertEvalsTo(
      ArraySort(
        ToStream(TableAggregate(newTable, IRAggCollect(Ref(TableIR.rowName, newRow.typ)))),
        True(),
      ),
      expected,
    )
  }

  @Test def testScanCollectBehavesLikeRange(implicit ctx: ExecuteContext): Unit = {
    implicit val execStrats = ExecStrategy.interpretOnly
    val t = rangeKT
    val oldRow = Ref(TableIR.rowName, t.typ.rowType)

    val newRow = InsertFields(oldRow, FastSeq("range" -> IRScanCollect(GetField(oldRow, "idx"))))
    val newTable = TableMapRows(t, newRow)

    val expected = ArraySeq.tabulate(20)(i => RowSeq(i, ArraySeq.range(0, i)))
    assertEvalsTo(
      ArraySort(
        ToStream(TableAggregate(newTable, IRAggCollect(Ref(TableIR.rowName, newRow.typ)))),
        True(),
      ),
      expected,
    )
  }

  val rowType = TStruct(("A", TInt32), ("B", TInt32), ("C", TInt32))

  val joinedType =
    TStruct(("A", TInt32), ("B", TInt32), ("C", TInt32), ("B_1", TInt32), ("C_1", TInt32))

  val kType = TStruct(("A", TInt32), ("B", TInt32))

  val leftData = FastSeq(
    (3, 1, -1),
    (3, 2, -1),
    (11, 1, -1),
    (11, 2, -1),
    (16, 1, -1),
    (16, 2, -1),
    (17, 1, -1),
    (17, 2, -1),
    (22, 1, -1),
    (22, 2, -1),
    (23, 1, -1),
    (23, 2, -1),
    (26, 1, -1),
    (26, 2, -1),
    (27, 1, -1),
    (27, 2, -1),
    (32, 1, -1),
    (32, 2, -1),
    (33, 1, -1),
    (33, 2, -1),
    (36, 1, -1),
    (36, 2, -1),
    (37, 1, -1),
    (37, 2, -1),
  ).map(RowSeq.fromTuple)

  val rightData = FastSeq(
    (6, 1, 1),
    (6, 2, 1),
    (17, 1, 1),
    (17, 2, 1),
    (18, 1, 1),
    (18, 2, 1),
    (21, 1, 1),
    (21, 2, 1),
    (22, 1, 1),
    (22, 2, 1),
    (27, 1, 1),
    (27, 2, 1),
    (28, 1, 1),
    (28, 2, 1),
    (31, 1, 1),
    (31, 2, 1),
    (32, 1, 1),
    (32, 2, 1),
    (37, 1, 1),
    (37, 2, 1),
    (38, 1, 1),
    (38, 2, 1),
    (41, 1, 1),
    (41, 2, 1),
  ).map(RowSeq.fromTuple)

  val expectedUnion = ArraySeq(
    (3, 1, -1),
    (3, 2, -1),
    (6, 1, 1),
    (6, 2, 1),
    (11, 1, -1),
    (11, 2, -1),
    (16, 1, -1),
    (16, 2, -1),
    (17, 1, -1),
    (17, 1, 1),
    (17, 2, -1),
    (17, 2, 1),
    (18, 1, 1),
    (18, 2, 1),
    (21, 1, 1),
    (21, 2, 1),
    (22, 1, -1),
    (22, 1, 1),
    (22, 2, -1),
    (22, 2, 1),
    (23, 1, -1),
    (23, 2, -1),
    (26, 1, -1),
    (26, 2, -1),
    (27, 1, -1),
    (27, 1, 1),
    (27, 2, -1),
    (27, 2, 1),
    (28, 1, 1),
    (28, 2, 1),
    (31, 1, 1),
    (31, 2, 1),
    (32, 1, -1),
    (32, 1, 1),
    (32, 2, -1),
    (32, 2, 1),
    (33, 1, -1),
    (33, 2, -1),
    (36, 1, -1),
    (36, 2, -1),
    (37, 1, -1),
    (37, 1, 1),
    (37, 2, -1),
    (37, 2, 1),
    (38, 1, 1),
    (38, 2, 1),
    (41, 1, 1),
    (41, 2, 1),
  ).map(RowSeq.fromTuple)

  val expectedZipJoin = ArraySeq(
    (3, 1, FastSeq(RowSeq(-1), null)),
    (3, 2, FastSeq(RowSeq(-1), null)),
    (6, 1, FastSeq(null, RowSeq(1))),
    (6, 2, FastSeq(null, RowSeq(1))),
    (11, 1, FastSeq(RowSeq(-1), null)),
    (11, 2, FastSeq(RowSeq(-1), null)),
    (16, 1, FastSeq(RowSeq(-1), null)),
    (16, 2, FastSeq(RowSeq(-1), null)),
    (17, 1, FastSeq(RowSeq(-1), RowSeq(1))),
    (17, 2, FastSeq(RowSeq(-1), RowSeq(1))),
    (18, 1, FastSeq(null, RowSeq(1))),
    (18, 2, FastSeq(null, RowSeq(1))),
    (21, 1, FastSeq(null, RowSeq(1))),
    (21, 2, FastSeq(null, RowSeq(1))),
    (22, 1, FastSeq(RowSeq(-1), RowSeq(1))),
    (22, 2, FastSeq(RowSeq(-1), RowSeq(1))),
    (23, 1, FastSeq(RowSeq(-1), null)),
    (23, 2, FastSeq(RowSeq(-1), null)),
    (26, 1, FastSeq(RowSeq(-1), null)),
    (26, 2, FastSeq(RowSeq(-1), null)),
    (27, 1, FastSeq(RowSeq(-1), RowSeq(1))),
    (27, 2, FastSeq(RowSeq(-1), RowSeq(1))),
    (28, 1, FastSeq(null, RowSeq(1))),
    (28, 2, FastSeq(null, RowSeq(1))),
    (31, 1, FastSeq(null, RowSeq(1))),
    (31, 2, FastSeq(null, RowSeq(1))),
    (32, 1, FastSeq(RowSeq(-1), RowSeq(1))),
    (32, 2, FastSeq(RowSeq(-1), RowSeq(1))),
    (33, 1, FastSeq(RowSeq(-1), null)),
    (33, 2, FastSeq(RowSeq(-1), null)),
    (36, 1, FastSeq(RowSeq(-1), null)),
    (36, 2, FastSeq(RowSeq(-1), null)),
    (37, 1, FastSeq(RowSeq(-1), RowSeq(1))),
    (37, 2, FastSeq(RowSeq(-1), RowSeq(1))),
    (38, 1, FastSeq(null, RowSeq(1))),
    (38, 2, FastSeq(null, RowSeq(1))),
    (41, 1, FastSeq(null, RowSeq(1))),
    (41, 2, FastSeq(null, RowSeq(1))),
  ).map(RowSeq.fromTuple)

  val expectedOuterJoin = ArraySeq(
    (3, 1, -1, null, null),
    (3, 2, -1, null, null),
    (6, null, null, 1, 1),
    (6, null, null, 2, 1),
    (11, 1, -1, null, null),
    (11, 2, -1, null, null),
    (16, 1, -1, null, null),
    (16, 2, -1, null, null),
    (17, 1, -1, 1, 1),
    (17, 1, -1, 2, 1),
    (17, 2, -1, 1, 1),
    (17, 2, -1, 2, 1),
    (18, null, null, 1, 1),
    (18, null, null, 2, 1),
    (21, null, null, 1, 1),
    (21, null, null, 2, 1),
    (22, 1, -1, 1, 1),
    (22, 1, -1, 2, 1),
    (22, 2, -1, 1, 1),
    (22, 2, -1, 2, 1),
    (23, 1, -1, null, null),
    (23, 2, -1, null, null),
    (26, 1, -1, null, null),
    (26, 2, -1, null, null),
    (27, 1, -1, 1, 1),
    (27, 1, -1, 2, 1),
    (27, 2, -1, 1, 1),
    (27, 2, -1, 2, 1),
    (28, null, null, 1, 1),
    (28, null, null, 2, 1),
    (31, null, null, 1, 1),
    (31, null, null, 2, 1),
    (32, 1, -1, 1, 1),
    (32, 1, -1, 2, 1),
    (32, 2, -1, 1, 1),
    (32, 2, -1, 2, 1),
    (33, 1, -1, null, null),
    (33, 2, -1, null, null),
    (36, 1, -1, null, null),
    (36, 2, -1, null, null),
    (37, 1, -1, 1, 1),
    (37, 1, -1, 2, 1),
    (37, 2, -1, 1, 1),
    (37, 2, -1, 2, 1),
    (38, null, null, 1, 1),
    (38, null, null, 2, 1),
    (41, null, null, 1, 1),
    (41, null, null, 2, 1),
  ).map(RowSeq.fromTuple)

  val joinTypes = ArraySeq(
    ("outer", (row: Row) => true),
    ("left", (row: Row) => !row.isNullAt(1)),
    ("right", (row: Row) => !row.isNullAt(3)),
    ("inner", (row: Row) => !row.isNullAt(1) && !row.isNullAt(3)),
  )

  def testTableJoin() = {
    val defaultLParts = 2
    val defaultRParts = 2
    val defaultLeftProject = Set(1, 2)
    val defaultRightProject = Set(1, 2)

    val ab = ArraySeq.newBuilder[(Int, Int, String, Row => Boolean, Set[Int], Set[Int])]
    for ((j, p) <- joinTypes) {
      for {
        lParts <- Array[Integer](1, 2, 3)
        rParts <- Array[Integer](1, 2, 3)
      }
        ab += ((lParts, rParts, j, p, defaultLeftProject, defaultRightProject))

      for {
        leftProject <- Seq[Set[Int]](Set(), Set(1), Set(2), Set(1, 2))
        rightProject <- Seq[Set[Int]](Set(), Set(1), Set(2), Set(1, 2))
        if !leftProject.contains(1) || rightProject.contains(1)
      }
        ab += ((defaultLParts, defaultRParts, j, p, leftProject, rightProject))
    }
    ab.result()
  }

  @ParameterizedTest
  def testTableJoin(
    lParts: Int,
    rParts: Int,
    joinType: String,
    pred: Row => Boolean,
    leftProject: Set[Int],
    rightProject: Set[Int],
  )(implicit ctx: ExecuteContext
  ): Unit = {
    val (leftType, leftProjectF) = rowType.filter(f => !leftProject.contains(f.index))
    val left = TableKeyBy(
      TableParallelize(
        Literal(
          TStruct("rows" -> TArray(leftType), "global" -> TStruct.empty),
          RowSeq(leftData.map(leftProjectF.asInstanceOf[Row => Row]), RowSeq()),
        ),
        Some(lParts),
      ),
      if (!leftProject.contains(1)) FastSeq("A", "B") else FastSeq("A"),
    )

    val (rightType, rightProjectF) = rowType.filter(f => !rightProject.contains(f.index))
    val right = TableKeyBy(
      TableParallelize(
        Literal(
          TStruct("rows" -> TArray(rightType), "global" -> TStruct.empty),
          RowSeq(rightData.map(rightProjectF.asInstanceOf[Row => Row]), RowSeq()),
        ),
        Some(rParts),
      ),
      if (!rightProject.contains(1)) FastSeq("A", "B") else FastSeq("A"),
    )

    val (_, joinProjectF) =
      joinedType.filter(f => !leftProject.contains(f.index) && !rightProject.contains(f.index - 2))
    val joined = collect(
      TableJoin(
        left,
        TableRename(
          right,
          Array("A", "B", "C")
            .filter(right.typ.rowType.hasField)
            .map(a => a -> (a + "_"))
            .toMap,
          Map.empty,
        ),
        joinType,
        1,
      )
    )

    assertEvalsTo(joined, RowSeq(expectedOuterJoin.filter(pred).map(joinProjectF), RowSeq()))
  }

  def unionData() =
    for {
      lParts <- ArraySeq[Int](1, 2, 3)
      rParts <- ArraySeq[Int](1, 2, 3)
    } yield (lParts, rParts)

  @ParameterizedTest("unionData")
  def testTableUnion(lParts: Int, rParts: Int)(implicit ctx: ExecuteContext): Unit = {
    val left = TableKeyBy(
      TableParallelize(
        Literal(
          TStruct("rows" -> TArray(rowType), "global" -> TStruct.empty),
          RowSeq(leftData, RowSeq()),
        ),
        Some(lParts),
      ),
      FastSeq("A", "B"),
    )

    val right = TableKeyBy(
      TableParallelize(
        Literal(
          TStruct("rows" -> TArray(rowType), "global" -> TStruct.empty),
          RowSeq(rightData, RowSeq()),
        ),
        Some(rParts),
      ),
      FastSeq("A", "B"),
    )

    val merged = collect(TableUnion(FastSeq(left, right)))

    assertEvalsTo(merged, RowSeq(expectedUnion, RowSeq()))
  }

  @ParameterizedTest("unionData")
  def testTableMultiWayZipJoin(lParts: Int, rParts: Int)(implicit ctx: ExecuteContext): Unit = {
    implicit val execStrats = Set(ExecStrategy.LoweredJVMCompile)
    val left = TableKeyBy(
      TableParallelize(
        Literal(
          TStruct("rows" -> TArray(rowType), "global" -> TStruct.empty),
          RowSeq(leftData, RowSeq()),
        ),
        Some(lParts),
      ),
      FastSeq("A", "B"),
    )

    val right = TableKeyBy(
      TableParallelize(
        Literal(
          TStruct("rows" -> TArray(rowType), "global" -> TStruct.empty),
          RowSeq(rightData, RowSeq()),
        ),
        Some(rParts),
      ),
      FastSeq("A", "B"),
    )

    val merged = collect(TableMultiWayZipJoin(FastSeq(left, right), "row", "global"))

    assertEvalsTo(merged, RowSeq(expectedZipJoin, RowSeq(FastSeq(RowSeq(), RowSeq()))))
  }

  // Catches a bug in the partitioner created by the importer.
  @Test def testTableJoinOfImport(implicit ctx: ExecuteContext): Unit = {
    val mnr = MatrixNativeReader(ctx.fs, ctx.references, getTestResource("sample.vcf.mt"))
    val mt2 = MatrixRead(mnr.fullMatrixType, false, false, mnr)
    val t2 = MatrixRowsTable(mt2)
    val mt = importVCF(getTestResource("sample.vcf"))
    var t: TableIR = MatrixRowsTable(mt)
    t = TableMapRows(
      t,
      SelectFields(Ref(TableIR.rowName, t.typ.rowType), FastSeq("locus", "alleles")),
    )
    val join: TableIR = TableJoin(t, t2, "inner", 2)
    assertEvalsTo(TableCount(join), 346L)
  }

  @Test def testNativeReaderWithOverlappingPartitions(implicit ctx: ExecuteContext): Unit = {
    val path = getTestResource("sample.vcf-20-partitions-with-overlap.mt/rows")
    // i1 overlaps the first two partitions
    val i1 = Interval(RowSeq(Locus("20", 10200000)), RowSeq(Locus("20", 10500000)), true, true)

    def test(filterIntervals: Boolean, expectedNParts: Int): Unit = {
      val opts = NativeReaderOptions(FastSeq(i1), tlocus("GRCh37"), filterIntervals)
      val tr = TableNativeReader(
        ctx.fs,
        ctx.references,
        TableNativeReaderParameters(path, Some(opts)),
      )
      val tir = TableRead(tr.fullTypeWithoutUIDs, false, tr)
      val nParts = TableToValueApply(tir, NPartitionsTable())
      val count = TableToValueApply(tir, ForceCountTable())
      assertEvalsTo(nParts, expectedNParts)
      assertEvalsTo(count, 20L)
    }

    test(false, 1)
    test(true, 2)
  }

  @Test def testTableKeyBy(implicit ctx: ExecuteContext): Unit = {
    implicit val execStrats = ExecStrategy.interpretOnly
    val data = ArraySeq(ArraySeq("A", 1), ArraySeq("A", 2), ArraySeq("B", 1))
    val rdd = ctx.backend.asSpark.sc.parallelize(data.map(RowSeq.fromSeq(_)))
    val signature = TStruct(("field1", TString), ("field2", TInt32))
    val keyNames = FastSeq("field1", "field2")
    val tt = TableType(rowType = signature, key = keyNames, globalType = TStruct.empty)
    val base = TableLiteral(
      TableValue(ctx, tt.rowType, tt.key, rdd),
      ctx.theHailClassLoader,
    )

    /* construct the table with a longer key, then copy the table to shorten the key in type, but
     * not rvd */
    val distinctCount = TableCount(TableDistinct(TableLiteral(
      tt.copy(key = FastSeq("field1")),
      base.rvd,
      base.enc,
      base.encodedGlobals,
    )))
    assertEvalsTo(distinctCount, 2L)
  }

  @Test def testTableKeyByLowering(implicit ctx: ExecuteContext): Unit = {
    implicit val execStrats = ExecStrategy.lowering
    val t = TStruct(
      "rows" -> TArray(TStruct("a" -> TInt32, "b" -> TString)),
      "global" -> TStruct("x" -> TString),
    )
    val length = 10
    val value = RowSeq(FastSeq(0 until length: _*).map(i => RowSeq(0, "row" + i)), RowSeq("global"))

    val par = TableParallelize(Literal(t, value))

    val keyed = TableKeyBy(par, IndexedSeq("a"), false)
    assertEvalsTo(TableCount(keyed), length.toLong)
  }

  @Test def testTableParallelize(implicit ctx: ExecuteContext): Unit = {
    implicit val execStrats = ExecStrategy.allRelational
    val t = TStruct(
      "rows" -> TArray(TStruct("a" -> TInt32, "b" -> TString)),
      "global" -> TStruct("x" -> TString),
    )
    Array(1, 10, 17, 34, 103).foreach { length =>
      val value =
        RowSeq(FastSeq(0 until length: _*).map(i => RowSeq(i, "row" + i)), RowSeq("global"))
      assertEvalsTo(
        collectNoKey(
          TableParallelize(
            Literal(
              t,
              value,
            )
          )
        ),
        value,
      )
    }
  }

  @Test def testTableParallelizeCount(implicit ctx: ExecuteContext): Unit = {
    implicit val execStrats: Set[ExecStrategy] = ExecStrategy.allRelational
    val t = TStruct(
      "rows" -> TArray(TStruct("a" -> TInt32, "b" -> TString)),
      "global" -> TStruct("x" -> TString),
    )
    val value = RowSeq(FastSeq(RowSeq(0, "row1"), RowSeq(1, "row2")), RowSeq("glob"))

    assertEvalsTo(
      TableCount(
        TableParallelize(
          Literal(
            t,
            value,
          )
        )
      ),
      2L,
    )
  }

  def testHeadAndTailRunChildLetsOnce(): ArraySeq[TableIR] = {
    val mapped = TableRange(10, 3).mapGlobals((_, _) => makestruct("n" -> ApplyAggOp(Count())()))
    ArraySeq(TableHead(mapped, 3L), TableTail(mapped, 3L))
  }

  @ParameterizedTest
  def testHeadAndTailRunChildLetsOnce(ir: TableIR)(implicit ctx: ExecuteContext): Unit = {
    val stage = LowerTableIR.applyTable(ir, DArrayLowering.All, LoweringContext(ctx, ir))

    val jobs =
      stage.letBindings.flatMap { case (_, v) =>
        IRTraversal.preOrder(v).filter(_.isInstanceOf[CollectDistributedArray])
      }

    assert(jobs.isEmpty)
    assertEvalsTo(collect(ir).get("global"), RowSeq(10L))
  }

  @Test def testTableHead(implicit ctx: ExecuteContext): Unit = {
    val t = TStruct(
      "rows" -> TArray(TStruct("a" -> TInt32, "b" -> TString)),
      "global" -> TStruct("x" -> TString),
    )
    def makeData(length: Int): Row =
      RowSeq(FastSeq(0 until length: _*).map(i => RowSeq(i, "row" + i)), RowSeq("global"))
    val numRowsToTakeArray = Array(0, 4, 7, 12)
    val numInitialPartitionsArray = Array(1, 2, 6, 10, 13)
    val initialDataLength = 10
    val initialData = makeData(initialDataLength)

    numRowsToTakeArray.foreach { howManyRowsToTake =>
      val headData = makeData(Math.min(howManyRowsToTake, initialDataLength))
      numInitialPartitionsArray.foreach { howManyInitialPartitions =>
        assertEvalsTo(
          collectNoKey(
            TableHead(
              TableParallelize(
                Literal(t, initialData),
                Some(howManyInitialPartitions),
              ),
              howManyRowsToTake.toLong,
            )
          ),
          headData,
        )
      }
    }
  }

  @Test def testTableTail(implicit ctx: ExecuteContext): Unit = {
    val t = TStruct(
      "rows" -> TArray(TStruct("a" -> TInt32, "b" -> TString)),
      "global" -> TStruct("x" -> TString),
    )
    val numRowsToTakeArray = Array(0, 2, 7, 10, 12)
    val numInitialPartitionsArray = Array(1, 3, 6, 10, 13)
    val initialDataLength = 10
    def makeData(length: Int): Row =
      RowSeq(
        FastSeq((initialDataLength - length) until initialDataLength: _*).map(i =>
          RowSeq(i, "row" + i)
        ),
        RowSeq("global"),
      )
    val initialData = makeData(initialDataLength)

    numRowsToTakeArray.foreach { howManyRowsToTake =>
      val headData = makeData(Math.min(howManyRowsToTake, initialDataLength))
      numInitialPartitionsArray.foreach { howManyInitialPartitions =>
        assertEvalsTo(
          collectNoKey(
            TableTail(
              TableParallelize(
                Literal(t, initialData),
                Some(howManyInitialPartitions),
              ),
              howManyRowsToTake.toLong,
            )
          ),
          headData,
        )
      }
    }
  }

  @Test def testShuffleAndJoinDoesntMemoryLeak(implicit ctx: ExecuteContext): Unit = {
    implicit val execStrats = Set(ExecStrategy.LoweredJVMCompile, ExecStrategy.Interpret)
    val row = Ref(TableIR.rowName, TStruct("idx" -> TInt32))
    val t1 = TableRename(TableRange(1, 1), Map("idx" -> "idx_"), Map.empty)
    val t2 =
      TableKeyBy(
        TableMapRows(
          TableRange(50000, 1),
          InsertFields(row, FastSeq("k" -> (I32(49999) - GetField(row, "idx")))),
        ),
        FastSeq("k"),
      )

    assertEvalsTo(TableCount(TableJoin(t1, t2, "left")), 1L)
  }

  @Test def testTableRename(implicit ctx: ExecuteContext): Unit = {
    implicit val execStrats = ExecStrategy.lowering
    val t = TStruct(
      "rows" -> TArray(TStruct("a" -> TInt32, "b" -> TString)),
      "global" -> TStruct(("x", TString), ("y", TInt32)),
    )
    val value =
      RowSeq(FastSeq(0 until 10: _*).map(i => RowSeq(i, "row" + i)), RowSeq("globalVal", 3))
    val adjustedValue =
      RowSeq(FastSeq(0 until 10: _*).map(i => RowSeq(i + 3, "row" + i)), RowSeq("globalVal", 3))

    val renameIR =
      TableRename(
        TableParallelize(
          Literal(
            t,
            value,
          )
        ),
        Map[String, String]("a" -> "c"),
        Map[String, String]("y" -> "z"),
      )

    val newRow = MakeStruct(FastSeq(
      (
        "foo",
        GetField(Ref(TableIR.rowName, renameIR.typ.rowType), "c") + GetField(
          Ref(TableIR.globalName, TStruct(("x", TString), ("z", TInt32))),
          "z",
        ),
      ),
      ("bar", GetField(Ref(TableIR.rowName, renameIR.typ.rowType), "b")),
    ))
    val mapped = TableMapRows(renameIR, newRow)

    assertEvalsTo(
      collectNoKey(
        mapped
      ),
      adjustedValue,
    )
  }

  @Test def testTableMapGlobals(implicit ctx: ExecuteContext): Unit = {
    val t = TStruct(
      "rows" -> TArray(TStruct("a" -> TInt32, "b" -> TString)),
      "global" -> TStruct("x" -> TString),
    )
    val innerRowRef = Ref(TableIR.rowName, t.field("rows").typ.asInstanceOf[TArray].elementType)
    val innerGlobalRef = Ref(TableIR.globalName, t.field("global").typ)
    val length = 10
    val value = RowSeq(FastSeq(0 until length: _*).map(i => RowSeq(i, "row" + i)), RowSeq("global"))
    val modifedValue =
      RowSeq(FastSeq(0 until length: _*).map(i => RowSeq(i, "global")), RowSeq("newGlobals"))
    assertEvalsTo(
      collectNoKey(
        TableMapGlobals(
          TableMapRows(
            TableParallelize(
              Literal(
                t,
                value,
              )
            ),
            MakeStruct(FastSeq(
              "a" -> GetField(innerRowRef, "a"),
              "b" -> GetField(innerGlobalRef, "x"),
            )),
          ),
          MakeStruct(FastSeq("x" -> Str("newGlobals"))),
        )
      ),
      modifedValue,
    )
  }

  def testTableMapGlobalsAggregation(implicit ctx: ExecuteContext) = {
    def count = ApplyAggOp(Count())()
    val rows = FastSeq(0 until 5: _*).map(RowSeq(_))

    val tt = TableType(
      rowType = TStruct("field1" -> TString, "field2" -> TInt32),
      key = FastSeq("field1", "field2"),
      globalType = TStruct.empty,
    )
    val data = FastSeq(RowSeq("A", 1), RowSeq("A", 2), RowSeq("B", 1))
    val rdd = ctx.backend.asSpark.sc.parallelize(data)
    val base = TableLiteral(TableValue(ctx, tt.rowType, tt.key, rdd), ctx.theHailClassLoader)
    // keyed by field1, but its RVD is keyed by field1 and field2
    val prefixKeyed =
      TableLiteral(tt.copy(key = FastSeq("field1")), base.rvd, base.enc, base.encodedGlobals)

    FastSeq(
      (
        TableRange(5, 2)
          .mapGlobals((_, row) => makestruct("sum" -> ApplyAggOp(Sum())(row.get("idx").toL)))
          .keyBy(FastSeq())
          .collect,
        RowSeq(rows, RowSeq(10L)),
      ),
      (
        TableDistinct(prefixKeyed.mapGlobals((_, _) => makestruct("n" -> count)))
          .keyBy(FastSeq())
          .collect,
        RowSeq(FastSeq(RowSeq("A", 1), RowSeq("B", 1)), RowSeq(3L)),
      ),
      (
        TableRange(5, 2)
          .mapGlobals((_, _) =>
            If(count > I64(0), makestruct("n" -> count), NA(TStruct("n" -> TInt64)))
          )
          .keyBy(FastSeq())
          .collect,
        RowSeq(rows, RowSeq(5L)),
      ),
    )
  }

  @ParameterizedTest
  def testTableMapGlobalsAggregation(ir: IR, expected: Row)(implicit ctx: ExecuteContext): Unit =
    assertEvalsTo(ir, expected)

  @Test def testTableMapGlobalsOptionalTypeExecuteRelational(implicit ctx: ExecuteContext): Unit = {
    def count = ApplyAggOp(Count())()
    val table = TableRange(5, 2).mapGlobals((_, _) =>
      If(count > I64(0), makestruct("n" -> count), NA(TStruct("n" -> TInt64)))
    )
    val value = ExecuteRelational(LoweringContext(ctx, table), table).asTableValue(ctx)
    assert(value.globals.safeJavaValue == Row(5L))
  }

  @Test def testTableMapGlobalsKeepsRVDExecuteRelational(implicit ctx: ExecuteContext): Unit = {
    val range = TableRange(5, 2)
    val child = ExecuteRelational(LoweringContext(ctx, range), range).asTableValue(ctx)
    val table = TableLiteral(child, ctx.theHailClassLoader)
      .mapGlobals((_, _) => makestruct("n" -> I32(1)))
    val mapped = ExecuteRelational(LoweringContext(ctx, table), table).asTableValue(ctx)
    assert(mapped.rvd eq child.rvd)
    assert(mapped.globals.safeJavaValue == Row(1))
  }

  @Test def testTableWrite(implicit ctx: ExecuteContext): Unit = {
    val table = TableRange(5, 4)
    val path = ctx.createTmpPath("test-table-write", "ht")
    Interpret[Unit](ctx, TableWrite(table, TableNativeWriter(path)))
    val before = ExecuteRelational(LoweringContext(ctx, table), table).asTableValue(ctx)
    val read = TableIR.read(ctx.fs, ctx.references, path, requestedType = Some(table.typ))
    assert(read.isDistinctlyKeyed)
    val after = unoptimized(Interpret(read, _))
    assert(before.globals.javaValue == after.globals.javaValue)
    assert(before.rdd.collect().toFastSeq == after.rdd.collect().toFastSeq)
  }

  // Unstable encodings encode loci as integers, which decode to packed loci.
  @Test def testNativeWriteReadLoci(implicit ctx: ExecuteContext): Unit = {
    implicit val execStrats = ExecStrategy.lowering

    def withUnstableEncodingsIf[A](
      unstable: Boolean
    )(
      f: ExecuteContext => A
    )(implicit ctx: ExecuteContext
    ): A =
      if (unstable) withUnstableEncodings(f) else withStableEncodings(f)

    for (rg <- references)
      withReference(rg) { implicit ctx =>
        val tl = TLocus(rg)
        val rowType = TStruct(
          "locus" -> tl,
          "interval" -> TInterval(tl),
          "loci" -> TArray(tl),
          "set" -> TSet(tl),
          "dict" -> TDict(tl, TInt32),
          "nested" -> TStruct("l" -> tl, "i" -> TInt32),
        )
        val globalType = TStruct("l" -> tl)

        val loci = ArraySeq.tabulate(12)(i => Locus(rg.contigs(i % 3), 12 - i))
        val rows = loci.zipWithIndex.map { case (l, i) =>
          if (i == 5) RowSeq(l, null, null, null, null, null)
          else RowSeq(
            l,
            Interval(l, Locus(l.contig, l.position + 1), true, i % 2 == 0),
            FastSeq(l, null, loci(0)),
            Set(l, loci(1)),
            Map(l -> i, loci(2) -> -i),
            RowSeq(l, i),
          )
        }
        val global = RowSeq(loci(7))
        val sortedRows = rows.sortBy { r =>
          val l = r.getAs[Locus](0)
          (rg.getContigIndex(l.contig), l.position)
        }

        val table = TableKeyBy(
          TableParallelize(
            Literal(
              TStruct("rows" -> TArray(rowType), "global" -> globalType),
              RowSeq(rows, global),
            ),
            Some(3),
          ),
          FastSeq("locus"),
        )

        for (writeUnstable <- FastSeq(false, true)) {
          val path = ctx.createTmpPath("test-native-write-read-loci", "ht")
          withUnstableEncodingsIf(writeUnstable) { implicit ctx =>
            assertEvalsTo(TableWrite(table, TableNativeWriter(path, overwrite = true)), ())
          }
          for (readUnstable <- FastSeq(false, true))
            withUnstableEncodingsIf(readUnstable) { implicit ctx =>
              val read =
                TableIR.read(ctx.fs, ctx.references, path, requestedType = Some(table.typ))
              assertEvalsTo(collect(read), RowSeq(sortedRows, global))
            }
        }
      }
  }

  @Test def testWriteKeyDistinctness(implicit ctx: ExecuteContext): Unit = {
    val at = TableRange(40, 4).mapRows { (_, row) =>
      row.get("idx").bind { idx =>
        makestruct(
          "idx" -> idx,
          "const" -> 5,
          "half" -> idx.floorDiv(2),
          "oneRepeat" -> If(idx ceq I32(10), I32(9), idx),
          "oneMissing" -> If(idx ceq I32(4), NA(TInt32), idx),
          "twoMissing" -> If((idx ceq 10) || (idx ceq 2), NA(TInt32), idx),
        )
      }
    }
    val keyedByConst = TableKeyBy(at, IndexedSeq("const"))
    val pathConst = ctx.createTmpPath("test-table-write-distinctness", "ht")
    Interpret[Unit](ctx, TableWrite(keyedByConst, TableNativeWriter(pathConst)))
    val readConst = TableIR.read(ctx.fs, ctx.references, pathConst)
    assert(!readConst.isDistinctlyKeyed)

    val keyedByHalf = TableKeyBy(at, IndexedSeq("half"))
    val pathHalf = ctx.createTmpPath("test-table-write-distinctness", "ht")
    Interpret[Unit](ctx, TableWrite(keyedByHalf, TableNativeWriter(pathHalf)))
    val readHalf = TableIR.read(ctx.fs, ctx.references, pathHalf)
    assert(!readHalf.isDistinctlyKeyed)

    val keyedByIdxAndHalf = TableKeyBy(at, IndexedSeq("idx", "half"))
    val pathIdxAndHalf = ctx.createTmpPath("test-table-write-distinctness", "ht")
    Interpret[Unit](ctx, TableWrite(keyedByIdxAndHalf, TableNativeWriter(pathIdxAndHalf)))
    val readIdxAndHalf = TableIR.read(ctx.fs, ctx.references, pathIdxAndHalf)
    assert(readIdxAndHalf.isDistinctlyKeyed)

    val keyedByOneRepeat = TableKeyBy(at, IndexedSeq("oneRepeat"))
    val pathOneRepeat = ctx.createTmpPath("test-table-write-distinctness", "ht")
    Interpret[Unit](ctx, TableWrite(keyedByOneRepeat, TableNativeWriter(pathOneRepeat)))
    val readOneRepeat = TableIR.read(ctx.fs, ctx.references, pathOneRepeat)
    assert(!readOneRepeat.isDistinctlyKeyed)

    val keyedByOneMissing = TableKeyBy(at, IndexedSeq("oneMissing"))
    val pathOneMissing = ctx.createTmpPath("test-table-write-distinctness", "ht")
    Interpret[Unit](ctx, TableWrite(keyedByOneMissing, TableNativeWriter(pathOneMissing)))
    val readOneMissing = TableIR.read(ctx.fs, ctx.references, pathOneMissing)
    assert(readOneMissing.isDistinctlyKeyed)

    val keyedByTwoMissing = TableKeyBy(at, IndexedSeq("twoMissing"))
    val pathTwoMissing = ctx.createTmpPath("test-table-write-distinctness", "ht")
    Interpret[Unit](ctx, TableWrite(keyedByTwoMissing, TableNativeWriter(pathTwoMissing)))
    val readTwoMissing = TableIR.read(ctx.fs, ctx.references, pathTwoMissing)
    assert(!readTwoMissing.isDistinctlyKeyed)
  }

  @Test def testPartitionCountsWithDropRows(implicit ctx: ExecuteContext): Unit = {
    val tr = new FakeTableReader {
      override def pathsUsed: Seq[String] = Seq.empty
      override def partitionCounts: Option[IndexedSeq[Long]] = Some(FastSeq(1, 2, 3, 4))
      override def fullType: TableType = TableType(TStruct(), FastSeq(), TStruct.empty)
    }
    val tir = TableRead(tr.fullType, true, tr)
    assert(PartitionCounts(tir).forall(_.sum == 0))
  }

  @Test def testScanInAggInMapRows(implicit ctx: ExecuteContext): Unit = {
    implicit val execStrats = ExecStrategy.interpretOnly
    var tr: TableIR = TableRange(10, 3)
    tr = TableKeyBy(tr, FastSeq(), false)
    tr = TableMapRows(
      tr,
      InsertFields(
        Ref(TableIR.rowName, tr.typ.rowType),
        FastSeq((
          "result",
          streamAggIR(
            streamAggScanIR(
              StreamRange(0, GetField(Ref(TableIR.rowName, tr.typ.rowType), "idx"), 1)
            )(elt => ApplyScanOp(Sum())(elt.toL))
          )(ApplyAggOp(Sum())(_)),
        )),
      ),
    )
    assertEvalsTo(
      TableCollect(tr),
      RowSeq(
        IndexedSeq.tabulate(10) { i =>
          val r = (0 until i).map(_.toLong).scanLeft(0L)(_ + _).init.sum
          RowSeq(i, r)
        },
        RowSeq(),
      ),
    )
  }

  @Test def testScanInAggInScanInMapRows(implicit ctx: ExecuteContext): Unit = {
    implicit val execStrats = ExecStrategy.interpretOnly
    var tr: TableIR = TableRange(10, 3)
    tr = TableKeyBy(tr, FastSeq(), false)
    tr = TableMapRows(
      tr,
      InsertFields(
        Ref(TableIR.rowName, tr.typ.rowType),
        FastSeq((
          "result",
          ApplyScanOp(Sum())(
            streamAggIR(
              streamAggScanIR(
                StreamRange(0, GetField(Ref(TableIR.rowName, tr.typ.rowType), "idx"), 1)
              )(elt => ApplyScanOp(Sum())(elt.toL))
            )(ApplyAggOp(Sum())(_))
          ),
        )),
      ),
    )
    assertEvalsTo(
      TableCollect(tr),
      RowSeq(
        ArraySeq.tabulate(10)(i => (0 until i).map(_.toLong).scanLeft(0L)(_ + _).init.sum).scanLeft(
          0L
        )(_ + _)
          .zipWithIndex
          .map { case (x, idx) => RowSeq(idx, x) }.init,
        RowSeq(),
      ),
    )
  }

  // # 15700
  @Test def testTreeAggScanInMapRows(implicit ctx: ExecuteContext): Unit = {
    val bFactor = 2

    val ir =
      TableRange(3, bFactor + 1)
        .keyBy(ArraySeq())
        .mapRows((_, row) => makestruct("idx" -> ApplyScanOp(Take(), 2)(row.get("idx"))))
        .collect
        .get("rows")

    ctx.local(flags = ctx.flags + (HailFeatureFlags.Agg.BranchingFactor -> bFactor.toString)) {
      implicit ctx =>
        assertEvalsTo(ir, ArraySeq(RowSeq(ArraySeq()), RowSeq(ArraySeq(0)), RowSeq(ArraySeq(0, 1))))
    }
  }

  @Test def testTableAggregateByKey(implicit ctx: ExecuteContext): Unit = {
    implicit val execStrats = ExecStrategy.allRelational
    var tir: TableIR =
      TableRead.native(ctx.fs, ctx.references, getTestResource("three_key.ht"))
    tir = TableKeyBy(tir, FastSeq("x", "y"), true)
    tir = TableAggregateByKey(
      tir,
      MakeStruct(FastSeq(
        (
          "sum",
          ApplyAggOp(Sum())(GetField(Ref(TableIR.rowName, tir.typ.rowType), "z").toL),
        ),
        ("n", ApplyAggOp(Count())()),
      )),
    )
    val ir = GetField(TableCollect(TableKeyBy(tir, FastSeq())), "rows")
    assertEvalsTo(
      ir,
      (0 until 10).flatMap(i =>
        (0 until i).map(j => RowSeq(i, j, (0 until j).sum.toLong, j.toLong))
      ).filter(_.getAs[Long](3) > 0),
    )
  }

  @Test def testTableDistinct(implicit ctx: ExecuteContext): Unit = {
    val tir: TableIR =
      TableRead.native(ctx.fs, ctx.references, getTestResource("three_key.ht"))
    val keyedByX = TableKeyBy(tir, FastSeq("x"), true)
    val distinctByX = TableDistinct(keyedByX)
    assertEvalsTo(TableCount(distinctByX), 8L)
    assertEvalsTo(
      collect(distinctByX),
      RowSeq(FastSeq(2 to 9: _*).map(i => RowSeq(i, 1, 0)), RowSeq()),
    )

    val keyedByXAndY = TableKeyBy(tir, FastSeq("x", "y"), true)
    val distinctByXAndY = TableDistinct(keyedByXAndY)
    assertEvalsTo(TableCount(distinctByXAndY), 36L)

    val distinctByAll = TableDistinct(tir)
    assertEvalsTo(TableCount(distinctByAll), 120L)
  }

  @Test def testRangeOrderByDescending(implicit ctx: ExecuteContext): Unit = {
    implicit val execStrats: Set[ExecStrategy] = ExecStrategy.allRelational
    var tir: TableIR = TableRange(10, 3)
    tir = TableOrderBy(tir, FastSeq(SortField("idx", Descending)))
    val x = GetField(TableCollect(tir), "rows")

    assertEvalsTo(x, (0 until 10).reverse.map(i => RowSeq(i)))
  }

  @Test def testTableLeftJoinRightDistinctRangeTables(implicit ctx: ExecuteContext): Unit = {
    IndexedSeq((1, 1), (3, 2), (10, 5), (5, 10)).foreach { case (nParts1, nParts2) =>
      val rangeTable1 = TableRange(10, nParts1)
      var rangeTable2: TableIR = TableRange(5, nParts2)
      val row = Ref(TableIR.rowName, rangeTable2.typ.rowType)
      rangeTable2 =
        TableMapRows(rangeTable2, InsertFields(row, FastSeq("x" -> GetField(row, "idx"))))
      val joinedRanges = TableLeftJoinRightDistinct(rangeTable1, rangeTable2, "foo")
      assertEvalsTo(TableCount(joinedRanges), 10L)

      val expectedJoinCollectResult = RowSeq(
        (0 until 5).map(i => RowSeq(FastSeq(i, RowSeq(i)): _*)) ++ (5 until 10).map(i =>
          RowSeq(FastSeq(i, null): _*)
        ),
        RowSeq(),
      )
      assertEvalsTo(collect(joinedRanges), expectedJoinCollectResult)
    }
  }

  @Test def testNestedStreamInTable(implicit ctx: ExecuteContext): Unit = {
    var tir: TableIR = TableRange(1, 1)
    var ir: IR = rangeIR(5)
    ir = StreamGrouped(ir, 2)
    ir = ToArray(mapIR(ir)(ToArray(_)))
    ir = InsertFields(Ref(TableIR.rowName, tir.typ.rowType), FastSeq("foo" -> ir))
    tir = TableMapRows(tir, ir)
    assertEvalsTo(
      collect(tir),
      RowSeq(FastSeq(RowSeq(0, FastSeq(FastSeq(0, 1), FastSeq(2, 3), FastSeq(4)))), RowSeq()),
    )
  }

  val parTable1Length = 7

  val parTable1Type = TStruct(
    "rows" -> TArray(TStruct("a1" -> TString, "b1" -> TInt32, "c1" -> TString)),
    "global" -> TStruct("x" -> TString),
  )

  val value1 = RowSeq(
    FastSeq(0 until parTable1Length: _*).map(i => RowSeq("row" + i, i * i, s"t1_$i")),
    RowSeq("global"),
  )

  val table1 = TableParallelize(Literal(parTable1Type, value1), Some(2))

  val parTable2Length = 9

  val parTable2Type = TStruct(
    "rows" -> TArray(TStruct("a2" -> TString, "b2" -> TInt32, "c2" -> TString)),
    "global" -> TStruct("y" -> TInt32),
  )

  val value2 =
    RowSeq(
      FastSeq(0 until parTable2Length: _*).map(i => RowSeq("row" + i, -2 * i, s"t2_$i")),
      RowSeq(15),
    )

  val table2 = TableParallelize(Literal(parTable2Type, value2), Some(3))

  val table1KeyedByA = TableKeyBy(table1, IndexedSeq("a1"))
  val table2KeyedByA = TableKeyBy(table2, IndexedSeq("a2"))
  val joinedParKeyedByA = TableLeftJoinRightDistinct(table1KeyedByA, table2KeyedByA, "joinRoot")

  @Test def testTableLeftJoinRightDistinctParallelizeSameKey(implicit ctx: ExecuteContext): Unit = {
    assertEvalsTo(TableCount(table1KeyedByA), parTable1Length.toLong)
    assertEvalsTo(TableCount(table2KeyedByA), parTable2Length.toLong)

    assertEvalsTo(TableCount(joinedParKeyedByA), parTable1Length.toLong)
    assertEvalsTo(
      collect(joinedParKeyedByA),
      RowSeq(
        FastSeq(0 until parTable1Length: _*).map(i =>
          RowSeq("row" + i, i * i, s"t1_$i", RowSeq(-2 * i, s"t2_$i"))
        ),
        RowSeq("global"),
      ),
    )
  }

  @Test def testTableLeftJoinRightDistinctParallelizePrefixKey(implicit ctx: ExecuteContext)
    : Unit = {
    val table1KeyedByAAndB = TableKeyBy(table1, IndexedSeq("a1", "b1"))
    val joinedParKeyedByAAndB =
      TableLeftJoinRightDistinct(table1KeyedByAAndB, table2KeyedByA, "joinRoot")

    assertEvalsTo(TableCount(joinedParKeyedByAAndB), parTable1Length.toLong)
    assertEvalsTo(
      collect(joinedParKeyedByAAndB),
      RowSeq(
        FastSeq(0 until parTable1Length: _*).map(i =>
          RowSeq("row" + i, i * i, s"t1_$i", RowSeq(-2 * i, s"t2_$i"))
        ),
        RowSeq("global"),
      ),
    )
  }

  @Test def testTableIntervalJoin(implicit ctx: ExecuteContext): Unit = {
    val intervals: IndexedSeq[Interval] =
      for {
        (start, end, includesStart, includesEnd) <- FastSeq(
          (1, 6, true, false),
          (2, 2, false, false),
          (3, 5, true, true),
          (4, 6, true, true),
          (6, 7, false, true),
        )
      } yield Interval(
        IntervalEndpoint(start, if (includesStart) -1 else 1),
        IntervalEndpoint(end, if (includesEnd) 1 else -1),
      )

    val left =
      TableKeyBy(
        TableParallelize(MakeStruct(FastSeq(
          "rows" -> Literal(TArray(TStruct("a" -> TInt32)), (0 until 9).map(RowSeq(_))),
          "global" -> MakeStruct(FastSeq("left" -> Str("globals"))),
        ))),
        FastSeq("a"),
        isSorted = true,
      )

    val right =
      TableKeyBy(
        TableParallelize(MakeStruct(FastSeq(
          "rows" -> Literal(
            TArray(TStruct("interval" -> TInterval(TInt32), "b" -> TInt32)),
            intervals.zipWithIndex.map { case (i, idx) => RowSeq(i, idx) },
          ),
          "global" -> MakeStruct(FastSeq("bye" -> I32(-1))),
        ))),
        FastSeq("interval"),
        isSorted = true,
      )

    val join = TableIntervalJoin(left, right, "rights", product = true)

    assertEvalsTo(
      collect(join),
      RowSeq(
        FastSeq(
          RowSeq(0, FastSeq()),
          RowSeq(1, FastSeq(RowSeq(0))),
          RowSeq(2, FastSeq(RowSeq(0))),
          RowSeq(3, FastSeq(RowSeq(2), RowSeq(0))),
          RowSeq(4, FastSeq(RowSeq(2), RowSeq(0), RowSeq(3))),
          RowSeq(5, FastSeq(RowSeq(2), RowSeq(0), RowSeq(3))),
          RowSeq(6, FastSeq(RowSeq(3))),
          RowSeq(7, FastSeq(RowSeq(4))),
          RowSeq(8, FastSeq()),
        ),
        RowSeq("globals"),
      ),
    )
  }

  // The RVD interval join shuffles the right side through a codec, so under unstable encodings its
  // loci reach the join packed even when they started canonical.
  @Test def testTableIntervalJoinLociUnstableEncodings(implicit ctx: ExecuteContext): Unit =
    for (rg <- references)
      withReference(rg) { implicit ctx =>
        withStableEncodings { implicit ctx =>
          val tl = TLocus(rg)
          val Seq(c0, c1, c2) = rg.contigs.take(3)

          val left = TableKeyBy(
            TableParallelize(Literal(
              TStruct("rows" -> TArray(TStruct("locus" -> tl)), "global" -> TStruct.empty),
              RowSeq(
                FastSeq(
                  Locus(c2, 2),
                  Locus(c0, 5),
                  Locus(c1, 8),
                  Locus(c0, 1),
                  Locus(c1, 3),
                ).map(RowSeq(_)),
                RowSeq(),
              ),
            )),
            FastSeq("locus"),
          )

          val right = TableKeyBy(
            TableParallelize(Literal(
              TStruct(
                "rows" -> TArray(TStruct("interval" -> TInterval(tl), "b" -> TInt32)),
                "global" -> TStruct.empty,
              ),
              RowSeq(
                FastSeq(
                  RowSeq(Interval(Locus(c0, 1), Locus(c0, 5), true, false), 0),
                  RowSeq(Interval(Locus(c1, 4), Locus(c2, 3), true, true), 1),
                ),
                RowSeq(),
              ),
            )),
            FastSeq("interval"),
          )

          val leftTV = ExecuteRelational(LoweringContext(ctx, left), left).asTableValue(ctx)
          val rightTV = ExecuteRelational(LoweringContext(ctx, right), right).asTableValue(ctx)
          val rightPointType =
            rightTV.rvd.rowPType.fieldType("interval").asInstanceOf[PInterval].pointType
          assert(rightPointType.isInstanceOf[PCanonicalLocus], rightPointType)

          val matches = FastSeq(0, null, null, 1, 1)
          val loci = FastSeq(Locus(c0, 1), Locus(c0, 5), Locus(c1, 3), Locus(c1, 8), Locus(c2, 2))
          for (product <- FastSeq(false, true)) {
            val joined = withUnstableEncodings { uctx =>
              leftTV.copy(ctx = uctx).intervalJoin(rightTV, "rights", product).rdd.collect()
            }
            val expected = loci.lazyZip(matches).map { (l, b) =>
              val right = if (b == null) null else RowSeq(b)
              RowSeq(l, if (!product) right else if (b == null) FastSeq() else FastSeq(right))
            }
            assert(joined.toFastSeq == expected, s"product = $product")
          }
        }
      }

  @Test def testTableKeyByAndAggregate(implicit ctx: ExecuteContext): Unit = {
    val tir: TableIR =
      TableRead.native(ctx.fs, ctx.references, getTestResource("three_key.ht"))
    val unkeyed = TableKeyBy(tir, IndexedSeq[String]())
    val rowRef = Ref(TableIR.rowName, unkeyed.typ.rowType)
    val aggExpression = MakeStruct(FastSeq(
      "y_sum" -> ApplyAggOp(Sum())(Cast(GetField(rowRef, "y"), TInt64))
    ))
    val keyByXAndAggregateSum = TableKeyByAndAggregate(
      unkeyed,
      aggExpression,
      MakeStruct(FastSeq("x" -> GetField(rowRef, "x"))),
      bufferSize = 50,
    )

    assertEvalsTo(
      collect(keyByXAndAggregateSum),
      RowSeq(
        FastSeq(
          RowSeq(2, 1L),
          RowSeq(3, 5L),
          RowSeq(4, 14L),
          RowSeq(5, 30L),
          RowSeq(6, 55L),
          RowSeq(7, 91L),
          RowSeq(8, 140L),
          RowSeq(9, 204L),
        ),
        RowSeq(),
      ),
    )

    // Keying by a newly computed field.
    val keyByXPlusTwoAndAggregateSum = TableKeyByAndAggregate(
      unkeyed,
      aggExpression,
      MakeStruct(FastSeq("xPlusTwo" -> (GetField(rowRef, "x") + 2))),
      bufferSize = 50,
    )
    assertEvalsTo(
      collect(keyByXPlusTwoAndAggregateSum),
      RowSeq(
        FastSeq(
          RowSeq(4, 1L),
          RowSeq(5, 5L),
          RowSeq(6, 14L),
          RowSeq(7, 30L),
          RowSeq(8, 55L),
          RowSeq(9, 91L),
          RowSeq(10, 140L),
          RowSeq(11, 204L),
        ),
        RowSeq(),
      ),
    )

    // Keying by just Z when original is keyed by x,y,z, naming it x anyway.
    val keyByZAndAggregateSum = TableKeyByAndAggregate(
      tir,
      aggExpression,
      MakeStruct(FastSeq("x" -> GetField(rowRef, "z"))),
      bufferSize = 50,
    )
    assertEvalsTo(
      collect(keyByZAndAggregateSum),
      RowSeq(
        FastSeq(
          RowSeq(0, 120L),
          RowSeq(1, 112L),
          RowSeq(2, 98L),
          RowSeq(3, 80L),
          RowSeq(4, 60L),
          RowSeq(5, 40L),
          RowSeq(6, 22L),
          RowSeq(7, 8L),
        ),
        RowSeq(),
      ),
    )
  }

  @Test def testTableAggregateCollectAndTake(implicit ctx: ExecuteContext): Unit = {
    implicit val execStrats = ExecStrategy.allRelational
    var tir: TableIR = TableRange(10, 3)
    tir =
      TableMapRows(
        tir,
        InsertFields(Ref(TableIR.rowName, tir.typ.rowType), FastSeq("aStr" -> Str("foo"))),
      )
    val x = TableAggregate(
      tir,
      MakeTuple.ordered(FastSeq(
        ApplyAggOp(Collect())(Ref(TableIR.rowName, tir.typ.rowType)),
        ApplyAggOp(Take(), I32(5))(GetField(Ref(TableIR.rowName, tir.typ.rowType), "idx")),
      )),
    )

    assertEvalsTo(
      x,
      RowSeq(
        (0 until 10).map(i => RowSeq(i, "foo")),
        0 until 5,
      ),
    )
  }

  @Test def testNDArrayMultiplyAddAggregator(implicit ctx: ExecuteContext): Unit = {
    implicit val execStrats = ExecStrategy.allRelational
    var tir: TableIR = TableRange(6, 3)
    val nDArray1 = Literal(
      TNDArray(TFloat64, Nat(2)),
      SafeNDArray(IndexedSeq(2L, 2L), IndexedSeq(1.0, 1.0, 1.0, 1.0)),
    )
    val nDArray2 = Literal(
      TNDArray(TFloat64, Nat(2)),
      SafeNDArray(IndexedSeq(2L, 2L), IndexedSeq(2.0, 2.0, 2.0, 2.0)),
    )
    tir = TableMapRows(
      tir,
      InsertFields(
        Ref(TableIR.rowName, tir.typ.rowType),
        FastSeq("nDArrayA" -> nDArray1, "nDArrayB" -> nDArray2),
      ),
    )
    val x = TableAggregate(
      tir,
      ApplyAggOp(NDArrayMultiplyAdd())(
        GetField(Ref(TableIR.rowName, tir.typ.rowType), "nDArrayA"),
        GetField(Ref(TableIR.rowName, tir.typ.rowType), "nDArrayB"),
      ),
    )
    assertEvalsTo(x, SafeNDArray(Vector(2, 2), IndexedSeq(24.0, 24.0, 24.0, 24.0)))
  }

  @Test def testTableScanCollect(implicit ctx: ExecuteContext): Unit = {
    implicit val execStrats = ExecStrategy.allRelational
    var tir: TableIR = TableRange(5, 3)
    tir = TableMapRows(
      tir,
      InsertFields(
        Ref(TableIR.rowName, tir.typ.rowType),
        FastSeq("scans" -> MakeTuple.ordered(FastSeq(
          ApplyScanOp(Count())(),
          ApplyScanOp(Collect())(GetField(Ref(TableIR.rowName, tir.typ.rowType), "idx")),
        ))),
      ),
    )
    val x = TableAggregate(tir, ApplyAggOp(Collect())(Ref(TableIR.rowName, tir.typ.rowType)))

    assertEvalsTo(
      x,
      FastSeq(
        RowSeq(0, RowSeq(0L, FastSeq())),
        RowSeq(1, RowSeq(1L, FastSeq(0))),
        RowSeq(2, RowSeq(2L, FastSeq(0, 1))),
        RowSeq(3, RowSeq(3L, FastSeq(0, 1, 2))),
        RowSeq(4, RowSeq(4L, FastSeq(0, 1, 2, 3))),
      ),
    )
  }

  // The transitive bindings, directly and inside a scan filter's body.
  def testTableScanTransitiveInitArg() = {
    def take = takeWithTransitiveInitArg(
      ApplyScanOp(Take(), _)(Ref(TableIR.rowName, TStruct("idx" -> TInt32)).get("idx"))
    )
    FastSeq(take, AggFilter(True(), take, isScan = true))
  }

  @ParameterizedTest
  def testTableScanTransitiveInitArg(v: IR)(implicit ctx: ExecuteContext): Unit = {
    val t = TableRange(5, 2)
    val row = Ref(TableIR.rowName, t.typ.rowType)
    val mapped = TableMapRows(t, InsertFields(row, FastSeq("v" -> v)))
    assertEvalsTo(
      GetField(collectNoKey(TableKeyBy(mapped, FastSeq())), "rows"),
      (0 until 5).map(i => RowSeq(i, RowSeq(0 until math.min(i, 1), 2))),
    )
  }

  /* One Block with the transitive bindings, the same bindings in nested Blocks, and the Block
   * inside an agg filter's body. */
  def testTableAggregateTransitiveInitArg() = {
    def idx = Ref(TableIR.rowName, TStruct("idx" -> TInt32)).get("idx")
    FastSeq(
      takeWithTransitiveInitArg(ApplyAggOp(Take(), _)(idx)),
      AggFilter(True(), takeWithTransitiveInitArg(ApplyAggOp(Take(), _)(idx)), isScan = false),
      bindIR(I32(3) - I32(1)) { n =>
        bindIR(n - I32(1))(m => maketuple(ApplyAggOp(Take(), m)(idx), n))
      },
    )
  }

  @ParameterizedTest
  def testTableAggregateTransitiveInitArg(v: IR)(implicit ctx: ExecuteContext): Unit =
    assertEvalsTo(TableAggregate(TableRange(5, 2), v), RowSeq(FastSeq(0), 2))

  // Init args that read a loop variable or an APE index.
  def testTableAggregateInitArgReadsVarying() = {
    def idx = Ref(TableIR.rowName, TStruct("idx" -> TInt32)).get("idx")
    FastSeq(
      ToArray(mapIR(rangeIR(3))(i => ApplyAggOp(Take(), i)(idx))),
      aggArrayPerElement(MakeArray(idx, idx))((elt, i) => ApplyAggOp(Take(), i)(elt)),
    )
  }

  @ParameterizedTest
  def testTableAggregateInitArgReadsVarying(v: IR)(implicit ctx: ExecuteContext): Unit = {
    // Without the optimiser, which can forward a binding into an init arg and change the error.
    implicit val execStrats: Set[ExecStrategy] = ExecStrategy.unoptimizedRelational
    assertFatal(
      TableAggregate(TableRange(5, 2), v),
      "init argument refers to .*, which varies per element",
    )
  }

  def testTableAggregateInitArgReadsAggResult() =
    initArgsReadingResult(isScan = false)(Ref(TableIR.rowName, TStruct("idx" -> TInt32)).get("idx"))

  @ParameterizedTest
  def testTableAggregateInitArgReadsAggResult(v: IR)(implicit ctx: ExecuteContext): Unit = {
    // Without the optimiser, which can forward a binding into an init arg and change the error.
    implicit val execStrats: Set[ExecStrategy] = ExecStrategy.unoptimizedRelational
    assertFatal(TableAggregate(TableRange(5, 2), v), "depends on an aggregation result")
  }

  def testTableScanInitArgReadsScanResult() =
    initArgsReadingResult(isScan = true)(Ref(TableIR.rowName, TStruct("idx" -> TInt32)).get("idx"))

  @ParameterizedTest
  def testTableScanInitArgReadsScanResult(v: IR)(implicit ctx: ExecuteContext): Unit = {
    // Without the optimiser, which can forward a binding into an init arg and change the error.
    implicit val execStrats: Set[ExecStrategy] = ExecStrategy.unoptimizedRelational
    val t = TableRange(5, 2)
    val row = Ref(TableIR.rowName, t.typ.rowType)
    val mapped = TableMapRows(t, InsertFields(row, FastSeq("v" -> v)))
    assertFatal(collectNoKey(TableKeyBy(mapped, FastSeq())), "depends on a scan result")
  }

  @Test def testIssue9016(implicit ctx: ExecuteContext): Unit = {
    val rows =
      mapIR(ToStream(MakeArray(makestruct("a" -> MakeTuple.ordered(FastSeq(I32(0), I32(1))))))) {
        row =>
          If(
            IsNA(row),
            NA(TStruct("a" -> TTuple(FastSeq(TupleField(1, TInt32))))),
            makestruct("a" -> bindIR(GetField(row, "a")) { a =>
              If(
                IsNA(a),
                NA(TTuple(FastSeq(TupleField(1, TInt32)))),
                MakeTuple(FastSeq(1 -> GetTupleElement(a, 1))),
              )
            }),
          )
      }
    val table =
      TableParallelize(makestruct("rows" -> ToArray(rows), "global" -> makestruct()), None)
    assertEvalsTo(TableCollect(table), RowSeq(FastSeq(RowSeq(RowSeq(1))), RowSeq()))
  }

  @Test def testTableNativeZippedReaderWithPrefixKey(implicit ctx: ExecuteContext): Unit = {
    /* This test is important because it tests that we can handle lowering with a
     * TableNativeZippedReader when elements of the original key get pruned away (so I copy key to
     * only be "locus" instead of "locus", "alleles") */
    val rowsPath = getTestResource("sample.vcf.mt/rows")
    val entriesPath = getTestResource("sample.vcf.mt/entries")

    val mnr = MatrixNativeReader(ctx.fs, ctx.references, getTestResource("sample.vcf.mt"))
    val mnrSpec = mnr.spec

    val reader =
      TableNativeZippedReader(rowsPath, entriesPath, None, mnrSpec.rowsSpec, mnrSpec.entriesSpec)
    val tableType = mnr.matrixToTableType(mnr.fullMatrixType).copy(
      globalType = TStruct(),
      key = IndexedSeq("locus"),
    )
    val irToLower = TableAggregate(
      TableRead(tableType, false, reader),
      MakeTuple.ordered(FastSeq(
        ApplyAggOp(Collect())(GetField(Ref(TableIR.rowName, tableType.rowType), "rsid"))
      )),
    )
    val optimized = Optimize(ctx, irToLower)
    LowerTableIR(optimized, DArrayLowering.All, LoweringContext(ctx, optimized)): Unit
  }

  @Test def testTableMapPartitions(implicit ctx: ExecuteContext): Unit = {

    val table =
      TableKeyBy(
        TableMapGlobals(
          TableRange(20, nPartitions = 4),
          MakeStruct(FastSeq("greeting" -> Str("Hello"))),
        ),
        IndexedSeq(),
      )

    val rowType = TStruct("idx" -> TInt32)

    assertEvalsTo(
      collect(
        mapPartitions(table) { (_, part) =>
          mapIR(part)(InsertFields(_, FastSeq("str" -> Str("foo"))))
        }
      ),
      RowSeq(IndexedSeq.tabulate(20)(i => RowSeq(i, "foo")), RowSeq("Hello")),
    )

    assertEvalsTo(
      collect(
        mapPartitions(table)((_, part) => filterIR(part)(GetField(_, "idx") > 0))
      ),
      RowSeq(IndexedSeq.tabulate(20)(i => RowSeq(i)).filter(_.getAs[Int](0) > 0), RowSeq("Hello")),
    )

    assertEvalsTo(
      collect(
        mapPartitions(table) { (_, part) =>
          flatMapIR(part) { _ =>
            mapIR(rangeIR(3))(i => MakeStruct(FastSeq("str" -> Str("Hello"), "i" -> i)))
          }
        }
      ),
      RowSeq((0 until 20).flatMap(i => (0 until 3).map(j => RowSeq("Hello", j))), RowSeq("Hello")),
    )

    assertEvalsTo(
      collect(
        mapPartitions(table) { (_, part) =>
          // replace every row in partition with the first row
          filterIR(
            streamScanIR(part, NA(rowType))((acc, row) => If(IsNA(acc), row, acc))
          )(x => !IsNA(x))
        }
      ),
      RowSeq(
        IndexedSeq.tabulate(20) { i =>
          // 0,1,2,3,4,5,6,7,8,9,... ==>
          // 0,0,0,0,0,5,5,5,5,5,...
          RowSeq((i / 5) * 5)
        },
        RowSeq("Hello"),
      ),
    )

    interceptException[Throwable]("must iterate over the partition exactly once") {
      TypeCheck(
        ctx,
        mapPartitions(table)((_, part) => flatMapIR(StreamRange(0, 2, 1))(_ => part)).collect,
      )
    }
  }

  @Test def testRepartitionCostEstimate(): Unit = {
    val empty = RVDPartitioner.empty(TStruct.empty)
    val some = RVDPartitioner.unkeyed(_)

    val data = IndexedSeq(
      (empty, empty, Succeeded, Failed("Repartitioning from an empty partitioner should be free")),
      (
        empty,
        some(1),
        Succeeded,
        Failed("Repartitioning from an empty partitioner should be free"),
      ),
      (some(1), empty, Succeeded, Failed("Repartitioning to an empty partitioner should be free")),
      (
        some(5),
        some(1),
        Succeeded,
        Failed("Combining multiple partitions into one should not incur a reload"),
      ),
      (
        some(1),
        some(60),
        Failed("Recomputing the same partition multiple times should be replaced with a reload"),
        Succeeded,
      ),
    )

    data.foreach { case (a, b, t, f) =>
      (if (LowerTableIR.isRepartitioningCheap(a, b)) t else f).toSucceeded.asInstanceOf[
        Unit
      ]
    }
  }

}
