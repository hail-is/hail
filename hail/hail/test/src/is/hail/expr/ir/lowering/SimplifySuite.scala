package is.hail.expr.ir.lowering

import is.hail.{ExecStrategy, ParameterizedTest}
import is.hail.ExecStrategy.ExecStrategy
import is.hail.TestUtils._
import is.hail.annotations.RowSeq
import is.hail.backend.ExecuteContext
import is.hail.collection.FastSeq
import is.hail.expr.ir._
import is.hail.expr.ir.TestUtils._
import is.hail.expr.ir.defs._
import is.hail.expr.ir.implicits.forTesting._
import is.hail.io.fs.FS
import is.hail.types.RTable
import is.hail.types.virtual._
import is.hail.utils.Interval
import is.hail.variant.Locus

import scala.collection.immutable.ArraySeq

import org.junit.jupiter.api.{Disabled, Test}
import org.scalactic.{Equivalence, Prettifier}
import org.scalatest.matchers.{MatchResult, Matcher}
import org.scalatest.matchers.dsl.MatcherFactory1
import org.scalatest.matchers.must.Matchers.not
import org.scalatest.matchers.should.Matchers.{a, convertToAnyShouldWrapper}

class SimplifySuite {

  implicit val execStrats: Set[ExecStrategy] = ExecStrategy.interpretOnly

  def simplifyTo(expected: BaseIR)(implicit ctx: ExecuteContext)
    : MatcherFactory1[BaseIR, Equivalence] =
    new MatcherFactory1[BaseIR, Equivalence] {
      override def matcher[T <: BaseIR: Equivalence]: Matcher[T] =
        Matcher[BaseIR] { input =>
          val simplified =
            Simplify(ctx, input)

          val prettyDiff =
            s"""  before = ${Pretty.sexprStyle(input).strip}
               |   after = ${Pretty.sexprStyle(simplified).strip}
               |expected = ${Pretty.sexprStyle(expected).strip}
               | """.stripMargin

          MatchResult(
            matches =
              simplified isAlphaEquiv expected,
            rawFailureMessage =
              s"The simplified IR was not alpha-equivalent:\n$prettyDiff",
            rawNegatedFailureMessage =
              s"The simplified IR was alpha-equivalent:\n$prettyDiff",
          )
        }
    }

  implicit def irPrettifier(implicit ctx: ExecuteContext): Prettifier = {
    case ir: BaseIR => Pretty(ctx, ir)
    case x => Prettifier.default(x)
  }

  @Test def testTableMultiWayZipJoinGlobalsRewrite(implicit ctx: ExecuteContext): Unit = {
    val tmwzj = TableGetGlobals(TableMultiWayZipJoin(
      ArraySeq(TableRange(10, 10), TableRange(10, 10), TableRange(10, 10)),
      "rowField",
      "globalField",
    ))
    assertEvalsTo(tmwzj, RowSeq(FastSeq(RowSeq(), RowSeq(), RowSeq())))
  }

  @Test def testRepartitionableMapUpdatesForUpstreamOptimizations(implicit ctx: ExecuteContext)
    : Unit = {
    val range = TableKeyBy(TableRange(10, 3), FastSeq())
    val simplifiableIR =
      If(True(), GetField(Ref(TableIR.rowName, range.typ.rowType), "idx").ceq(0), False())
    val checksRepartitioningIR =
      TableFilter(
        TableOrderBy(range, FastSeq(SortField("idx", Ascending))),
        simplifiableIR,
      )

    assertEvalsTo(checksRepartitioningIR.aggregate((_, _) => IRAggCount), 1L)
  }

  lazy val base = Literal(TStruct("1" -> TInt32, "2" -> TInt32), RowSeq(1, 2))

  @Test def testInsertFieldsRewriteRules(implicit ctx: ExecuteContext): Unit = {
    val ir1 =
      InsertFields(InsertFields(base, FastSeq("1" -> I32(2)), None), FastSeq("1" -> I32(3)), None)

    ir1 should simplifyTo(InsertFields(
      base,
      FastSeq("1" -> I32(3)),
      Some(FastSeq("1", "2")),
    ))

    val ir2 =
      InsertFields(
        InsertFields(base, FastSeq("3" -> I32(2)), Some(FastSeq("3", "1", "2"))),
        FastSeq("3" -> I32(3)),
        None,
      )

    ir2 should simplifyTo(InsertFields(
      base,
      FastSeq("3" -> I32(3)),
      Some(FastSeq("3", "1", "2")),
    ))

    val ir3 =
      InsertFields(
        InsertFields(base, FastSeq("3" -> I32(2)), Some(FastSeq("3", "1", "2"))),
        FastSeq("4" -> I32(3)),
        Some(FastSeq("3", "1", "2", "4")),
      )

    ir3 should simplifyTo(InsertFields(
      base,
      FastSeq("3" -> I32(2), "4" -> I32(3)),
      Some(FastSeq("3", "1", "2", "4")),
    ))

    val ir4 =
      InsertFields(
        InsertFields(base, FastSeq("3" -> I32(0), "4" -> I32(1))),
        FastSeq("3" -> I32(5)),
      )

    ir4 should simplifyTo(InsertFields(
      base,
      FastSeq("4" -> I32(1), "3" -> I32(5)),
      Some(FastSeq("1", "2", "3", "4")),
    ))
  }

  def testInsertFieldsNoOp() =
    Seq(
      (InsertFields(base, FastSeq("1" -> GetField(base, "1"))), base),
      (InsertFields(base, FastSeq("1" -> GetField(base, "1"), "2" -> GetField(base, "2"))), base),
      // inserting a different value is not a no-op
      (InsertFields(base, FastSeq("1" -> I32(5))), InsertFields(base, FastSeq("1" -> I32(5)))),
    )

  @ParameterizedTest
  def testInsertFieldsNoOp(ir: IR, expected: BaseIR)(implicit ctx: ExecuteContext): Unit =
    ir should simplifyTo(expected)

  lazy val base2 =
    Literal(TStruct("A" -> TInt32, "B" -> TInt32, "C" -> TInt32, "D" -> TInt32), RowSeq(1, 2, 3, 4))

  @Test def testInsertFieldsWhereFieldBeingInsertedCouldBeSelected(implicit ctx: ExecuteContext)
    : Unit = {
    val ir1 =
      InsertFields(
        SelectFields(base2, IndexedSeq("A", "B", "C")),
        IndexedSeq("B" -> GetField(base2, "B")),
        None,
      )
    val simplify1 = Simplify(ctx, ir1)
    assert(simplify1.typ == ir1.typ)
  }

  @Test def testInsertSelectRewriteRules(implicit ctx: ExecuteContext): Unit = {
    SelectFields(InsertFields(base, FastSeq("3" -> I32(1)), None), FastSeq("1")) should
      simplifyTo(SelectFields(base, FastSeq("1")))

    SelectFields(InsertFields(base, FastSeq("3" -> I32(1)), None), FastSeq("3", "1")) should
      simplifyTo {
        InsertFields(
          SelectFields(base, FastSeq("1")),
          FastSeq("3" -> I32(1)),
          Some(FastSeq("3", "1")),
        )
      }
  }

  @Test def testContainsRewrites(implicit ctx: ExecuteContext): Unit = {
    assertEvalsTo(
      invoke("contains", TBoolean, Literal(TArray(TString), FastSeq("a")), In(0, TString)),
      FastSeq("a" -> TString),
      true,
    )

    assertEvalsTo(
      invoke("contains", TBoolean, ToSet(ToStream(In(0, TArray(TString)))), Str("a")),
      FastSeq(FastSeq("a") -> TArray(TString)),
      true,
    )

    assertEvalsTo(
      invoke("contains", TBoolean, ToArray(ToStream(In(0, TSet(TString)))), Str("a")),
      FastSeq(Set("a") -> TSet(TString)),
      true,
    )
  }

  def testNestedInsertsSimplify() = {
    val unbound = Name("do-not-touch")
    val r = Ref(Name("unbound-struct"), TStruct("x" -> TInt32))

    Seq(
      (
        bindIR(InsertFields(r, FastSeq("y" -> F64(0)))) { r2 =>
          InsertFields(r2, FastSeq("z" -> GetField(r2, "x").toD))
        },
        bindIRs(F64(0), r) { case Seq(x0, r2) =>
          InsertFields(
            r2,
            FastSeq("y" -> x0, "z" -> GetField(r2, "x").toD),
            Some(FastSeq("x", "y", "z")),
          )
        },
      ),
      (
        bindIR(InsertFields(r, FastSeq("y" -> F64(0)))) { r2 =>
          InsertFields(r2, FastSeq("z" -> (GetField(r2, "x").toD + GetField(r2, "y"))))
        },
        bindIRs(F64(0), r) { case Seq(x0, r2) =>
          InsertFields(
            r2,
            FastSeq("y" -> x0, "z" -> (GetField(r2, "x").toD + x0)),
            Some(FastSeq("x", "y", "z")),
          )
        },
      ),
      (
        bindIR(InsertFields(r, FastSeq("y" -> F64(0)))) { r2 =>
          InsertFields(Ref(unbound, TStruct.empty), FastSeq("z" -> GetField(r2, "y").toI))
        },
        bindIRs(F64(0), r) { case Seq(x0, _) =>
          InsertFields(Ref(unbound, TStruct.empty), FastSeq("z" -> x0.toI))
        },
      ), {
        val u = bindIR(InsertFields(r, FastSeq("y" -> Ref(unbound, TFloat64)))) { r2 =>
          InsertFields(r2, FastSeq(("z", invoke("str", TString, r2))))
        }
        (u, u)
      },
      (
        IRBuilder.scoped { b =>
          val a = b.strictMemoize(I32(32))
          val r2 = b.strictMemoize(InsertFields(r, FastSeq("y" -> F64(0))))
          val r3 = b.strictMemoize(InsertFields(r2, FastSeq("w" -> a)))
          InsertFields(r3, FastSeq("z" -> (GetField(r3, "x").toD + GetField(r3, "y"))))
        },
        IRBuilder.scoped { b =>
          val a = b.strictMemoize(I32(32))
          val x0 = b.strictMemoize(F64(0))
          val r2 = b.strictMemoize(r)
          val x1 = b.strictMemoize(x0)
          val x2 = b.strictMemoize(a)
          val r3 = b.strictMemoize(r2)
          InsertFields(
            r3,
            FastSeq(
              "y" -> x1,
              "w" -> x2,
              "z" -> (GetField(r3, "x").toD + x1),
            ),
            Some(FastSeq("x", "y", "w", "z")),
          )
        },
      ),
      (
        IRBuilder.scoped { outer =>
          val ins =
            outer.strictMemoize {
              IRBuilder.scoped { in =>
                val a = in.strictMemoize(I32(1) + Ref(unbound, TInt32))
                InsertFields(r, FastSeq("field0" -> a, "field1" -> (I32(1) + a)))
              }
            }

          InsertFields(ins, FastSeq("field2" -> (I32(1) + GetField(ins, "field1"))))
        },
        IRBuilder.scoped { ib =>
          val a = ib.strictMemoize(I32(1) + Ref(unbound, TInt32))
          val x0 = ib.strictMemoize(a)
          val x1 = ib.strictMemoize(I32(1) + a)
          val s = ib.strictMemoize(r)
          InsertFields(
            s,
            FastSeq("field0" -> x0, "field1" -> x1, "field2" -> (I32(1) + x1)),
            Some(FastSeq("x", "field0", "field1", "field2")),
          )
        },
      ),
    )
  }

  @ParameterizedTest
  def testNestedInsertsSimplify(input: IR, expected: IR)(implicit ctx: ExecuteContext): Unit =
    input should simplifyTo(expected)

  @Test def testArrayAggNoAggRewrites(implicit ctx: ExecuteContext): Unit = {
    val doesRewrite: Array[StreamAgg] = {
      val x = Ref(freshName(), TInt32)
      Array(
        streamAggIR(ToStream(In(0, TArray(TInt32))))(_ => x),
        streamAggIR(ToStream(In(0, TArray(TInt32)))) { _ =>
          aggBindIR(In(1, TInt32) * In(1, TInt32), true)(_ => x)
        },
      )
    }

    doesRewrite.foreach(a => a should simplifyTo(a.query))

    val doesNotRewrite: Array[StreamAgg] = Array(
      streamAggIR(ToStream(In(0, TArray(TInt32))))(ApplyAggOp(Sum())(_)),
      streamAggIR(ToStream(In(0, TArray(TInt32)))) { _ =>
        aggBindIR(In(1, TInt32) * In(1, TInt32))(_ => Ref(freshName(), TInt32))
      },
    )

    doesNotRewrite.foreach(a => a should simplifyTo(a))
  }

  @Test def testArrayAggScanNoAggRewrites(implicit ctx: ExecuteContext): Unit = {
    val doesRewrite: Array[StreamAggScan] = Array(
      streamAggScanIR(ToStream(In(0, TArray(TInt32))))(_ => Ref(freshName(), TInt32)),
      streamAggScanIR(ToStream(In(0, TArray(TInt32)))) { _ =>
        aggBindIR(In(1, TInt32) * In(1, TInt32))(_ => Ref(freshName(), TInt32))
      },
    )

    doesRewrite.foreach(ir => Simplify(ctx, ir) should not be a[StreamAggScan])

    val doesNotRewrite: Array[StreamAggScan] = Array(
      streamAggScanIR(ToStream(In(0, TArray(TInt32))))(foo => ApplyScanOp(Sum())(foo)),
      streamAggScanIR(ToStream(In(0, TArray(TInt32)))) { _ =>
        aggBindIR(In(1, TInt32) * In(1, TInt32), true)(_ => Ref(freshName(), TInt32))
      },
    )

    doesNotRewrite.foreach(a => Simplify(ctx, a) shouldBe a)
  }

  @Test def testArrayLenCollectToTableCount(implicit ctx: ExecuteContext): Unit = {
    val tr = TableRange(10, 10)
    val a = ArrayLen(GetField(TableCollect(tr), "rows"))
    assert(a.typ == TInt32)
    val s = Simplify(ctx, a).asInstanceOf[IR]
    assertEvalsTo(s, 10)
    assert(s.typ == TInt32)
  }

  @Test def testMatrixColsTableMatrixMapColsWithAggLetDoesNotSimplify(implicit ctx: ExecuteContext)
    : Unit = {
    val reader = MatrixRangeReader(ctx, 1, 1, None)
    var mir: MatrixIR = MatrixRead(reader.fullMatrixType, false, false, reader)
    val colType = reader.fullMatrixType.colType
    mir = MatrixMapCols(
      mir,
      aggBindIR(I32(1)) { _ =>
        InsertFields(Ref(MatrixIR.colName, colType), FastSeq(("bar", I32(2))))
      },
      None,
    )
    val tir = MatrixColsTable(mir)

    tir should simplifyTo(tir)
  }

  @Test def testFilterColsPushesThroughMapEntries(implicit ctx: ExecuteContext): Unit = {
    val reader = MatrixRangeReader(ctx, 5, 5, None)
    val typ = reader.fullMatrixType

    val newEntries = Ref(MatrixIR.entryName, typ.entryType).insert("x" -> I32(1))
    val pred = Ref(MatrixIR.colName, typ.colType).get("col_idx") > 0

    val mt = MatrixRead(typ, false, false, reader)
    val input = MatrixFilterCols(MatrixMapEntries(mt, newEntries), pred)
    val expected = MatrixMapEntries(MatrixFilterCols(mt, pred), newEntries)

    input should simplifyTo(expected)
  }

  @Test def testFilterColsPushesThroughFilterEntries(implicit ctx: ExecuteContext): Unit = {
    val reader = MatrixRangeReader(ctx, 5, 5, None)
    val typ = reader.fullMatrixType

    val entryPred = True()
    val colPred = Ref(MatrixIR.colName, typ.colType).get("col_idx") > 0

    val mr = MatrixRead(typ, false, false, reader)
    val input = MatrixFilterCols(MatrixFilterEntries(mr, entryPred), colPred)
    val expected = MatrixFilterEntries(MatrixFilterCols(mr, colPred), entryPred)

    input should simplifyTo(expected)
  }

  def testFilterParallelize(): ArraySeq[IR] = ArraySeq(
    makestruct(
      "rows" -> In(0, TArray(TStruct("x" -> TInt32))),
      "global" -> In(1, TStruct.empty),
    ),
    In(0, TStruct("rows" -> TArray(TStruct("x" -> TInt32)), "global" -> TStruct.empty)),
  )

  @ParameterizedTest
  def testFilterParallelize(rowsAndGlobals: IR)(implicit ctx: ExecuteContext): Unit = {
    val tp = TableParallelize(rowsAndGlobals, None)
    val tf = TableFilter(tp, GetField(Ref(TableIR.rowName, tp.typ.rowType), "x") < 100)

    val rw = Simplify(ctx, tf)
    TypeCheck(ctx, rw)
    assert(!Exists(rw, _.isInstanceOf[TableFilter]))
  }

  def testStreamSimplifications = {
    def s = Ref(Name("sierra"), TStream(TInt32))
    def t = Ref(Name("tango"), TStream(TInt32))
    def g = Ref(Name("golf"), TInt32)
    def arr = Ref(Name("alpha"), TArray(TInt32))

    def bindings = FastSeq(Binding(Name("x"), ref(TInt32)))

    FastSeq(
      // -- StreamFlatMap --
      Block(bindings, s).streamFlatMap(_ => t) ->
        Block(bindings, s.streamFlatMap(_ => t)),
      s.streamMap(_ => ref(TInt32)).streamFlatMap(_ => t) ->
        s.streamFlatMap(_ => bindIR(ref(TInt32))(_ => t)),
      s.streamFlatMap(_ => t).streamFlatMap(_ => t) ->
        s.streamFlatMap(_ => t.streamFlatMap(_ => t)),
      NA(TStream(TInt32)).streamFlatMap(_ => t) ->
        NA(TStream(TInt32)),
      // -- StreamMap --
      Block(bindings, s).streamMap(_ => ref(TInt32)) ->
        Block(bindings, s.streamMap(_ => ref(TInt32))),
      s.streamMap(_ => ref(TInt32)).streamMap(_ => ref(TInt32)) ->
        s.streamMap(_ => bindIR(ref(TInt32))(_ => ref(TInt32))),
      s.zip(t)((_, _) => ref(TInt32)).streamMap(_ => ref(TInt32)) ->
        s.zip(t)((_, _) => bindIR(ref(TInt32))(_ => ref(TInt32))),
      s.streamFlatMap(_ => t).streamMap(_ => ref(TInt32)) ->
        s.streamFlatMap(_ => t.streamMap(_ => ref(TInt32))),
      RunAggScan(s, Name(""), Void(), Void(), ref(TTuple(TInt32)), FastSeq())
        .streamMap(_.get(0)) ->
        RunAggScan(s, Name(""), Void(), Void(), bindIR(ref(TTuple(TInt32)))(_.get(0)), FastSeq()),
      NA(TStream(TInt32)).streamMap(_ => ref(TInt32)) ->
        NA(TStream(TInt32)),
      s.streamMap(x => x) ->
        s,
      // mapping over the empty stream is the empty stream of the map's element type
      MakeStream.empty(TInt32).streamMap(_ => ref(TInt64)) ->
        MakeStream.empty(TInt64),
      // -- StreamFilter --
      Block(bindings, s).filter(_ => ref(TBoolean)) ->
        Block(bindings, s.filter(_ => ref(TBoolean))),
      StreamFilter(sortIR(s)((_, _) => ref(TBoolean)), Name("a"), ref(TBoolean)) ->
        sortIR(StreamFilter(s, Name("a"), ref(TBoolean)))((_, _) => ref(TBoolean)),
      s.streamFlatMap(_ => t).filter(_ => ref(TBoolean)) ->
        s.streamFlatMap(_ => t.filter(_ => ref(TBoolean))),
      NA(TStream(TInt32)).filter(_ => ref(TBoolean)) ->
        NA(TStream(TInt32)),
      s.filter(_ => True()) ->
        s,
      // filter(s, false) is empty but must preserve the missingness of `s`
      s.filter(_ => False()) ->
        StreamTake(s, I32(0)),
      // -- StreamFor --
      Block(bindings, s).streamFor(_ => ref(TVoid)) ->
        Block(bindings, s.streamFor(_ => ref(TVoid))),
      s.streamMap(_ => ref(TInt32)).streamFor(_ => ref(TVoid)) ->
        s.streamFor(_ => bindIR(ref(TInt32))(_ => ref(TVoid))),
      s.streamFlatMap(_ => t).streamFor(_ => ref(TVoid)) ->
        s.streamFor(_ => t.streamFor(_ => ref(TVoid))),
      s.filter(i => i > 0).streamFor(_ => ref(TVoid)) ->
        s.streamFor(i => If(i > 0, ref(TVoid), Void())),
      s.streamFor(_ => Void()) ->
        Void(),
      // -- StreamAgg --
      s.streamAgg(_ => ref(TInt32)) ->
        ref(TInt32),
      // -- StreamAggScan --
      s.streamAggScan(_ => ref(TInt32)) ->
        s.streamMap(_ => ref(TInt32)),
      // -- StreamFold --
      foldIR(Block(bindings, s), ref(TInt32))((_, _) => ref(TInt32)) ->
        Block(bindings, foldIR(s, ref(TInt32))((_, _) => ref(TInt32))),
      foldIR(s.filter(_ > 0), ref(TInt32))(_ + _) ->
        foldIR(s, ref(TInt32))((acc, elem) => If(elem > 0, acc + elem, acc)),
      foldIR(s.streamFlatMap(_ => t), ref(TInt32))(_ + _) ->
        foldIR(s, ref(TInt32))((acc, _) => foldIR(t, acc)(_ + _)),
      foldIR(s.streamMap(_ => ref(TInt32)), ref(TInt32))((_, _) => ref(TInt32)) ->
        foldIR(s, ref(TInt32))((_, _) => bindIR(ref(TInt32))(_ => ref(TInt32))),
      foldIR(NA(TStream(TInt32)), ref(TInt32))((_, _) => ref(TInt32)) ->
        NA(TInt32),
      // -- StreamZip --
      StreamZip(FastSeq(s), FastSeq(Name("a")), ref(TInt32), ArrayZipBehavior.AssertSameLength) ->
        StreamMap(s, Name("a"), ref(TInt32)),
      // -- StreamLen --
      MakeStream(1, 2, 3).len ->
        I32(3),
      MakeStream.empty(TInt32).len ->
        I32(0),
      Block(bindings, s).len ->
        Block(bindings, s.len),
      s.streamMap(_ => ref(TInt32)).len ->
        s.len,
      s.streamFlatMap(_ => ref(TStream(TInt32))).len ->
        foldIR(s, 0)((accum, _) => ref(TStream(TInt32)).len.bind(accum + _)),
      s.grouped(g).len ->
        g.bind(g2 => (s.len + g2 - I32(1)) floorDiv g2),
      // -- StreamRange --
      // a zero step is a runtime error and may not be rewritten
      StreamRange(I32(0), I32(5), I32(0)) ->
        StreamRange(I32(0), I32(5), I32(0)),
      // -- StreamTake --
      StreamTake(s.streamMap(_ => ref(TInt32)), I32(2)) ->
        StreamTake(s, I32(2)).streamMap(_ => ref(TInt32)),
      // nested takes fuse to the smaller count
      StreamTake(StreamTake(s, I32(5)), I32(3)) ->
        StreamTake(s, I32(3)),
      StreamTake(StreamTake(s, I32(3)), I32(5)) ->
        StreamTake(s, I32(3)),
      // takes push into every branch of a zip; computed counts are bound and evaluated once
      StreamTake(s.zip(t)((_, _) => ref(TInt32)), I32(3)) ->
        StreamTake(s, I32(3)).zip(StreamTake(t, I32(3)))((_, _) => ref(TInt32)),
      StreamTake(s.zip(t)((_, _) => ref(TInt32)), g) ->
        StreamTake(s, g).zip(StreamTake(t, g))((_, _) => ref(TInt32)),
      StreamTake(s.zip(t)((_, _) => ref(TInt32)), g + I32(1)) ->
        bindIR(g + I32(1)) { len =>
          StreamTake(s, len).zip(StreamTake(t, len))((_, _) => ref(TInt32))
        },
      // a negative take is a runtime error and may not be rewritten
      StreamTake(StreamRange(I32(0), I32(10), I32(1)), I32(-1)) ->
        StreamTake(StreamRange(I32(0), I32(10), I32(1)), I32(-1)),
      StreamTake(StreamTake(s, I32(3)), I32(-1)) ->
        StreamTake(StreamTake(s, I32(3)), I32(-1)),
      // take(s, 0) must preserve the missingness of `s`
      StreamTake(s, I32(0)) ->
        StreamTake(s, I32(0)),
      // take(to_stream(arr), len(arr)) == to_stream(arr)
      StreamTake(ToStream(arr), ArrayLen(arr)) ->
        ToStream(arr),
      // ...and cascades with ToArray(ToStream(arr)) == arr
      ToArray(StreamTake(ToStream(arr), ArrayLen(arr))) ->
        arr,
      // taking the length of a different array is not a full take
      StreamTake(ToStream(arr), ArrayLen(ref(TArray(TInt32)))) ->
        StreamTake(ToStream(arr), ArrayLen(ref(TArray(TInt32)))),
      // drop(to_stream(arr), len(arr)) is empty, preserving the missingness of `arr`
      StreamDrop(ToStream(arr), ArrayLen(arr)) ->
        StreamTake(ToStream(arr), I32(0)),
      // -- StreamTakeWhile --
      StreamTakeWhile(s, Name("a"), True()) ->
        s,
      // take nothing, preserving the missingness of `s`
      StreamTakeWhile(s, Name("a"), False()) ->
        StreamTake(s, I32(0)),
      StreamTakeWhile(s, Name("a"), ref(TBoolean)) ->
        StreamTakeWhile(s, Name("a"), ref(TBoolean)),
      // -- StreamDropWhile --
      // drop everything, preserving the missingness of `s`
      StreamDropWhile(s, Name("a"), True()) ->
        StreamTake(s, I32(0)),
      StreamDropWhile(s, Name("a"), False()) ->
        s,
      StreamDropWhile(s, Name("a"), ref(TBoolean)) ->
        StreamDropWhile(s, Name("a"), ref(TBoolean)),
      // -- StreamDrop --
      StreamDrop(s.streamMap(_ => ref(TInt32)), I32(2)) ->
        StreamDrop(s, I32(2)).streamMap(_ => ref(TInt32)),
      // nested drops fuse to the summed count, saturating on overflow
      StreamDrop(StreamDrop(s, I32(3)), I32(5)) ->
        StreamDrop(s, I32(8)),
      StreamDrop(StreamDrop(s, I32(Int.MaxValue)), I32(Int.MaxValue)) ->
        StreamDrop(s, I32(Int.MaxValue)),
      // drops push into every branch of a zip; computed counts are bound and evaluated once
      StreamDrop(s.zip(t)((_, _) => ref(TInt32)), I32(3)) ->
        StreamDrop(s, I32(3)).zip(StreamDrop(t, I32(3)))((_, _) => ref(TInt32)),
      StreamDrop(s.zip(t)((_, _) => ref(TInt32)), g) ->
        StreamDrop(s, g).zip(StreamDrop(t, g))((_, _) => ref(TInt32)),
      StreamDrop(s.zip(t)((_, _) => ref(TInt32)), g + I32(1)) ->
        bindIR(g + I32(1)) { len =>
          StreamDrop(s, len).zip(StreamDrop(t, len))((_, _) => ref(TInt32))
        },
      // windows canonicalise as take-of-drop
      StreamDrop(StreamTake(s, I32(5)), I32(2)) ->
        StreamTake(StreamDrop(s, I32(2)), I32(3)),
      StreamDrop(StreamTake(s, I32(2)), I32(5)) ->
        StreamTake(StreamDrop(s, I32(5)), I32(0)),
      StreamDrop(s, I32(0)) ->
        s,
      // a negative drop is a runtime error and may not be rewritten
      StreamDrop(s, I32(-1)) ->
        StreamDrop(s, I32(-1)),
      StreamDrop(StreamDrop(s, I32(3)), I32(-1)) ->
        StreamDrop(StreamDrop(s, I32(3)), I32(-1)),
      // -- ToArray --
      ToArray(MakeStream(1, 2)) ->
        MakeArray(FastSeq(I32(1), I32(2)), TArray(TInt32)),
      ToArray(MakeStream.empty(TInt32)) ->
        MakeArray(FastSeq(), TArray(TInt32)),
      // -- ToStream --
      ToStream(MakeArray(FastSeq(I32(1), I32(2)), TArray(TInt32))) ->
        MakeStream(1, 2),
      ToStream(MakeArray(FastSeq(), TArray(TInt32))) ->
        MakeStream.empty(TInt32),
    )
  }

  @ParameterizedTest
  def testStreamSimplifications(input: IR, expected: IR)(implicit ctx: ExecuteContext): Unit =
    input should simplifyTo(expected)

  def testIfCaseOfCase = {
    def p = Ref(Name("papa"), TBoolean)
    def q = Ref(Name("quebec"), TBoolean)
    def r = Ref(Name("romeo"), TBoolean)
    def atom = Ref(Name("alpha"), TInt32)

    def BIG = Ref(Name("xray"), TInt32) + I32(1)

    FastSeq(
      // atoms are safe to duplicate under any inner conditional
      If(If(p, q, r), atom, I32(0)) ->
        If(p, If(q, atom, I32(0)), If(r, atom, I32(0))),
      If(If(p, NA(TBoolean), False()), q, r) ->
        If(p, NA(TBoolean), r),
      If(If(p, True(), False()), q, r) ->
        If(p, q, r),
      // neither guard holds: pushing in would duplicate `BIG`
      If(If(p, q, r), BIG, atom) ->
        If(If(p, q, r), BIG, atom),
    )
  }

  @ParameterizedTest
  def testIfCaseOfCase(input: IR, expected: IR)(implicit ctx: ExecuteContext): Unit =
    input should simplifyTo(expected)

  def testTakeAndDropOfConstantStreams() =
    for {
      (start, stop, step) <-
        FastSeq((0, 10, 1), (10, 0, -2), (5, 5, 1), (5, 0, 1), (0, 5, -1))

      elems = Range(start, stop, step).to(ArraySeq)

      ir <-
        FastSeq(
          StreamRange(I32(start), I32(stop), I32(step)),
          MakeStream(elems.map(I32(_)), TStream(TInt32)),
        )
      k <- FastSeq(0, 2, 20)
    } yield (ir, elems, k)

  @ParameterizedTest("testTakeAndDropOfConstantStreams")
  def testTakeOfConstantStream(stream: IR, elems: Seq[Int], k: Int)(implicit ctx: ExecuteContext)
    : Unit = {
    val take = Simplify(ctx, StreamTake(stream, I32(k))).asInstanceOf[IR]
    assert(!Exists(take, _.isInstanceOf[StreamTake]), Pretty(ctx, take))
    assertEvalsTo(ToArray(take), FastSeq(elems.take(k): _*))
  }

  @ParameterizedTest("testTakeAndDropOfConstantStreams")
  def testDropOfConstantStream(stream: IR, elems: Seq[Int], k: Int)(implicit ctx: ExecuteContext)
    : Unit = {
    val drop = Simplify(ctx, StreamDrop(stream, I32(k))).asInstanceOf[IR]
    assert(!Exists(drop, _.isInstanceOf[StreamDrop]), Pretty(ctx, drop))
    assertEvalsTo(ToArray(drop), FastSeq(elems.drop(k): _*))
  }

  def testStreamLenSimplifications =
    ArraySeq(
      rangeIR(10).len,
      StreamRange(0, 5, 2).len,
      StreamRange(5, 0, -2).len,
    )

  @ParameterizedTest
  def testStreamLenSimplifications(input: IR)(implicit ctx: ExecuteContext): Unit =
    assert(!Exists(Simplify(ctx, input), _.typ.isInstanceOf[TStream]))

  // nested heads fuse to the smaller count
  def testTableHeadFusion() = Seq((5L, 3L, 3L), (2L, 5L, 2L))

  @ParameterizedTest
  def testTableHeadFusion(m: Long, n: Long, expected: Long)(implicit ctx: ExecuteContext): Unit = {
    val tr = TableRange(10, 3)
    val pred = GetField(Ref(TableIR.rowName, tr.typ.rowType), "idx").ceq(0)
    val child = TableFilter(tr, pred)
    TableHead(TableHead(child, m), n) should simplifyTo(TableHead(child, expected))
  }

  def testTableTailFusion() = Seq((5L, 3L, 3L), (2L, 5L, 2L))

  @ParameterizedTest
  def testTableTailFusion(m: Long, n: Long, expected: Long)(implicit ctx: ExecuteContext): Unit = {
    val tr = TableRange(10, 3)
    val pred = GetField(Ref(TableIR.rowName, tr.typ.rowType), "idx").ceq(0)
    val child = TableFilter(tr, pred)
    TableTail(TableTail(child, m), n) should simplifyTo(TableTail(child, expected))
  }

  def testTableTailPushThrough() = {
    val tr = TableRange(10, 3)
    def row = Ref(TableIR.rowName, tr.typ.rowType)
    def global = Ref(TableIR.globalName, tr.typ.globalType)
    val child = TableFilter(tr, GetField(row, "idx").ceq(0))

    def mapRows = InsertFields(row, FastSeq("x" -> I32(1)))
    def scanRows = InsertFields(row, FastSeq("s" -> ApplyScanOp(Sum())(I64(1))))
    def mapGlobals = InsertFields(global, FastSeq("g" -> I32(1)))

    Seq(
      (
        TableTail(TableMapRows(child, mapRows), 3L),
        TableMapRows(TableTail(child, 3L), mapRows),
      ),
      // scans see the rows a tail would drop, so may not commute with it
      (
        TableTail(TableMapRows(child, scanRows), 3L),
        TableTail(TableMapRows(child, scanRows), 3L),
      ),
      (
        TableTail(TableRepartition(child, 5, RepartitionStrategy.SHUFFLE), 3L),
        TableRepartition(TableTail(child, 3L), 5, RepartitionStrategy.SHUFFLE),
      ),
      (
        TableTail(TableMapGlobals(child, mapGlobals), 3L),
        TableMapGlobals(TableTail(child, 3L), mapGlobals),
      ),
    )
  }

  @ParameterizedTest
  def testTableTailPushThrough(ir: TableIR, expected: BaseIR)(implicit ctx: ExecuteContext): Unit =
    ir should simplifyTo(expected)

  def testTableCountSimplification() = {
    def range = TableRange(10, 3)
    def filtered(k: Int) = range.filter((_, row) => row.get("idx").ceq(k))
    def base = filtered(0)

    val matrixReader = MatrixRangeReader(MatrixRangeReaderParameters(3, 7, None), 1)
    def matrixRange = MatrixRead(matrixReader.fullMatrixType, false, false, matrixReader)
    def distinctMatrix = MatrixDistinctByRow(matrixRange)

    val rowsAndGlobalsType = TStruct(
      "rows" -> TArray(TStruct("nested" -> TStruct("arr" -> TArray(TInt32)))),
      "global" -> TStruct.empty,
    )
    def rowsAndGlobals = In(0, rowsAndGlobalsType)
    def parallelized = rowsAndGlobals.parallelize()

    def intervalTable = TableRange(5, 1)
      .mapRows((_, row) =>
        row.insert(
          "i" -> row.get("idx").invoke(
            "Interval",
            TInterval(TInt32),
            row.get("idx") + 1,
            True(),
            False(),
          )
        )
      )
      .keyBy(FastSeq("i"))

    Seq(
      (range, I64(10L)),
      (MatrixColsTable(matrixRange), I64(7L)),
      (CastMatrixToTable(distinctMatrix, "entries", "cols"), MatrixRowsTable(distinctMatrix).count),
      (parallelized, rowsAndGlobals.get("rows").len.toL),
      (base.mapGlobals((_, _) => makestruct("g" -> I32(1))), base.count),
      (base.mapRows((_, row) => row.insert("x" -> I32(1))), base.count),
      (TableRepartition(base, 5, RepartitionStrategy.SHUFFLE), base.count),
      (TableUnion(FastSeq(filtered(0), filtered(1))), filtered(0).count + filtered(1).count),
      (base.keyBy(FastSeq()), base.count),
      (TableOrderBy(base.keyBy(FastSeq()), FastSeq(SortField("idx", Descending))), base.count),
      (TableLeftJoinRightDistinct(base, range, "right"), base.count),
      (TableIntervalJoin(base, intervalTable, "right", product = false), base.count),
      (base.rename(Map("idx" -> "idx2")), base.count),
      (
        base.aggregateByKey((_, _) => makestruct("n" -> ApplyAggOp(Count())())),
        base.distinct.count,
      ),
      (
        parallelized.explode("nested", "arr"),
        parallelized.aggregate((_, row) => ApplyAggOp(Sum())(row.get("nested").get("arr").len.toL)),
      ),
      (base, base.count),
    )
  }

  @ParameterizedTest
  def testTableCountSimplification(table: TableIR, expected: IR)(implicit ctx: ExecuteContext)
    : Unit =
    table.count should simplifyTo(expected)

  def testAggregatingTableMapGlobalsStaysAboveRowFilters(): ArraySeq[TableIR] = {
    val mapped = TableRange(10, 3).mapGlobals((_, _) => makestruct("n" -> ApplyAggOp(Count())()))
    ArraySeq(
      TableHead(mapped, 3L),
      TableTail(mapped, 3L),
      TableFilterIntervals(mapped, FastSeq(Interval(RowSeq(0), RowSeq(1), true, false)), true),
    )
  }

  @ParameterizedTest
  def testAggregatingTableMapGlobalsStaysAboveRowFilters(
    ir: TableIR
  )(implicit ctx: ExecuteContext
  ): Unit =
    ir should simplifyTo(ir)

  @Test def testAggregatingTableMapGlobalsDoesNotMerge(implicit ctx: ExecuteContext): Unit = {
    val inner = TableRange(10, 3).mapGlobals((_, _) => makestruct("a" -> I64(1)))
    val outer = inner.mapGlobals((g, _) => makestruct("b" -> ApplyAggOp(Sum())(g.get("a"))))
    outer should simplifyTo(outer)
  }

  @Test def testTableGetGlobalsOfAggregatingTableMapGlobals(implicit ctx: ExecuteContext): Unit = {
    val table = TableRange(10, 3)
    def newGlobals = makestruct("n" -> ApplyAggOp(Count())())
    // Simplify also drops the key under an aggregating TableMapGlobals
    table.mapGlobals((_, _) => newGlobals).getGlobals should
      simplifyTo(table.keyBy(FastSeq()).mapGlobals((_, _) => newGlobals).getGlobals)
  }

  def testAggregateKeyAndOrder() = {
    def keyed: TableIR = TableRange(10, 3)
    def unkeyed: TableIR = keyed.keyBy(FastSeq())
    def descending(t: TableIR): TableIR = TableOrderBy(t, FastSeq(SortField("idx", Descending)))

    def count(t: TableIR): IR =
      t.aggregate((_, _) => ApplyAggOp(Count())())
    def collect(t: TableIR): IR =
      t.aggregate((_, row) => ApplyAggOp(Collect())(row.get("idx")))
    def fold(t: TableIR): IR =
      t.aggregate((_, row) =>
        aggFoldIR(I32(0))(acc => acc * I32(2) + row.get("idx"))((l, r) => l * I32(2) + r)
      )
    def countAndStreamAgg(t: TableIR): IR =
      t.aggregate((_, _) =>
        makestruct(
          "n" -> ApplyAggOp(Count())(),
          "xs" -> StreamRange(0, 3, 1).streamAgg(ApplyAggOp(Collect())(_)),
        )
      )

    Seq(
      count(descending(keyed)) -> count(unkeyed),
      count(descending(unkeyed)) -> count(unkeyed),
      collect(keyed) -> collect(keyed),
      fold(descending(keyed)) -> fold(descending(keyed)),
      countAndStreamAgg(keyed) -> countAndStreamAgg(unkeyed),
    )
  }

  @ParameterizedTest
  def testAggregateKeyAndOrder(input: IR, expected: IR)(implicit ctx: ExecuteContext): Unit =
    input should simplifyTo(expected)

  @Test def testGlobalsAggFusesMapRows(implicit ctx: ExecuteContext): Unit = {
    def addX(row: Atom): IR = makestruct("idx" -> row.get("idx"), "x" -> (row.get("idx") + 1))
    def sumX(row: Atom): IR = makestruct("sum" -> ApplyAggOp(Sum())(row.get("x").toL))

    val unkeyed = TableRange(10, 3).keyBy(FastSeq())
    val mapped = unkeyed.mapRows((_, row) => addX(row)).mapGlobals((_, row) => sumX(row)).getGlobals
    mapped should
      simplifyTo(unkeyed.mapGlobals((_, row) => aggBindIR(addX(row))(sumX)).getGlobals)
    assertEvalsTo(mapped.get("sum"), 55L)

    val keyed = TableRange(10, 3)
    val keyedMapped =
      keyed.mapRows((_, row) => addX(row)).mapGlobals((_, row) => sumX(row)).getGlobals
    keyedMapped should simplifyTo(
      keyed.keyBy(FastSeq()).mapGlobals((_, row) => aggBindIR(addX(row))(sumX)).getGlobals
    )
    assertEvalsTo(keyedMapped.get("sum"), 55L)

    val withScan = unkeyed
      .mapRows((_, _) => makestruct("x" -> ApplyScanOp(Count())()))
      .mapGlobals((_, row) => makestruct("sum" -> ApplyAggOp(Sum())(row.get("x"))))
      .getGlobals
    withScan should simplifyTo(withScan)
    assertEvalsTo(withScan.get("sum"), 45L)
  }

  @Test def testNestedFilterIntervals(implicit ctx: ExecuteContext): Unit = {
    var tir: TableIR = TableRange(10, 5)
    def r = Ref(TableIR.rowName, tir.typ.rowType)
    tir = TableMapRows(tir, InsertFields(r, FastSeq("idx2" -> GetField(r, "idx"))))
    tir = TableKeyBy(tir, FastSeq("idx", "idx2"))
    tir = TableFilterIntervals(tir, FastSeq(Interval(RowSeq(0), RowSeq(1), true, false)), false)
    tir = TableFilterIntervals(tir, FastSeq(Interval(RowSeq(8), RowSeq(10), true, false)), false)
    assert(Simplify(ctx, tir).asInstanceOf[TableFilterIntervals].intervals == FastSeq(
      Interval(RowSeq(0), RowSeq(1), true, false),
      Interval(RowSeq(8), RowSeq(10), true, false),
    ))
  }

  @Test def testSimplifyReadFilterIntervals(fs: FS)(implicit ctx: ExecuteContext): Unit = {
    val src = getTestResource("sample-indexed-0.2.52.mt")

    val mnr = MatrixNativeReader(fs, ctx.references, src, None)
    val mr = MatrixRead(mnr.fullMatrixType, false, false, mnr)

    val tnr =
      TableNativeReader(fs, ctx.references, TableNativeReaderParameters(src + "/rows", None))
    val tr = TableRead(tnr.fullType, false, tnr)

    val tzr = mr.lower(ctx).asInstanceOf[TableMapGlobals].child.asInstanceOf[TableRead]
    val tzrr = tzr.tr.asInstanceOf[TableNativeZippedReader]

    val intervals1 = FastSeq(
      Interval(RowSeq(Locus("1", 100000)), RowSeq(Locus("1", 200000)), true, false),
      Interval(RowSeq(Locus("2", 100000)), RowSeq(Locus("2", 200000)), true, false),
    )
    val intervals2 = FastSeq(
      Interval(RowSeq(Locus("1", 150000)), RowSeq(Locus("1", 250000)), true, false),
      Interval(RowSeq(Locus("2", 150000)), RowSeq(Locus("2", 250000)), true, false),
    )
    val intersection = FastSeq(
      Interval(RowSeq(Locus("1", 150000)), RowSeq(Locus("1", 200000)), true, false),
      Interval(RowSeq(Locus("2", 150000)), RowSeq(Locus("2", 200000)), true, false),
    )

    val exp1 =
      TableRead(
        tnr.fullType,
        false,
        TableNativeReader(
          fs,
          ctx.references,
          TableNativeReaderParameters(
            src + "/rows",
            Some(NativeReaderOptions(intervals1, tnr.fullType.keyType, true)),
          ),
        ),
      )

    TableFilterIntervals(tr, intervals1, true) should simplifyTo(exp1)

    TableFilterIntervals(exp1, intervals2, true) should simplifyTo {
      TableRead(
        tnr.fullType,
        false,
        TableNativeReader(
          fs,
          ctx.references,
          TableNativeReaderParameters(
            src + "/rows",
            Some(NativeReaderOptions(intersection, tnr.fullType.keyType, true)),
          ),
        ),
      )
    }

    val ztfi1 = TableFilterIntervals(tzr, intervals1, true)

    ztfi1 should simplifyTo {
      TableRead(
        tzr.typ,
        false,
        tzrr.copy(options = Some(NativeReaderOptions(intervals1, tnr.fullType.keyType, true))),
      )
    }

    TableFilterIntervals(ztfi1, intervals2, true) should simplifyTo {
      TableRead(
        tzr.typ,
        false,
        tzrr.copy(options = Some(NativeReaderOptions(intersection, tnr.fullType.keyType, true))),
      )
    }
  }

  @Disabled
  @Test def testFilterIntervalsKeyByToFilter(implicit ctx: ExecuteContext): Unit = {
    var t: TableIR = TableRange(100, 10)
    t = TableMapRows(
      t,
      InsertFields(
        Ref(TableIR.rowName, t.typ.rowType),
        FastSeq(("x", I32(1) - GetField(Ref(TableIR.rowName, t.typ.rowType), "idx"))),
      ),
    )
    t = TableKeyBy(t, FastSeq("x"))
    t = TableFilterIntervals(
      t,
      FastSeq(Interval(RowSeq(-10), RowSeq(10), includesStart = true, includesEnd = false)),
      keep = true,
    )

    val t2 = Simplify(ctx, t)
    assert(t2 match {
      case TableKeyBy(TableFilter(child, _), _, _, _) =>
        !Exists(child, _.isInstanceOf[TableFilterIntervals])
      case _ => false
    })
  }

  def ref(typ: Type) = Ref(Name("#undefined"), typ)

  def testUnaryBooleanSimplification() =
    Seq(
      (ApplyUnaryPrimOp(Bang, ApplyUnaryPrimOp(Bang, ref(TBoolean))), ref(TBoolean))
    )

  @ParameterizedTest
  def testUnaryBooleanSimplification(input: IR, expected: IR)(implicit ctx: ExecuteContext): Unit =
    input should simplifyTo(expected)

  def testUnaryPrimOpPushesThroughIf = {
    def p = Ref(Name("papa"), TBoolean)
    def q = Ref(Name("quebec"), TBoolean)
    def r = Ref(Name("romeo"), TBoolean)
    def x = Ref(Name("xray"), TInt32)

    FastSeq(
      // the op folds in a constant branch
      ApplyUnaryPrimOp(Negate, If(p, x, I32(3))) ->
        If(p, ApplyUnaryPrimOp(Negate, x), I32(-3)),
      // double negation cancels per-branch
      ApplyUnaryPrimOp(Bang, If(p, ApplyUnaryPrimOp(Bang, q), r)) ->
        If(p, q, ApplyUnaryPrimOp(Bang, r)),
      // the op is transparent to a missing branch
      ApplyUnaryPrimOp(Negate, If(p, NA(TInt32), x)) ->
        If(p, NA(TInt32), ApplyUnaryPrimOp(Negate, x)),
    )
  }

  @ParameterizedTest
  def testUnaryPrimOpPushesThroughIf(input: IR, expected: IR)(implicit ctx: ExecuteContext): Unit =
    input should simplifyTo(expected)

  def testUnaryIntegralSimplification() =
    Array(TInt32, TInt64).toSeq.flatMap { typ =>
      Seq(
        (ApplyUnaryPrimOp(Negate, ApplyUnaryPrimOp(Negate, ref(typ))), ref(typ)),
        (ApplyUnaryPrimOp(BitNot, ApplyUnaryPrimOp(BitNot, ref(typ))), ref(typ)),
        (
          ApplyUnaryPrimOp(Negate, ApplyUnaryPrimOp(BitNot, ref(typ))),
          ApplyUnaryPrimOp(Negate, ApplyUnaryPrimOp(BitNot, ref(typ))),
        ),
        (
          ApplyUnaryPrimOp(BitNot, ApplyUnaryPrimOp(Negate, ref(typ))),
          ApplyUnaryPrimOp(BitNot, ApplyUnaryPrimOp(Negate, ref(typ))),
        ),
      )
    }

  @ParameterizedTest
  def testUnaryIntegralSimplification(input: IR, expected: IR)(implicit ctx: ExecuteContext): Unit =
    input should simplifyTo(expected)

  def testBinaryIntegralSimplification() =
    Array((Literal.coerce(TInt32, _)) -> TInt32, (Literal.coerce(TInt64, _)) -> TInt64).toSeq
      .flatMap {
        case (pure, typ) =>
          Seq(
            // Addition
            (
              ApplyBinaryPrimOp(Add(), ref(typ), ref(typ)),
              ApplyBinaryPrimOp(Multiply(), pure(2), ref(typ)),
            ),
            (ApplyBinaryPrimOp(Add(), pure(0), ref(typ)), ref(typ)),
            (ApplyBinaryPrimOp(Add(), ref(typ), pure(0)), ref(typ)),

            // Subtraction
            (ApplyBinaryPrimOp(Subtract(), ref(typ), ref(typ)), pure(0)),
            (
              ApplyBinaryPrimOp(Subtract(), pure(0), ref(typ)),
              ApplyUnaryPrimOp(Negate, ref(typ)),
            ),
            (ApplyBinaryPrimOp(Subtract(), ref(typ), pure(0)), ref(typ)),

            // Multiplication
            (ApplyBinaryPrimOp(Multiply(), pure(0), ref(typ)), pure(0)),
            (ApplyBinaryPrimOp(Multiply(), ref(typ), pure(0)), pure(0)),
            (ApplyBinaryPrimOp(Multiply(), pure(1), ref(typ)), ref(typ)),
            (ApplyBinaryPrimOp(Multiply(), ref(typ), pure(1)), ref(typ)),
            (
              ApplyBinaryPrimOp(Multiply(), pure(-1), ref(typ)),
              ApplyUnaryPrimOp(Negate, ref(typ)),
            ),
            (
              ApplyBinaryPrimOp(Multiply(), ref(typ), pure(-1)),
              ApplyUnaryPrimOp(Negate, ref(typ)),
            ),

            // Div (truncated to -Inf)
            (ApplyBinaryPrimOp(RoundToNegInfDivide(), ref(typ), ref(typ)), pure(1)),
            (ApplyBinaryPrimOp(RoundToNegInfDivide(), pure(0), ref(typ)), pure(0)),
            (
              ApplyBinaryPrimOp(RoundToNegInfDivide(), ref(typ), pure(0)),
              Die("division by zero", typ),
            ),
            (ApplyBinaryPrimOp(RoundToNegInfDivide(), ref(typ), pure(1)), ref(typ)),
            (
              ApplyBinaryPrimOp(RoundToNegInfDivide(), ref(typ), pure(-1)),
              ApplyUnaryPrimOp(Negate, ref(typ)),
            ),

            // Bitwise And
            (ApplyBinaryPrimOp(BitAnd(), pure(0), ref(typ)), pure(0)),
            (ApplyBinaryPrimOp(BitAnd(), ref(typ), pure(0)), pure(0)),
            (ApplyBinaryPrimOp(BitAnd(), pure(-1), ref(typ)), ref(typ)),
            (ApplyBinaryPrimOp(BitAnd(), ref(typ), pure(-1)), ref(typ)),

            // Bitwise Or
            (ApplyBinaryPrimOp(BitOr(), pure(0), ref(typ)), ref(typ)),
            (ApplyBinaryPrimOp(BitOr(), ref(typ), pure(0)), ref(typ)),
            (ApplyBinaryPrimOp(BitOr(), pure(-1), ref(typ)), pure(-1)),
            (ApplyBinaryPrimOp(BitOr(), ref(typ), pure(-1)), pure(-1)),

            // Bitwise Xor
            (ApplyBinaryPrimOp(BitXOr(), ref(typ), ref(typ)), pure(0)),
            (ApplyBinaryPrimOp(BitXOr(), ref(typ), pure(0)), ref(typ)),
            (ApplyBinaryPrimOp(BitXOr(), pure(0), ref(typ)), ref(typ)),
          ) ++
            // Shifts
            Array(LeftShift(), RightShift(), LogicalRightShift()).toSeq.flatMap { shift =>
              Seq(
                (ApplyBinaryPrimOp(shift, pure(0), ref(TInt32)), pure(0)),
                (ApplyBinaryPrimOp(shift, ref(typ), I32(0)), ref(typ)),
              )
            }
      }

  @ParameterizedTest
  def testBinaryIntegralSimplification(input: IR, expected: IR)(implicit ctx: ExecuteContext)
    : Unit =
    input should simplifyTo(expected)

  def testBinaryFloatingSimplification() =
    Array(
      (Literal.coerce(TFloat32, _)) -> TFloat32,
      (Literal.coerce(TFloat64, _)) -> TFloat64,
    ).toSeq.flatMap { case (pure, typ) =>
      Seq(
        // Addition
        (ApplyBinaryPrimOp(Add(), pure(0), ref(typ)), ref(typ)),
        (ApplyBinaryPrimOp(Add(), ref(typ), pure(0)), ref(typ)),

        // Subtraction
        (ApplyBinaryPrimOp(Subtract(), pure(0), ref(typ)), ApplyUnaryPrimOp(Negate, ref(typ))),
        (ApplyBinaryPrimOp(Subtract(), ref(typ), pure(0)), ref(typ)),

        // Multiplication
        (ApplyBinaryPrimOp(Multiply(), pure(1), ref(typ)), ref(typ)),
        (ApplyBinaryPrimOp(Multiply(), ref(typ), pure(1)), ref(typ)),
        (
          ApplyBinaryPrimOp(Multiply(), pure(-1), ref(typ)),
          ApplyUnaryPrimOp(Negate, ref(typ)),
        ),
        (
          ApplyBinaryPrimOp(Multiply(), ref(typ), pure(-1)),
          ApplyUnaryPrimOp(Negate, ref(typ)),
        ),

        // Div (truncated to -Inf)
        (ApplyBinaryPrimOp(RoundToNegInfDivide(), ref(typ), pure(1)), ref(typ)),
        (
          ApplyBinaryPrimOp(RoundToNegInfDivide(), ref(typ), pure(-1)),
          ApplyUnaryPrimOp(Negate, ref(typ)),
        ),
      )
    }

  @ParameterizedTest
  def testBinaryFloatingSimplification(input: IR, expected: IR)(implicit ctx: ExecuteContext)
    : Unit =
    input should simplifyTo(expected)

  def testBlockMatrixSimplification() = {
    val matrix =
      ValueToBlockMatrix(
        MakeArray((1 to 4).map(i => F64(i.toDouble)), TArray(TFloat64)),
        FastSeq(2L, 2L),
        10,
      )

    Seq(
      (BlockMatrixBroadcast(matrix, 0 to 1, matrix.shape, matrix.blockSize), matrix),
      (bmMap(matrix, true)(x => x), matrix),
      (
        bmMap(matrix, true)(_ => F64(2356)),
        BlockMatrixBroadcast(
          ValueToBlockMatrix(F64(2356), FastSeq(1, 1), matrix.blockSize),
          FastSeq(),
          matrix.shape,
          matrix.blockSize,
        ),
      ),
    )
  }

  @ParameterizedTest
  def testBlockMatrixSimplification(
    input: BlockMatrixIR,
    expected: BlockMatrixIR,
  )(implicit ctx: ExecuteContext
  ): Unit =
    input should simplifyTo(expected)

  def testTestSwitchSimplification() =
    Seq(
      (I32(-1), I32(-1), IndexedSeq.tabulate(5)(I32), I32(-1)),
      (I32(1), I32(-1), IndexedSeq.tabulate(5)(I32), I32(1)),
      (
        ref(TInt32),
        I32(-1),
        IndexedSeq.tabulate(5)(I32),
        Switch(ref(TInt32), I32(-1), IndexedSeq.tabulate(5)(I32)),
      ),
      (I32(256), I32(-1), IndexedSeq.empty[IR], I32(-1)),
      (
        ref(TInt32),
        I32(-1),
        IndexedSeq.empty[IR],
        Switch(ref(TInt32), I32(-1), IndexedSeq.empty[IR]),
      ),
    )

  @ParameterizedTest
  def testTestSwitchSimplification(
    x: IR,
    default: IR,
    cases: IndexedSeq[IR],
    expected: BaseIR,
  )(implicit ctx: ExecuteContext
  ): Unit =
    Switch(x, default, cases) should simplifyTo(expected)

  def testIfSimplification() = {
    val x = Ref(freshName(), TInt32)
    val y = Ref(freshName(), TInt32)
    val c = Ref(freshName(), TBoolean)

    Seq(
      (True(), x, Die("Failure", x.typ), x),
      (False(), Die("Failure", x.typ), x, x),
      (IsNA(x), NA(x.typ), x, x),
      (ApplyUnaryPrimOp(Bang, c), x, y, If(c, y, x)),
      (c, If(c, x, y), y, If(c, x, y)),
      (c, x, If(c, x, y), If(c, x, y)),
      (IsNA(y), x, x.deepCopy, x),
      (c, x, x.deepCopy, If(c, x, x.deepCopy)),
      (c, True(), False(), c),
      (c, False(), True(), ApplyUnaryPrimOp(Bang, c)),
    )
  }

  @ParameterizedTest
  def testIfSimplification(
    pred: IR,
    cnsq: IR,
    altr: IR,
    expected: BaseIR,
  )(implicit ctx: ExecuteContext
  ): Unit =
    If(pred, cnsq, altr) should simplifyTo(expected)

  @Test def testEqualBranchIfKeepsRequiredness(implicit ctx: ExecuteContext): Unit = {
    val tr = TableRange(4, 2)
    val row = Ref(TableIR.rowName, tr.typ.rowType)
    val pred = ApplyComparisonOp(EQ, GetField(row, "idx"), I32(0))
    val mapped =
      TableMapRows(tr, InsertFields(row, FastSeq("same" -> If(pred, I32(1), I32(1)))))
    val simplified = Simplify(ctx, mapped).asInstanceOf[TableIR]
    val req = Requiredness(simplified, ctx).r.lookup(simplified).asInstanceOf[RTable]
    assert(
      req.field("same").required,
      s"\n${Pretty.sexprStyle(simplified)}\n$req",
    )
  }

  def testLandSimplification() = {
    def na = NA(TBoolean)
    def x = Ref(Name("x"), TBoolean)
    def y = Ref(Name("y"), TBoolean)

    Seq(
      (True() && x, x),
      (x && True(), x),
      // Kleene logic: a False operand wins even when the other side is missing
      (False() && x, False()),
      (na && False(), False()),
      (na && True(), na),
      (x && x, x),

      // -- does not re-write --
      (x && y, x && y),
      (na && x, na && x),
      (x && na, x && na),
      // left operand must be evaluated for effects
      (x && False(), x && False()),
    )
  }

  @ParameterizedTest
  def testLandSimplification(ir: IR, expected: BaseIR)(implicit ctx: ExecuteContext): Unit =
    ir should simplifyTo(expected)

  def testLorSimplification() = {
    def na = NA(TBoolean)
    def x = Ref(Name("x"), TBoolean)
    def y = Ref(Name("y"), TBoolean)

    Seq(
      (False() || x, x),
      (x || False(), x),
      // Kleene logic: a True operand wins even when the other side is missing
      (True() || x, True()),
      (na || True(), True()),
      (na || False(), na),
      (x || x, x),

      // -- does not re-write --
      (x || y, x || y),
      (na || x, na || x),
      (x || na, x || na),
      // left operand must be evaluated for effects
      (x || True(), x || True()),
    )
  }

  @ParameterizedTest
  def testLorSimplification(ir: IR, expected: BaseIR)(implicit ctx: ExecuteContext): Unit =
    ir should simplifyTo(expected)

  def testCoalesceSimplification() = {
    def x = Ref(Name("x"), TInt32)

    Seq(
      (Coalesce(FastSeq(x)), x),
      // an NA can never supply the value
      (Coalesce(FastSeq(NA(TInt32), x)), x),
      (Coalesce(FastSeq(x, NA(TInt32))), x),
      (Coalesce(FastSeq(x, NA(TInt32), x)), Coalesce(FastSeq(x, x))),
      (Coalesce(FastSeq(NA(TInt32), NA(TInt32))), NA(TInt32)),
      // values after the first definitely-defined value are dropped
      (Coalesce(FastSeq(I32(1), x)), I32(1)),
    )
  }

  @ParameterizedTest
  def testCoalesceSimplification(ir: IR, expected: BaseIR)(implicit ctx: ExecuteContext): Unit =
    ir should simplifyTo(expected)

  def testIsNASimplification() = {
    val s = ref(TStream(TInt32))
    val a = ref(TArray(TInt32))
    val x = ref(TInt32)
    val st = ref(TStruct("a" -> TInt32))
    val elt = freshName()

    Seq(
      (IsNA(NA(TInt32)), True()),
      (IsNA(MakeStream(FastSeq(I32(1)), TStream(TInt32))), False()),
      (IsNA(StreamRange(I32(0), I32(5), I32(1))), False()),
      (IsNA(StreamMap(s, elt, IsNA(Ref(elt, TInt32)))), IsNA(s)),
      (IsNA(StreamFilter(s, elt, IsNA(Ref(elt, TInt32)))), IsNA(s)),
      (
        IsNA(StreamFlatMap(s, elt, MakeStream(FastSeq(Ref(elt, TInt32)), TStream(TInt32)))),
        IsNA(s),
      ),
      (IsNA(ToArray(s)), IsNA(s)),
      (IsNA(ToStream(a)), IsNA(a)),
      (IsNA(ToArray(StreamMap(ToStream(a), elt, IsNA(Ref(elt, TInt32))))), IsNA(a)),
      (IsNA(Cast(x, TInt64)), IsNA(x)),
      (IsNA(SelectFields(st, FastSeq("a"))), IsNA(st)),
      (
        IsNA(Let(FastSeq(elt -> x), Ref(elt, TInt32))),
        Let(FastSeq(elt -> x), IsNA(Ref(elt, TInt32))),
      ),
      /* nodes with more than one strict child are transparent when every other child is definitely
       * defined */
      (IsNA(StreamTake(s, I32(2))), IsNA(s)),
      (IsNA(StreamDrop(s, I32(2))), IsNA(s)),
      (IsNA(a.slice(I32(1), Some(I32(3)))), IsNA(a)),
      // ...but not when the other children may be missing
      (IsNA(StreamTake(s, x)), IsNA(StreamTake(s, x))),
    )
  }

  @ParameterizedTest
  def testIsNASimplification(ir: IR, expected: BaseIR)(implicit ctx: ExecuteContext): Unit =
    ir should simplifyTo(expected)

  def testArraySliceSimplification() = {
    val s = ref(TStream(TInt32))
    val a = ref(TArray(TInt32))

    Seq(
      (a.slice(I32(0), Some(ArrayLen(a))), a),
      (a.slice(I32(0), None), a),
      // degenerate takes and drops cascade via the `StreamTake`/`StreamDrop` rules,
      // and `ToStream(ToArray(s))` cancels
      (ToArray(s).slice(I32(0), Some(I32(3))), ToArray(StreamTake(s, I32(3)))),
      (
        ToArray(s).slice(I32(2), Some(I32(5))),
        ToArray(StreamTake(StreamDrop(s, I32(2)), I32(3))),
      ),
      // an empty slice preserves the missingness of its argument
      (
        ToArray(s).slice(I32(3), Some(I32(2))),
        ToArray(StreamTake(StreamDrop(s, I32(3)), I32(0))),
      ),
      // array tail can be windowed without copying
      (a.slice(I32(1), None), ToArray(StreamDrop(ToStream(a), I32(1)))),

      // identity
      (a.slice(I32(0), None), a),
      (a.slice(I32(0), Some(a.ir.len)), a),

      // -- does not re-write --
      (a.slice(I32(1), Some(I32(5))), a.slice(I32(1), Some(I32(5)))),
      // negative bounds count from the end of the array
      (a.slice(I32(-2), None), a.slice(I32(-2), None)),
      (a.slice(I32(0), Some(I32(-2))), a.slice(I32(0), Some(I32(-2)))),
      // non-unit steps reorder or skip elements
      (a.slice(I32(2), None, I32(2)), a.slice(I32(2), None, I32(2))),
    )
  }

  @ParameterizedTest
  def testArraySliceSimplification(ir: IR, expected: BaseIR)(implicit ctx: ExecuteContext): Unit =
    ir should simplifyTo(expected)

  def testMakeStruct() = {
    val s = ref(TStruct(
      "a" -> TInt32,
      "b" -> TInt64,
      "c" -> TFloat32,
    ))

    def get(name: String) = GetField(s, name)

    Seq(
      (
        FastSeq("x" -> get("a")),
        CastRename(SelectFields(s, FastSeq("a")), TStruct("x" -> TInt32)),
      ),
      (
        FastSeq("x" -> get("a"), "y" -> get("b")),
        CastRename(SelectFields(s, FastSeq("a", "b")), TStruct("x" -> TInt32, "y" -> TInt64)),
      ),
      (
        FastSeq("a" -> get("a"), "b" -> get("b")),
        SelectFields(s, FastSeq("a", "b")),
      ),
      (
        FastSeq("a" -> get("a"), "b" -> get("b"), "c" -> get("c")),
        s,
      ),
    )
  }

  @ParameterizedTest
  def testMakeStruct(fields: IndexedSeq[(String, IR)], expected: IR)(implicit ctx: ExecuteContext)
    : Unit =
    MakeStruct(fields) should simplifyTo(expected)

  def testCastSimplify() =
    Seq(
      (TInt32, TFloat32, false),
      (TInt32, TInt64, true),
      (TInt64, TInt32, false),
      (TInt32, TFloat64, true),
      (TFloat32, TFloat64, true),
      (TFloat64, TFloat32, false),
    )

  @ParameterizedTest
  def testCastSimplify(t1: Type, t2: Type, simplifies: Boolean)(implicit ctx: ExecuteContext)
    : Unit = {
    val x = ref(t1)
    val ir = Cast(Cast(x, t2), t1)
    ir should simplifyTo(if (simplifies) x else ir)
  }
}
