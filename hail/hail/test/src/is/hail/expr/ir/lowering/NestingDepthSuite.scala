package is.hail.expr.ir.lowering

import is.hail.ParameterizedTest
import is.hail.backend.ExecuteContext
import is.hail.collection.FastSeq
import is.hail.expr.Nat
import is.hail.expr.ir._
import is.hail.expr.ir.defs._
import is.hail.types.virtual._

class NestingDepthSuite {

  def range: IR = StreamRange(I32(0), I32(10), I32(1))

  def let(scope: Scope)(body: Ref => IR): (Block, Ref) = {
    val x = Ref(freshName(), TInt32)
    (Block(FastSeq(Binding(x.name, I32(0), scope)), body(x)), x)
  }

  def atRoot(scope: Scope)(body: Ref => IR): (BaseIR, Block, Scope, Ref) = {
    val (b, x) = let(scope)(body)
    (b, b, scope, x)
  }

  def testSameDepth()(implicit ctx: ExecuteContext): IndexedSeq[(BaseIR, Block, Scope, Ref)] = {
    def inRelational(place: IR => BaseIR): (BaseIR, Block, Scope, Ref) = {
      val (b, x) = let(Scope.EVAL)(x => x)
      (place(b), b, Scope.EVAL, x)
    }

    def inLaterBinding(scope: Scope): (BaseIR, Block, Scope, Ref) = {
      val x = Ref(freshName(), TInt32)
      val b = Block(FastSeq(Binding(x.name, I32(0), scope), Binding(freshName(), x, scope)), I32(0))
      (b, b, scope, x)
    }

    FastSeq(Scope.EVAL, Scope.AGG, Scope.SCAN).map(inLaterBinding) ++ FastSeq(
      atRoot(Scope.EVAL)(x => fold2IR(range, I32(0))((_, accs) => accs.head)(_ => x)),
      atRoot(Scope.AGG)(x => aggFoldIR(I32(0))(_ => x)((l, _) => l)),
      atRoot(Scope.SCAN)(x => aggFoldIR(I32(0), isScan = true)(_ => x)((l, _) => l)),
      inRelational(b => TableMapRows(TableRange(1, 1), makestruct("x" -> b))),
      inRelational(b => TableFilter(TableRange(1, 1), b)),
      inRelational(b => TableCount(TableMapRows(TableRange(1, 1), makestruct("x" -> b)))),
      inRelational(b => MatrixMapRows(MatrixIR.range(ctx, 1, 1, None), makestruct("x" -> b))),
    )
  }

  @ParameterizedTest
  def testSameDepth(ir: BaseIR, d: Block, scope: Scope, use: Ref)(implicit ctx: ExecuteContext)
    : Unit = {
    val depth = NestingDepth(ctx, ir)
    assert(depth.lookupRef(use) == depth.lookupBinding(d, scope))
  }

  def testDifferentDepth(): IndexedSeq[(BaseIR, Block, Scope, Ref)] = {
    val aggCases = FastSeq(false, true).flatMap { isScan =>
      FastSeq[Ref => IR](
        x => aggArrayPerElement(ToArray(range), isScan = isScan)((_, _) => x),
        x => AggGroupBy(I32(0), x, isScan),
      )
    }

    val others = FastSeq[Ref => IR](
      x => mapIR(range)(_ => x),
      x => filterIR(range)(_ => x),
      x => flatMapIR(range)(_ => x),
      x => forIR(range)(_ => x),
      x => takeWhile(range)(_ => x),
      x => dropWhile(range)(_ => x),
      x => foldIR(range, I32(0))((_, _) => x),
      x => streamScanIR(range, I32(0))((_, _) => x),
      x => zipIR(FastSeq(range, range), ArrayZipBehavior.TakeMinLength)(_ => x),
      x => TailLoop(freshName(), FastSeq(freshName() -> I32(0)), TInt32, x),
      x => {
        val loop = freshName()
        TailLoop(loop, FastSeq(freshName() -> I32(0)), TInt32, Recur(loop, FastSeq(x), TInt32))
      },
      x => ndMap(In(0, TNDArray(TInt32, Nat(1))))(_ => x),
      x => StreamAgg(range, freshName(), ApplyAggOp(Collect())(x)),
      x => StreamAggScan(range, freshName(), x),
      x => StreamAggScan(range, freshName(), ApplyScanOp(Collect())(x)),
      x => ArraySort(range, freshName(), freshName(), x),
      x => RunAggScan(range, freshName(), Void(), x, Void(), FastSeq()),
      x => RunAggScan(range, freshName(), Void(), Void(), x, FastSeq()),
      x => StreamBufferedAggregate(range, x, Void(), Void(), freshName(), FastSeq(), 8),
      x => StreamBufferedAggregate(range, Void(), x, Void(), freshName(), FastSeq(), 8),
      x => StreamBufferedAggregate(range, Void(), Void(), x, freshName(), FastSeq(), 8),
    )

    (aggCases ++ others).map(atRoot(Scope.EVAL))
  }

  @ParameterizedTest
  def testDifferentDepth(ir: BaseIR, d: Block, scope: Scope, use: Ref)(implicit ctx: ExecuteContext)
    : Unit = {
    val depth = NestingDepth(ctx, ir)
    assert(depth.lookupRef(use) != depth.lookupBinding(d, scope))
  }
}
