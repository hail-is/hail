package is.hail.expr.ir.lowering

import is.hail.backend.ExecuteContext
import is.hail.expr.ir.{BaseIR, Binds, Memo, Name, RefEquality, Scope, Scopes}
import is.hail.expr.ir.defs._
import is.hail.expr.ir.lowering.invariant.NoSharedNodes
import is.hail.utils.TimedBlock

case class ScopedDepth(eval: Int, agg: Int, scan: Int) {
  def incrementEval: ScopedDepth = ScopedDepth(eval + 1, agg, scan)
}

object ScopedDepth {
  type E[_] = ScopedDepth

  implicit private[lowering] object scopes extends Scopes[E] {
    override def empty[A](e: E[A]): E[A] = ScopedDepth(e.eval, 0, 0)

    override def bind[A](e: E[A], s: Scope, bs: Seq[(Name, A)]): E[A] =
      s match {
        case Scope.EVAL => e.copy(eval = e.eval + 1)
        case Scope.AGG => e.copy(agg = e.agg + 1)
        case Scope.SCAN => e.copy(scan = e.scan + 1)
      }

    override def create[A](e: E[A], s: Scope): E[A] =
      s match {
        case Scope.EVAL => e
        case Scope.AGG => e.copy(agg = e.eval)
        case Scope.SCAN => e.copy(scan = e.eval)
      }

    override def drop[A](e: E[A], s: Scope): E[A] =
      s match {
        case Scope.EVAL => e.copy(eval = 0)
        case Scope.AGG => e.copy(agg = 0)
        case Scope.SCAN => e.copy(scan = 0)
      }

    override def promote[A](e: E[A], s: Scope): E[A] =
      s match {
        case Scope.EVAL => e
        case Scope.AGG => e.copy(eval = e.agg, agg = 0)
        case Scope.SCAN => e.copy(eval = e.scan, scan = 0)
      }
  }
}

// A use and its def have the same nesting depth only if computing the
// def's value at the use runs it no more often than the def does.
final class NestingDepth(private val memo: Memo[ScopedDepth]) {
  def lookupRef(x: RefEquality[BaseRef]): Int = memo.lookup(x).eval
  def lookupRef(x: BaseRef): Int = memo.lookup(x).eval

  def lookupBinding(x: Block, scope: Scope): Int = scope match {
    case Scope.EVAL => memo(x).eval
    case Scope.AGG => memo(x).agg
    case Scope.SCAN => memo(x).scan
  }
}

object NestingDepth {
  def apply(ctx: ExecuteContext, ir0: BaseIR): NestingDepth =
    TimedBlock.enter {

      val memo = Memo.empty[ScopedDepth]

      def computeIR(ir: BaseIR, depth: ScopedDepth.E[Unit]): Unit = {

        def go(f: (BaseIR, ScopedDepth) => ScopedDepth): Unit =
          ir.forEachChildWithEnv(depth)((_, _) => ())((c, d) => computeIR(c, f(c, d)))

        ir match {
          case Block(bindings, body) =>
            memo.bind(ir, depth)
            bindings.foreach(b => computeIR(b.value, Binds.aggSeq(depth, b.scope)))
            computeIR(body, depth)
          case _: BaseRef =>
            memo.bind(ir, depth)
            go((_, d) => d)
          case StreamFold2(_, _, _, _, result) =>
            go((c, d) => if (c eq result) depth else d)
          case AggGroupBy(_, aggIR, _) =>
            go((c, d) => if (c eq aggIR) d.incrementEval else d) // per group
          case AggFold(_, seqOp, _, _, _, isScan) =>
            val s = if (isScan) Scope.SCAN else Scope.AGG
            go((c, d) => if (c eq seqOp) Binds.aggSeq(depth, s) else d)
          case StreamBufferedAggregate(_, initAggs, _, _, _, _, _) =>
            go((c, d) => if (c eq initAggs) d.incrementEval else d)
          case _ =>
            go((_, d) => d)
        }
      }

      NoSharedNodes.verify(ctx, ir0)
      computeIR(ir0, ScopedDepth(0, 0, 0))
      new NestingDepth(memo)
    }
}
