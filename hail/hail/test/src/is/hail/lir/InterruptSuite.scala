package is.hail.lir

import is.hail.ParameterizedTest
import is.hail.annotations.Region
import is.hail.asm4s._
import is.hail.backend.ExecuteContext
import is.hail.collection.FastSeq
import is.hail.expr.ir.{
  atomToPrimitiveIR, filterIR, intToIR, irToPrimitiveIR, longToIR, rangeIR, streamSumIR, tailLoop,
  Compile, EmitFunctionBuilder, Name, SingleCodeEmitParamType,
}
import is.hail.expr.ir.defs.{If, In}
import is.hail.types.physical.stypes.Int64SingleCodeType
import is.hail.types.virtual.TInt64

import scala.collection.immutable.ArraySeq

import org.scalatest.matchers.should.Matchers._

class InterruptSuite {

  private[this] def withPreInterrupted[A](body: => A): A = {
    Thread.currentThread().interrupt()
    try body
    finally Thread.interrupted(): Unit
  }

  private[this] def whileLoopFn(implicit ctx: ExecuteContext) = {
    val fb = EmitFunctionBuilder[Int, Int](ctx, "WhileLoop")
    fb.emitWithBuilder { cb =>
      val n = fb.getCodeParam[Int](1)
      val i = cb.newLocal[Int]("i", 0)
      val sum = cb.newLocal[Int]("sum", 0)
      cb.while_(
        i < n, {
          cb.assign(sum, sum + i)
          cb.assign(i, i + 1)
        },
      )
      sum
    }
    fb.resultWithIndex()(ctx.theHailClassLoader, ctx.fs, ctx.taskContext, ctx.r)
  }

  private[this] def doWhileLoopFn(implicit ctx: ExecuteContext) = {
    val fb = EmitFunctionBuilder[Int, Int](ctx, "DoWhileLoop")
    fb.emitWithBuilder { cb =>
      val n = fb.getCodeParam[Int](1)
      val i = cb.newLocal[Int]("i", 0)
      cb.loop { L =>
        cb.assign(i, i + 1)
        cb.if_(i < n, cb.goto(L))
      }
      i
    }
    fb.resultWithIndex()(ctx.theHailClassLoader, ctx.fs, ctx.taskContext, ctx.r)
  }

  private[this] def nestedLoopFn(implicit ctx: ExecuteContext) = {
    val fb = EmitFunctionBuilder[Int, Int, Int](ctx, "NestedLoop")
    fb.emitWithBuilder { cb =>
      val n = fb.getCodeParam[Int](1)
      val m = fb.getCodeParam[Int](2)
      val i = cb.newLocal[Int]("i", 0)
      val sum = cb.newLocal[Int]("sum", 0)
      cb.loop { Louter =>
        val j = cb.newLocal[Int]("j", 0)
        cb.while_(
          j < m, {
            cb.assign(sum, sum + 1)
            cb.assign(j, j + 1)
          },
        )
        cb.assign(i, i + 1)
        cb.if_(i < n, cb.goto(Louter))
      }
      sum
    }
    fb.resultWithIndex()(ctx.theHailClassLoader, ctx.fs, ctx.taskContext, ctx.r)
  }

  def testInterruptOnBackEdge(implicit ctx: ExecuteContext): IndexedSeq[(() => Any, Any)] = {
    val whileFn = whileLoopFn
    val doWhileFn = doWhileLoopFn
    val nestedFn = nestedLoopFn

    val (_, streamFilterCompiled) =
      Compile[AsmFunction2RegionLongInt](
        ctx,
        FastSeq((Name("p"), SingleCodeEmitParamType(true, Int64SingleCodeType))),
        FastSeq(classInfo[Region], LongInfo),
        IntInfo,
        streamSumIR(
          filterIR(rangeIR(100))(x =>
            x.toL.ceq(In(0, SingleCodeEmitParamType(true, Int64SingleCodeType)))
          )
        ),
      )
    val streamFilterFn =
      streamFilterCompiled(ctx.theHailClassLoader, ctx.fs, ctx.taskContext, ctx.r)

    val (_, tailLoopCompiled) =
      Compile[AsmFunction1RegionLong](
        ctx,
        FastSeq(),
        FastSeq(classInfo[Region]),
        LongInfo,
        tailLoop(TInt64, 0L) { case (recur, Seq(i)) =>
          If(i < 10L, recur(ArraySeq(i + 1L)), i)
        },
      )
    val tailLoopFn = tailLoopCompiled(ctx.theHailClassLoader, ctx.fs, ctx.taskContext, ctx.r)

    ArraySeq(
      (() => whileFn(10), 45),
      (() => doWhileFn(5), 5),
      (() => nestedFn(2, 10), 20),
      (() => streamFilterFn(ctx.r, -1L), 0),
      (() => tailLoopFn(ctx.r), 10L),
    )
  }

  @ParameterizedTest
  def testInterruptOnBackEdge(run: () => Any, expected: Any): Unit = {
    run() shouldBe expected
    withPreInterrupted {
      a[InterruptedException] should be thrownBy run()
      Thread.currentThread().isInterrupted shouldBe false
    }
  }

  def testNoInterruptWithoutBackEdge(implicit ctx: ExecuteContext): IndexedSeq[(() => Any, Any)] = {
    val acyclicFb = EmitFunctionBuilder[Int, Int](ctx, "Acyclic")
    acyclicFb.emitWithBuilder { cb =>
      val x = acyclicFb.getCodeParam[Int](1)
      val res = cb.newLocal[Int]("res", 0)
      cb.if_(x > 0, cb.assign(res, x + 1), cb.assign(res, x - 1))
      res
    }
    val acyclicFn =
      acyclicFb.resultWithIndex()(ctx.theHailClassLoader, ctx.fs, ctx.taskContext, ctx.r)
    val whileFn = whileLoopFn
    val doWhileFn = doWhileLoopFn
    val nestedFn = nestedLoopFn

    ArraySeq(
      // acyclic method has no loops
      (() => acyclicFn(5), 6),
      // 0-iteration while loop never hits the back-edge
      (() => whileFn(0), 0),
      // single-pass do-while exits without taking the conditional back-edge trampoline
      (() => doWhileFn(1), 1),
      // nested loop runs 10 inner iterations without taking the outer back-edge
      (() => nestedFn(1, 10), 10),
    )
  }

  @ParameterizedTest
  def testNoInterruptWithoutBackEdge(run: () => Any, expected: Any): Unit =
    withPreInterrupted {
      run() shouldBe expected
      Thread.currentThread().isInterrupted shouldBe true
    }
}
