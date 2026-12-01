package is.hail.expr.ir

import is.hail.collection.implicits.toRichIndexedSeqAnyRef
import is.hail.types.virtual.{Type, VType}
import is.hail.utils.StackSafe._

import scala.collection.immutable.ArraySeq

case class Name(str: String) {
  override def toString: String = str
}

/** @param tag
  *   identifies this node's class, for dispatch with `@switch`. See [[Tag]]. It is a field, not a
  *   method, so reading it is a load rather than a virtual call.
  */
abstract class BaseIR(final val tag: Tag) {
  def typ: VType

  protected def childrenSeq: IndexedSeq[BaseIR]

  def children: Iterable[BaseIR] = childrenSeq

  def getChild(idx: Int): BaseIR = childrenSeq(idx)

  protected def copyWithNewChildren(newChildren: IndexedSeq[BaseIR]): BaseIR

  def deepCopy: BaseIR =
    copyWithNewChildren(newChildren = childrenSeq.map(_.deepCopy))

  // For use as a boolean flag by IR passes. Each pass uses a different sentinel value to encode
  // "true" (and anything else is false). As long as we maintain the global invariant that no
  // two passes use the same sentinel value, this allows us to reuse this field across passes
  // without ever having to initialize it at the start of a pass.
  // New sentinel values can be obtained by `nextFlag` on `IRMetadata`.
  var mark: Int = 0

  private def rebuilt(cs: IndexedSeq[BaseIR], newChildren: IndexedSeq[BaseIR]): BaseIR =
    if (cs.elementsSameObjects(newChildren)) this else copyWithNewChildren(newChildren)

  def mapChildrenWithIndex(f: (BaseIR, Int) => BaseIR): BaseIR = {
    val cs = childrenSeq
    if (cs.isEmpty) this
    else rebuilt(cs, cs.view.zipWithIndex.map(f.tupled).to(ArraySeq))
  }

  def mapChildren(f: BaseIR => BaseIR): BaseIR = {
    val cs = childrenSeq
    if (cs.isEmpty) this
    else rebuilt(cs, cs.map(f))
  }

  def mapChildrenWithIndexStackSafe(f: (BaseIR, Int) => StackFrame[BaseIR]): StackFrame[BaseIR] = {
    val cs = childrenSeq
    if (cs.isEmpty) done(this)
    else cs.iterator.zipWithIndex.map(f.tupled).collectRecur.map(rebuilt(cs, _))
  }

  def mapChildrenStackSafe(f: BaseIR => StackFrame[BaseIR]): StackFrame[BaseIR] = {
    val cs = childrenSeq
    if (cs.isEmpty) done(this)
    else cs.mapRecur(f).map(rebuilt(cs, _))
  }

  def forEachChildWithEnv[E[_]: Scopes, A](
    env: E[A]
  )(
    v: (Name, Type) => A
  )(
    f: (BaseIR, E[A]) => Unit
  ): Unit = {
    val cs = childrenSeq
    var acc = env
    var i = 0
    while (i < cs.length) {
      f(cs(i), ChildEnv.get(acc, this, cs, i)(v))
      acc = ChildEnv.advance(acc, this, cs, i)(v)
      i += 1
    }
  }

  def existsChildWithEnv[E[_]: Scopes, A](
    env: E[A]
  )(
    v: (Name, Type) => A
  )(
    p: (BaseIR, E[A]) => Boolean
  ): Boolean = {
    val cs = childrenSeq
    var acc = env
    var i = 0
    while (i < cs.length) {
      if (p(cs(i), ChildEnv.get(acc, this, cs, i)(v))) return true
      acc = ChildEnv.advance(acc, this, cs, i)(v)
      i += 1
    }
    false
  }

  def mapChildrenWithEnv[E[_]: Scopes, A](
    env: E[A]
  )(
    v: (Name, Type) => A
  )(
    f: (BaseIR, E[A]) => BaseIR
  ): BaseIR = {
    val children = childrenSeq
    if (children.isEmpty) this
    else {
      val newChildren = children.toArray
      val cs = ArraySeq.unsafeWrapArray(newChildren)
      var acc = env
      var i = 0
      while (i < newChildren.length) {
        newChildren(i) = f(newChildren(i), ChildEnv.get(acc, this, cs, i)(v))
        acc = ChildEnv.advance(acc, this, cs, i)(v)
        i += 1
      }
      rebuilt(children, cs)
    }
  }

  def mapChildrenWithEnvStackSafe[E[_]: Scopes, A](
    env: E[A]
  )(
    v: (Name, Type) => A
  )(
    f: (BaseIR, E[A]) => StackFrame[BaseIR]
  ): StackFrame[BaseIR] = {
    val children = childrenSeq
    if (children.isEmpty) done(this)
    else {
      val newChildren = children.toArray
      val cs = ArraySeq.unsafeWrapArray(newChildren)
      var acc = env
      times(newChildren.length) { i =>
        if (i > 0) acc = ChildEnv.advance(acc, this, cs, i - 1)(v)
        f(newChildren(i), ChildEnv.get(acc, this, cs, i)(v)).map(newChildren(i) = _)
      }.map(_ => rebuilt(children, cs))
    }
  }

  def forEachChildWithEnvStackSafe[E[_]: Scopes, A](
    env: E[A]
  )(
    v: (Name, Type) => A
  )(
    f: (BaseIR, Int, E[A]) => StackFrame[Unit]
  ): StackFrame[Unit] = {
    val cs = childrenSeq
    if (cs.isEmpty) done(())
    else {
      var acc = env
      times(cs.length) { i =>
        if (i > 0) acc = ChildEnv.advance(acc, this, cs, i - 1)(v)
        f(cs(i), i, ChildEnv.get(acc, this, cs, i)(v))
      }
    }
  }
}

trait PreservesRowsOrCols extends BaseIR {
  def preservesRowsOrColsFrom: BaseIR
}

object PreservesOrRemovesRows {
  def unapply(ir: BaseIR): Option[BaseIR] = ir match {
    case ir: PreservesRows if ir.preservesRowsCond => Some(ir.preservesRowsOrColsFrom)
    case _ => None
  }
}

/** A Table or MatrixTable node should implement this when each row in the `preservesRowsOrColsFrom`
  * input is either deleted or corresponds to a row in the output with the same key. In particular,
  * the total number of rows cannot increase.
  *
  * If `preservesPartitioning` is true, then moreover each surviving input row stays in the same
  * partition.
  */
trait PreservesOrRemovesRows extends PreservesRowsOrCols {
  // Allows the trait to be conditionally applied
  def preservesRowsCond: Boolean = true
  def preservesPartitioning: Boolean = true
}

object PreservesRows {
  def unapply(ir: BaseIR): Option[(BaseIR, Boolean)] = ir match {
    case ir: PreservesRows if ir.preservesRowsCond =>
      Some((ir.preservesRowsOrColsFrom, ir.preservesPartitioning))
    case _ => None
  }
}

/** A Table or MatrixTable implementing this has all the properties of `PreservesOrRemovesRows`, but
  * input rows are never deleted. In particular, the total number of rows is preserved exactly.
  *
  * If `preservesPartitioning` is true, then partition counts are also preserved exactly.
  */
trait PreservesRows extends PreservesOrRemovesRows

object PreservesCols {
  def unapply(ir: BaseIR): Option[BaseIR] = ir match {
    case ir: PreservesCols => Some(ir.preservesRowsOrColsFrom)
    case _ => None
  }
}

/** A MatrixTable should implement this when each column in `preservesRowsOrColsFrom` corresponds to
  * a column in the output with the same key. In particular, the number of columns is preserved
  * exactly.
  */
trait PreservesCols extends PreservesRowsOrCols
