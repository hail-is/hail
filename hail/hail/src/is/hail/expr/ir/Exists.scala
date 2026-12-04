package is.hail.expr.ir

import is.hail.expr.ir.defs._

//
// Search an IR tree for the first node satisfying some condition
//

object Exists {
  def inIR(node: IR, visitor: IR => Boolean): Boolean = {
    if (visitor(node))
      true
    else
      node.children.exists {
        case child: TableAggregate => visitor(child)
        case child: MatrixAggregate => visitor(child)
        case child: IR => inIR(child, visitor)
        case _ => false
      }
  }

  def apply(node: BaseIR, visitor: BaseIR => Boolean): Boolean =
    if (visitor(node))
      true
    else
      node.children.exists(Exists(_, visitor))
}

object Forall {
  def apply(node: IR, visitor: IR => Boolean): Boolean =
    !Exists.inIR(node, n => !visitor(n))
}

object Contains {
  def apply(s: Scope)(ir: IR): Boolean = {
    val isScan = s == Scope.SCAN
    val tracked: Tracked.T[Unit] = Tracked.track(s)

    def go(ir: IR): Boolean =
      reads(ir, isScan) || ir.existsChildWithEnv(tracked)((_, _) => ()) {
        case (c: IR, Some(scope)) => scope == Scope.EVAL || go(c)
        case _ => false
      }

    go(ir)
  }

  private[ir] def reads(ir: IR, isScan: Boolean): Boolean =
    ir match {
      case _: ApplyAggOp => !isScan
      case _: ApplyScanOp => isScan
      case AggFold(_, _, _, _, _, `isScan`) => true
      case AggFilter(_, _, `isScan`) => true
      case AggExplode(_, _, _, `isScan`) => true
      case AggGroupBy(_, _, `isScan`) => true
      case AggArrayPerElement(_, _, _, _, _, `isScan`) => true
      case _ => false
    }
}

object ContainsAgg {
  def apply(root: IR): Boolean =
    Contains(Scope.AGG)(root)
}

object ContainsScan {
  def apply(root: IR): Boolean =
    Contains(Scope.SCAN)(root)
}

object ContainsAggIntermediate {
  def apply(root: IR): Boolean =
    (root match {
      case _: ResultOp => true
      case _: SeqOp => true
      case _: InitOp => true
      case _: CombOp => true
      case _: DeserializeAggs => true
      case _: SerializeAggs => true
      case _: AggStateValue => true
      case _: CombOpValue => true
      case _: InitFromSerializedValue => true
      case _ => false
    }) || root.children.exists {
      case child: IR => ContainsAggIntermediate(child)
      case _ => false
    }
}

object AggIsCommutative {
  def apply(op: AggOp): Boolean = op match {
    case Take() | Collect() | PrevNonnull() | TakeBy(_) | ReservoirSample() | Fold() => false
    case _ => true
  }
}

object ContainsNonCommutativeAgg {
  def apply(root: IR): Boolean = root match {
    case ApplyAggOp(_, _, op) => !AggIsCommutative(op)
    case AggFold(_, _, _, _, _, false) => true
    case _: TableAggregate => false
    case _: MatrixAggregate => false
    case _ => root.children.exists {
        case child: IR => ContainsNonCommutativeAgg(child)
        case _ => false
      }
  }
}
