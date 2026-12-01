package is.hail.expr.ir

sealed trait Scope {
  import Scope.{AGG, EVAL, SCAN}

  def toInt: Int =
    this match {
      case EVAL => 0
      case AGG => 1
      case SCAN => 2
    }
}

object Scope {
  case object EVAL extends Scope
  case object AGG extends Scope
  case object SCAN extends Scope
}

trait Scopes[E[_]] {
  def empty[A](e: E[A]): E[A]
  def create[A](e: E[A], s: Scope): E[A]
  def drop[A](e: E[A], s: Scope): E[A]
  def promote[A](e: E[A], s: Scope): E[A]
  def bind[A](e: E[A], s: Scope, bs: Seq[(Name, A)]): E[A]
}

object Scopes {
  implicit class ScopesSyntax[E[_], A](private val e: E[A]) extends AnyVal {
    def empty(implicit S: Scopes[E]): E[A] = S.empty(e)
    def create(s: Scope)(implicit S: Scopes[E]): E[A] = S.create(e, s)
    def drop(s: Scope)(implicit S: Scopes[E]): E[A] = S.drop(e, s)
    def promote(s: Scope)(implicit S: Scopes[E]): E[A] = S.promote(e, s)
    def bind(s: Scope, bs: Seq[(Name, A)])(implicit S: Scopes[E]): E[A] = S.bind(e, s, bs)
  }
}
