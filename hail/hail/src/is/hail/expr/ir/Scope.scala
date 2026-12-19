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

// How a child sees one scope of its parent's env. Some(s): as s; Some(EVAL): promoted;
// None: created, dropped or emptied
object Tracked {
  type T[+A] <: Option[Scope]
  def apply[A](s: Option[Scope]): T[A] = s.asInstanceOf[T[A]]
  def track(s: Scope): T[Nothing] = Tracked(Some(s))

  implicit object scopes extends Scopes[T] {
    override def empty[A](e: T[A]): T[A] = Tracked(None)
    override def create[A](e: T[A], s: Scope): T[A] = if (e.contains(s)) Tracked(None) else e
    override def drop[A](e: T[A], s: Scope): T[A] = if (e.contains(s)) Tracked(None) else e
    override def promote[A](e: T[A], s: Scope): T[A] = if (e.contains(s)) track(Scope.EVAL) else e
    override def bind[A](e: T[A], s: Scope, bs: Seq[(Name, A)]): T[A] = e
  }
}

object Tupled {
  import Scopes.ScopesSyntax

  type T2[E1[_], E2[_], A] <: (E1[A], E2[A])
  type L2[E1[_], E2[_]] = { type L[A] = T2[E1, E2, A] }

  def apply[E1[_], E2[_], A](l: E1[A], r: E2[A]): T2[E1, E2, A] =
    (l, r).asInstanceOf[T2[E1, E2, A]]

  implicit def scopes2[E1[_]: Scopes, E2[_]: Scopes]: Scopes[L2[E1, E2]#L] =
    new Scopes[L2[E1, E2]#L] {
      override def empty[A](e: T2[E1, E2, A]): T2[E1, E2, A] =
        Tupled(e._1.empty, e._2.empty)

      override def create[A](e: T2[E1, E2, A], s: Scope): T2[E1, E2, A] =
        Tupled(e._1.create(s), e._2.create(s))

      override def drop[A](e: T2[E1, E2, A], s: Scope): T2[E1, E2, A] =
        Tupled(e._1.drop(s), e._2.drop(s))

      override def promote[A](e: T2[E1, E2, A], s: Scope): T2[E1, E2, A] =
        Tupled(e._1.promote(s), e._2.promote(s))

      override def bind[A](e: T2[E1, E2, A], s: Scope, bs: Seq[(Name, A)]): T2[E1, E2, A] =
        Tupled(e._1.bind(s, bs), e._2.bind(s, bs))
    }
}
