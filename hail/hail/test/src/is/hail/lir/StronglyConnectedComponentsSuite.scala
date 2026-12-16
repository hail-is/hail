package is.hail.lir

import is.hail.ParameterizedTest

import scala.collection.immutable.ArraySeq

import org.junit.jupiter.api.Test
import org.scalatest.matchers.should.Matchers._

class StronglyConnectedComponentsSuite {

  def testStronglyConnectedComponents(): IndexedSeq[(IndexedSeq[Seq[Int]], Set[Set[Int]])] =
    ArraySeq(
      // empty graph
      (ArraySeq.empty, Set.empty),
      // single node without self-loop
      (ArraySeq(Seq()), Set(Set(0))),
      // single node with self-loop
      (ArraySeq(Seq(0)), Set(Set(0))),
      // acyclic diamond: 0 -> 2, 0 -> 1, 1 -> 2
      (ArraySeq(Seq(2, 1), Seq(2), Seq()), Set(Set(0), Set(1), Set(2))),
      // simple cycle: 0 -> 1 -> 2 -> 0
      (ArraySeq(Seq(1), Seq(2), Seq(0)), Set(Set(0, 1, 2))),
      // while-loop CFG: 0 -> 1 -> 2 -> 1, 1 -> 3
      (ArraySeq(Seq(1), Seq(2, 3), Seq(1), Seq()), Set(Set(0), Set(1, 2), Set(3))),
      // nested loops merge into one SCC: 0 -> 1 -> 2 -> 3 -> 2, 3 -> 1, 1 -> 4
      (
        ArraySeq(Seq(1), Seq(2, 4), Seq(3), Seq(2, 1), Seq()),
        Set(Set(0), Set(1, 2, 3), Set(4)),
      ),
      // sequential loops are distinct SCCs: 0 <-> 1 -> 2 <-> 3
      (ArraySeq(Seq(1), Seq(0, 2), Seq(3), Seq(2)), Set(Set(0, 1), Set(2, 3))),
      // irreducible multi-entry loop: 0 -> 1, 0 -> 2, 1 <-> 2, 2 -> 3
      (ArraySeq(Seq(1, 2), Seq(2), Seq(1, 3), Seq()), Set(Set(0), Set(1, 2), Set(3))),
      // cross-edge to completed SCC ignored: 0 -> 1 <-> 2, 0 -> 3 -> 2
      (ArraySeq(Seq(1, 3), Seq(2), Seq(1), Seq(2)), Set(Set(0), Set(1, 2), Set(3))),
      // disconnected components: 0 <-> 1, 2 <-> 3, isolated 4
      (
        ArraySeq(Seq(1), Seq(0), Seq(3), Seq(2), Seq()),
        Set(Set(0, 1), Set(2, 3), Set(4)),
      ),
    )

  @ParameterizedTest
  def testStronglyConnectedComponents(
    adj: IndexedSeq[Seq[Int]],
    expected: Set[Set[Int]],
  ): Unit =
    StronglyConnectedComponents(adj.length, adj(_).iterator).toSet shouldBe expected

  @Test def testDeepCycleDoesNotStackOverflow(): Unit = {
    val n = 20000
    val sccs = StronglyConnectedComponents(n, v => Iterator.single((v + 1) % n))
    sccs should have length 1
    sccs.head.size shouldBe n
  }
}
