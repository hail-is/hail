package is.hail.lir

import is.hail.asm4s.UnitInfo
import is.hail.collection.{IntArrayStack, ObjectArrayStack}

import scala.collection.immutable.ArraySeq

import org.objectweb.asm.Opcodes.INVOKESTATIC
import org.objectweb.asm.Type

// Partitions a directed graph on vertices 0 until n into its strongly connected components
// (maximal subsets of mutually reachable vertices) in reverse topological order, using an
// iterative form of Tarjan's algorithm:
// Robert Tarjan (1972), "Depth-First Search and Linear Graph Algorithms",
// SIAM Journal on Computing, 1(2):146-160, https://doi.org/10.1137/0201010
object StronglyConnectedComponents {
  def apply(n: Int, succ: Int => Iterator[Int]): IndexedSeq[Set[Int]] = {
    val index = Array.fill(n)(-1)
    val low = new Array[Int](n)
    val onStack = new Array[Boolean](n)
    val tarjan = new IntArrayStack()
    val work = new ObjectArrayStack[(Int, Iterator[Int])]()
    val sccs = ArraySeq.newBuilder[Set[Int]]
    var nextIndex = 0

    def push(v: Int): Unit = {
      index(v) = nextIndex
      low(v) = nextIndex
      nextIndex += 1
      tarjan.push(v)
      onStack(v) = true
      work.push(v -> succ(v))
    }

    var start = 0
    while (start < n) {
      if (index(start) == -1) {
        push(start)
        while ({
          val (u, it) = work.top
          if (it.hasNext) {
            val v = it.next()
            if (index(v) == -1) push(v)
            // Edge to an active node; ignore nodes already popped into completed SCCs.
            else if (onStack(v)) low(u) = math.min(low(u), index(v))
            true
          } else {
            work.pop(): Unit
            // u is an SCC root: pop its entire component off the Tarjan stack.
            if (low(u) == index(u)) {
              val scc = Set.newBuilder[Int]
              while ({
                val w = tarjan.pop()
                onStack(w) = false
                scc += w
                w != u
              }) ()
              sccs += scc.result()
            }
            // Propagate u's lowest reachable ancestor back to its DFS parent.
            work.nonEmpty && {
              val parent = work.top._1
              low(parent) = math.min(low(parent), low(u))
              true
            }
          }
        }) ()
      }
      start += 1
    }

    sccs.result()
  }
}

object Interrupt {
  def poll(): Unit =
    if (Thread.interrupted()) throw new InterruptedException()
}

object InsertInterruptPolls {
  private[this] val PollOwner: String =
    Type.getInternalName(classOf[Interrupt.type]).stripSuffix("$")

  private def newPollStmt(): StmtX =
    methodStmt(
      INVOKESTATIC,
      PollOwner,
      "poll",
      "()V",
      isInterface = false,
      UnitInfo,
      ArraySeq.empty,
    )

  def apply(m: Method, blocks: Blocks, cfg: CFG): Unit = {
    if (m.name == "<init>" || m.name == "<clinit>" || cfg.nBlocks == 0)
      return

    for {
      scc <- StronglyConnectedComponents(cfg.nBlocks, cfg.succ(_).iterator)
      if scc.size > 1 || cfg.succ(scc.head).contains(scc.head) // non-trivial SCC (outer loop nest)
      h <- scc
      if h == cfg.entry || cfg.pred(h).exists(!scc(_)) // outer loop header
    } insertOnBackEdges(m, blocks(h), cfg.pred(h).iterator.filter(scc).map(blocks(_)))
  }

  private def insertOnBackEdges(m: Method, header: Block, backEdges: Iterator[Block]): Unit = {
    // Share one poll trampoline for all back-edges into this header
    val trampoline = new Block()
    trampoline.method = m
    trampoline.append(newPollStmt())
    trampoline.append(goto(header))

    for (edge <- backEdges) {
      val ctrl = edge.last.asInstanceOf[ControlX]
      val T = ctrl.targetArity()
      var t = 0
      while (t < T) {
        if (ctrl.target(t) eq header)
          ctrl.setTarget(t, trampoline)
        t += 1
      }
    }
  }
}
