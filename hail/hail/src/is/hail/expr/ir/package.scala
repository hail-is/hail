package is.hail.expr

import is.hail.asm4s._
import is.hail.collection.FastSeq
import is.hail.collection.implicits.toRichIterable
import is.hail.expr.ir.{Memoized => M}
import is.hail.expr.ir.defs._
import is.hail.expr.ir.functions.IRFunctionRegistry
import is.hail.expr.ir.lowering.TableStageDependency
import is.hail.rvd.RVDPartitioner
import is.hail.sparkextras.implicits._
import is.hail.types.physical.stypes.SValue
import is.hail.types.tcoerce
import is.hail.types.virtual._
import is.hail.types.virtual.TIterable.elementType
import is.hail.utils.fatal

import scala.collection.BufferedIterator
import scala.collection.immutable.ArraySeq

import java.security.SecureRandom
import java.util.UUID

import org.apache.commons.lang3.StringUtils
import org.apache.spark.TaskContext

package ir {
  trait LowerPriorityImplicits {
    implicit def irToPrimitiveIR(ir: IR): PrimitiveIR = new PrimitiveIR(ir)
    implicit def irToMemoized(ir: IR): M = M.ret(ir)
    implicit def bindingToMemoized(binding: (Name, IR)): M = M.let(binding)
    implicit def irToIROps(ir: IR): IROps = new IROps(ir)
  }
}

package object ir extends CompileOps with LowerPriorityImplicits {
  type TokenIterator = BufferedIterator[Token]
  type IEmitCode = IEmitCodeGen[SValue]

  var uidCounter: Long = 0

  def genUID(): String = {
    val uid = s"__iruid_$uidCounter"
    uidCounter += 1
    uid
  }

  def freshName(): Name = Name(genUID())

  def uuid4(): String = UUID.randomUUID().toString

  private[this] lazy val uuid7Rng = new SecureRandom()

  /** A version 7 UUID (RFC 9562): a 48-bit big-endian Unix timestamp in milliseconds, followed by
    * the version and variant bits, with the remaining 74 bits random.
    */
  def uuid7(): String = {
    val millis = System.currentTimeMillis()
    val randA = uuid7Rng.nextInt() & 0xfff
    val randB = uuid7Rng.nextLong() & 0x3fffffffffffffffL
    val msb = (millis << 16) | 0x7000L | randA
    val lsb = randB | 0x8000000000000000L
    new UUID(msb, lsb).toString
  }

  // Build consistent expression for a filter-condition with keep polarity,
  // using Let to manage missing-ness.
  def filterPredicateWithKeep(irPred: IR, keep: Boolean): IR =
    bindIR(if (keep) irPred else ApplyUnaryPrimOp(Bang, irPred)) { pred =>
      If(IsNA(pred), False(), pred)
    }

  def invoke(name: String, rt: Type, typeArgs: IndexedSeq[Type], errorID: Int, args: IR*): IR = {
    val argSeq = args.toFastSeq
    IRFunctionRegistry.lookup(name, rt, typeArgs, argSeq.map(_.typ)) match {
      case Some(f) => f(argSeq, errorID)
      case None => fatal(
          s"no conversion found for $name[${typeArgs.mkString(", ")}](${args.map(_.typ).mkString(", ")}) => $rt"
        )
    }
  }

  def invoke(name: String, rt: Type, typeArgs: IndexedSeq[Type], args: IR*): IR =
    invoke(name, rt, typeArgs, ErrorIDs.NO_ERROR, args: _*)

  def invoke(name: String, rt: Type, args: IR*): IR =
    invoke(name, rt, ArraySeq.empty, ErrorIDs.NO_ERROR, args: _*)

  def invoke(name: String, rt: Type, errorID: Int, args: IR*): IR =
    invoke(name, rt, ArraySeq.empty, errorID, args: _*)

  implicit def atomToPrimitiveIR(ir: Atom): PrimitiveIR = new PrimitiveIR(ir)
  implicit def atomicBinding[N](binding: (N, Atom)): (N, IR) = (binding._1, binding._2)
  implicit def atomToMemoized(a: Atom): M = M.ret(a)
  implicit def atomicBindingMemoized(binding: (Name, Atom)): M = M.let(binding)

  implicit def intToIR(i: Int): I32 = I32(i)

  implicit def longToIR(l: Long): I64 = I64(l)

  implicit def floatToIR(f: Float): F32 = F32(f)

  implicit def doubleToIR(d: Double): F64 = F64(d)

  implicit def booleanToIR(b: Boolean): IR with Atom = if (b) True() else False()

  def zero(t: Type): IR = t match {
    case TInt32 => I32(0)
    case TInt64 => I64(0L)
    case TFloat32 => F32(0f)
    case TFloat64 => F64(0d)
  }

  def bindIRs(values: IR*)(body: IndexedSeq[Atom] => IR): IR = {
    val bindings = values.toFastSeq.map(expr => Binding(freshName(), expr, Scope.EVAL))
    Block(bindings, body(bindings.map(b => Ref(b.name, b.value.typ))))
  }

  def bindIR(v: IR)(body: Atom => IR): IR = {
    val ref = Ref(freshName(), v.typ)
    new Block(ArraySeq(Binding(ref.name, v, Scope.EVAL)), body(ref))
  }

  def iota(start: IR, step: IR): IR = StreamIota(start, step)

  def dropWhile(v: IR)(f: Atom => IR): IR = {
    val ref = Ref(freshName(), tcoerce[TStream](v.typ).elementType)
    StreamDropWhile(v, ref.name, f(ref))
  }

  def takeWhile(v: IR)(f: Atom => IR): IR = {
    val ref = Ref(freshName(), tcoerce[TStream](v.typ).elementType)
    StreamTakeWhile(v, ref.name, f(ref))
  }

  def maxIR(A: IR, B: IR): IR =
    M.eval {
      for {
        a <- A
        b <- B
      } yield If(a > b, a, b)
    }

  def minIR(A: IR, B: IR): IR =
    M.eval {
      for {
        a <- A
        b <- B
      } yield If(a < b, a, b)
    }

  def streamAggIR(stream: IR)(f: Atom => IR): StreamAgg = {
    val ref = Ref(freshName(), tcoerce[TStream](stream.typ).elementType)
    StreamAgg(stream, ref.name, f(ref))
  }

  def streamAggScanIR(stream: IR)(f: Atom => IR): StreamAggScan = {
    val ref = Ref(freshName(), tcoerce[TStream](stream.typ).elementType)
    StreamAggScan(stream, ref.name, f(ref))
  }

  def forIR(stream: IR)(f: Atom => IR): IR = {
    val ref = Ref(freshName(), tcoerce[TStream](stream.typ).elementType)
    StreamFor(stream, ref.name, f(ref))
  }

  def filterIR(stream: IR)(f: Atom => IR): IR = {
    val ref = Ref(freshName(), tcoerce[TStream](stream.typ).elementType)
    StreamFilter(stream, ref.name, f(ref))
  }

  def maybeIR(ir: IR)(f: Atom => IR): IR =
    ir.bind { a =>
      val r = f(a)
      If(IsNA(a), NA(r.typ), r)
    }

  def guardIR(condition: IR)(body: IR): IR =
    If(condition, body, NA(body.typ))

  def mapIR(stream: IR)(f: Atom => IR): IR with TypedIR[TStream] = {
    val ref = Ref(freshName(), tcoerce[TStream](stream.typ).elementType)
    StreamMap(stream, ref.name, f(ref))
  }

  def mapArray(array: IR)(f: Atom => IR): IR with TypedIR[TArray] =
    ToArray(mapIR(ToStream(array))(f))

  def concatIR(containers: IR*): IR =
    flatten(MakeStream(containers: _*))

  def flatMapIR(stream: IR)(f: Atom => IR): IR with TypedIR[TStream] = {
    val ref = Ref(freshName(), tcoerce[TStream](stream.typ).elementType)
    StreamFlatMap(stream, ref.name, f(ref))
  }

  def flatten(stream: IR): IR with TypedIR[TStream] =
    flatMapIR(if (stream.typ.isInstanceOf[TStream]) stream else ToStream(stream)) { elt =>
      if (elt.typ.isInstanceOf[TStream]) elt else ToStream(elt)
    }

  def foldIR(stream: IR, zero: IR)(f: (Atom, Atom) => IR): StreamFold = {
    val elt = Ref(freshName(), tcoerce[TStream](stream.typ).elementType)
    val accum = Ref(freshName(), zero.typ)
    StreamFold(stream, zero, accum.name, elt.name, f(accum, elt))
  }

  def fold2IR(
    stream: IR,
    inits: IR*
  )(
    seqs: ((Atom, IndexedSeq[Atom]) => IR)*
  )(
    result: IndexedSeq[Atom] => IR
  ): IR = {
    val elt = Ref(freshName(), tcoerce[TStream](stream.typ).elementType)
    val accums = inits.toFastSeq.map(i => Ref(freshName(), i.typ))
    StreamFold2(
      stream,
      accums.lazyZip(inits).map((acc, i) => (acc.name, i)),
      elt.name,
      seqs.toFastSeq.map(f => f(elt, accums)),
      result(accums),
    )
  }

  def streamScanIR(stream: IR, zero: IR)(f: (Atom, Atom) => IR): IR = {
    val elt = Ref(freshName(), tcoerce[TStream](stream.typ).elementType)
    val accum = Ref(freshName(), zero.typ)
    StreamScan(stream, zero, accum.name, elt.name, f(accum, elt))
  }

  def sortIR(stream: IR)(f: (Atom, Atom) => IR): IR = {
    val t = tcoerce[TStream](stream.typ).elementType
    val l = Ref(freshName(), t)
    val r = Ref(freshName(), t)
    ArraySort(stream, l.name, r.name, f(l, r))
  }

  def sliceArrayIR(arrayIR: IR, startIR: IR, stopIR: IR): IR =
    ArraySlice(arrayIR, startIR, Some(stopIR))

  def joinIR(
    left: IR,
    right: IR,
    lkey: IndexedSeq[String],
    rkey: IndexedSeq[String],
    joinType: String,
    requiresMemoryManagement: Boolean = false,
    rightKeyIsDistinct: Boolean = true,
  )(
    f: (Atom, Atom) => IR
  ): IR = {
    val lRef = Ref(freshName(), TIterable.elementType(left.typ))
    val rRef = Ref(freshName(), TIterable.elementType(right.typ))
    StreamJoin(
      left,
      right,
      lkey,
      rkey,
      lRef.name,
      rRef.name,
      f(lRef, rRef),
      joinType,
      requiresMemoryManagement,
      rightKeyIsDistinct,
    )
  }

  def zipJoin2IR(streams: IndexedSeq[IR], key: IndexedSeq[String])(f: (Atom, Atom) => IR): IR = {
    val eltType = tcoerce[TStruct](elementType(streams.head.typ))
    val curKey = Ref(freshName(), eltType.typeAfterSelectNames(key))
    val curVals = Ref(freshName(), TArray(eltType))
    StreamZipJoin(streams, key, curKey.name, curVals.name, f(curKey, curVals))
  }

  def joinRightDistinctIR(
    left: IR,
    right: IR,
    lkey: IndexedSeq[String],
    rkey: IndexedSeq[String],
    joinType: String,
  )(
    f: (Atom, Atom) => IR
  ): IR with TypedIR[TStream] = {
    val lRef = Ref(freshName(), TIterable.elementType(left.typ))
    val rRef = Ref(freshName(), TIterable.elementType(right.typ))
    StreamJoinRightDistinct(left, right, lkey, rkey, lRef.name, rRef.name, f(lRef, rRef), joinType)
  }

  def leftIntervalJoinIR(
    left: IR,
    right: IR,
    keyField: String,
    intervalField: String,
  )(
    f: (Atom, Atom) => IR
  ): IR with TypedIR[TStream] = {
    val lRef = Ref(freshName(), TIterable.elementType(left.typ))
    val rRef = Ref(freshName(), TArray(TIterable.elementType(right.typ)))
    StreamLeftIntervalJoin(
      left,
      right,
      keyField,
      intervalField,
      lRef.name,
      rRef.name,
      f(lRef, rRef),
    )
  }

  def streamSumIR(stream: IR): IR =
    foldIR(stream, 0) { case (accum, elt) => accum + elt }

  def streamForceCount(stream: IR): IR =
    streamSumIR(mapIR(stream)(_ => I32(1)))

  def rangeIR(n: IR): IR = StreamRange(0, n, 1)

  def rangeIR(start: IR, stop: IR): IR = StreamRange(start, stop, 1)

  def insertIR(old: IR, fields: (String, IR)*): InsertFields =
    InsertFields(old, fields.toFastSeq)

  def selectIR(old: IR, fields: String*): SelectFields = SelectFields(old, fields.toFastSeq)

  def zip2(
    s1: IR,
    s2: IR,
    behavior: ArrayZipBehavior.ArrayZipBehavior,
  )(
    f: (Atom, Atom) => IR
  ): IR = {
    val r1 = Ref(freshName(), tcoerce[TStream](s1.typ).elementType)
    val r2 = Ref(freshName(), tcoerce[TStream](s2.typ).elementType)
    StreamZip(FastSeq(s1, s2), FastSeq(r1.name, r2.name), f(r1, r2), behavior)
  }

  def zipWithIndex(s: IR): IR = {
    val r1 = Ref(freshName(), tcoerce[TStream](s.typ).elementType)
    val r2 = Ref(freshName(), TInt32)
    StreamZip(
      FastSeq(s, StreamIota(I32(0), I32(1))),
      FastSeq(r1.name, r2.name),
      MakeStruct(FastSeq(("elt", r1), ("idx", r2))),
      ArrayZipBehavior.TakeMinLength,
    )
  }

  def zipIR(
    ss: IndexedSeq[IR],
    behavior: ArrayZipBehavior.ArrayZipBehavior,
    errorId: Int = ErrorIDs.NO_ERROR,
  )(
    f: IndexedSeq[Atom] => IR
  ): IR = {
    val refs = ss.map(s => Ref(freshName(), tcoerce[TStream](s.typ).elementType))
    StreamZip(ss, refs.map(_.name), f(refs), behavior, errorId)
  }

  def ndMap(nd: IR)(f: Atom => IR): IR = {
    val ref = Ref(freshName(), tcoerce[TNDArray](nd.typ).elementType)
    NDArrayMap(nd, ref.name, f(ref))
  }

  def ndMap2(nd1: IR, nd2: IR)(f: (Atom, Atom) => IR): IR = {
    val ref1 = Ref(freshName(), tcoerce[TNDArray](nd1.typ).elementType)
    val ref2 = Ref(freshName(), tcoerce[TNDArray](nd2.typ).elementType)
    NDArrayMap2(nd1, nd2, ref1.name, ref2.name, f(ref1, ref2), ErrorIDs.NO_ERROR)
  }

  def bmMap(bm: BlockMatrixIR, needsDense: Boolean)(f: Atom => IR): BlockMatrixMap = {
    val ref = Ref(freshName(), bm.typ.elementType)
    BlockMatrixMap(bm, ref.name, f(ref), needsDense)
  }

  def makestruct(fields: (String, IR)*): MakeStruct = MakeStruct(fields.toFastSeq)

  def maketuple(fields: IR*): MakeTuple =
    MakeTuple(fields.toFastSeq.zipWithIndex.map { case (field, idx) => (idx, field) })

  def aggBindIR(v: IR, isScan: Boolean = false)(body: Atom => IR): IR = {
    val ref = Ref(freshName(), v.typ)
    AggLet(ref.name, v, body(ref), isScan = isScan)
  }

  def aggExplodeIR(v: IR, isScan: Boolean = false)(body: Atom => IR): AggExplode = {
    val r = Ref(freshName(), v.typ.asInstanceOf[TIterable].elementType)
    AggExplode(v, r.name, body(r), isScan)
  }

  def aggArrayPerElement(
    v: IR,
    knownLength: Option[IR] = None,
    isScan: Boolean = false,
  )(
    body: (Atom, Atom) => IR
  ): AggArrayPerElement = {
    val elt = Ref(freshName(), v.typ.asInstanceOf[TIterable].elementType)
    val idx = Ref(freshName(), TInt32)
    AggArrayPerElement(v, elt.name, idx.name, body(elt, idx), knownLength, isScan)
  }

  def aggFoldIR(
    zero: IR,
    isScan: Boolean = false,
  )(
    seqOp: Atom => IR
  )(
    combOp: (Atom, Atom) => IR
  ): AggFold = {
    val accum1 = Ref(freshName(), zero.typ)
    val accum2 = Ref(freshName(), zero.typ)
    AggFold(zero, seqOp(accum1), combOp(accum1, accum2), accum1.name, accum2.name, isScan)
  }

  def cdaIR(
    contexts: IR,
    globals: IR,
    staticID: String,
    dynamicID: IR = NA(TString),
    tsd: Option[TableStageDependency] = None,
  )(
    body: (Atom, Atom) => IR
  ): CollectDistributedArray = {
    val contextRef = Ref(freshName(), contexts.typ.asInstanceOf[TStream].elementType)
    val globalRef = Ref(freshName(), globals.typ)

    CollectDistributedArray(
      contexts,
      globals,
      contextRef.name,
      globalRef.name,
      body(contextRef, globalRef),
      dynamicID,
      staticID,
      tsd,
    )
  }

  def tailLoop(
    resultType: Type,
    inits: IR*
  )(
    f: (IndexedSeq[IR] => IR, IndexedSeq[Atom]) => IR
  ): IR = {
    val loopName = freshName()
    val vars = inits.toFastSeq.map(x => Ref(freshName(), x.typ))
    def recur(vs: IndexedSeq[IR]): IR = Recur(loopName, vs, resultType)
    TailLoop(loopName, vars.map(_.name).zip(inits), resultType, f(recur, vars))
  }

  def mapPartitions(child: TableIR)(f: (Atom, Atom) => IR): TableMapPartitions = {
    val globals = Ref(freshName(), child.typ.globalType)
    val part = Ref(freshName(), TStream(child.typ.rowType))
    TableMapPartitions(child, globals.name, part.name, f(globals, part))
  }

  def mapPartitions(
    child: TableIR,
    requestedKey: Int,
    allowedOverlap: Int,
  )(
    f: (Atom, Atom) => IR
  ): TableMapPartitions = {
    val globals = Ref(freshName(), child.typ.globalType)
    val part = Ref(freshName(), TStream(child.typ.rowType))
    TableMapPartitions(
      child,
      globals.name,
      part.name,
      f(globals, part),
      requestedKey,
      allowedOverlap,
    )
  }

  def tableGen(
    contexts: IR,
    globals: IR,
    partitioner: RVDPartitioner,
    errorID: Int = ErrorIDs.NO_ERROR,
  )(
    f: (Atom, Atom) => IR
  ): TableGen = {
    TypeCheck.coerce[TStream]("contexts", contexts.typ): Unit
    val c = Ref(freshName(), elementType(contexts.typ))
    val g = Ref(freshName(), globals.typ)
    TableGen(contexts, globals, c.name, g.name, f(c, g), partitioner, errorID)
  }

  def strConcat(irs: AnyRef*): IR = {
    assert(irs.nonEmpty)

    def str(x: AnyRef): IR =
      x match {
        case s: String => Str(s)
        case a: Atom => if (a.typ == TString) a else a.invoke("str", TString)
        case ir: IR => if (ir.typ == TString) ir else ir.invoke("str", TString)
      }

    irs.tail.foldLeft(str(irs.head))(_ + str(_))
  }

  def logIR(result: IR, messages: AnyRef*): IR = ConsoleLog(strConcat(messages: _*), result)

  def partFile(numDigits: Int, i: Int): String = {
    val is = i.toString
    assert(is.length <= numDigits)
    "part-" + StringUtils.leftPad(is, numDigits, "0")
  }

  def partFile(d: Int, i: Int, ctx: TaskContext): String =
    s"${partFile(d, i)}-${ctx.partSuffix}"

  implicit def toRichIndexedSeqEmitSettable(s: IndexedSeq[EmitSettable])
    : RichIndexedSeqEmitSettable = new RichIndexedSeqEmitSettable(s)

  implicit def emitValueToCode(ev: EmitValue): EmitCode = ev.load

  implicit def toCodeParamType(ti: TypeInfo[_]): CodeParamType = CodeParamType(ti)

  implicit def toCodeParam(c: Value[_]): CodeParam = CodeParam(c)

  implicit def sValueToSCodeParam(sv: SValue): SCodeParam = SCodeParam(sv)

  implicit def toEmitParam(ec: EmitCode): EmitParam = EmitParam(ec)

  implicit def emitValueToEmitParam(ev: EmitValue): EmitParam = EmitParam(ev)
}
