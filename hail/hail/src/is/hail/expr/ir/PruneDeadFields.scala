package is.hail.expr.ir

import is.hail.annotations._
import is.hail.backend.ExecuteContext
import is.hail.collection.FastSeq
import is.hail.collection.implicits._
import is.hail.expr.Nat
import is.hail.expr.ir.defs._
import is.hail.expr.ir.lowering.invariant.NoSharedNodes
import is.hail.types._
import is.hail.types.virtual._
import is.hail.types.virtual.TIterable.elementType
import is.hail.utils._

import scala.annotation.tailrec
import scala.collection.immutable.ArraySeq
import scala.collection.mutable
import scala.reflect.ClassTag

object PruneDeadFields extends Logging {

  private val MaxAccumulatorPasses = 3

  class ComputeMutableState {
    val requestedType: Memo[BaseType] = Memo.empty

    def rebuildState: RebuildMutableState =
      RebuildMutableState(requestedType)
  }

  case class RebuildMutableState(requestedType: Memo[BaseType])

  object TypeState {
    def apply(origType: Type): TypeState = new TypeState(origType)
  }

  class TypeState(val origType: Type) {
    private var _newType: Type = null
    def newType: Type = if (_newType == null) minimal(origType) else _newType
    def newStructType: TStruct = newType.asInstanceOf[TStruct]
    def isUndefined: Boolean = _newType == null
    def requested: Option[Type] = Option(_newType)

    def union(requestedType: Type): this.type = {
      _newType = if (_newType == null) requestedType else unify(origType, _newType, requestedType)
      this
    }

    def union(requestedType: Option[Type]): this.type = {
      requestedType.foreach(t => union(t))
      this
    }

    def requireFields(fields: IndexedSeq[String]): TypeState =
      union(selectKey(origType.asInstanceOf[TStruct], fields))

    def requireFieldsInElt(fields: IndexedSeq[String]): TypeState = origType match {
      case TArray(eltType) => union(TArray(selectKey(eltType.asInstanceOf[TStruct], fields)))
      case TStream(eltType) => union(TStream(selectKey(eltType.asInstanceOf[TStruct], fields)))
    }

  }

  private class TableStates(typ: TableType) {
    val global: TypeState = TypeState(typ.globalType)
    val row: TypeState = TypeState(typ.rowType)

    def dep: TableType =
      TableType(
        key = FastSeq(),
        rowType = row.newStructType,
        globalType = global.newStructType,
      )
  }

  private class MatrixStates(typ: MatrixType) {
    val global: TypeState = TypeState(typ.globalType)
    val col: TypeState = TypeState(typ.colType)
    val row: TypeState = TypeState(typ.rowType)
    val entry: TypeState = TypeState(typ.entryType)

    def dep: MatrixType =
      MatrixType(
        rowKey = FastSeq(),
        colKey = FastSeq(),
        globalType = global.newStructType,
        colType = col.newStructType,
        rowType = row.newStructType,
        entryType = entry.newStructType,
      )
  }

  def subsetType(t: Type, path: Array[String], index: Int = 0): Type = {
    if (index == path.length)
      PruneDeadFields.minimal(t)
    else
      t match {
        case ts: TStruct =>
          TStruct(path(index) -> subsetType(ts.field(path(index)).typ, path, index + 1))
        case ta: TArray => TArray(subsetType(ta.elementType, path, index))
        case ts: TStream => TStream(subsetType(ts.elementType, path, index))
      }
  }

  def isSupertype(superType: BaseType, subType: BaseType): Boolean = {
    try {
      (superType, subType) match {
        case (tt1: TableType, tt2: TableType) =>
          isSupertype(tt1.globalType, tt2.globalType) &&
          isSupertype(tt1.rowType, tt2.rowType) &&
          tt2.key.startsWith(tt1.key)
        case (mt1: MatrixType, mt2: MatrixType) =>
          isSupertype(mt1.globalType, mt2.globalType) &&
          isSupertype(mt1.rowType, mt2.rowType) &&
          isSupertype(mt1.colType, mt2.colType) &&
          isSupertype(mt1.entryType, mt2.entryType) &&
          mt2.rowKey.startsWith(mt1.rowKey) &&
          mt2.colKey.startsWith(mt1.colKey)
        case (TArray(et1), TArray(et2)) => isSupertype(et1, et2)
        case (TNDArray(et1, ndims1), TNDArray(et2, ndims2)) =>
          (ndims1 == ndims2) && isSupertype(et1, et2)
        case (TStream(et1), TStream(et2)) => isSupertype(et1, et2)
        case (TSet(et1), TSet(et2)) => isSupertype(et1, et2)
        case (TDict(kt1, vt1), TDict(kt2, vt2)) => isSupertype(kt1, kt2) && isSupertype(vt1, vt2)
        case (s1: TStruct, s2: TStruct) =>
          var idx = -1
          s1.fields.forall { f =>
            val s2field = s2.field(f.name)
            if (s2field.index > idx) {
              idx = s2field.index
              isSupertype(f.typ, s2field.typ)
            } else
              false
          }
        case (t1: TTuple, t2: TTuple) =>
          var idx = -1
          t1._types.forall { f =>
            val t2field = t2.fields(t2.fieldIndex(f.index))
            if (t2field.index > idx) {
              idx = t2field.index
              isSupertype(f.typ, t2field.typ)
            } else {
              false
            }
          }
        case (t1: Type, t2: Type) => t1 == t2
        case _ => fatal(s"invalid comparison: $superType / $subType")
      }
    } catch {
      case e: Throwable =>
        fatal(s"error while checking subtype:\n  super: $superType\n  sub:   $subType", e)
    }
  }

  def apply(ctx: ExecuteContext, ir: BaseIR): BaseIR =
    TimedBlock.enter {
      NoSharedNodes.verify(ctx, ir)
      try {
        val ms = new ComputeMutableState
        ir match {
          case mir: MatrixIR =>
            memoizeMatrixIR(ctx, mir, mir.typ, ms)
            rebuild(ctx, mir, ms.rebuildState)
          case tir: TableIR =>
            memoizeTableIR(ctx, tir, tir.typ, ms)
            rebuild(ctx, tir, ms.rebuildState)
          case bmir: BlockMatrixIR =>
            memoizeBlockMatrixIR(ctx, bmir, bmir.typ, ms)
            rebuild(ctx, bmir, ms.rebuildState)
          case vir: IR =>
            memoizeValueIR(ctx, vir, vir.typ, ms)
            rebuildIR(ctx, vir, BindingEnv.noBindings, ms.rebuildState)
        }
      } catch {
        case e: Throwable =>
          fatal(s"error trying to rebuild IR:\n${Pretty(ctx, ir, allowUnboundRefs = true)}", e)
      }
    }

  def selectKey(t: TStruct, k: IndexedSeq[String]): TStruct = t.filterSet(k.toSet)._1

  private def minimal(tt: TableType): TableType =
    TableType(
      rowType = TStruct.empty,
      key = FastSeq(),
      globalType = TStruct.empty,
    )

  private def minimal(mt: MatrixType): MatrixType = {
    MatrixType(
      rowKey = FastSeq(),
      colKey = FastSeq(),
      rowType = TStruct.empty,
      colType = TStruct.empty,
      globalType = TStruct.empty,
      entryType = TStruct.empty,
    )
  }

  private def minimal[T <: Type](base: T): T = {
    val result = base match {
      case _: TStruct => TStruct.empty
      case ta: TArray => TArray(minimal(ta.elementType))
      case ta: TStream => TStream(minimal(ta.elementType))
      case t => t
    }
    result.asInstanceOf[T]
  }

  private def minimalBT[T <: BaseType](base: T): T =
    (base match {
      case tt: TableType => minimal(tt)
      case mt: MatrixType => minimal(mt)
      case t: Type => minimal(t)
    }).asInstanceOf[T]

  private def unifyKey(children: Seq[IndexedSeq[String]]): IndexedSeq[String] =
    children.foldLeft(FastSeq[String]()) { case (comb, k) =>
      if (k.length > comb.length) k else comb
    }

  private def unifyBaseTypeSeq(base: BaseType, children: IndexedSeq[BaseType]): BaseType = {
    try {
      if (children.isEmpty)
        return minimalBT(base)
      base match {
        case tt: TableType =>
          val ttChildren = children.map(_.asInstanceOf[TableType])
          tt.copy(
            key = unifyKey(ttChildren.map(_.key)),
            rowType = unify(tt.rowType, ttChildren.map(_.rowType): _*),
            globalType = unify(tt.globalType, ttChildren.map(_.globalType): _*),
          )
        case mt: MatrixType =>
          val mtChildren = children.map(_.asInstanceOf[MatrixType])
          mt.copy(
            rowKey = unifyKey(mtChildren.map(_.rowKey)),
            colKey = unifyKey(mtChildren.map(_.colKey)),
            globalType = unifySeq(mt.globalType, mtChildren.map(_.globalType)),
            rowType = unifySeq(mt.rowType, mtChildren.map(_.rowType)),
            entryType = unifySeq(mt.entryType, mtChildren.map(_.entryType)),
            colType = unifySeq(mt.colType, mtChildren.map(_.colType)),
          )
        case t: Type =>
          if (children.isEmpty)
            return minimal(t)
          t match {
            case ts: TStruct =>
              val subStructs = children.map(_.asInstanceOf[TStruct])
              val fieldArrays = ArraySeq.fill(ts.fields.length)(ArraySeq.newBuilder[Type])

              var nPresent = 0
              ts.fields.foreach { f =>
                val idx = f.index

                var found = false
                subStructs.foreach { s =>
                  s.fieldIdx.get(f.name).foreach { sIdx =>
                    if (!found) {
                      nPresent += 1
                      found = true
                    }

                    fieldArrays(idx) += s.types(sIdx)
                  }
                }
              }

              val subFields = new Array[Field](nPresent)

              var newIdx = 0
              var oldIdx = 0
              while (oldIdx < fieldArrays.length) {
                val fields = fieldArrays(oldIdx).result()
                if (fields.nonEmpty) {
                  val oldField = ts.fields(oldIdx)
                  subFields(newIdx) =
                    Field(oldField.name, unifySeq(oldField.typ, fields), newIdx)
                  newIdx += 1
                }
                oldIdx += 1
              }
              TStruct(ArraySeq.unsafeWrapArray(subFields))
            case tt: TTuple =>
              val subTuples = children.map(_.asInstanceOf[TTuple])

              val fieldArrays = ArraySeq.fill(tt.size)(ArraySeq.newBuilder[Type])

              var nPresent = 0

              var typIndex = 0
              while (typIndex < tt.size) {
                val tupleField = tt._types(typIndex)

                var found = false
                subTuples.foreach { s =>
                  s.fieldIndex.get(tupleField.index).foreach { sIdx =>
                    if (!found) {
                      nPresent += 1
                      found = true
                    }
                    fieldArrays(typIndex) += s.types(sIdx)
                  }
                }
                typIndex += 1
              }

              val subFields = ArraySeq.newBuilder[TupleField]
              subFields.sizeHint(nPresent)

              var oldIdx = 0
              while (oldIdx < fieldArrays.length) {
                val fields = fieldArrays(oldIdx).result()
                if (fields.nonEmpty) {
                  val oldField = tt._types(oldIdx)
                  subFields +=
                    TupleField(oldField.index, unifySeq(oldField.typ, fields))
                }
                oldIdx += 1
              }
              TTuple(subFields.result())
            case td: TDict =>
              val subDicts = children.map(_.asInstanceOf[TDict])
              TDict(
                unifySeq(td.keyType, subDicts.map(_.keyType)),
                unifySeq(td.valueType, subDicts.map(_.valueType)),
              )
            case ta: TArray =>
              TArray(unifySeq(ta.elementType, children.map(TIterable.elementType)))
            case ts: TStream =>
              TStream(unifySeq(ts.elementType, children.map(TIterable.elementType)))
            case _ =>
              if (!children.forall(_.asInstanceOf[Type] == t)) {
                val badChildren = children.filter(c => c.asInstanceOf[Type] != t)
                  .map(c => "\n  child: " + c.asInstanceOf[Type].parsableString())
                throw new RuntimeException(
                  s"invalid unification:\n  base:  ${t.parsableString()}${badChildren.mkString("\n")}"
                )
              }
              base
          }
      }
    } catch {
      case e: RuntimeException =>
        throw new RuntimeException(
          s"failed to unify children while unifying:\n  base:  $base\n${children.mkString("\n")}",
          e,
        )
    }
  }

  def unify[T <: BaseType: ClassTag](base: T, children: T*): T =
    unifyBaseTypeSeq(base, children.toFastSeq).asInstanceOf[T]

  private def unifySeq[T <: BaseType](base: T, children: IndexedSeq[T]): T =
    unifyBaseTypeSeq(base, children).asInstanceOf[T]

  def memoizeTableIR(
    ctx: ExecuteContext,
    tir: TableIR,
    requestedType: TableType,
    memo: ComputeMutableState,
  ): Unit = {
    memo.requestedType.bind(tir, requestedType)
    tir match {
      case _: TableRead =>
      case _: TableLiteral =>
      case TableParallelize(rowsAndGlobal, _) =>
        val typ =
          TStruct("rows" -> TArray(requestedType.rowType), "global" -> requestedType.globalType)
        memoizeValueIR(ctx, rowsAndGlobal, typ, memo, BindingEnv.empty)
      case _: TableRange =>
      case TableRepartition(child, _, _) => memoizeTableIR(ctx, child, requestedType, memo)
      case TableHead(child, _) => memoizeTableIR(
          ctx,
          child,
          TableType(
            key = child.typ.key,
            rowType = unify(
              child.typ.rowType,
              selectKey(child.typ.rowType, child.typ.key),
              requestedType.rowType,
            ),
            globalType = requestedType.globalType,
          ),
          memo,
        )
      case TableTail(child, _) => memoizeTableIR(
          ctx,
          child,
          TableType(
            key = child.typ.key,
            rowType = unify(
              child.typ.rowType,
              selectKey(child.typ.rowType, child.typ.key),
              requestedType.rowType,
            ),
            globalType = requestedType.globalType,
          ),
          memo,
        )

      case TableGen(contexts, globals, cname, gname, body, _, _) =>
        val contextState = TypeState(elementType(contexts.typ))
        val globalState = TypeState(globals.typ)
        memoizeValueIR(
          ctx,
          body,
          TStream(requestedType.rowType),
          memo,
          Binds.tableGen(BindingEnv.empty[TypeState], cname, gname, contextState, globalState),
        )
        // Contexts are only used in the body so we only need to keep the fields used therein
        val contextsElemType = contextState.newType
        // Globals are exported and used in body, so keep the union of the used fields
        val globalsType = globalState.union(requestedType.globalType).newType

        memoizeValueIR(ctx, contexts, TStream(contextsElemType), memo, BindingEnv.empty)
        memoizeValueIR(ctx, globals, globalsType, memo, BindingEnv.empty)

      case TableJoin(left, right, _, joinKey) =>
        val lk =
          unifyKey(FastSeq(requestedType.key.take(left.typ.key.length), left.typ.key.take(joinKey)))
        val lkSet = lk.toSet
        val leftDep = TableType(
          key = lk,
          rowType = TStruct(left.typ.rowType.fieldNames.flatMap(f =>
            if (lkSet.contains(f))
              Some(f -> left.typ.rowType.field(f).typ)
            else
              requestedType.rowType.selfField(f).map(reqF => f -> reqF.typ)
          ): _*),
          globalType = TStruct(left.typ.globalType.fieldNames.flatMap(f =>
            requestedType.globalType.selfField(f).map(reqF => f -> reqF.typ)
          ): _*),
        )
        memoizeTableIR(ctx, left, leftDep, memo)

        val rk =
          right.typ.key.take(joinKey + math.max(0, requestedType.key.length - left.typ.key.length))
        val rightKeyFields = rk.toSet
        val rightDep = TableType(
          key = rk,
          rowType = TStruct(right.typ.rowType.fieldNames.flatMap(f =>
            if (rightKeyFields.contains(f))
              Some(f -> right.typ.rowType.field(f).typ)
            else
              requestedType.rowType.selfField(f).map(reqF => f -> reqF.typ)
          ): _*),
          globalType = TStruct(right.typ.globalType.fieldNames.flatMap(f =>
            requestedType.globalType.selfField(f).map(reqF => f -> reqF.typ)
          ): _*),
        )
        memoizeTableIR(ctx, right, rightDep, memo)
      case TableLeftJoinRightDistinct(left, right, root) =>
        val fieldDep = requestedType.rowType.selfField(root).map(_.typ.asInstanceOf[TStruct])
        fieldDep match {
          case Some(struct) =>
            val rightDep = TableType(
              key = right.typ.key,
              rowType = unify(
                right.typ.rowType,
                FastSeq[TStruct](right.typ.rowType.filterSet(right.typ.key.toSet, true)._1) ++
                  FastSeq(struct): _*
              ),
              globalType = minimal(right.typ.globalType),
            )
            memoizeTableIR(ctx, right, rightDep, memo)

            val lk = unifyKey(FastSeq(left.typ.key.take(right.typ.key.length), requestedType.key))
            val leftDep = TableType(
              key = lk,
              rowType = unify(
                left.typ.rowType,
                requestedType.rowType.filterSet(Set(root), include = false)._1,
                selectKey(left.typ.rowType, lk),
              ),
              globalType = requestedType.globalType,
            )
            memoizeTableIR(ctx, left, leftDep, memo)
          case None =>
            // don't memoize right if we are going to elide it during rebuild
            memoizeTableIR(ctx, left, requestedType, memo)
        }
      case TableIntervalJoin(left, right, root, product) =>
        val fieldDep = requestedType.rowType.selfField(root).map { field =>
          if (product)
            field.typ.asInstanceOf[TArray].elementType.asInstanceOf[TStruct]
          else
            field.typ.asInstanceOf[TStruct]
        }
        fieldDep match {
          case Some(struct) =>
            val rightDep = TableType(
              key = right.typ.key,
              rowType = unify(
                right.typ.rowType,
                FastSeq[TStruct](right.typ.rowType.filterSet(right.typ.key.toSet, true)._1) ++
                  FastSeq(struct): _*
              ),
              globalType = minimal(right.typ.globalType),
            )
            memoizeTableIR(ctx, right, rightDep, memo)

            val lk = unifyKey(FastSeq(left.typ.key.take(right.typ.key.length), requestedType.key))
            val leftDep = TableType(
              key = lk,
              rowType = unify(
                left.typ.rowType,
                requestedType.rowType.filterSet(Set(root), include = false)._1,
                selectKey(left.typ.rowType, lk),
              ),
              globalType = requestedType.globalType,
            )
            memoizeTableIR(ctx, left, leftDep, memo)
          case None =>
            // don't memoize right if we are going to elide it during rebuild
            memoizeTableIR(ctx, left, requestedType, memo)
        }
      case TableMultiWayZipJoin(children, fieldName, globalName) =>
        val gType = requestedType.globalType.selfField(globalName)
          .map(_.typ.asInstanceOf[TArray].elementType)
          .getOrElse(TStruct.empty).asInstanceOf[TStruct]
        val rType = requestedType.rowType.selfField(fieldName)
          .map(_.typ.asInstanceOf[TArray].elementType)
          .getOrElse(TStruct.empty).asInstanceOf[TStruct]
        val child1 = children.head
        val dep = TableType(
          key = child1.typ.key,
          rowType = TStruct(child1.typ.rowType.fieldNames.flatMap(f =>
            child1.typ.keyType.selfField(f).orElse(rType.selfField(f)).map(reqF => f -> reqF.typ)
          ): _*),
          globalType = gType,
        )
        children.foreach(memoizeTableIR(ctx, _, dep, memo))
      case TableExplode(child, path) =>
        def getExplodedField(typ: TableType): Type = typ.rowType.queryTyped(path.toList)._1

        val preExplosionFieldType = getExplodedField(child.typ)
        val prunedPreExlosionFieldType =
          try
            TArray(getExplodedField(requestedType))
          catch {
            case _: AnnotationPathException => minimal(preExplosionFieldType)
          }
        val dep = requestedType.copy(rowType =
          unify(
            child.typ.rowType,
            requestedType.rowType.insert(prunedPreExlosionFieldType, path)._1.asInstanceOf[TStruct],
          )
        )
        memoizeTableIR(ctx, child, dep, memo)
      case TableFilter(child, pred) =>
        val states = new TableStates(child.typ)
        memoizeValueIR(
          ctx,
          pred,
          pred.typ,
          memo,
          Binds.tableFilter(BindingEnv.empty[TypeState], states.global, states.row),
        )
        val irDep = states.dep
        memoizeTableIR(ctx, child, unify(child.typ, requestedType, irDep), memo)
      case TableKeyBy(child, _, isSorted, _) =>
        val reqKey = requestedType.key
        val isPrefix = reqKey.zip(child.typ.key).forall { case (l, r) => l == r }
        val childReqKey = if (isSorted)
          child.typ.key
        else if (isPrefix)
          if (reqKey.length <= child.typ.key.length) reqKey else child.typ.key
        else FastSeq()

        memoizeTableIR(
          ctx,
          child,
          TableType(
            key = childReqKey,
            rowType = unify(
              child.typ.rowType,
              selectKey(child.typ.rowType, childReqKey),
              requestedType.rowType,
            ),
            globalType = requestedType.globalType,
          ),
          memo,
        )
      case TableOrderBy(child, sortFields) =>
        val k =
          if (
            sortFields.forall(_.sortOrder == Ascending) && child.typ.key.startsWith(
              sortFields.map(_.field)
            )
          )
            child.typ.key
          else
            FastSeq()
        memoizeTableIR(
          ctx,
          child,
          TableType(
            key = k,
            rowType = unify(
              child.typ.rowType,
              selectKey(child.typ.rowType, sortFields.map(_.field) ++ k),
              requestedType.rowType,
            ),
            globalType = requestedType.globalType,
          ),
          memo,
        )
      case TableDistinct(child) =>
        val dep = TableType(
          key = child.typ.key,
          rowType = unify(
            child.typ.rowType,
            requestedType.rowType,
            selectKey(child.typ.rowType, child.typ.key),
          ),
          globalType = requestedType.globalType,
        )
        memoizeTableIR(ctx, child, dep, memo)
      case TableMapPartitions(child, globalName, partitionStreamName, body, requestedKey, _) =>
        val requestedKeyStruct =
          child.typ.keyType.truncate(math.max(requestedType.key.length, requestedKey))
        val reqRowsType =
          unify(body.typ, TStream(requestedType.rowType), TStream(requestedKeyStruct))
        val globalState = TypeState(child.typ.globalType)
        val partitionState = TypeState(TStream(child.typ.rowType))
        memoizeValueIR(
          ctx,
          body,
          reqRowsType,
          memo,
          Binds.tableMapPartitions(
            BindingEnv.empty[TypeState],
            globalName,
            partitionStreamName,
            globalState,
            partitionState,
          ),
        )
        val newGlobalType = globalState.union(requestedType.globalType).newStructType
        val newRowType = elementType(partitionState.union(TStream(requestedKeyStruct)).newType)
        val dep = TableType(
          key = requestedKeyStruct.fieldNames,
          rowType = newRowType.asInstanceOf[TStruct],
          globalType = newGlobalType,
        )
        memoizeTableIR(ctx, child, dep, memo)
      case TableMapRows(child, newRow) =>
        val (reqKey, reqRowType) = if (ContainsScan(newRow)) {
          val reqRowType = unify(
            newRow.typ,
            requestedType.rowType,
            selectKey(newRow.typ.asInstanceOf[TStruct], child.typ.key),
          )
          (child.typ.key, reqRowType)
        } else {
          (requestedType.key, requestedType.rowType)
        }
        val states = new TableStates(child.typ)
        memoizeValueIR(
          ctx,
          newRow,
          reqRowType,
          memo,
          Binds.tableMapRows(BindingEnv.empty[TypeState], states.global, states.row),
        )
        val rowDep = states.dep
        val dep = TableType(
          key = reqKey,
          rowType = unify(child.typ.rowType, selectKey(child.typ.rowType, reqKey), rowDep.rowType),
          globalType = unify(child.typ.globalType, requestedType.globalType, rowDep.globalType),
        )
        memoizeTableIR(ctx, child, dep, memo)
      case TableMapGlobals(child, newGlobals) =>
        // newGlobals may aggregate over the rows, so the child keeps the row fields it reads,
        // and its key, which fixes the row order an aggregation like Collect sees
        val reqKey = if (ContainsAgg(newGlobals)) child.typ.key else requestedType.key
        val states = new TableStates(child.typ)
        memoizeValueIR(
          ctx,
          newGlobals,
          requestedType.globalType,
          memo,
          Binds.tableMapGlobals(BindingEnv.empty[TypeState], states.global, states.row),
        )
        memoizeTableIR(
          ctx,
          child,
          TableType(
            key = reqKey,
            rowType = unify(
              child.typ.rowType,
              requestedType.rowType,
              selectKey(child.typ.rowType, reqKey),
              states.row.newStructType,
            ),
            globalType = states.global.newStructType,
          ),
          memo,
        )
      case TableAggregateByKey(child, expr) =>
        val exprRequestedType =
          requestedType.rowType.filter(f => expr.typ.asInstanceOf[TStruct].hasField(f.name))._1
        val states = new TableStates(child.typ)
        memoizeValueIR(
          ctx,
          expr,
          exprRequestedType,
          memo,
          Binds.tableAggregateByKey(BindingEnv.empty[TypeState], states.global, states.row),
        )
        val aggDep = states.dep
        memoizeTableIR(
          ctx,
          child,
          TableType(
            key = child.typ.key,
            rowType =
              unify(child.typ.rowType, aggDep.rowType, selectKey(child.typ.rowType, child.typ.key)),
            globalType = unify(child.typ.globalType, aggDep.globalType, requestedType.globalType),
          ),
          memo,
        )
      case TableKeyByAndAggregate(child, expr, newKey, _, _) =>
        val states = new TableStates(child.typ)
        memoizeValueIR(
          ctx,
          newKey,
          newKey.typ,
          memo,
          Binds.tableKeyByAndAggregateNewKey(
            BindingEnv.empty[TypeState],
            states.global,
            states.row,
          ),
        )
        memoizeValueIR(
          ctx,
          expr,
          requestedType.valueType,
          memo,
          Binds.tableKeyByAndAggregateExpr(BindingEnv.empty[TypeState], states.global, states.row),
        )
        memoizeTableIR(
          ctx,
          child,
          TableType(
            key = FastSeq(), // note: this can deoptimize if prune runs before Simplify
            rowType = states.row.newStructType,
            globalType = states.global.union(requestedType.globalType).newStructType,
          ),
          memo,
        )
      case MatrixColsTable(child) =>
        val mtDep = minimal(child.typ).copy(
          globalType = requestedType.globalType,
          entryType = TStruct.empty,
          colType = requestedType.rowType,
          colKey = requestedType.key,
        )
        memoizeMatrixIR(ctx, child, mtDep, memo)
      case MatrixRowsTable(child) =>
        val minChild = minimal(child.typ)
        val mtDep = minChild.copy(
          globalType = requestedType.globalType,
          rowType = unify(
            child.typ.rowType,
            selectKey(child.typ.rowType, requestedType.key),
            requestedType.rowType,
          ),
          rowKey = requestedType.key,
        )
        memoizeMatrixIR(ctx, child, mtDep, memo)
      case MatrixEntriesTable(child) =>
        val mtDep = MatrixType(
          rowKey = requestedType.key.take(child.typ.rowKey.length),
          colKey = requestedType.key.drop(child.typ.rowKey.length),
          globalType = requestedType.globalType,
          colType = TStruct(
            child.typ.colType.fields.flatMap(f =>
              requestedType.rowType.selfField(f.name).map(f2 => f.name -> f2.typ)
            ): _*
          ),
          rowType = TStruct(
            child.typ.rowType.fields.flatMap(f =>
              requestedType.rowType.selfField(f.name).map(f2 => f.name -> f2.typ)
            ): _*
          ),
          entryType = TStruct(
            child.typ.entryType.fields.flatMap(f =>
              requestedType.rowType.selfField(f.name).map(f2 => f.name -> f2.typ)
            ): _*
          ),
        )
        memoizeMatrixIR(ctx, child, mtDep, memo)
      case TableUnion(children) =>
        memoizeTableIR(ctx, children(0), requestedType, memo)
        val noGlobals = requestedType.copy(globalType = TStruct())
        children.iterator.drop(1).foreach(memoizeTableIR(ctx, _, noGlobals, memo))
      case CastMatrixToTable(child, entriesFieldName, colsFieldName) =>
        val childDep = MatrixType(
          rowKey = requestedType.key,
          colKey = FastSeq(),
          globalType = if (requestedType.globalType.hasField(colsFieldName))
            requestedType.globalType.deleteKey(colsFieldName)
          else
            requestedType.globalType,
          colType = if (requestedType.globalType.hasField(colsFieldName))
            requestedType.globalType.field(colsFieldName).typ.asInstanceOf[
              TArray
            ].elementType.asInstanceOf[TStruct]
          else
            TStruct.empty,
          entryType = if (requestedType.rowType.hasField(entriesFieldName))
            requestedType.rowType.field(entriesFieldName).typ.asInstanceOf[
              TArray
            ].elementType.asInstanceOf[TStruct]
          else
            TStruct.empty,
          rowType = if (requestedType.rowType.hasField(entriesFieldName))
            requestedType.rowType.deleteKey(entriesFieldName)
          else
            requestedType.rowType,
        )
        memoizeMatrixIR(ctx, child, childDep, memo)
      case TableRename(child, rowMap, globalMap) =>
        val rowMapRev = rowMap.map { case (k, v) => (v, k) }
        val globalMapRev = globalMap.map { case (k, v) => (v, k) }
        val childDep = TableType(
          rowType = requestedType.rowType.rename(rowMapRev),
          globalType = requestedType.globalType.rename(globalMapRev),
          key = requestedType.key.map(k => rowMapRev.getOrElse(k, k)),
        )
        memoizeTableIR(ctx, child, childDep, memo)
      case TableFilterIntervals(child, _, _) =>
        memoizeTableIR(
          ctx,
          child,
          requestedType.copy(
            key = child.typ.key,
            rowType = PruneDeadFields.unify(
              child.typ.rowType,
              requestedType.rowType,
              PruneDeadFields.selectKey(child.typ.rowType, child.typ.key),
            ),
          ),
          memo,
        )
      case TableToTableApply(child, _) => memoizeTableIR(ctx, child, child.typ, memo)
      case MatrixToTableApply(child, _) => memoizeMatrixIR(ctx, child, child.typ, memo)
      case BlockMatrixToTableApply(bm, aux, _) =>
        memoizeBlockMatrixIR(ctx, bm, bm.typ, memo)
        memoizeValueIR(ctx, aux, aux.typ, memo)
      case BlockMatrixToTable(child) => memoizeBlockMatrixIR(ctx, child, child.typ, memo)
    }
  }

  def memoizeMatrixIR(
    ctx: ExecuteContext,
    mir: MatrixIR,
    requestedType: MatrixType,
    memo: ComputeMutableState,
  ): Unit = {
    memo.requestedType.bind(mir, requestedType)
    mir match {
      case MatrixFilterCols(child, pred) =>
        val states = new MatrixStates(child.typ)
        memoizeValueIR(
          ctx,
          pred,
          pred.typ,
          memo,
          Binds.matrixFilterCols(BindingEnv.empty[TypeState], states.global, states.col),
        )
        val irDep = states.dep
        memoizeMatrixIR(ctx, child, unify(child.typ, requestedType, irDep), memo)
      case MatrixFilterRows(child, pred) =>
        val states = new MatrixStates(child.typ)
        memoizeValueIR(
          ctx,
          pred,
          pred.typ,
          memo,
          Binds.matrixFilterRows(BindingEnv.empty[TypeState], states.global, states.row),
        )
        val irDep = states.dep
        memoizeMatrixIR(ctx, child, unify(child.typ, requestedType, irDep), memo)
      case MatrixFilterEntries(child, pred) =>
        val states = new MatrixStates(child.typ)
        memoizeValueIR(
          ctx,
          pred,
          pred.typ,
          memo,
          Binds.matrixFilterEntries(
            BindingEnv.empty[TypeState],
            states.global,
            states.col,
            states.row,
            states.entry,
          ),
        )
        val irDep = states.dep
        assertNoEntriesInRow(ctx, mir, irDep)
        memoizeMatrixIR(ctx, child, unify(child.typ, requestedType, irDep), memo)
      case MatrixUnionCols(left, right, _) =>
        val leftRequestedType = requestedType.copy(
          rowKey = left.typ.rowKey,
          rowType = unify(
            left.typ.rowType,
            requestedType.rowType,
            selectKey(left.typ.rowType, left.typ.rowKey),
          ),
        )
        val rightRequestedType = requestedType.copy(
          globalType = TStruct.empty,
          rowKey = right.typ.rowKey,
          rowType = unify(
            right.typ.rowType,
            requestedType.rowType,
            selectKey(right.typ.rowType, right.typ.rowKey),
          ),
        )
        memoizeMatrixIR(ctx, left, leftRequestedType, memo)
        memoizeMatrixIR(ctx, right, rightRequestedType, memo)
      case MatrixMapEntries(child, newEntries) =>
        val states = new MatrixStates(child.typ)
        memoizeValueIR(
          ctx,
          newEntries,
          requestedType.entryType,
          memo,
          Binds.matrixMapEntries(
            BindingEnv.empty[TypeState],
            states.global,
            states.col,
            states.row,
            states.entry,
          ),
        )
        val irDep = states.dep
        assertNoEntriesInRow(ctx, mir, irDep)
        val depMod = requestedType.copy(entryType = TStruct.empty)
        memoizeMatrixIR(ctx, child, unify(child.typ, depMod, irDep), memo)
      case MatrixKeyRowsBy(child, _, isSorted) =>
        val reqKey = requestedType.rowKey
        val isPrefix = reqKey.zip(child.typ.rowKey).forall { case (l, r) => l == r }
        val childReqKey = if (isSorted)
          child.typ.rowKey
        else if (isPrefix)
          if (reqKey.length <= child.typ.rowKey.length) reqKey else child.typ.rowKey
        else FastSeq()

        memoizeMatrixIR(
          ctx,
          child,
          requestedType.copy(
            rowKey = childReqKey,
            rowType = unify(
              child.typ.rowType,
              requestedType.rowType,
              selectKey(child.typ.rowType, childReqKey),
            ),
          ),
          memo,
        )
      case MatrixMapRows(child, newRow) =>
        val (reqKey, reqRowType) = if (ContainsScan(newRow))
          (
            child.typ.rowKey,
            unify(
              newRow.typ,
              requestedType.rowType,
              selectKey(newRow.typ.asInstanceOf[TStruct], child.typ.rowKey),
            ),
          )
        else
          (requestedType.rowKey, requestedType.rowType)

        val states = new MatrixStates(child.typ)
        val nColsState = TypeState(TInt32)
        memoizeValueIR(
          ctx,
          newRow,
          reqRowType,
          memo,
          Binds.matrixMapRows(
            BindingEnv.empty[TypeState],
            states.global,
            states.col,
            states.row,
            states.entry,
            nColsState,
          ),
        )
        val irDep = states.dep
        assertNoEntriesInRow(ctx, mir, irDep)
        val depMod =
          requestedType.copy(rowType = selectKey(child.typ.rowType, reqKey), rowKey = reqKey)
        memoizeMatrixIR(ctx, child, unify(child.typ, depMod, irDep), memo)
      case MatrixMapCols(child, newCol, newKey) =>
        val states = new MatrixStates(child.typ)
        val nRowsState = TypeState(TInt64)
        memoizeValueIR(
          ctx,
          newCol,
          requestedType.colType,
          memo,
          Binds.matrixMapCols(
            BindingEnv.empty[TypeState],
            states.global,
            states.col,
            states.row,
            states.entry,
            nRowsState,
          ),
        )
        val irDep = states.dep
        assertNoEntriesInRow(ctx, mir, irDep)
        val reqKey = newKey match {
          case Some(_) => FastSeq()
          case None => requestedType.colKey
        }
        val depMod =
          requestedType.copy(colType = selectKey(child.typ.colType, reqKey), colKey = reqKey)
        memoizeMatrixIR(ctx, child, unify(child.typ, depMod, irDep), memo)
      case MatrixMapGlobals(child, newGlobals) =>
        val globalState = TypeState(child.typ.globalType)
        memoizeValueIR(
          ctx,
          newGlobals,
          requestedType.globalType,
          memo,
          Binds.matrixMapGlobals(BindingEnv.empty[TypeState], globalState),
        )
        memoizeMatrixIR(
          ctx,
          child,
          unify(child.typ, requestedType.copy(globalType = globalState.newStructType)),
          memo,
        )
      case MatrixRead(_, _, _, _) =>
      case MatrixLiteral(_, _) =>
      case MatrixChooseCols(child, _) =>
        memoizeMatrixIR(ctx, child, unify(child.typ, requestedType), memo)
      case MatrixCollectColsByKey(child) =>
        val colKeySet = child.typ.colKey.toSet
        val requestedColType = requestedType.colType
        val explodedDep = requestedType.copy(
          colKey = child.typ.colKey,
          colType = TStruct(child.typ.colType.fields.flatMap { f =>
            if (colKeySet.contains(f.name))
              Some(f.name -> f.typ)
            else {
              requestedColType.selfField(f.name)
                .map(requestedField =>
                  f.name -> requestedField.typ.asInstanceOf[TArray].elementType
                )
            }
          }: _*),
          rowType = requestedType.rowType,
          entryType = TStruct(requestedType.entryType.fields.map(f =>
            f.copy(typ = f.typ.asInstanceOf[TArray].elementType)
          )),
        )
        memoizeMatrixIR(ctx, child, explodedDep, memo)
      case MatrixAggregateRowsByKey(child, entryExpr, rowExpr) =>
        val states = new MatrixStates(child.typ)
        memoizeValueIR(
          ctx,
          entryExpr,
          requestedType.entryType,
          memo,
          Binds.matrixAggregateRowsByKeyEntryExpr(
            BindingEnv.empty[TypeState],
            states.global,
            states.col,
            states.row,
            states.entry,
          ),
        )
        memoizeValueIR(
          ctx,
          rowExpr,
          requestedType.rowValueStruct,
          memo,
          Binds.matrixAggregateRowsByKeyRowExpr(
            BindingEnv.empty[TypeState],
            states.global,
            states.row,
          ),
        )
        val childDep = MatrixType(
          rowKey = child.typ.rowKey,
          colKey = requestedType.colKey,
          entryType = states.entry.newStructType,
          rowType = states.row.requireFields(child.typ.rowKey).newStructType,
          colType = states.col.union(requestedType.colType).newStructType,
          globalType = states.global.union(requestedType.globalType).newStructType,
        )
        memoizeMatrixIR(ctx, child, childDep, memo)
      case MatrixAggregateColsByKey(child, entryExpr, colExpr) =>
        val states = new MatrixStates(child.typ)
        memoizeValueIR(
          ctx,
          entryExpr,
          requestedType.entryType,
          memo,
          Binds.matrixAggregateColsByKeyEntryExpr(
            BindingEnv.empty[TypeState],
            states.global,
            states.col,
            states.row,
            states.entry,
          ),
        )
        memoizeValueIR(
          ctx,
          colExpr,
          requestedType.colValueStruct,
          memo,
          Binds.matrixAggregateColsByKeyColExpr(
            BindingEnv.empty[TypeState],
            states.global,
            states.col,
          ),
        )
        val childDep: MatrixType = MatrixType(
          rowKey = requestedType.rowKey,
          colKey = child.typ.colKey,
          colType = states.col.requireFields(child.typ.colKey).newStructType,
          globalType = states.global.union(requestedType.globalType).newStructType,
          rowType = states.row.union(requestedType.rowType).newStructType,
          entryType = states.entry.newStructType,
        )
        memoizeMatrixIR(ctx, child, childDep, memo)
      case MatrixAnnotateRowsTable(child, table, root, product) =>
        val fieldDep = requestedType.rowType.selfField(root).map { field =>
          if (product)
            field.typ.asInstanceOf[TArray].elementType.asInstanceOf[TStruct]
          else
            field.typ.asInstanceOf[TStruct]
        }
        fieldDep match {
          case Some(struct) =>
            val tk = table.typ.key
            val tableDep = TableType(
              key = tk,
              rowType = unify(table.typ.rowType, struct, selectKey(table.typ.rowType, tk)),
              globalType = minimal(table.typ.globalType),
            )
            memoizeTableIR(ctx, table, tableDep, memo)

            val mk = unifyKey(FastSeq(child.typ.rowKey.take(tk.length), requestedType.rowKey))
            val matDep = requestedType.copy(
              rowKey = mk,
              rowType =
                unify(
                  child.typ.rowType,
                  selectKey(child.typ.rowType, mk),
                  requestedType.rowType.filterSet(Set(root), include = false)._1,
                ),
            )
            memoizeMatrixIR(ctx, child, matDep, memo)
          case None =>
            // don't depend on key IR dependencies if we are going to elide the node anyway
            memoizeMatrixIR(ctx, child, requestedType, memo)
        }
      case MatrixAnnotateColsTable(child, table, uid) =>
        val fieldDep = requestedType.colType.selfField(uid).map(_.typ.asInstanceOf[TStruct])
        fieldDep match {
          case Some(struct) =>
            val tk = table.typ.key
            val tableDep = TableType(
              key = tk,
              rowType = unify(table.typ.rowType, struct, selectKey(table.typ.rowType, tk)),
              globalType = minimal(table.typ.globalType),
            )
            memoizeTableIR(ctx, table, tableDep, memo)

            val mk =
              unifyKey(FastSeq(child.typ.colKey.take(table.typ.key.length), requestedType.colKey))
            val matDep = requestedType.copy(
              colKey = mk,
              colType = unify(
                child.typ.colType,
                requestedType.colType.filterSet(Set(uid), include = false)._1,
                selectKey(child.typ.colType, mk),
              ),
            )
            memoizeMatrixIR(ctx, child, matDep, memo)
          case None =>
            // don't depend on key IR dependencies if we are going to elide the node anyway
            memoizeMatrixIR(ctx, child, requestedType, memo)
        }
      case MatrixExplodeRows(child, path) =>
        def getExplodedField(typ: MatrixType): Type = typ.rowType.queryTyped(path.toList)._1

        val preExplosionFieldType = getExplodedField(child.typ)
        val prunedPreExlosionFieldType =
          try
            TArray(getExplodedField(requestedType))
          catch {
            case _: AnnotationPathException => minimal(preExplosionFieldType)
          }
        val dep = requestedType.copy(rowType =
          unify(
            child.typ.rowType,
            requestedType.rowType.insert(prunedPreExlosionFieldType, path)._1,
          )
        )
        memoizeMatrixIR(ctx, child, dep, memo)
      case MatrixExplodeCols(child, path) =>
        def getExplodedField(typ: MatrixType): Type = typ.colType.queryTyped(path.toList)._1

        val preExplosionFieldType = getExplodedField(child.typ)
        val prunedPreExplosionFieldType =
          try
            TArray(getExplodedField(requestedType))
          catch {
            case _: AnnotationPathException => minimal(preExplosionFieldType)
          }
        val dep = requestedType.copy(colType =
          unify(
            child.typ.colType,
            requestedType.colType.insert(prunedPreExplosionFieldType, path)._1,
          )
        )
        memoizeMatrixIR(ctx, child, dep, memo)
      case MatrixRepartition(child, _, _) =>
        memoizeMatrixIR(ctx, child, requestedType, memo)
      case MatrixUnionRows(children) =>
        memoizeMatrixIR(ctx, children.head, requestedType, memo)
        children.tail.foreach(memoizeMatrixIR(
          ctx,
          _,
          requestedType.copy(colType = requestedType.colKeyStruct),
          memo,
        ))
      case MatrixDistinctByRow(child) =>
        val dep = requestedType.copy(
          rowKey = child.typ.rowKey,
          rowType = unify(
            child.typ.rowType,
            requestedType.rowType,
            selectKey(child.typ.rowType, child.typ.rowKey),
          ),
        )
        memoizeMatrixIR(ctx, child, dep, memo)
      case MatrixRowsHead(child, _) =>
        val dep = requestedType.copy(
          rowKey = child.typ.rowKey,
          rowType = unify(
            child.typ.rowType,
            requestedType.rowType,
            selectKey(child.typ.rowType, child.typ.rowKey),
          ),
        )
        memoizeMatrixIR(ctx, child, dep, memo)
      case MatrixColsHead(child, _) => memoizeMatrixIR(ctx, child, requestedType, memo)
      case MatrixRowsTail(child, _) =>
        val dep = requestedType.copy(
          rowKey = child.typ.rowKey,
          rowType = unify(
            child.typ.rowType,
            requestedType.rowType,
            selectKey(child.typ.rowType, child.typ.rowKey),
          ),
        )
        memoizeMatrixIR(ctx, child, dep, memo)
      case MatrixColsTail(child, _) => memoizeMatrixIR(ctx, child, requestedType, memo)
      case CastTableToMatrix(child, entriesFieldName, colsFieldName, _) =>
        val childDep = child.typ.copy(
          key = requestedType.rowKey,
          globalType = unify(
            child.typ.globalType,
            requestedType.globalType,
            TStruct((colsFieldName, TArray(requestedType.colType))),
          ),
          rowType = unify(
            child.typ.rowType,
            requestedType.rowType,
            TStruct((entriesFieldName, TArray(requestedType.entryType))),
          ),
        )
        memoizeTableIR(ctx, child, childDep, memo)
      case MatrixFilterIntervals(child, _, _) =>
        memoizeMatrixIR(
          ctx,
          child,
          requestedType.copy(
            rowKey = child.typ.rowKey,
            rowType = unify(
              child.typ.rowType,
              requestedType.rowType,
              selectKey(child.typ.rowType, child.typ.rowKey),
            ),
          ),
          memo,
        )
      case MatrixToMatrixApply(child, _) => memoizeMatrixIR(ctx, child, child.typ, memo)
      case MatrixRename(child, globalMap, colMap, rowMap, entryMap) =>
        val globalMapRev = globalMap.map { case (k, v) => (v, k) }
        val colMapRev = colMap.map { case (k, v) => (v, k) }
        val rowMapRev = rowMap.map { case (k, v) => (v, k) }
        val entryMapRev = entryMap.map { case (k, v) => (v, k) }
        val childDep = MatrixType(
          globalType = requestedType.globalType.rename(globalMapRev),
          colType = requestedType.colType.rename(colMapRev),
          rowKey = requestedType.rowKey.map(k => rowMapRev.getOrElse(k, k)),
          colKey = requestedType.colKey.map(k => colMapRev.getOrElse(k, k)),
          rowType = requestedType.rowType.rename(rowMapRev),
          entryType = requestedType.entryType.rename(entryMapRev),
        )
        memoizeMatrixIR(ctx, child, childDep, memo)
    }
  }

  private def memoizeBlockMatrixIR(
    ctx: ExecuteContext,
    bmir: BlockMatrixIR,
    requestedType: BlockMatrixType,
    memo: ComputeMutableState,
  ): Unit = {
    memo.requestedType.bind(bmir, requestedType)
    val env = BindingEnv.noBindings[TypeState]
    bmir.forEachChildWithEnv(env)((_, t) => TypeState(t)) {
      case (mir: MatrixIR, _) => memoizeMatrixIR(ctx, mir, mir.typ, memo)
      case (tir: TableIR, _) => memoizeTableIR(ctx, tir, tir.typ, memo)
      case (bmir: BlockMatrixIR, _) => memoizeBlockMatrixIR(ctx, bmir, bmir.typ, memo)
      case (ir: IR, env) => memoizeValueIR(ctx, ir, ir.typ, memo, env)
    }
  }

  private def assertNoEntriesInRow(ctx: ExecuteContext, ir: MatrixIR, dep: MatrixType): Unit =
    if (dep.rowType.hasField(MatrixType.entriesIdentifier))
      throw new RuntimeException(
        s"prune: found dependence on entry array in row binding:\n${Pretty(ctx, ir)}"
      )

  /** This function does *not* necessarily bind each child node in `memo`. Known dead code is not
    * memoized. For instance:
    *
    * ir = MakeStruct(Seq("a" -> (child1), "b" -> (child2))) requestedType = TStruct("a" -> (reqType
    * of a))
    *
    * In the above, `child2` will not be memoized because `ir` does not require any of the "b"
    * dependencies in order to create its own requested type, which only contains "a".
    */
  def memoizeValueIR(
    ctx: ExecuteContext,
    ir: IR,
    requestedType: Type,
    memo: ComputeMutableState,
    env: BindingEnv[TypeState] = BindingEnv.noBindings,
  ): Unit = {
    def recurMax(ir: IR, childIdx: Int): Unit =
      recur(ir, childIdx, ir.getChild(childIdx).asInstanceOf[IR].typ)

    def recurMin(ir: IR, childIdx: Int): Unit =
      recur(ir, childIdx, minimal(ir.getChild(childIdx).asInstanceOf[IR].typ))

    def recurWithEnv(child: IR, requestedType: Type, childEnv: BindingEnv[TypeState]): Unit =
      memoizeValueIR(ctx, child, requestedType, memo, childEnv)

    def recur(ir: IR, childIdx: Int, requestedType: Type): Unit =
      memoizeValueIR(
        ctx,
        ir.getChild(childIdx).asInstanceOf[IR],
        requestedType,
        memo,
        ChildEnv.get(env, ir, childIdx)((_, t) => TypeState(t)),
      )

    def recurStreamFilter(binds: TypeState => BindingEnv[TypeState]): Unit = {
      val eltState = TypeState(elementType(ir.getChild(0).asInstanceOf[IR].typ))
      val pred = ir.getChild(1).asInstanceOf[IR]
      recurWithEnv(pred, pred.typ, binds(eltState))
      recur(ir, 0, TStream(eltState.union(TIterable.elementType(requestedType)).newType))
    }

    def recurMap(bodyType: Type)(binds: TypeState => BindingEnv[TypeState]): Unit = {
      val eltState = TypeState(elementType(ir.getChild(0).asInstanceOf[IR].typ))
      recurWithEnv(ir.getChild(1).asInstanceOf[IR], bodyType, binds(eltState))
      recur(ir, 0, TStream(eltState.newType))
    }

    def untilStable[A](
      full: IndexedSeq[Type],
      seed: IndexedSeq[Option[Type]],
    )(
      pass: (IndexedSeq[Option[Type]], ComputeMutableState) => (IndexedSeq[Option[Type]], A)
    ): A = {
      @tailrec def loop(seed: IndexedSeq[Option[Type]], n: Int): A = {
        val scratch = new ComputeMutableState
        val (grown, result) = pass(seed, scratch)
        if (grown == seed || n > MaxAccumulatorPasses) {
          scratch.requestedType.m.foreach { case (k, v) => memo.requestedType.bind(k, v) }
          result
        } else if (n == MaxAccumulatorPasses) loop(full.map(Option(_)), n + 1)
        else loop(grown, n + 1)
      }
      loop(seed, 1)
    }

    def recurStreamFold(
      accRequested: Type
    )(
      binds: (TypeState, TypeState) => BindingEnv[TypeState]
    ): Unit = {
      val accType = ir.getChild(1).asInstanceOf[IR].typ
      val eltType = elementType(ir.getChild(0).asInstanceOf[IR].typ)
      val body = ir.getChild(2).asInstanceOf[IR]
      val (accNewType, eltNewType) =
        untilStable(FastSeq(accType), FastSeq(Option(accRequested))) { (seed, m) =>
          val accState = TypeState(accType).union(seed.head)
          val bodyType = accState.newType
          val valueState = TypeState(eltType)
          memoizeValueIR(ctx, body, bodyType, m, binds(accState, valueState))
          (FastSeq(accState.requested), (accState.newType, valueState.newType))
        }
      recur(ir, 1, accNewType)
      recur(ir, 0, TStream(eltNewType))
    }

    def recurZipJoinF(
      joinF: IR,
      struct: TStruct,
      key: IndexedSeq[String],
    )(
      binds: (TypeState, TypeState) => BindingEnv[TypeState]
    ): Type = {
      val keyState = TypeState(struct.typeAfterSelectNames(key))
      val valsState = TypeState(TArray(struct))
      recurWithEnv(joinF, tcoerce[TStream](requestedType).elementType, binds(keyState, valsState))
      elementType(valsState.requireFieldsInElt(key).newType)
    }

    def iterableWithElement(childType: Type, eltType: Type): Type =
      childType match {
        case _: TArray => TArray(eltType)
        case _: TStream => TStream(eltType)
        case _: TSet => childType
        case TDict(k, v) =>
          TDict(k, tcoerce[TStruct](eltType).selfField("value").fold(minimal(v))(_.typ))
      }

    def keyValueStream(childType: Type, valueType: Type): Type =
      TStream(tcoerce[TBaseStruct](elementType(childType)) match {
        case s: TStruct => TStruct(s.fields(0).name -> s.types(0), s.fields(1).name -> valueType)
        case t: TTuple => TTuple(FastSeq(t._types(0), TupleField(t._types(1).index, valueType)))
      })

    memo.requestedType.bind(ir, requestedType)
    ir match {
      case ir: IsNA =>
        recurMin(ir, 0)

      case CastRename(v, _typ) =>
        def loop(reqType: Type, castType: Type, baseType: Type): Type = {
          ((reqType, castType, baseType): @unchecked) match {
            case (TStruct(reqFields), cast: TStruct, base: TStruct) =>
              TStruct(reqFields.map { f =>
                val idx = cast.fieldIdx(f.name)
                Field(base.fieldNames(idx), loop(f.typ, cast.types(idx), base.types(idx)), f.index)
              })
            case (TTuple(req), TTuple(cast), TTuple(base)) =>
              assert(base.length == cast.length)
              val castFields = cast.map(f => f.index -> f.typ).toMap
              val baseFields = base.map(f => f.index -> f.typ).toMap
              TTuple(req.map { f =>
                TupleField(f.index, loop(f.typ, castFields(f.index), baseFields(f.index)))
              })
            case (TArray(req), TArray(cast), TArray(base)) =>
              TArray(loop(req, cast, base))
            case (TSet(req), TSet(cast), TSet(base)) =>
              TSet(loop(req, cast, base))
            case (TDict(reqK, reqV), TDict(castK, castV), TDict(baseK, baseV)) =>
              TDict(loop(reqK, castK, baseK), loop(reqV, castV, baseV))
            case (TInterval(req), TInterval(cast), TInterval(base)) =>
              TInterval(loop(req, cast, base))
            case _ => reqType
          }
        }

        recur(ir, 0, loop(requestedType, _typ, v.typ))

      case _: If | _: Switch | _: RunAgg | _: AggFilter =>
        recurMax(ir, 0)
        (1 until ir.children.size).foreach(recur(ir, _, requestedType))

      case Coalesce(values) =>
        values.indices.foreach(recur(ir, _, requestedType))

      case Block(bindings, body) =>
        val typeStates = mutable.HashMap.empty[Name, TypeState]
        val childEnvs = ArraySeq.newBuilder[BindingEnv[TypeState]]
        ir.forEachChildWithEnv(env) { (name, typ) =>
          val state = typeStates.getOrElseUpdate(name, TypeState(typ))
          assert(typ == state.origType)
          state
        }((_, childEnv) => childEnvs += childEnv: Unit)
        val envOf = childEnvs.result()

        memoizeValueIR(ctx, body, requestedType, memo, envOf(bindings.length))
        for (i <- bindings.indices.reverse) {
          val Binding(name, value, _) = bindings(i)
          memoizeValueIR(ctx, value, typeStates(name).newType, memo, envOf(i))
        }

      case Ref(name, _) =>
//        env.eval.lookupOption(name).foreach(_.union(requestedType))
        env.eval(name).union(requestedType): Unit

      case _: MakeArray | _: MakeStream =>
        val eltType = TIterable.elementType(requestedType)
        (0 until ir.children.size).foreach(recur(ir, _, eltType))

      case ir: ArrayRef =>
        recur(ir, 0, TArray(requestedType))
        recurMax(ir, 1)

      case _: ArrayLen | _: StreamLen =>
        recurMin(ir, 0)

      case _: ToArray =>
        recur(ir, 0, TStream(TIterable.elementType(requestedType)))

      case _: ToStream | _: CastToArray =>
        val childType = ir.getChild(0).asInstanceOf[IR].typ
        recur(ir, 0, iterableWithElement(childType, TIterable.elementType(requestedType)))

      case _: ArraySlice =>
        recur(ir, 0, requestedType)
        (1 until ir.children.size).foreach(recurMax(ir, _))

      case ToDict(a) =>
        recur(ir, 0, keyValueStream(a.typ, tcoerce[TDict](requestedType).valueType))

      case GroupByKey(a) =>
        val valueType = tcoerce[TArray](tcoerce[TDict](requestedType).valueType).elementType
        recur(ir, 0, keyValueStream(a.typ, valueType))

      case _: ConsoleLog =>
        recurMax(ir, 0)
        recur(ir, 1, requestedType)

      case _: StreamTake | _: StreamDrop =>
        recur(ir, 0, requestedType)
        recurMax(ir, 1)

      case StreamWhiten(a, newChunk, prevWindow, _, _, _, _, _) =>
        val matType = TNDArray(TFloat64, Nat(2))
        val unifiedStructType = unify(
          a.typ.asInstanceOf[TStream].elementType,
          requestedType.asInstanceOf[TStream].elementType,
          TStruct((newChunk, matType), (prevWindow, matType)),
        )
        recur(ir, 0, TStream(unifiedStructType))

      case ir: StreamGrouped =>
        recur(ir, 0, TIterable.elementType(requestedType))
        recurMax(ir, 1)

      case StreamGroupByKey(a, key, _) =>
        val reqStructT = tcoerce[TStruct](
          tcoerce[TStream](tcoerce[TStream](requestedType).elementType).elementType
        )
        val origStructT = tcoerce[TStruct](tcoerce[TStream](a.typ).elementType)
        recur(
          ir,
          0,
          TStream(unify(origStructT, reqStructT, selectKey(origStructT, key))),
        )

      case StreamZip(as, names, body, behavior, _) =>
        val states = as.map(a => TypeState(elementType(a.typ)))
        recurWithEnv(
          body,
          TIterable.elementType(requestedType),
          Binds.streamZip(env, names, states),
        )
        if (behavior == ArrayZipBehavior.AssumeSameLength && states.forall(_.isUndefined)) {
          recurMin(ir, 0)
        } else {
          as.indices.foreach { i =>
            val state = states(i)
            if (behavior != ArrayZipBehavior.AssumeSameLength || !state.isUndefined) {
              recur(ir, i, TStream(state.newType))
            }
          }
        }

      case StreamZipJoin(as, key, curKey, curVals, joinF) =>
        val struct = tcoerce[TStruct](elementType(as.head.typ))
        val childRequestedEltType =
          recurZipJoinF(joinF, struct, key)(Binds.streamZipJoin(env, curKey, curVals, _, _))
        as.indices.foreach(recur(ir, _, TStream(childRequestedEltType)))

      case StreamZipJoinProducers(contexts, ctxName, makeProducer, key, curKey, curVals, joinF) =>
        val struct = tcoerce[TStruct](elementType(makeProducer.typ))
        val producerRequestedEltType = recurZipJoinF(joinF, struct, key)(
          Binds.streamZipJoinProducersJoinF(env, curKey, curVals, _, _)
        )
        val ctxState = TypeState(elementType(contexts.typ))
        recurWithEnv(
          makeProducer,
          TStream(producerRequestedEltType),
          Binds.streamZipJoinProducersMakeProducer(env, ctxName, ctxState),
        )
        recur(ir, 0, TArray(ctxState.newType))

      case StreamMultiMerge(as, key) =>
        val eltType = tcoerce[TStruct](tcoerce[TStream](as.head.typ).elementType)
        val requestedEltType = tcoerce[TStream](requestedType).elementType
        val childRequestedEltType = unify(eltType, requestedEltType, selectKey(eltType, key))
        as.indices.foreach(recur(ir, _, TStream(childRequestedEltType)))

      case StreamFilter(_, name, _) =>
        recurStreamFilter(Binds.streamFilter(env, name, _))

      case StreamTakeWhile(_, name, _) =>
        recurStreamFilter(Binds.streamTakeWhile(env, name, _))

      case StreamDropWhile(_, name, _) =>
        recurStreamFilter(Binds.streamDropWhile(env, name, _))

      case StreamFlatMap(_, name, _) =>
        recurMap(requestedType)(Binds.streamFlatMap(env, name, _))

      case StreamFold(_, _, accumName, valueName, _) =>
        recurStreamFold(requestedType)(Binds.streamFold(env, accumName, valueName, _, _))

      case StreamScan(_, _, accumName, valueName, _) =>
        recurStreamFold(elementType(requestedType))(
          Binds.streamScan(env, accumName, valueName, _, _)
        )

      case StreamFold2(a, accum, valueName, seq, result) =>
        val accumNames = accum.map(_._1)
        val accTypes = accum.map(_._2.typ)
        val resultStates = accTypes.map(TypeState(_))
        recurWithEnv(result, requestedType, Binds.streamFold2Result(env, accumNames, resultStates))
        val (accNewTypes, eltNewType) =
          untilStable(accTypes, resultStates.map(_.requested)) { (seed, m) =>
            val accStates = accTypes.lazyZip(seed).map((t, s) => TypeState(t).union(s))
            val seqTypes = accStates.map(_.newType)
            val valueState = TypeState(elementType(a.typ))
            val seqEnv = Binds.streamFold2Seq(env, valueName, accumNames, valueState, accStates)
            seq.lazyZip(seqTypes).foreach((s, t) => memoizeValueIR(ctx, s, t, m, seqEnv))
            (accStates.map(_.requested), (accStates.map(_.newType), valueState.newType))
          }
        accNewTypes.indices.foreach(i => recur(ir, i + 1, accNewTypes(i)))
        recur(ir, 0, TStream(eltNewType))

      case StreamJoinRightDistinct(left, right, lKey, rKey, l, r, joinF, _) =>
        val lState = TypeState(elementType(left.typ))
        val rState = TypeState(elementType(right.typ))
        recurWithEnv(
          joinF,
          TIterable.elementType(requestedType),
          Binds.streamJoinRightDistinct(env, l, r, lState, rState),
        )
        val lRequested = lState.requireFields(lKey).newType
        val rRequested = rState.requireFields(rKey).newType
        recur(ir, 0, TStream(lRequested))
        recur(ir, 1, TStream(rRequested))

      case StreamLeftIntervalJoin(
            left,
            right,
            keyFieldName,
            intervalFieldName,
            lEltName,
            rEltName,
            body,
          ) =>
        val lState = TypeState(elementType(left.typ))
        val rState = TypeState(TArray(elementType(right.typ)))
        recurWithEnv(
          body,
          elementType(requestedType),
          Binds.streamLeftIntervalJoin(env, lEltName, rEltName, lState, rState),
        )
        val lRequestedType = lState.requireFields(FastSeq(keyFieldName)).newType
        val rEltType = elementType(rState.origType).asInstanceOf[TStruct]
        val rRequestedType =
          rState.union(TArray(selectKey(rEltType, FastSeq(intervalFieldName)))).newType
        recur(ir, 0, TStream(lRequestedType))
        recur(ir, 1, TStream(elementType(rRequestedType)))

      case ArraySort(a, left, right, lessThan) =>
        val eltState = TypeState(elementType(a.typ))
        recurWithEnv(lessThan, lessThan.typ, Binds.arraySort(env, left, right, eltState, eltState))
        val requestedElementType = eltState.union(TIterable.elementType(requestedType)).newType
        recur(ir, 0, TStream(requestedElementType))

      case StreamFor(_, name, _) =>
        assert(requestedType == TVoid)
        recurMap(requestedType)(Binds.streamFor(env, name, _))

      case MakeNDArray(data, _, _, _) =>
        val elementType = requestedType.asInstanceOf[TNDArray].elementType
        val dataType =
          if (data.typ.isInstanceOf[TArray]) TArray(elementType)
          else TStream(elementType)
        recur(ir, 0, dataType)
        recurMax(ir, 1)
        recurMax(ir, 2)

      case NDArrayMap(nd, name, body) =>
        val ndType = nd.typ.asInstanceOf[TNDArray]
        val eltState = TypeState(ndType.elementType)
        recurWithEnv(
          body,
          requestedType.asInstanceOf[TNDArray].elementType,
          Binds.ndArrayMap(env, name, eltState),
        )
        recur(ir, 0, ndType.copy(elementType = eltState.newType))

      case NDArrayMap2(left, right, lName, rName, body, _) =>
        val lType = left.typ.asInstanceOf[TNDArray]
        val rType = right.typ.asInstanceOf[TNDArray]
        val lState = TypeState(lType.elementType)
        val rState = TypeState(rType.elementType)
        recurWithEnv(
          body,
          requestedType.asInstanceOf[TNDArray].elementType,
          Binds.ndArrayMap2(env, lName, rName, lState, rState),
        )
        recur(ir, 0, lType.copy(elementType = lState.newType))
        recur(ir, 1, rType.copy(elementType = rState.newType))

      case AggExplode(_, name, _, isScan) =>
        val scope = if (isScan) Scope.SCAN else Scope.AGG
        recurMap(requestedType)(Binds.aggExplode(env, scope, name, _))

      case AggGroupBy(_, _, _) =>
        val tdict = requestedType.asInstanceOf[TDict]
        recur(ir, 1, tdict.valueType)
        recur(ir, 0, tdict.keyType)

      case AggArrayPerElement(a, elementName, indexName, aggBody, knownLength, isScan) =>
        val eltState = TypeState(elementType(a.typ))
        val indexState = TypeState(TInt32)
        val scope = if (isScan) Scope.SCAN else Scope.AGG
        recurWithEnv(
          aggBody,
          TIterable.elementType(requestedType),
          Binds.aggArrayPerElement(env, scope, elementName, indexName, eltState, indexState),
        )
        recur(ir, 0, TArray(eltState.newType))
        if (knownLength.nonEmpty) recurMax(ir, 2)

      case a @ (_: ApplyAggOp | _: ApplyScanOp) =>
        val (initOpArgs, seqOpArgs, op) = a match {
          case ApplyAggOp(initOpArgs, seqOpArgs, op) =>
            (initOpArgs.map(_.typ), seqOpArgs.map(_.typ), op)
          case ApplyScanOp(initOpArgs, seqOpArgs, op) =>
            (initOpArgs.map(_.typ), seqOpArgs.map(_.typ), op)
        }

        val prunedSeqOpArgs = AggOp.prune(op, seqOpArgs, requestedType)
        initOpArgs.zipWithIndex.foreach { case (req, i) =>
          recur(ir, i, req)
        }
        prunedSeqOpArgs.zipWithIndex.foreach { case (req, i) =>
          recur(ir, initOpArgs.length + i, req)
        }

      case StreamAgg(_, name, _) =>
        recurMap(requestedType)(Binds.streamAgg(env, name, _))

      case StreamMap(_, name, _) =>
        recurMap(TIterable.elementType(requestedType))(Binds.streamMap(env, name, _))

      case StreamAggScan(_, name, _) =>
        recurMap(TIterable.elementType(requestedType))(Binds.streamAggScan(env, name, _))

      case RunAggScan(a, name, _, seqs, result, _) =>
        val eltState = TypeState(elementType(a.typ))
        val bodyEnv = Binds.runAggScan(env, name, eltState)
        recurWithEnv(result, TIterable.elementType(requestedType), bodyEnv)
        recurWithEnv(seqs, seqs.typ, bodyEnv)
        recurMax(ir, 1)
        recur(ir, 0, TStream(eltState.newType))

      case MakeStruct(fields) =>
        val sType = requestedType.asInstanceOf[TStruct]
        fields.view.zipWithIndex.foreach { case ((fname, _), i) =>
          // ignore unreachable fields, these are eliminated on the upwards pass
          sType.selfField(fname).foreach(f => recur(ir, i, f.typ))
        }

      case InsertFields(old, fields, _) =>
        val sType = requestedType.asInstanceOf[TStruct]
        val rightDep = sType.typeAfterSelectNames(sType.fieldNames.intersect(fields.map(_._1)))
        val leftDep = TStruct(
          old.typ.asInstanceOf[TStruct]
            .fields
            .flatMap { f =>
              if (rightDep.hasField(f.name))
                Some(f.name -> minimal(f.typ))
              else
                sType.selfField(f.name).map(f.name -> _.typ)
            }: _*
        )
        recur(ir, 0, leftDep)
        fields.view.zipWithIndex.foreach { case ((fname, _), i) =>
          rightDep.selfField(fname).foreach(f => recur(ir, i + 1, f.typ))
        }

      case SelectFields(old, _) =>
        val sType = requestedType.asInstanceOf[TStruct]
        val oldReqType = TStruct(old.typ.asInstanceOf[TStruct]
          .fieldNames
          .flatMap(fn => sType.selfField(fn).map(fd => (fd.name, fd.typ))): _*)
        recur(ir, 0, oldReqType)

      case GetField(_, name) =>
        recur(ir, 0, TStruct(name -> requestedType))

      case MakeTuple(fields) =>
        val tType = requestedType.asInstanceOf[TTuple]
        fields.view.zipWithIndex.foreach { case ((fieldIdx, _), childIdx) =>
          // ignore unreachable fields, these are eliminated on the upwards pass
          tType.fieldIndex.get(fieldIdx).foreach(idx => recur(ir, childIdx, tType.types(idx)))
        }
      case GetTupleElement(_, idx) =>
        val tupleDep = TTuple(FastSeq(TupleField(idx, requestedType)))
        recur(ir, 0, tupleDep)

      case MatrixCount(child) =>
        memoizeMatrixIR(ctx, child, minimal(child.typ), memo)

      case TableCount(child) =>
        memoizeTableIR(ctx, child, minimal(child.typ), memo)

      case TableGetGlobals(child) =>
        val childReqType = minimal(child.typ).copy(globalType = requestedType.asInstanceOf[TStruct])
        memoizeTableIR(ctx, child, childReqType, memo)

      case TableCollect(child) =>
        val rStruct = requestedType.asInstanceOf[TStruct]
        memoizeTableIR(
          ctx,
          child,
          TableType(
            key = child.typ.key,
            rowType = unify(
              child.typ.rowType,
              rStruct.selfField("rows").map(
                _.typ.asInstanceOf[TArray].elementType.asInstanceOf[TStruct]
              ).getOrElse(TStruct.empty),
            ),
            globalType =
              rStruct.selfField("global").map(_.typ.asInstanceOf[TStruct]).getOrElse(TStruct.empty),
          ),
          memo,
        )

      case BlockMatrixToValueApply(child, _) =>
        memoizeBlockMatrixIR(ctx, child, child.typ, memo)

      case TableAggregate(child, query) =>
        val states = new TableStates(child.typ)
        recurWithEnv(query, requestedType, Binds.tableAggregate(env, states.global, states.row))
        val dep = TableType(
          key = child.typ.key,
          rowType = states.row.requireFields(child.typ.key).newStructType,
          globalType = states.global.newStructType,
        )
        memoizeTableIR(ctx, child, dep, memo)

      case MatrixAggregate(child, query) =>
        val states = new MatrixStates(child.typ)
        recurWithEnv(
          query,
          requestedType,
          Binds.matrixAggregate(env, states.global, states.col, states.row, states.entry),
        )
        val dep = MatrixType(
          rowKey = child.typ.rowKey,
          colKey = FastSeq(),
          rowType = states.row.requireFields(child.typ.rowKey).newStructType,
          entryType = states.entry.newStructType,
          colType = states.col.newStructType,
          globalType = states.global.newStructType,
        )
        memoizeMatrixIR(ctx, child, dep, memo)

      case TailLoop(name, params, resultType, body) =>
        val argTypes = params.map(_._2.typ)
        val paramTypes = untilStable(argTypes, argTypes.map(_ => Option.empty[Type])) { (seed, m) =>
          val paramStates = argTypes.lazyZip(seed).map((t, s) => TypeState(t).union(s))
          val recurState = TypeState(TTuple(TTuple(argTypes: _*), resultType))
            .union(TTuple(TTuple(paramStates.map(_.newType): _*), resultType))
          memoizeValueIR(
            ctx,
            body,
            body.typ,
            m,
            Binds.tailLoop(env, name, params.map(_._1), paramStates, recurState),
          )
          (paramStates.map(_.requested), paramStates.map(_.newType))
        }
        paramTypes.indices.foreach(i => recur(ir, i, paramTypes(i)))

      case Recur(name, args, _) =>
        val paramTypes = tcoerce[TTuple](tcoerce[TTuple](env.eval(name).newType).types(0)).types
        args.indices.foreach(i => recur(ir, i, paramTypes(i)))

      case CollectDistributedArray(contexts, globals, cname, gname, body, _, _, _) =>
        recur(ir, 3, TString)
        val contextState = TypeState(elementType(contexts.typ))
        val globalState = TypeState(globals.typ)
        recurWithEnv(
          body,
          requestedType.asInstanceOf[TArray].elementType,
          Binds.collectDistributedArray(env, cname, gname, contextState, globalState),
        )
        recur(ir, 1, globalState.newType)
        recur(ir, 0, TStream(contextState.newType))

      case _: IR =>
        ir.forEachChildWithEnv(env)((_, t) => TypeState(t)) {
          case (mir: MatrixIR, _) =>
            memoizeMatrixIR(ctx, mir, mir.typ, memo)
          case (tir: TableIR, _) =>
            memoizeTableIR(ctx, tir, tir.typ, memo)
          case (_: BlockMatrixIR, _) => // NOTE BlockMatrixIR does not have dead fields
          case (child: IR, childEnv) =>
            memoizeValueIR(ctx, child, child.typ, memo, childEnv)
        }
    }
  }

  private def rebuiltEnv(env: BindingEnv[Type], ir: BaseIR, i: Int, children: BaseIR*)
    : BindingEnv[Type] =
    ChildEnv.get(env, ir, children.toFastSeq, i)((_, t) => t)

  def rebuild(
    ctx: ExecuteContext,
    tir: TableIR,
    memo: RebuildMutableState,
  ): TableIR = {
    val requestedType = memo.requestedType.lookup(tir).asInstanceOf[TableType]
    tir match {
      case TableParallelize(rowsAndGlobal, nPartitions) =>
        TableParallelize(
          upcast(
            ctx,
            rebuildIR(ctx, rowsAndGlobal, BindingEnv.empty, memo),
            memo.requestedType.lookup(rowsAndGlobal).asInstanceOf[TStruct],
          ),
          nPartitions,
        )

      case TableGen(contexts, globals, cname, gname, body, partitioner, errorId) =>
        val newContexts = rebuildIR(ctx, contexts, BindingEnv.empty, memo)
        val newGlobals = rebuildIR(ctx, globals, BindingEnv.empty, memo)
        val bodyEnv = rebuiltEnv(BindingEnv.empty, tir, 2, newContexts, newGlobals)
        TableGen(
          contexts = newContexts,
          globals = newGlobals,
          cname = cname,
          gname = gname,
          body = rebuildIR(ctx, body, bodyEnv, memo),
          partitioner.coarsen(requestedType.key.length),
          errorId,
        )

      case TableRead(typ, dropRows, tr) =>
        // FIXME: remove this when all readers know how to read without keys
        val requestedTypeWithKey = TableType(
          key = typ.key,
          rowType = unify(typ.rowType, selectKey(typ.rowType, typ.key), requestedType.rowType),
          globalType = requestedType.globalType,
        )
        TableRead(requestedTypeWithKey, dropRows, tr)
      case TableFilter(child, pred) =>
        val child2 = rebuild(ctx, child, memo)
        val pred2 = rebuildIR(ctx, pred, rebuiltEnv(BindingEnv.empty, tir, 1, child2), memo)
        TableFilter(child2, pred2)
      case TableMapPartitions(child, gName, pName, body, requestedKey, allowedOverlap) =>
        val child2 = rebuild(ctx, child, memo)
        val body2 = rebuildIR(ctx, body, rebuiltEnv(BindingEnv.empty, tir, 1, child2), memo)
        val body2ElementType = TIterable.elementType(body2.typ).asInstanceOf[TStruct]
        val child2Keyed = if (child2.typ.key.exists(k => !body2ElementType.hasField(k)))
          TableKeyBy(child2, child2.typ.key.takeWhile(body2ElementType.hasField))
        else
          child2
        val childKeyLen = child2Keyed.typ.key.length
        require(requestedKey <= childKeyLen)
        TableMapPartitions(
          child2Keyed,
          gName,
          pName,
          body2,
          requestedKey,
          math.min(allowedOverlap, childKeyLen),
        )
      case TableMapRows(child, newRow) =>
        val child2 = rebuild(ctx, child, memo)
        val newRow2 = rebuildIR(ctx, newRow, rebuiltEnv(BindingEnv.empty, tir, 1, child2), memo)
        val newRowType = newRow2.typ.asInstanceOf[TStruct]
        val child2Keyed = if (child2.typ.key.exists(k => !newRowType.hasField(k))) {
          val upcastKey = child2.typ.key.takeWhile(newRowType.hasField)
          assert(upcastKey.startsWith(requestedType.key))
          TableKeyBy(child2, upcastKey)
        } else
          child2
        TableMapRows(child2Keyed, newRow2)
      case TableMapGlobals(child, newGlobals) =>
        val child2 = rebuild(ctx, child, memo)
        TableMapGlobals(
          child2,
          rebuildIR(ctx, newGlobals, rebuiltEnv(BindingEnv.empty, tir, 1, child2), memo),
        )
      case TableKeyBy(child, _, isSorted, nPartitions) =>
        var child2 = rebuild(ctx, child, memo)
        val keys2 = requestedType.key
        // fully upcast before shuffle
        if (!isSorted && keys2.nonEmpty)
          child2 = upcastTable(
            ctx,
            child2,
            memo.requestedType.lookup(child).asInstanceOf[TableType],
            upcastGlobals = false,
          )
        TableKeyBy(child2, keys2, isSorted, nPartitions)
      case TableOrderBy(child, sortFields) =>
        val child2 =
          if (
            sortFields.forall(_.sortOrder == Ascending) && child.typ.key.startsWith(
              sortFields.map(_.field)
            )
          )
            rebuild(ctx, child, memo)
          else {
            // fully upcast before shuffle
            upcastTable(
              ctx,
              rebuild(ctx, child, memo),
              memo.requestedType.lookup(child).asInstanceOf[TableType],
              upcastGlobals = false,
            )
          }
        TableOrderBy(child2, sortFields)
      case TableLeftJoinRightDistinct(left, right, root) =>
        if (requestedType.rowType.hasField(root))
          TableLeftJoinRightDistinct(rebuild(ctx, left, memo), rebuild(ctx, right, memo), root)
        else
          rebuild(ctx, left, memo)
      case TableIntervalJoin(left, right, root, product) =>
        if (requestedType.rowType.hasField(root))
          TableIntervalJoin(rebuild(ctx, left, memo), rebuild(ctx, right, memo), root, product)
        else
          rebuild(ctx, left, memo)
      case TableMultiWayZipJoin(children, fieldName, globalName) =>
        val rebuilt = children.map(c => rebuild(ctx, c, memo))
        val upcasted = rebuilt.map { t =>
          upcastTable(ctx, t, memo.requestedType.lookup(children(0)).asInstanceOf[TableType])
        }
        TableMultiWayZipJoin(upcasted, fieldName, globalName)
      case TableAggregateByKey(child, expr) =>
        val child2 = rebuild(ctx, child, memo)
        TableAggregateByKey(
          child2,
          rebuildIR(ctx, expr, rebuiltEnv(BindingEnv.empty, tir, 1, child2), memo),
        )
      case TableKeyByAndAggregate(child, expr, newKey, nPartitions, bufferSize) =>
        val child2 = rebuild(ctx, child, memo)
        val expr2 = rebuildIR(ctx, expr, rebuiltEnv(BindingEnv.empty, tir, 1, child2), memo)
        val newKey2 = rebuildIR(ctx, newKey, rebuiltEnv(BindingEnv.empty, tir, 2, child2), memo)
        TableKeyByAndAggregate(child2, expr2, newKey2, nPartitions, bufferSize)
      case TableRename(child, rowMap, globalMap) =>
        val child2 = rebuild(ctx, child, memo)
        TableRename(
          child2,
          rowMap.view.filterKeys(child2.typ.rowType.hasField).toMap,
          globalMap.view.filterKeys(child2.typ.globalType.hasField).toMap,
        )
      case TableUnion(children) =>
        val requestedType = memo.requestedType.lookup(tir).asInstanceOf[TableType]
        val rebuilt = children.map { c =>
          upcastTable(ctx, rebuild(ctx, c, memo), requestedType, upcastGlobals = false)
        }
        TableUnion(rebuilt)
      case BlockMatrixToTableApply(bmir, aux, function) =>
        val bmir2 = rebuild(ctx, bmir, memo)
        val aux2 = rebuildIR(ctx, aux, BindingEnv.empty, memo)
        BlockMatrixToTableApply(bmir2, aux2, function)
      case _ => tir.mapChildren {
          // IR should be a match error - all nodes with child value IRs should have a rule
          case childT: TableIR => rebuild(ctx, childT, memo)
          case childM: MatrixIR => rebuild(ctx, childM, memo)
          case childBm: BlockMatrixIR => rebuild(ctx, childBm, memo)
        }.asInstanceOf[TableIR]
    }
  }

  def rebuild(
    ctx: ExecuteContext,
    mir: MatrixIR,
    memo: RebuildMutableState,
  ): MatrixIR = {
    val requestedType = memo.requestedType.lookup(mir).asInstanceOf[MatrixType]
    mir match {
      case MatrixRead(typ, dropCols, dropRows, reader) =>
        // FIXME: remove this when all readers know how to read without keys
        val requestedTypeWithKeys = MatrixType(
          rowKey = typ.rowKey,
          colKey = typ.colKey,
          rowType = unify(typ.rowType, selectKey(typ.rowType, typ.rowKey), requestedType.rowType),
          entryType = requestedType.entryType,
          colType = unify(typ.colType, selectKey(typ.colType, typ.colKey), requestedType.colType),
          globalType = requestedType.globalType,
        )
        MatrixRead(requestedTypeWithKeys, dropCols, dropRows, reader)
      case MatrixFilterCols(child, pred) =>
        val child2 = rebuild(ctx, child, memo)
        MatrixFilterCols(
          child2,
          rebuildIR(ctx, pred, rebuiltEnv(BindingEnv.empty, mir, 1, child2), memo),
        )
      case MatrixFilterRows(child, pred) =>
        val child2 = rebuild(ctx, child, memo)
        MatrixFilterRows(
          child2,
          rebuildIR(ctx, pred, rebuiltEnv(BindingEnv.empty, mir, 1, child2), memo),
        )
      case MatrixFilterEntries(child, pred) =>
        val child2 = rebuild(ctx, child, memo)
        MatrixFilterEntries(
          child2,
          rebuildIR(ctx, pred, rebuiltEnv(BindingEnv.empty, mir, 1, child2), memo),
        )
      case MatrixMapEntries(child, newEntries) =>
        val child2 = rebuild(ctx, child, memo)
        MatrixMapEntries(
          child2,
          rebuildIR(ctx, newEntries, rebuiltEnv(BindingEnv.empty, mir, 1, child2), memo),
        )
      case MatrixMapRows(child, newRow) =>
        val child2 = rebuild(ctx, child, memo)
        val newRow2 = rebuildIR(ctx, newRow, rebuiltEnv(BindingEnv.empty, mir, 1, child2), memo)
        val newRowType = newRow2.typ.asInstanceOf[TStruct]
        val child2Keyed = if (child2.typ.rowKey.exists(k => !newRowType.hasField(k)))
          MatrixKeyRowsBy(child2, child2.typ.rowKey.takeWhile(newRowType.hasField))
        else
          child2
        MatrixMapRows(child2Keyed, newRow2)
      case MatrixMapCols(child, newCol, newKey) =>
        val child2 = rebuild(ctx, child, memo)
        val newCol2 = rebuildIR(ctx, newCol, rebuiltEnv(BindingEnv.empty, mir, 1, child2), memo)
        val newColType = newCol2.typ.asInstanceOf[TStruct]
        val newKey2 = newKey match {
          case Some(nk) => Some(nk.takeWhile(newColType.hasField))
          case None => if (child2.typ.colKey.exists(k => !newColType.hasField(k)))
              Some(child2.typ.colKey.takeWhile(newColType.hasField))
            else
              None
        }
        MatrixMapCols(child2, newCol2, newKey2)
      case MatrixMapGlobals(child, newGlobals) =>
        val child2 = rebuild(ctx, child, memo)
        MatrixMapGlobals(
          child2,
          rebuildIR(ctx, newGlobals, rebuiltEnv(BindingEnv.empty, mir, 1, child2), memo),
        )
      case MatrixKeyRowsBy(child, keys, isSorted) =>
        val child2 = rebuild(ctx, child, memo)
        val keys2 = keys.takeWhile(child2.typ.rowType.hasField)
        MatrixKeyRowsBy(child2, keys2, isSorted)
      case MatrixAggregateRowsByKey(child, entryExpr, rowExpr) =>
        val child2 = rebuild(ctx, child, memo)
        MatrixAggregateRowsByKey(
          child2,
          rebuildIR(ctx, entryExpr, rebuiltEnv(BindingEnv.empty, mir, 1, child2), memo),
          rebuildIR(ctx, rowExpr, rebuiltEnv(BindingEnv.empty, mir, 2, child2), memo),
        )
      case MatrixAggregateColsByKey(child, entryExpr, colExpr) =>
        val child2 = rebuild(ctx, child, memo)
        MatrixAggregateColsByKey(
          child2,
          rebuildIR(ctx, entryExpr, rebuiltEnv(BindingEnv.empty, mir, 1, child2), memo),
          rebuildIR(ctx, colExpr, rebuiltEnv(BindingEnv.empty, mir, 2, child2), memo),
        )
      case MatrixUnionRows(children) =>
        val requestedType = memo.requestedType.lookup(mir).asInstanceOf[MatrixType]
        val firstChild =
          upcast(ctx, rebuild(ctx, children.head, memo), requestedType, upcastGlobals = false)
        val remainingChildren = children.tail.map { child =>
          upcast(
            ctx,
            rebuild(ctx, child, memo),
            requestedType.copy(colType = requestedType.colKeyStruct),
            upcastGlobals = false,
          )
        }
        MatrixUnionRows(firstChild +: remainingChildren)
      case MatrixUnionCols(left, right, joinType) =>
        val requestedType = memo.requestedType.lookup(mir).asInstanceOf[MatrixType]
        val left2 = rebuild(ctx, left, memo)
        val right2 = rebuild(ctx, right, memo)

        if (
          left2.typ.colType == right2.typ.colType && left2.typ.entryType == right2.typ.entryType
        ) {
          MatrixUnionCols(
            left2,
            right2,
            joinType,
          )
        } else {
          MatrixUnionCols(
            upcast(ctx, left2, requestedType, upcastRows = false, upcastGlobals = false),
            upcast(ctx, right2, requestedType, upcastRows = false, upcastGlobals = false),
            joinType,
          )
        }
      case MatrixAnnotateRowsTable(child, table, root, product) =>
        // if the field is not used, this node can be elided entirely
        if (!requestedType.rowType.hasField(root))
          rebuild(ctx, child, memo)
        else {
          val child2 = rebuild(ctx, child, memo)
          val table2 = rebuild(ctx, table, memo)
          MatrixAnnotateRowsTable(child2, table2, root, product)
        }
      case MatrixAnnotateColsTable(child, table, uid) =>
        // if the field is not used, this node can be elided entirely
        if (!requestedType.colType.hasField(uid))
          rebuild(ctx, child, memo)
        else {
          val child2 = rebuild(ctx, child, memo)
          val table2 = rebuild(ctx, table, memo)
          MatrixAnnotateColsTable(child2, table2, uid)
        }
      case MatrixRename(child, globalMap, colMap, rowMap, entryMap) =>
        val child2 = rebuild(ctx, child, memo)
        MatrixRename(
          child2,
          globalMap.view.filterKeys(child2.typ.globalType.hasField).toMap,
          colMap.view.filterKeys(child2.typ.colType.hasField).toMap,
          rowMap.view.filterKeys(child2.typ.rowType.hasField).toMap,
          entryMap.view.filterKeys(child2.typ.entryType.hasField).toMap,
        )
      case CastTableToMatrix(child, entriesFieldName, colsFieldName, _) =>
        CastTableToMatrix(
          rebuild(ctx, child, memo),
          entriesFieldName,
          colsFieldName,
          requestedType.colKey,
        )
      case _ => mir.mapChildren {
          // IR should be a match error - all nodes with child value IRs should have a rule
          case childT: TableIR => rebuild(ctx, childT, memo)
          case childM: MatrixIR => rebuild(ctx, childM, memo)
        }.asInstanceOf[MatrixIR]
    }
  }

  def rebuild(
    ctx: ExecuteContext,
    bmir: BlockMatrixIR,
    memo: RebuildMutableState,
  ): BlockMatrixIR =
    bmir.mapChildren {
      case tir: TableIR => rebuild(ctx, tir, memo)
      case mir: MatrixIR => rebuild(ctx, mir, memo)
      case ir: IR => rebuildIR(ctx, ir, BindingEnv.empty[Type], memo)
      case bmir: BlockMatrixIR => rebuild(ctx, bmir, memo)
    }.asInstanceOf[BlockMatrixIR]

  def rebuildIR(
    ctx: ExecuteContext,
    ir: IR,
    env: BindingEnv[Type],
    memo: RebuildMutableState,
  ): IR = {
    val requestedType = memo.requestedType.lookup(ir).asInstanceOf[Type]

    def rebuildAsRequested(child: IR, childEnv: BindingEnv[Type]): IR =
      upcast(
        ctx,
        rebuildIR(ctx, child, childEnv, memo),
        memo.requestedType.lookup(child).asInstanceOf[Type],
      )

    ir match {
      case NA(_) => NA(requestedType)
      case StreamFold(a, zero, accumName, valueName, body) =>
        val a2 = rebuildIR(ctx, a, env, memo)
        val zero2 = rebuildAsRequested(zero, env)
        val bodyEnv = Binds.streamFold(env, accumName, valueName, zero2.typ, elementType(a2.typ))
        StreamFold(a2, zero2, accumName, valueName, rebuildAsRequested(body, bodyEnv))
      case StreamScan(a, zero, accumName, valueName, body) =>
        val a2 = rebuildIR(ctx, a, env, memo)
        val zero2 = rebuildAsRequested(zero, env)
        val bodyEnv = Binds.streamScan(env, accumName, valueName, zero2.typ, elementType(a2.typ))
        StreamScan(a2, zero2, accumName, valueName, rebuildAsRequested(body, bodyEnv))
      case StreamFold2(a, accum, valueName, seq, result) =>
        val accumNames = accum.map(_._1)
        val a2 = rebuildIR(ctx, a, env, memo)
        val accum2 = accum.map { case (name, init) => name -> rebuildAsRequested(init, env) }
        val accTypes = accum2.map(_._2.typ)
        val seqEnv = Binds.streamFold2Seq(env, valueName, accumNames, elementType(a2.typ), accTypes)
        val resultEnv = Binds.streamFold2Result(env, accumNames, accTypes)
        StreamFold2(
          a2,
          accum2,
          valueName,
          seq.map(rebuildAsRequested(_, seqEnv)),
          rebuildIR(ctx, result, resultEnv, memo),
        )
      case TailLoop(name, params, resultType, body) =>
        val params2 = params.map { case (param, init) => param -> rebuildAsRequested(init, env) }
        val argTypes = params2.map(_._2.typ)
        val bodyEnv = Binds.tailLoop(
          env,
          name,
          params.map(_._1),
          argTypes,
          TTuple(TTuple(argTypes: _*), resultType),
        )
        TailLoop(name, params2, resultType, rebuildIR(ctx, body, bodyEnv, memo))
      case Recur(name, args, typ) =>
        Recur(name, args.map(rebuildAsRequested(_, env)), typ)
      case CastRename(v, _typ) =>
        val v2 = rebuildIR(ctx, v, env, memo)

        def recur(rebuildType: Type, castType: Type, baseType: Type): Type = {
          ((rebuildType, castType, baseType): @unchecked) match {
            case (TStruct(rebFields), cast: TStruct, base: TStruct) =>
              TStruct(rebFields.map { f =>
                val idx = base.fieldIdx(f.name)
                Field(cast.fieldNames(idx), recur(f.typ, cast.types(idx), base.types(idx)), f.index)
              })
            case (TTuple(reb), TTuple(cast), TTuple(base)) =>
              assert(base.length == cast.length)
              val castFields = cast.map(f => f.index -> f.typ).toMap
              val baseFields = base.map(f => f.index -> f.typ).toMap
              TTuple(reb.map { f =>
                TupleField(f.index, recur(f.typ, castFields(f.index), baseFields(f.index)))
              })
            case (TArray(reb), TArray(cast), TArray(base)) =>
              TArray(recur(reb, cast, base))
            case (TSet(reb), TSet(cast), TSet(base)) =>
              TSet(recur(reb, cast, base))
            case (TDict(rebK, rebV), TDict(castK, castV), TDict(baseK, baseV)) =>
              TDict(recur(rebK, castK, baseK), recur(rebV, castV, baseV))
            case (TInterval(reb), TInterval(cast), TInterval(base)) =>
              TInterval(recur(reb, cast, base))
            case _ => rebuildType
          }
        }

        CastRename(v2, recur(v2.typ, _typ, v.typ))
      case If(cond, cnsq, alt) =>
        val cond2 = rebuildIR(ctx, cond, env, memo)
        val cnsq2 = rebuildIR(ctx, cnsq, env, memo)
        val alt2 = rebuildIR(ctx, alt, env, memo)

        if (cnsq2.typ == alt2.typ)
          If(cond2, cnsq2, alt2)
        else
          If(cond2, upcast(ctx, cnsq2, requestedType), upcast(ctx, alt2, requestedType))
      case Coalesce(values) =>
        val values2 = values.map(rebuildIR(ctx, _, env, memo))
        require(values2.nonEmpty)
        if (values2.forall(_.typ == values2.head.typ))
          Coalesce(values2)
        else
          Coalesce(values2.map(upcast(ctx, _, requestedType)))
      case Ref(name, t) =>
        Ref(name, env.eval.lookupOption(name).getOrElse(t))
      case MakeArray(args, _) =>
        val dep = requestedType.asInstanceOf[TArray]
        val args2 = args.map(a => rebuildIR(ctx, a, env, memo))
        MakeArray.unify(ctx, args2, TArray(dep.elementType))
      case MakeStream(args, _, requiresMemoryManagementPerElement) =>
        val dep = requestedType.asInstanceOf[TStream]
        val args2 = args.map(a => rebuildIR(ctx, a, env, memo))
        MakeStream.unify(
          ctx,
          args2,
          requiresMemoryManagementPerElement,
          requestedType = TStream(dep.elementType),
        )
      case StreamZip(as, names, body, b, errorID) =>
        val (newAs, newNames) =
          as.lazyZip(names)
            .flatMap { case (a, name) =>
              Option.when(memo.requestedType.contains(a))((rebuildIR(ctx, a, env, memo), name))
            }
            .unzip

        StreamZip(
          newAs,
          newNames,
          rebuildIR(
            ctx,
            body,
            Binds.streamZip(env, newNames, newAs.map(a => elementType(a.typ))),
            memo,
          ),
          b,
          errorID,
        )
      case StreamMultiMerge(as, key) =>
        val eltType = tcoerce[TStruct](tcoerce[TStream](as.head.typ).elementType)
        val requestedEltType = tcoerce[TStream](requestedType).elementType
        val reqEltWithKey = unify(eltType, requestedEltType, selectKey(eltType, key))

        val newAs = as.map(a => rebuildIR(ctx, a, env, memo))
        val newAs2 = if (newAs.forall(_.typ == newAs(0).typ))
          newAs
        else
          newAs.map(a => upcast(ctx, a, TStream(reqEltWithKey)))

        StreamMultiMerge(newAs2, key)
      case MakeStruct(fields) =>
        val depStruct = requestedType.asInstanceOf[TStruct]
        // drop unnecessary field IRs
        val depFields = depStruct.fieldNames.toSet
        MakeStruct(fields.flatMap { case (f, fir) =>
          if (depFields.contains(f))
            Some(f -> rebuildIR(ctx, fir, env, memo))
          else {
            logger.info(s"Prune: MakeStruct: eliminating field '$f'")
            None
          }
        })
      case MakeTuple(fields) =>
        val depTuple = requestedType.asInstanceOf[TTuple]
        // drop unnecessary field IRs
        val depFieldIndices = depTuple.fieldIndex.keySet
        MakeTuple(fields.flatMap { case (i, f) =>
          if (depFieldIndices(i))
            Some(i -> rebuildIR(ctx, f, env, memo))
          else
            None
        })
      case InsertFields(old, fields, fieldOrder) =>
        val depStruct = requestedType.asInstanceOf[TStruct]
        val depFields = depStruct.fieldNames.toSet
        val rebuiltChild = rebuildIR(ctx, old, env, memo)
        val preservedChildFields = rebuiltChild.typ.asInstanceOf[TStruct].fieldNames.toSet

        val insertOverwritesUnrequestedButPreservedField = fields.exists { case (fieldName, _) =>
          preservedChildFields.contains(fieldName) && !depFields.contains(fieldName)
        }

        val wrappedChild = if (insertOverwritesUnrequestedButPreservedField) {
          val selectedChildFields = preservedChildFields.filter(s => depFields.contains(s))
          SelectFields(
            rebuiltChild,
            rebuiltChild.typ.asInstanceOf[TStruct].fieldNames.filter(
              selectedChildFields.contains(_)
            ),
          )
        } else {
          rebuiltChild
        }

        InsertFields(
          wrappedChild,
          fields.flatMap { case (f, fir) =>
            if (depFields.contains(f))
              Some(f -> rebuildIR(ctx, fir, env, memo))
            else {
              logger.info(s"Prune: InsertFields: eliminating field '$f'")
              None
            }
          },
          fieldOrder.map(fds =>
            fds.filter(f =>
              depFields.contains(f) || wrappedChild.typ.asInstanceOf[TStruct].hasField(f)
            )
          ),
        )
      case SelectFields(old, fields) =>
        val depStruct = requestedType.asInstanceOf[TStruct]
        val old2 = rebuildIR(ctx, old, env, memo)
        SelectFields(
          old2,
          fields.filter(f => old2.typ.asInstanceOf[TStruct].hasField(f) && depStruct.hasField(f)),
        )
      case TableCollect(child) =>
        val rStruct = requestedType.asInstanceOf[TStruct]
        if (!rStruct.hasField("rows"))
          if (rStruct.hasField("global"))
            MakeStruct(FastSeq("global" -> TableGetGlobals(rebuild(ctx, child, memo))))
          else
            MakeStruct(FastSeq())
        else {
          val rRowType = TIterable.elementType(rStruct.fieldType("rows")).asInstanceOf[TStruct]
          val rGlobType =
            rStruct.selfField("global").map(_.typ.asInstanceOf[TStruct]).getOrElse(TStruct())
          TableCollect(upcastTable(
            ctx,
            rebuild(ctx, child, memo),
            TableType(rowType = rRowType, FastSeq(), rGlobType),
            upcastRow = true,
            upcastGlobals = false,
          ))
        }
      case x: ApplyAggOp =>
        x.mapChildrenWithEnv(env)((_, t) => t) { (child, childEnv) =>
          rebuildIR(ctx, child.asInstanceOf[IR], childEnv, memo)
        }.asInstanceOf[ApplyAggOp]
      case x: ApplyScanOp =>
        x.mapChildrenWithEnv(env)((_, t) => t) { (child, childEnv) =>
          rebuildIR(ctx, child.asInstanceOf[IR], childEnv, memo)
        }.asInstanceOf[ApplyScanOp]
      case CollectDistributedArray(contexts, globals, cname, gname, body, dynamicID, staticID,
            tsd) =>
        val contexts2 = upcast(
          ctx,
          rebuildIR(ctx, contexts, env, memo),
          memo.requestedType.lookup(contexts).asInstanceOf[Type],
        )
        val globals2 = upcast(
          ctx,
          rebuildIR(ctx, globals, env, memo),
          memo.requestedType.lookup(globals).asInstanceOf[Type],
        )
        val body2 = rebuildIR(ctx, body, rebuiltEnv(env, ir, 2, contexts2, globals2), memo)
        val dynamicID2 = rebuildIR(ctx, dynamicID, env, memo)
        CollectDistributedArray(contexts2, globals2, cname, gname, body2, dynamicID2, staticID, tsd)
      case _ =>
        ir.mapChildrenWithEnv(env)((_, t) => t) { (child, childEnv) =>
          child match {
            case valueIR: IR => rebuildIR(ctx, valueIR, childEnv, memo)
            case mir: MatrixIR => rebuild(ctx, mir, memo)
            case tir: TableIR => rebuild(ctx, tir, memo)
            case bmir: BlockMatrixIR => bmir // BlockMatrixIRs have no dead fields
          }
        }
    }
  }

  def upcast(ctx: ExecuteContext, ir: IR, rType: Type): IR = {
    if (ir.typ == rType)
      ir
    else {
      val result = ir.typ match {
        case tstruct: TStruct =>
          if (rType.asInstanceOf[TStruct].fields.forall(f => tstruct.field(f.name).typ == f.typ)) {
            SelectFields(ir, rType.asInstanceOf[TStruct].fields.map(f => f.name))
          } else {
            bindIR(ir) { ref =>
              val ms = MakeStruct(rType.asInstanceOf[TStruct].fields.map { f =>
                f.name -> upcast(ctx, GetField(ref, f.name), f.typ)
              })
              If(IsNA(ref), NA(ms.typ), ms)
            }
          }
        case ts: TStream =>
          val ra = rType.asInstanceOf[TStream]
          val uid = freshName()
          val ref = Ref(uid, ts.elementType)
          StreamMap(ir, uid, upcast(ctx, ref, ra.elementType))
        case ts: TArray =>
          val ra = rType.asInstanceOf[TArray]
          val uid = freshName()
          val ref = Ref(uid, ts.elementType)
          ToArray(StreamMap(ToStream(ir), uid, upcast(ctx, ref, ra.elementType)))
        case _: TTuple =>
          bindIR(ir) { ref =>
            val mt = MakeTuple(rType.asInstanceOf[TTuple]._types.map { tupleField =>
              tupleField.index -> upcast(
                ctx,
                GetTupleElement(ref, tupleField.index),
                tupleField.typ,
              )
            })
            If(IsNA(ref), NA(mt.typ), mt)
          }
        case _: TDict =>
          val rd = rType.asInstanceOf[TDict]
          ToDict(upcast(ctx, ToStream(ir), TStream(rd.elementType)))
        case _: TSet =>
          val rs = rType.asInstanceOf[TSet]
          ToSet(upcast(ctx, ToStream(ir), TSet(rs.elementType)))
        case _ => ir
      }

      assert(result.typ == rType, s"${Pretty(ctx, result)}, ${result.typ}, $rType")
      result
    }
  }

  def upcast(
    ctx: ExecuteContext,
    ir: MatrixIR,
    rType: MatrixType,
    upcastRows: Boolean = true,
    upcastCols: Boolean = true,
    upcastGlobals: Boolean = true,
    upcastEntries: Boolean = true,
  ): MatrixIR = {
    if (ir.typ == rType || !(upcastRows || upcastCols || upcastGlobals || upcastEntries))
      ir
    else {
      var mt = ir

      if (upcastRows && (ir.typ.rowKey != rType.rowKey)) {
        assert(ir.typ.rowKey.startsWith(rType.rowKey))
        mt = MatrixKeyRowsBy(mt, rType.rowKey)
      }

      if (upcastEntries && mt.typ.entryType != rType.entryType)
        mt = MatrixMapEntries(
          mt,
          upcast(ctx, Ref(MatrixIR.entryName, mt.typ.entryType), rType.entryType),
        )

      if (upcastRows && mt.typ.rowType != rType.rowType)
        mt = MatrixMapRows(mt, upcast(ctx, Ref(MatrixIR.rowName, mt.typ.rowType), rType.rowType))

      if (upcastCols && (mt.typ.colType != rType.colType || mt.typ.colKey != rType.colKey)) {
        mt = MatrixMapCols(
          mt,
          upcast(ctx, Ref(MatrixIR.colName, mt.typ.colType), rType.colType),
          if (rType.colKey == mt.typ.colKey) None else Some(rType.colKey),
        )
      }

      if (upcastGlobals && mt.typ.globalType != rType.globalType)
        mt = MatrixMapGlobals(
          mt,
          upcast(ctx, Ref(MatrixIR.globalName, ir.typ.globalType), rType.globalType),
        )

      mt
    }
  }

  def upcastTable(
    ctx: ExecuteContext,
    ir: TableIR,
    rType: TableType,
    upcastRow: Boolean = true,
    upcastGlobals: Boolean = true,
  ): TableIR = {
    if (ir.typ == rType)
      ir
    else {
      var table = ir
      if (ir.typ.key != rType.key) {
        assert(ir.typ.key.startsWith(rType.key))
        table = TableKeyBy(table, rType.key)
      }
      if (upcastRow && ir.typ.rowType != rType.rowType) {
        table =
          TableMapRows(table, upcast(ctx, Ref(TableIR.rowName, table.typ.rowType), rType.rowType))
      }
      if (upcastGlobals && ir.typ.globalType != rType.globalType) {
        table =
          TableMapGlobals(
            table,
            upcast(ctx, Ref(TableIR.globalName, table.typ.globalType), rType.globalType),
          )
      }
      table
    }
  }
}
