package is.hail.expr.ir

import is.hail.ParameterizedTest
import is.hail.TestUtils.unoptimized
import is.hail.annotations.RowSeq
import is.hail.backend.ExecuteContext
import is.hail.collection.FastSeq
import is.hail.expr.Nat
import is.hail.expr.ir.PruneDeadFields.TypeState
import is.hail.expr.ir.agg.{PhysicalAggSig, TypedStateSig}
import is.hail.expr.ir.defs._
import is.hail.expr.ir.implicits.forTesting._
import is.hail.expr.ir.lowering.{ExecuteRelational, LoweringContext}
import is.hail.methods.{ForceCountMatrixTable, ForceCountTable}
import is.hail.rvd.{RVD, RVDPartitioner}
import is.hail.types._
import is.hail.types.virtual._

import scala.collection.immutable.ArraySeq

import org.apache.spark.sql.Row
import org.json4s.JValue
import org.junit.jupiter.api.Test

class PruneSuite {
  @Test def testUnionType(): Unit = {
    val base = TStruct(
      "a" -> TStruct(
        "aa" -> TInt32,
        "ab" -> TStruct(
          "aaa" -> TString
        ),
      ),
      "b" -> TInt32,
      "c" -> TArray(TStruct(
        "ca" -> TInt32
      )),
    )

    assert(PruneDeadFields.unify(base, TStruct.empty) == TStruct.empty)
    assert(PruneDeadFields.unify(base, TStruct("b" -> TInt32)) == TStruct("b" -> TInt32))
    assert(
      PruneDeadFields.unify(base, TStruct("a" -> TStruct.empty)) == TStruct("a" -> TStruct.empty)
    )
    assert(PruneDeadFields.unify(
      base,
      TStruct("a" -> TStruct.empty),
      TStruct("b" -> TInt32),
    ) == TStruct("a" -> TStruct.empty, "b" -> TInt32))
    assert(PruneDeadFields.unify(base, TStruct("c" -> TArray(TStruct.empty))) == TStruct(
      "c" -> TArray(TStruct.empty)
    ))
    assert(PruneDeadFields.unify(
      base,
      TStruct("a" -> TStruct("ab" -> TStruct.empty)),
      TStruct("c" -> TArray(TStruct.empty)),
    ) == TStruct("a" -> TStruct("ab" -> TStruct.empty), "c" -> TArray(TStruct.empty)))
  }

  @Test def testIsSupertype(): Unit = {
    val emptyTuple = TTuple.empty
    val tuple1Int = TTuple(TInt32)
    val tuple2Ints = TTuple(TInt32, TInt32)
    val tuple2IntsFirstRemoved = TTuple(IndexedSeq(TupleField(1, TInt32)))

    assert(PruneDeadFields.isSupertype(emptyTuple, tuple2Ints))
    assert(PruneDeadFields.isSupertype(tuple1Int, tuple2Ints))
    assert(PruneDeadFields.isSupertype(tuple2IntsFirstRemoved, tuple2Ints))
  }

  @Test def testIsSupertypeWithDistinctFieldTypes(): Unit = {
    val tuple2Ints = TTuple(TInt32, TFloat64)
    val tuple2IntsFirstRemoved = TTuple(IndexedSeq(TupleField(1, TFloat64)))

    assert(PruneDeadFields.isSupertype(tuple2IntsFirstRemoved, tuple2Ints))
  }

  def checkMemo(
    ir: BaseIR,
    requestedType: BaseType,
    expected: IndexedSeq[BaseType],
    env: BindingEnv[Type] = BindingEnv.empty,
  )(implicit ctx: ExecuteContext
  ): Unit = {
    TypeCheck(ctx, ir, env)
    val irCopy = ir.deepCopy
    assert(
      PruneDeadFields.isSupertype(requestedType, irCopy.typ),
      s"not supertype:\n  super: ${requestedType.parsableString()}\n  sub:   ${irCopy.typ.parsableString()}",
    )
    val ms = new PruneDeadFields.ComputeMutableState
    irCopy match {
      case mir: MatrixIR =>
        PruneDeadFields.memoizeMatrixIR(ctx, mir, requestedType.asInstanceOf[MatrixType], ms)
      case tir: TableIR =>
        PruneDeadFields.memoizeTableIR(ctx, tir, requestedType.asInstanceOf[TableType], ms)
      case ir: IR =>
        val envStates = env.mapValues(TypeState(_))
        PruneDeadFields.memoizeValueIR(ctx, ir, requestedType.asInstanceOf[Type], ms, envStates)
    }

    irCopy.children.zipWithIndex.foreach { case (child, i) =>
      assert(
        expected(i) == null || expected(i) == ms.requestedType.lookup(child),
        s"For base IR $ir\n  Child $i with IR $child\n  Expected: ${expected(i)}\n  Actual:   ${ms.requestedType.get(child)}",
      )
    }
  }

  def checkRebuild[T <: BaseIR](
    ir: T,
    requestedType: BaseType,
    env: BindingEnv[Type] = BindingEnv.empty,
  )(
    f: T => Boolean
  )(implicit ctx: ExecuteContext
  ): Unit = {
    TypeCheck(ctx, ir, env)
    val irCopy = ir.deepCopy
    val ms = new PruneDeadFields.ComputeMutableState
    val rebuilt = (irCopy match {
      case mir: MatrixIR =>
        PruneDeadFields.memoizeMatrixIR(ctx, mir, requestedType.asInstanceOf[MatrixType], ms)
        PruneDeadFields.rebuild(ctx, mir, ms.rebuildState)
      case tir: TableIR =>
        PruneDeadFields.memoizeTableIR(ctx, tir, requestedType.asInstanceOf[TableType], ms)
        PruneDeadFields.rebuild(ctx, tir, ms.rebuildState)
      case ir: IR =>
        val envStates = env.mapValues(TypeState(_))
        PruneDeadFields.memoizeValueIR(ctx, ir, requestedType.asInstanceOf[Type], ms, envStates)
        PruneDeadFields.rebuildIR(
          ctx,
          ir,
          BindingEnv(Env.empty, Some(Env.empty), Some(Env.empty)),
          ms.rebuildState,
        )
    }).asInstanceOf[T]
    TypeCheck(ctx, rebuilt, env)
    assert(
      f(rebuilt),
      s"IR did not rebuild the same:\n  Base:    ${Pretty.sexprStyle(ir)}\n  Rebuilt: ${Pretty.sexprStyle(rebuilt)}",
    )
  }

  def tab(implicit ctx: ExecuteContext) = {
    val keyed =
      TableKeyBy(
        TableParallelize(
          Literal(
            TStruct(
              "rows" -> TArray(TStruct(
                "1" -> TString,
                "2" -> TArray(TStruct("2A" -> TInt32)),
                "3" -> TString,
                "4" -> TStruct("A" -> TInt32, "B" -> TArray(TStruct("i" -> TString))),
                "5" -> TString,
              )),
              "global" -> TStruct("g1" -> TInt32, "g2" -> TInt32),
            ),
            RowSeq(
              FastSeq(RowSeq(
                "hi",
                FastSeq(RowSeq(1)),
                "bye",
                RowSeq(2, FastSeq(RowSeq("bar"))),
                "foo",
              )),
              RowSeq(5, 10),
            ),
          ),
          None,
        ),
        FastSeq("3"),
        false,
      )

    TableLiteral(
      ExecuteRelational(LoweringContext(ctx, keyed), keyed).asTableValue(ctx),
      ctx.theHailClassLoader,
    )
  }

  def tr(implicit ctx: ExecuteContext) = TableRead(
    tab.typ,
    false,
    new FakeTableReader {
      override def pathsUsed: Seq[String] = Seq.empty
      override def fullType: TableType = tab.typ
    },
  )

  lazy val mType = MatrixType(
    TStruct("g1" -> TInt32, "g2" -> TFloat64),
    FastSeq("ck"),
    TStruct("ck" -> TString, "c2" -> TInt32, "c3" -> TArray(TStruct("cc" -> TInt32))),
    FastSeq("rk"),
    TStruct(
      "rk" -> TInt32,
      "r2" -> TStruct("x" -> TInt32),
      "r3" -> TArray(TStruct("rr" -> TInt32)),
    ),
    TStruct("e1" -> TFloat64, "e2" -> TFloat64),
  )

  def mat(implicit ctx: ExecuteContext) = MatrixLiteral(
    ctx,
    mType,
    RVD.empty(mType.canonicalTableType.canonicalRVDType),
    RowSeq(1, 1.0),
    FastSeq(RowSeq("1", 2, FastSeq(RowSeq(3)))),
  )

  def mr(implicit ctx: ExecuteContext) = MatrixRead(
    mat.typ,
    false,
    false,
    new MatrixReader {
      override def pathsUsed: IndexedSeq[String] = FastSeq()

      override def columnCount: Option[Int] = None

      override def partitionCounts: Option[IndexedSeq[Long]] = None

      override def rowUIDType = TTuple(TInt64, TInt64)
      override def colUIDType = TTuple(TInt64, TInt64)

      override def fullMatrixTypeWithoutUIDs: MatrixType = mat.typ

      override def lower(
        ctx: ExecuteContext,
        requestedType: MatrixType,
        dropCols: Boolean,
        dropRows: Boolean,
      ): TableIR = ???

      override def toJValue: JValue = ???

      override def renderShort(): String = "mr"
    },
  )

  lazy val emptyTableDep = TableType(TStruct.empty, FastSeq(), TStruct.empty)

  def tableRefBoolean(tt: TableType, fields: String*): IR = {
    var let: IR = True()
    fields.foreach { f =>
      val split = f.split("\\.")
      var ir: IR = split(0) match {
        case "row" => Ref(TableIR.rowName, tt.rowType)
        case "global" => Ref(TableIR.globalName, tt.globalType)
      }

      split.tail.foreach(field => ir = GetField(ir, field))
      let = bindIR(ir)(_ => let)
    }
    let
  }

  def tableRefStruct(tt: TableType, fields: String*): IR =
    MakeStruct(tt.key.map(k => k -> GetField(Ref(TableIR.rowName, tt.rowType), k)) ++ FastSeq(
      "foo" -> tableRefBoolean(tt, fields: _*)
    ))

  def matrixRefBoolean(mt: MatrixType, fields: String*): IR = {
    var let: IR = True()
    fields.foreach { f =>
      val split = f.split("\\.")
      var ir: IR = split(0) match {
        case "va" => Ref(MatrixIR.rowName, mt.rowType)
        case "sa" => Ref(MatrixIR.colName, mt.colType)
        case "g" => Ref(MatrixIR.entryName, mt.entryType)
        case "global" => Ref(MatrixIR.globalName, mt.globalType)
      }

      split.tail.foreach(field => ir = GetField(ir, field))
      let = bindIR(ir)(_ => let)
    }
    let
  }

  def matrixRefStruct(mt: MatrixType, fields: String*): IR =
    MakeStruct(FastSeq("foo" -> matrixRefBoolean(mt, fields: _*)))

  def subsetTable(tt: TableType, fields: String*): TableType = {
    val rowFields = ArraySeq.newBuilder[TStruct]
    val globalFields = ArraySeq.newBuilder[TStruct]
    var noKey = false
    fields.foreach { f =>
      val split = f.split("\\.")
      split(0) match {
        case "row" =>
          rowFields += PruneDeadFields.subsetType(tt.rowType, split, 1).asInstanceOf[TStruct]
        case "global" =>
          globalFields += PruneDeadFields.subsetType(tt.globalType, split, 1).asInstanceOf[TStruct]
        case "NO_KEY" =>
          noKey = true
      }
    }
    val k = if (noKey) FastSeq() else tt.key
    tt.copy(
      key = k,
      rowType = PruneDeadFields.unify(
        tt.rowType,
        ArraySeq(PruneDeadFields.selectKey(tt.rowType, k)) ++ rowFields.result(): _*
      ),
      globalType = PruneDeadFields.unify(tt.globalType, globalFields.result(): _*),
    )
  }

  def subsetMatrixTable(mt: MatrixType, fields: String*): MatrixType = {
    val rowFields = ArraySeq.newBuilder[TStruct]
    val colFields = ArraySeq.newBuilder[TStruct]
    val entryFields = ArraySeq.newBuilder[TStruct]
    val globalFields = ArraySeq.newBuilder[TStruct]
    var noRowKey = false
    var noColKey = false
    fields.foreach { f =>
      val split = f.split("\\.")
      split(0) match {
        case "va" =>
          rowFields += PruneDeadFields.subsetType(mt.rowType, split, 1).asInstanceOf[TStruct]
        case "sa" =>
          colFields += PruneDeadFields.subsetType(mt.colType, split, 1).asInstanceOf[TStruct]
        case "g" =>
          entryFields += PruneDeadFields.subsetType(mt.entryType, split, 1).asInstanceOf[TStruct]
        case "global" =>
          globalFields += PruneDeadFields.subsetType(mt.globalType, split, 1).asInstanceOf[TStruct]
        case "NO_ROW_KEY" =>
          noRowKey = true
        case "NO_COL_KEY" =>
          noColKey = true
      }
    }
    val ck = if (noColKey) FastSeq() else mt.colKey
    val rk = if (noRowKey) FastSeq() else mt.rowKey
    MatrixType(
      rowKey = rk,
      colKey = ck,
      globalType = PruneDeadFields.unify(mt.globalType, globalFields.result(): _*),
      colType = PruneDeadFields.unify(
        mt.colType,
        ArraySeq(PruneDeadFields.selectKey(mt.colType, ck)) ++ colFields.result(): _*
      ),
      rowType = PruneDeadFields.unify(
        mt.rowType,
        ArraySeq(PruneDeadFields.selectKey(mt.rowType, rk)) ++ rowFields.result(): _*
      ),
      entryType = PruneDeadFields.unify(mt.entryType, entryFields.result(): _*),
    )
  }

  def mangle(t: TableIR): TableIR =
    TableRename(
      t,
      t.typ.rowType.fieldNames.map(x => x -> (x + "_")).toMap,
      t.typ.globalType.fieldNames.map(x => x -> (x + "_")).toMap,
    )

  @Test def testTableJoinMemo(implicit ctx: ExecuteContext): Unit = {
    val tk1 = TableKeyBy(tab, ArraySeq("1"))
    val tk2 = mangle(TableKeyBy(tab, ArraySeq("3")))
    val tj = TableJoin(tk1, tk2, "inner", 1)
    checkMemo(
      tj,
      subsetTable(tj.typ, "row.1", "row.4", "row.1_"),
      ArraySeq(
        subsetTable(tk1.typ, "row.1", "row.4"),
        subsetTable(tk2.typ, "row.1_", "row.3_"),
      ),
    )

    val tk3 = TableKeyBy(tab, ArraySeq("1", "2"))
    val tk4 = mangle(TableKeyBy(tab, ArraySeq("1", "2")))

    val tj2 = TableJoin(tk3, tk4, "inner", 1)
    checkMemo(
      tj2,
      subsetTable(tj2.typ, "row.3_"),
      ArraySeq(
        subsetTable(tk3.typ, "row.1", "row.2"),
        subsetTable(tk4.typ, "row.1_", "row.2_", "row.3_"),
      ),
    )

    checkMemo(
      tj2,
      subsetTable(tj2.typ, "row.3_", "NO_KEY"),
      ArraySeq(
        TableType(
          globalType = TStruct.empty,
          key = ArraySeq("1"),
          rowType = TStruct("1" -> TString),
        ),
        TableType(
          globalType = TStruct.empty,
          key = ArraySeq("1_"),
          rowType = TStruct("1_" -> TString, "3_" -> TString),
        ),
      ),
    )
  }

  @Test def testTableLeftJoinRightDistinctMemo(implicit ctx: ExecuteContext): Unit = {
    val tk1 = TableKeyBy(tab, ArraySeq("1"))
    val tk2 = TableKeyBy(tab, ArraySeq("3"))
    val tj = TableLeftJoinRightDistinct(tk1, tk2, "foo")
    checkMemo(
      tj,
      subsetTable(tj.typ, "row.1", "row.4", "row.foo"),
      ArraySeq(
        subsetTable(tk1.typ, "row.1", "row.4"),
        subsetTable(tk2.typ),
      ),
    )
  }

  @Test def testTableIntervalJoinMemo(implicit ctx: ExecuteContext): Unit = {
    val tk1 = TableKeyBy(tab, ArraySeq("1"))
    val tk2 = TableKeyBy(tab, ArraySeq("3"))
    val tj = TableIntervalJoin(tk1, tk2, "foo", product = false)
    checkMemo(
      tj,
      subsetTable(tj.typ, "row.1", "row.4", "row.foo"),
      ArraySeq(
        subsetTable(tk1.typ, "row.1", "row.4"),
        subsetTable(tk2.typ),
      ),
    )
  }

  @Test def testTableMultiWayZipJoinMemo(implicit ctx: ExecuteContext): Unit = {
    val tk1 = TableKeyBy(tab, ArraySeq("1"))
    val ts = ArraySeq(tk1, tk1, tk1)
    val tmwzj = TableMultiWayZipJoin(ts, "data", "gbls")
    checkMemo(
      tmwzj,
      subsetTable(tmwzj.typ, "row.data.2", "global.gbls.g1"),
      ts.map(t => subsetTable(t.typ, "row.2", "global.g1")),
    )
  }

  @Test def testTableExplodeMemo(implicit ctx: ExecuteContext): Unit = {
    val te = TableExplode(tab, ArraySeq("2"))
    checkMemo(te, subsetTable(te.typ), ArraySeq(subsetTable(tab.typ, "row.2")))
  }

  @Test def testTableFilterMemo(implicit ctx: ExecuteContext): Unit = {
    checkMemo(
      TableFilter(tab, tableRefBoolean(tab.typ, "row.2")),
      subsetTable(tab.typ, "row.3"),
      ArraySeq(subsetTable(tab.typ, "row.2", "row.3"), null),
    )
    checkMemo(
      TableFilter(tab, False()),
      subsetTable(tab.typ, "row.1"),
      ArraySeq(subsetTable(tab.typ, "row.1"), TBoolean),
    )
  }

  @Test def testTableKeyByMemo(implicit ctx: ExecuteContext): Unit = {
    val tk = TableKeyBy(tab, ArraySeq("1"))
    checkMemo(
      tk,
      subsetTable(tk.typ, "row.2"),
      ArraySeq(subsetTable(tab.typ, "row.1", "row.2", "NO_KEY")),
    )

    val tk2 = TableKeyBy(tab, ArraySeq("3"), isSorted = true)
    checkMemo(tk2, subsetTable(tk2.typ, "row.2"), ArraySeq(subsetTable(tab.typ, "row.2")))

  }

  @Test def testTableMapRowsMemo(implicit ctx: ExecuteContext): Unit = {
    val tmr = TableMapRows(tab, tableRefStruct(tab.typ, "row.1", "row.2"))
    checkMemo(
      tmr,
      subsetTable(tmr.typ, "row.foo"),
      ArraySeq(subsetTable(tab.typ, "row.1", "row.2"), null),
    )

    val tmr2 = TableMapRows(tab, tableRefStruct(tab.typ, "row.1", "row.2"))
    checkMemo(
      tmr2,
      subsetTable(tmr2.typ, "row.foo", "NO_KEY"),
      ArraySeq(subsetTable(tab.typ, "row.1", "row.2", "NO_KEY"), null),
    )
  }

  @Test def testTableMapGlobalsMemo(implicit ctx: ExecuteContext): Unit = {
    val tmg = TableMapGlobals(tab, tableRefStruct(tab.typ.copy(key = FastSeq()), "global.g1"))
    checkMemo(
      tmg,
      subsetTable(tmg.typ, "global.foo"),
      ArraySeq(subsetTable(tab.typ, "global.g1"), null),
    )
  }

  def testTableMapGlobalsAggregationMemo() = FastSeq(false, true)

  // PrevNonnull depends on row order, so the child keeps its key even when the output drops it
  @ParameterizedTest
  def testTableMapGlobalsAggregationMemo(dropKey: Boolean)(implicit ctx: ExecuteContext): Unit = {
    val tmg = tab.mapGlobals((_, _) =>
      makestruct("foo" -> ApplyAggOp(PrevNonnull())(tableRefBoolean(tab.typ, "row.2")))
    )
    val requested =
      if (dropKey) subsetTable(tmg.typ, "global.foo", "NO_KEY")
      else subsetTable(tmg.typ, "global.foo")
    checkMemo(tmg, requested, ArraySeq(subsetTable(tab.typ, "row.2"), null))
  }

  @Test def testMatrixColsTableMemo(implicit ctx: ExecuteContext): Unit = {
    val mct = MatrixColsTable(mat)
    checkMemo(
      mct,
      subsetTable(mct.typ, "global.g1", "row.c2"),
      ArraySeq(subsetMatrixTable(mat.typ, "global.g1", "sa.c2", "NO_ROW_KEY")),
    )
  }

  @Test def testMatrixRowsTableMemo(implicit ctx: ExecuteContext): Unit = {
    val mrt = MatrixRowsTable(mat)
    checkMemo(
      mrt,
      subsetTable(mrt.typ, "global.g1", "row.r2"),
      ArraySeq(subsetMatrixTable(mat.typ, "global.g1", "va.r2", "NO_COL_KEY")),
    )
  }

  @Test def testMatrixEntriesTableMemo(implicit ctx: ExecuteContext): Unit = {
    val met = MatrixEntriesTable(mat)
    checkMemo(
      met,
      subsetTable(met.typ, "global.g1", "row.r2", "row.c2", "row.e2"),
      ArraySeq(subsetMatrixTable(mat.typ, "global.g1", "va.r2", "sa.c2", "g.e2")),
    )
  }

  @Test def testTableKeyByAndAggregateMemo(implicit ctx: ExecuteContext): Unit = {
    val tka = TableKeyByAndAggregate(
      tab,
      ApplyAggOp(PrevNonnull())(tableRefStruct(tab.typ, "row.2")),
      MakeStruct(FastSeq("bar" -> tableRefBoolean(tab.typ, "row.3"))),
      None,
      1,
    )

    checkMemo(
      tka,
      subsetTable(tka.typ, "row.foo"),
      ArraySeq(subsetTable(tab.typ, "row.2", "row.3", "NO_KEY"), null, null),
    )
    checkMemo(
      tka,
      subsetTable(tka.typ),
      ArraySeq(subsetTable(tab.typ, "row.3", "NO_KEY"), null, null),
    )
  }

  @Test def testTableAggregateByKeyMemo(implicit ctx: ExecuteContext): Unit = {
    val tabk = TableAggregateByKey(
      tab,
      ApplyAggOp(PrevNonnull())(SelectFields(
        Ref(TableIR.rowName, tab.typ.rowType),
        IndexedSeq("5"),
      )),
    )
    checkMemo(
      tabk,
      requestedType = subsetTable(tabk.typ, "row.3", "row.5"),
      ArraySeq(subsetTable(tabk.typ, "row.3", "row.5"), TStruct(("5", TString))),
    )
  }

  @Test def testTableUnionMemo(implicit ctx: ExecuteContext): Unit =
    checkMemo(
      TableUnion(FastSeq(tab, tab)),
      subsetTable(tab.typ, "row.1", "global.g1"),
      ArraySeq(subsetTable(tab.typ, "row.1", "global.g1"), subsetTable(tab.typ, "row.1")),
    )

  @Test def testTableOrderByMemo(implicit ctx: ExecuteContext): Unit = {
    val tob = TableOrderBy(tab, ArraySeq(SortField("2", Ascending)))
    checkMemo(
      tob,
      subsetTable(tob.typ),
      ArraySeq(subsetTable(tab.typ, "row.2", "row.2.2A", "NO_KEY")),
    )

    val tob2 = TableOrderBy(tab, ArraySeq(SortField("3", Ascending)))
    checkMemo(tob2, subsetTable(tob2.typ), ArraySeq(subsetTable(tab.typ)))
  }

  @Test def testCastMatrixToTableMemo(implicit ctx: ExecuteContext): Unit = {
    val m2t = CastMatrixToTable(mat, "__entries", "__cols")
    checkMemo(
      m2t,
      subsetTable(m2t.typ, "row.r2", "global.__cols.c2", "global.g2", "row.__entries.e2"),
      ArraySeq(subsetMatrixTable(mat.typ, "va.r2", "global.g2", "sa.c2", "g.e2", "NO_COL_KEY")),
    )
  }

  @Test def testMatrixFilterColsMemo(implicit ctx: ExecuteContext): Unit = {
    val mfc = MatrixFilterCols(mat, matrixRefBoolean(mat.typ, "global.g1", "sa.c2"))
    checkMemo(
      mfc,
      subsetMatrixTable(mfc.typ, "sa.c3"),
      ArraySeq(subsetMatrixTable(mat.typ, "global.g1", "sa.c2", "sa.c3"), null),
    )
  }

  @Test def testMatrixFilterRowsMemo(implicit ctx: ExecuteContext): Unit = {
    val mfr = MatrixFilterRows(mat, matrixRefBoolean(mat.typ, "global.g1", "va.r2"))
    checkMemo(
      mfr,
      subsetMatrixTable(mfr.typ, "sa.c3", "va.r3"),
      ArraySeq(subsetMatrixTable(mat.typ, "global.g1", "va.r2", "sa.c3", "va.r3"), null),
    )
  }

  @Test def testMatrixFilterEntriesMemo(implicit ctx: ExecuteContext): Unit = {
    val mfe =
      MatrixFilterEntries(mat, matrixRefBoolean(mat.typ, "global.g1", "va.r2", "sa.c2", "g.e2"))
    checkMemo(
      mfe,
      subsetMatrixTable(mfe.typ, "sa.c3", "va.r3"),
      ArraySeq(
        subsetMatrixTable(mat.typ, "global.g1", "va.r2", "sa.c3", "sa.c2", "va.r3", "g.e2"),
        null,
      ),
    )
  }

  @Test def testMatrixMapColsMemo(implicit ctx: ExecuteContext): Unit = {
    val mmc = MatrixMapCols(
      mat,
      ApplyAggOp(PrevNonnull())(matrixRefStruct(mat.typ, "global.g1", "sa.c2", "va.r2", "g.e2")),
      Some(FastSeq()),
    )
    checkMemo(
      mmc,
      subsetMatrixTable(mmc.typ, "va.r3", "sa.foo"),
      ArraySeq(
        subsetMatrixTable(mat.typ, "global.g1", "sa.c2", "va.r2", "g.e2", "va.r3", "NO_COL_KEY"),
        null,
      ),
    )
    val mmc2 = MatrixMapCols(
      mat,
      ApplyAggOp(PrevNonnull())(MakeStruct(FastSeq(
        "ck" -> GetField(Ref(MatrixIR.colName, mat.typ.colType), "ck"),
        "foo" -> matrixRefStruct(mat.typ, "global.g1", "sa.c2", "va.r2", "g.e2"),
      ))),
      None,
    )
    checkMemo(
      mmc2,
      subsetMatrixTable(mmc2.typ, "va.r3", "sa.foo.foo"),
      ArraySeq(subsetMatrixTable(mat.typ, "global.g1", "sa.c2", "va.r2", "g.e2", "va.r3"), null),
    )
  }

  @Test def testMatrixKeyRowsByMemo(implicit ctx: ExecuteContext): Unit = {
    val mkr = MatrixKeyRowsBy(mat, FastSeq("rk"))
    checkMemo(
      mkr,
      subsetMatrixTable(mkr.typ, "va.rk"),
      ArraySeq(subsetMatrixTable(mat.typ, "va.rk")),
    )
  }

  @Test def testMatrixMapRowsMemo(implicit ctx: ExecuteContext): Unit = {
    val mmr = MatrixMapRows(
      MatrixKeyRowsBy(mat, IndexedSeq.empty),
      ApplyAggOp(PrevNonnull())(matrixRefStruct(mat.typ, "global.g1", "sa.c2", "va.r2", "g.e2")),
    )
    checkMemo(
      mmr,
      subsetMatrixTable(mmr.typ, "sa.c3", "va.foo"),
      ArraySeq(
        subsetMatrixTable(
          mat.typ.copy(rowKey = IndexedSeq.empty),
          "global.g1",
          "sa.c2",
          "va.r2",
          "g.e2",
          "sa.c3",
        ),
        null,
      ),
    )
  }

  @Test def testMatrixMapGlobalsMemo(implicit ctx: ExecuteContext): Unit = {
    val mmg = MatrixMapGlobals(mat, matrixRefStruct(mat.typ, "global.g1"))
    checkMemo(
      mmg,
      subsetMatrixTable(mmg.typ, "global.foo", "va.r3", "sa.c3"),
      ArraySeq(subsetMatrixTable(mat.typ, "global.g1", "va.r3", "sa.c3"), null),
    )
  }

  @Test def testMatrixAnnotateRowsTableMemo(implicit ctx: ExecuteContext): Unit = {
    val tl = TableLiteral(Interpret(MatrixRowsTable(mat), ctx), ctx.theHailClassLoader)
    val mart = MatrixAnnotateRowsTable(mat, tl, "foo", product = false)
    checkMemo(
      mart,
      subsetMatrixTable(mart.typ, "va.foo.r3", "va.r3"),
      ArraySeq(subsetMatrixTable(mat.typ, "va.r3"), subsetTable(tl.typ, "row.r3")),
    )
  }

  @Test def testCollectColsByKeyMemo(implicit ctx: ExecuteContext): Unit = {
    val ccbk = MatrixCollectColsByKey(mat)
    checkMemo(
      ccbk,
      subsetMatrixTable(ccbk.typ, "g.e2", "sa.c2", "NO_COL_KEY"),
      ArraySeq(subsetMatrixTable(mat.typ, "g.e2", "sa.c2")),
    )
  }

  @Test def testMatrixExplodeRowsMemo(implicit ctx: ExecuteContext): Unit = {
    val mer = MatrixExplodeRows(mat, FastSeq("r3"))
    checkMemo(
      mer,
      subsetMatrixTable(mer.typ, "va.r2"),
      ArraySeq(subsetMatrixTable(mat.typ, "va.r2", "va.r3")),
    )
  }

  @Test def testMatrixRepartitionMemo(implicit ctx: ExecuteContext): Unit = {
    checkMemo(
      MatrixRepartition(mat, 10, RepartitionStrategy.SHUFFLE),
      subsetMatrixTable(mat.typ, "va.r2", "global.g1"),
      ArraySeq(
        subsetMatrixTable(mat.typ, "va.r2", "global.g1"),
        subsetMatrixTable(mat.typ, "va.r2", "global.g1"),
      ),
    )
  }

  @Test def testMatrixUnionRowsMemo(implicit ctx: ExecuteContext): Unit = {
    checkMemo(
      MatrixUnionRows(FastSeq(mat, mat)),
      subsetMatrixTable(mat.typ, "va.r2", "global.g1"),
      ArraySeq(
        subsetMatrixTable(mat.typ, "va.r2", "global.g1"),
        subsetMatrixTable(mat.typ, "va.r2", "global.g1"),
      ),
    )
  }

  @Test def testMatrixDistinctByRowMemo(implicit ctx: ExecuteContext): Unit = {
    checkMemo(
      MatrixDistinctByRow(mat),
      subsetMatrixTable(mat.typ, "va.r2", "global.g1"),
      ArraySeq(
        subsetMatrixTable(mat.typ, "va.r2", "global.g1"),
        subsetMatrixTable(mat.typ, "va.r2", "global.g1"),
      ),
    )
  }

  @Test def testMatrixExplodeColsMemo(implicit ctx: ExecuteContext): Unit = {
    val mer = MatrixExplodeCols(mat, FastSeq("c3"))
    checkMemo(
      mer,
      subsetMatrixTable(mer.typ, "va.r2"),
      ArraySeq(subsetMatrixTable(mat.typ, "va.r2", "sa.c3")),
    )
  }

  @Test def testCastTableToMatrixMemo(implicit ctx: ExecuteContext): Unit = {
    val m2t = CastMatrixToTable(mat, "__entries", "__cols")
    val t2m = CastTableToMatrix(m2t, "__entries", "__cols", FastSeq("ck"))
    checkMemo(
      t2m,
      subsetMatrixTable(mat.typ, "va.r2", "sa.c2", "global.g2", "g.e2"),
      ArraySeq(subsetTable(
        m2t.typ,
        "row.r2",
        "global.g2",
        "global.__cols.ck",
        "global.__cols.c2",
        "row.__entries.e2",
      )),
    )
  }

  @Test def testMatrixAggregateRowsByKeyMemo(implicit ctx: ExecuteContext): Unit = {
    val magg = MatrixAggregateRowsByKey(
      mat,
      ApplyAggOp(PrevNonnull())(matrixRefStruct(mat.typ, "g.e2", "va.r2", "sa.c2")),
      ApplyAggOp(PrevNonnull())(matrixRefStruct(mat.typ, "va.r3", "global.g1")),
    )
    checkMemo(
      magg,
      subsetMatrixTable(magg.typ, "sa.c3", "g.foo", "va.foo"),
      ArraySeq(
        subsetMatrixTable(mat.typ, "sa.c3", "g.e2", "va.r2", "sa.c2", "global.g1", "va.r3"),
        null,
        null,
      ),
    )
  }

  @Test def testMatrixAggregateColsByKeyMemo(implicit ctx: ExecuteContext): Unit = {
    val magg = MatrixAggregateColsByKey(
      mat,
      ApplyAggOp(PrevNonnull())(matrixRefStruct(mat.typ, "g.e2", "va.r2", "sa.c2")),
      ApplyAggOp(PrevNonnull())(matrixRefStruct(mat.typ, "sa.c3", "global.g1")),
    )
    checkMemo(
      magg,
      subsetMatrixTable(magg.typ, "va.r3", "g.foo", "sa.foo"),
      ArraySeq(
        subsetMatrixTable(mat.typ, "sa.c2", "va.r2", "va.r3", "g.e2", "global.g1", "sa.c3"),
        null,
        null,
      ),
    )
  }

  val ref = Ref(freshName(), TStruct("a" -> TInt32, "b" -> TInt32, "c" -> TInt32))
  val refEnv = BindingEnv(Env(ref.name -> ref.typ))
  val arr = MakeArray(FastSeq(ref, ref), TArray(ref.typ))
  val st = MakeStream(FastSeq(ref, ref), TStream(ref.typ))
  val ndArr = MakeNDArray(arr, MakeTuple(IndexedSeq((0, I64(2L)))), True(), ErrorIDs.NO_ERROR)
  val empty = TStruct.empty
  val justA = TStruct("a" -> TInt32)
  val justB = TStruct("b" -> TInt32)
  val aAndB = TStruct("a" -> TInt32, "b" -> TInt32)
  val bAndA = TStruct("b" -> TInt32, "a" -> TInt32)
  val justARequired = TStruct("a" -> TInt32)
  val justBRequired = TStruct("b" -> TInt32)

  @Test def testIfMemo(implicit ctx: ExecuteContext): Unit =
    checkMemo(If(True(), ref, ref), justA, ArraySeq(TBoolean, justA, justA), refEnv)

  @Test def testSwitchMemo(implicit ctx: ExecuteContext): Unit =
    checkMemo(
      Switch(I32(0), ref, FastSeq(ref)),
      justA,
      ArraySeq(TInt32, justA, justA),
      refEnv,
    )

  @Test def testCoalesceMemo(implicit ctx: ExecuteContext): Unit =
    checkMemo(Coalesce(FastSeq(ref, ref)), justA, ArraySeq(justA, justA), refEnv)

  @Test def testLetMemo(implicit ctx: ExecuteContext): Unit = {
    checkMemo(bindIR(ref)(x => x), justA, ArraySeq(justA, null), refEnv)
    checkMemo(bindIR(ref)(_ => True()), TBoolean, ArraySeq(empty, null), refEnv)
  }

  @Test def testAggLetMemo(implicit ctx: ExecuteContext): Unit = {
    val env = BindingEnv.empty.createAgg.bindAgg(ref.name -> ref.typ)
    checkMemo(
      aggBindIR(ref)(foo => ApplyAggOp(Collect())(SelectFields(foo, IndexedSeq("a")))),
      TArray(justA),
      ArraySeq(justA, null),
      env,
    )
    checkMemo(aggBindIR(ref)(_ => True()), TBoolean, ArraySeq(empty, null), env)
  }

  @Test def testMakeArrayMemo(implicit ctx: ExecuteContext): Unit =
    checkMemo(arr, TArray(justB), ArraySeq(justB, justB), refEnv)

  @Test def testArrayRefMemo(implicit ctx: ExecuteContext): Unit =
    checkMemo(ArrayRef(arr, I32(0)), justB, ArraySeq(TArray(justB), null, null), refEnv)

  @Test def testArrayLenMemo(implicit ctx: ExecuteContext): Unit =
    checkMemo(ArrayLen(arr), TInt32, ArraySeq(TArray(empty)), refEnv)

  @Test def testStreamTakeMemo(implicit ctx: ExecuteContext): Unit =
    checkMemo(StreamTake(st, I32(2)), TStream(justA), ArraySeq(TStream(justA), null), refEnv)

  @Test def testStreamDropMemo(implicit ctx: ExecuteContext): Unit =
    checkMemo(StreamDrop(st, I32(2)), TStream(justA), ArraySeq(TStream(justA), null), refEnv)

  def testPassThroughMemo(): IndexedSeq[(IR, Type, IndexedSeq[Type])] = {
    val kvType = TStruct("k" -> ref.typ, "v" -> ref.typ)
    def kvStream: IR =
      MakeStream(FastSeq(MakeStruct(FastSeq("k" -> ref, "v" -> ref))), TStream(kvType))
    def set: IR = ToSet(st)
    def dict: IR = ToDict(kvStream)
    val kvJustB = TStruct("k" -> ref.typ, "v" -> justB)
    FastSeq(
      (ToArray(st), TArray(justA), FastSeq(TStream(justA))),
      (ToStream(arr), TStream(justA), FastSeq(TArray(justA))),
      (ToStream(set), TStream(justA), FastSeq(TSet(ref.typ))),
      (ToStream(dict), TStream(TStruct("value" -> justA)), FastSeq(TDict(ref.typ, justA))),
      (CastToArray(arr), TArray(justA), FastSeq(TArray(justA))),
      (CastToArray(set), TArray(justA), FastSeq(TSet(ref.typ))),
      (CastToArray(dict), TArray(TStruct("key" -> justA)), FastSeq(TDict(ref.typ, empty))),
      (
        ArraySlice(arr, I32(0), Some(I32(1)), I32(1), ErrorIDs.NO_ERROR),
        TArray(justA),
        FastSeq(TArray(justA), null, null, null),
      ),
      (ToDict(kvStream), TDict(justA, justB), FastSeq(TStream(kvJustB))),
      (GroupByKey(kvStream), TDict(justA, TArray(justB)), FastSeq(TStream(kvJustB))),
      (ConsoleLog(Str("m"), ref), justA, FastSeq(null, justA)),
      (StreamLen(st), TInt32, FastSeq(TStream(empty))),
    )
  }

  @ParameterizedTest
  def testPassThroughMemo(
    ir: IR,
    requestedType: Type,
    expected: IndexedSeq[Type],
  )(implicit ctx: ExecuteContext
  ): Unit =
    checkMemo(ir, requestedType, expected, refEnv)

  @Test def testStreamMapMemo(implicit ctx: ExecuteContext): Unit =
    checkMemo(
      mapIR(st)(x => x),
      TStream(justB),
      ArraySeq(TStream(justB), null),
      refEnv,
    )

  @Test def testStreamGroupedMemo(implicit ctx: ExecuteContext): Unit =
    checkMemo(
      StreamGrouped(st, I32(2)),
      TStream(TStream(justB)),
      ArraySeq(TStream(justB), null),
      refEnv,
    )

  @Test def testStreamGroupByKeyMemo(implicit ctx: ExecuteContext): Unit =
    checkMemo(
      StreamGroupByKey(st, FastSeq("a"), false),
      TStream(TStream(justB)),
      ArraySeq(TStream(TStruct("a" -> TInt32, "b" -> TInt32)), null),
      refEnv,
    )

  @Test def testStreamMergeMemo(implicit ctx: ExecuteContext): Unit = {
    val st2 = st.deepCopy
    checkMemo(
      StreamMultiMerge(
        IndexedSeq(st, st2),
        FastSeq("a"),
      ),
      TStream(justB),
      ArraySeq(TStream(aAndB), TStream(aAndB)),
      refEnv,
    )
  }

  @Test def testStreamZipMemo(implicit ctx: ExecuteContext): Unit = {
    val a2 = st.deepCopy
    val a3 = st.deepCopy
    for (
      b <- Array(
        ArrayZipBehavior.ExtendNA,
        ArrayZipBehavior.TakeMinLength,
        ArrayZipBehavior.AssertSameLength,
      )
    ) {
      checkMemo(
        zipIR(FastSeq(st, a2, a3), b) { case Seq(foo, bar, _) =>
          bindIRs(GetField(foo, "b"), GetField(bar, "a"))(_ => False())
        },
        TStream(TBoolean),
        ArraySeq(TStream(justB), TStream(justA), TStream(empty), null),
        refEnv,
      )
    }

    checkMemo(
      zipIR(
        FastSeq(st, a2, a3),
        ArrayZipBehavior.AssumeSameLength,
      ) { case Seq(foo, bar, _) =>
        bindIRs(GetField(foo, "b"), GetField(bar, "a"))(_ => False())
      },
      TStream(TBoolean),
      ArraySeq(TStream(justB), TStream(justA), null, null),
      refEnv,
    )
  }

  @Test def testStreamFilterMemo(implicit ctx: ExecuteContext): Unit = {
    checkMemo(
      filterIR(st)(foo => bindIR(GetField(foo, "b"))(_ => False())),
      TStream(empty),
      ArraySeq(TStream(justB), null),
      refEnv,
    )
    checkMemo(filterIR(st)(_ => False()), TStream(empty), ArraySeq(TStream(empty), null), refEnv)
    checkMemo(filterIR(st)(_ => False()), TStream(justB), ArraySeq(TStream(justB), null), refEnv)
  }

  @Test def testStreamFlatMapMemo(implicit ctx: ExecuteContext): Unit =
    checkMemo(
      flatMapIR(st)(MakeStream(_)),
      TStream(justA),
      ArraySeq(TStream(justA), null),
      refEnv,
    )

  @Test def testStreamFoldMemo(implicit ctx: ExecuteContext): Unit =
    checkMemo(
      foldIR(st, I32(0))((_, foo) => GetField(foo, "a")),
      TInt32,
      ArraySeq(TStream(justA), null, null),
      refEnv,
    )

  @Test def testStreamScanMemo(implicit ctx: ExecuteContext): Unit =
    checkMemo(
      streamScanIR(st, I32(0))((_, foo) => GetField(foo, "a")),
      TStream(TInt32),
      ArraySeq(TStream(justA), null, null),
      refEnv,
    )

  @Test def testStreamFold2Memo(implicit ctx: ExecuteContext): Unit =
    checkMemo(
      fold2IR(st, ref) { case (elt, Seq(acc)) =>
        makestruct("a" -> elt.get("a"), "b" -> acc.get("b"), "c" -> acc.get("c"))
      } { case Seq(acc) => acc.get("c") },
      TInt32,
      ArraySeq(TStream(empty), TStruct("c" -> TInt32), null, null),
      refEnv,
    )

  @Test def testRunAggScanMemo(implicit ctx: ExecuteContext): Unit = {
    val sig = PhysicalAggSig(
      Sum(),
      TypedStateSig(VirtualTypeWithReq.fullyOptional(TFloat64).setRequired(true)),
    )
    val elt = Ref(freshName(), ref.typ)
    checkMemo(
      RunAggScan(
        st,
        elt.name,
        InitOp(0, FastSeq(), sig),
        SeqOp(0, FastSeq(elt.get("a").toD), sig),
        makestruct("b" -> elt.get("b"), "s" -> ResultOp(0, sig)),
        ArraySeq(sig.state),
      ),
      TStream(TStruct("b" -> TInt32, "s" -> TFloat64)),
      ArraySeq(TStream(aAndB), null, null, null),
      refEnv,
    )
  }

  @Test def testStreamJoinRightDistinct(implicit ctx: ExecuteContext): Unit = {
    checkMemo(
      joinRightDistinctIR(
        st,
        st,
        FastSeq("a"),
        FastSeq("a"),
        "left",
      ) { (l, r) =>
        MakeStruct(FastSeq(
          "a" -> GetField(l, "a"),
          "b" -> GetField(l, "b"),
          "c" -> GetField(l, "c"),
          "d" -> GetField(r, "b"),
          "e" -> GetField(r, "c"),
        ))
      },
      TStream(TStruct("b" -> TInt32, "d" -> TInt32)),
      ArraySeq(
        TStream(TStruct("a" -> TInt32, "b" -> TInt32)),
        TStream(TStruct("a" -> TInt32, "b" -> TInt32)),
        TStruct("b" -> TInt32, "d" -> TInt32),
      ),
      refEnv,
    )
  }

  @Test def testStreamLeftIntervalJoin(implicit ctx: ExecuteContext): Unit = {
    val leftElemType = TStruct("a" -> TInt32, "b" -> TInt32, "c" -> TInt32)
    val rightElemType = TStruct("interval" -> TInterval(TInt32), "ignored" -> TInt32)

    val lname = Ref(freshName(), leftElemType)
    val rname = Ref(freshName(), TArray(rightElemType))
    val join =
      StreamLeftIntervalJoin(
        MakeStream(FastSeq(), TStream(leftElemType)),
        MakeStream(FastSeq(), TStream(rightElemType)),
        leftElemType.fieldNames.head,
        "interval",
        lname.name,
        rname.name,
        InsertFields(lname, FastSeq("intervals" -> rname)),
      )

    val prunedLElemType = leftElemType.deleteKey("b")
    val prunedRElemType = rightElemType.deleteKey("ignored")
    val requestedElemType = prunedLElemType.insertFields(
      FastSeq("intervals" -> TArray(prunedRElemType))
    )

    checkMemo(
      join,
      TStream(requestedElemType),
      ArraySeq(
        TStream(prunedLElemType),
        TStream(prunedRElemType),
        requestedElemType,
      ),
    )

    checkRebuild(join, TStream(requestedElemType)) { pruned =>
      pruned.left.typ == TStream(prunedLElemType) &&
      pruned.right.typ == TStream(prunedRElemType) &&
      pruned.body.typ == requestedElemType
    }
  }

  @Test def testStreamForMemo(implicit ctx: ExecuteContext): Unit = {
    checkMemo(
      forIR(st)(foo => Die(invoke("str", TString, GetField(foo, "a")), TVoid, ErrorIDs.NO_ERROR)),
      TVoid,
      ArraySeq(TStream(justA), null),
      refEnv,
    )
  }

  @Test def testMakeNDArrayMemo(implicit ctx: ExecuteContext): Unit = {
    val x = Ref(freshName(), TArray(TStruct("a" -> TInt32, "b" -> TInt64)))
    val y = Ref(freshName(), TTuple(TInt64, TInt64))
    checkMemo(
      MakeNDArray(x, y, True(), ErrorIDs.NO_ERROR),
      TNDArray(TStruct("a" -> TInt32), Nat(2)),
      ArraySeq(
        TArray(TStruct("a" -> TInt32)),
        TTuple(TInt64, TInt64),
        TBoolean,
      ),
      BindingEnv.empty.bindEval(x.name -> x.typ, y.name -> y.typ),
    )
  }

  @Test def testNDArrayMapMemo(implicit ctx: ExecuteContext): Unit =
    checkMemo(
      ndMap(ndArr)(x => x),
      TNDArray(justBRequired, Nat(1)),
      ArraySeq(TNDArray(justBRequired, Nat(1)), null),
      refEnv,
    )

  @Test def testNDArrayMap2Memo(implicit ctx: ExecuteContext): Unit = {
    checkMemo(
      ndMap2(ndArr, ndArr)((l, _) => l),
      TNDArray(justBRequired, Nat(1)),
      ArraySeq(TNDArray(justBRequired, Nat(1)), TNDArray(TStruct.empty, Nat(1)), null),
      refEnv,
    )
    checkMemo(
      ndMap2(ndArr, ndArr)((_, r) => r),
      TNDArray(justBRequired, Nat(1)),
      ArraySeq(TNDArray(TStruct.empty, Nat(1)), TNDArray(justBRequired, Nat(1)), null),
      refEnv,
    )
    checkMemo(
      ndMap2(ndArr, ndArr) { (l, r) =>
        ApplyBinaryPrimOp(Add(), GetField(l, "a"), GetField(r, "b"))
      },
      TNDArray(TInt32, Nat(1)),
      ArraySeq(TNDArray(justARequired, Nat(1)), TNDArray(justBRequired, Nat(1)), null),
      refEnv,
    )
  }

  @Test def testMakeStructMemo(implicit ctx: ExecuteContext): Unit = {
    checkMemo(
      MakeStruct(IndexedSeq("a" -> ref, "b" -> I32(10))),
      TStruct("a" -> justA),
      ArraySeq(justA, null),
      refEnv,
    )
    checkMemo(
      MakeStruct(IndexedSeq("a" -> ref, "b" -> I32(10))),
      TStruct.empty,
      ArraySeq(null, null),
      refEnv,
    )
  }

  @Test def testInsertFieldsMemo(implicit ctx: ExecuteContext): Unit =
    checkMemo(
      InsertFields(ref, IndexedSeq("d" -> ref)),
      justA ++ TStruct("d" -> justB),
      ArraySeq(justA, justB),
      refEnv,
    )

  @Test def testSelectFieldsMemo(implicit ctx: ExecuteContext): Unit = {
    checkMemo(SelectFields(ref, IndexedSeq("a", "b")), justA, ArraySeq(justA), refEnv)
    checkMemo(SelectFields(ref, IndexedSeq("b", "a")), bAndA, ArraySeq(aAndB), refEnv)
  }

  @Test def testGetFieldMemo(implicit ctx: ExecuteContext): Unit =
    checkMemo(GetField(ref, "a"), TInt32, ArraySeq(justA), refEnv)

  @Test def testMakeTupleMemo(implicit ctx: ExecuteContext): Unit =
    checkMemo(MakeTuple(IndexedSeq(0 -> ref)), TTuple(justA), ArraySeq(justA), refEnv)

  @Test def testGetTupleElementMemo(implicit ctx: ExecuteContext): Unit =
    checkMemo(
      GetTupleElement(MakeTuple.ordered(IndexedSeq(ref, ref)), 1),
      justB,
      ArraySeq(TTuple(FastSeq(TupleField(1, justB)))),
      refEnv,
    )

  @Test def testCastRenameMemo(implicit ctx: ExecuteContext): Unit = {
    val x = Ref(freshName(), TArray(TStruct("x" -> TInt32, "y" -> TString)))
    checkMemo(
      CastRename(x, TArray(TStruct("y" -> TInt32, "z" -> TString))),
      TArray(TStruct("z" -> TString)),
      ArraySeq(TArray(TStruct("y" -> TString))),
      BindingEnv.empty.bindEval(x.name -> x.typ),
    )
  }

  @Test def testAggFilterMemo(implicit ctx: ExecuteContext): Unit = {
    val t = TStruct("a" -> TInt32, "b" -> TInt64, "c" -> TString)
    val x = Ref(freshName(), t)
    checkMemo(
      AggFilter(
        ApplyComparisonOp(LT, GetField(x, "a"), I32(0)),
        ApplyAggOp(Collect())(SelectFields(x, IndexedSeq("c"))),
        false,
      ),
      TArray(TStruct("c" -> TString)),
      ArraySeq(null, TArray(TStruct("c" -> TString))),
      BindingEnv.empty.createAgg.bindAgg(x.name -> t),
    )
  }

  @Test def testAggExplodeMemo(implicit ctx: ExecuteContext): Unit = {
    val t = TStream(TStruct("a" -> TInt32, "b" -> TInt64))
    val x = Ref(freshName(), t)
    checkMemo(
      aggExplodeIR(x)(foo => ApplyAggOp(Collect())(SelectFields(foo, IndexedSeq("a")))),
      TArray(TStruct("a" -> TInt32)),
      ArraySeq(TStream(TStruct("a" -> TInt32)), TArray(TStruct("a" -> TInt32))),
      BindingEnv.empty.createAgg.bindAgg(x.name -> t),
    )
  }

  @Test def testAggArrayPerElementMemo(implicit ctx: ExecuteContext): Unit = {
    val t = TArray(TStruct("a" -> TInt32, "b" -> TInt64))
    val x = Ref(freshName(), t)
    checkMemo(
      aggArrayPerElement(x) { (foo, _) =>
        ApplyAggOp(Collect())(SelectFields(foo, IndexedSeq("a")))
      },
      TArray(TArray(TStruct("a" -> TInt32))),
      ArraySeq(TArray(TStruct("a" -> TInt32)), TArray(TStruct("a" -> TInt32))),
      BindingEnv.empty.createAgg.bindAgg(x.name -> t),
    )
  }

  @Test def testCDAMemo(implicit ctx: ExecuteContext): Unit = {
    val ctxT = TStruct("a" -> TInt32, "b" -> TString)
    val globT = TStruct("c" -> TInt64, "d" -> TFloat64)
    val x = cdaIR(NA(TStream(ctxT)), NA(globT), "test", NA(TString)) { (ctx, glob) =>
      MakeTuple.ordered(FastSeq(ctx, glob))
    }

    checkMemo(
      x,
      TArray(TTuple(
        ctxT.typeAfterSelectNames(ArraySeq("a")),
        globT.typeAfterSelectNames(ArraySeq("c")),
      )),
      ArraySeq(
        TStream(ctxT.typeAfterSelectNames(ArraySeq("a"))),
        globT.typeAfterSelectNames(ArraySeq("c")),
        null,
        TString,
      ),
    )
  }

  @Test def testTableCountMemo(implicit ctx: ExecuteContext): Unit =
    checkMemo(TableCount(tab), TInt64, ArraySeq(subsetTable(tab.typ, "NO_KEY")))

  @Test def testTableGetGlobalsMemo(implicit ctx: ExecuteContext): Unit =
    checkMemo(
      TableGetGlobals(tab),
      TStruct("g1" -> TInt32),
      ArraySeq(subsetTable(tab.typ, "global.g1", "NO_KEY")),
    )

  @Test def testTableCollectMemo(implicit ctx: ExecuteContext): Unit =
    checkMemo(
      TableCollect(TableKeyBy(tab, FastSeq())),
      TStruct("rows" -> TArray(TStruct("3" -> TString)), "global" -> TStruct("g2" -> TInt32)),
      ArraySeq(subsetTable(tab.typ.copy(key = FastSeq()), "row.3", "global.g2")),
    )

  @Test def testTableHeadMemo(implicit ctx: ExecuteContext): Unit =
    checkMemo(
      TableHead(tab, 10L),
      subsetTable(tab.typ.copy(key = FastSeq()), "global.g1"),
      ArraySeq(subsetTable(tab.typ, "row.3", "global.g1")),
    )

  @Test def testTableTailMemo(implicit ctx: ExecuteContext): Unit =
    checkMemo(
      TableTail(tab, 10L),
      subsetTable(tab.typ.copy(key = FastSeq()), "global.g1"),
      ArraySeq(subsetTable(tab.typ, "row.3", "global.g1")),
    )

  @Test def testTableToValueApplyMemo(implicit ctx: ExecuteContext): Unit =
    checkMemo(
      TableToValueApply(tab, ForceCountTable()),
      TInt64,
      ArraySeq(tab.typ),
    )

  @Test def testMatrixToValueApplyMemo(implicit ctx: ExecuteContext): Unit =
    checkMemo(
      MatrixToValueApply(mat, ForceCountMatrixTable()),
      TInt64,
      ArraySeq(mat.typ),
    )

  def testAggregateMemo()(implicit ctx: ExecuteContext)
    : IndexedSeq[(BaseIR, BaseType, IndexedSeq[BaseType])] = {
    val tq = MakeStruct(FastSeq(
      "a" -> tableRefBoolean(tab.typ, "global.g1"),
      "b" -> tableRefBoolean(tab.typ, "global.g2"),
    ))
    val mq = MakeStruct(FastSeq(
      "a" -> matrixRefBoolean(mat.typ, "global.g1"),
      "b" -> matrixRefBoolean(mat.typ, "global.g2"),
    ))
    val justA = TStruct("a" -> TBoolean)
    FastSeq(
      (
        TableAggregate(tab, tq),
        tq.typ,
        FastSeq(subsetTable(tab.typ, "global.g1", "global.g2"), tq.typ),
      ),
      (
        TableAggregate(tab, tq),
        justA,
        FastSeq(subsetTable(tab.typ, "global.g1"), justA),
      ),
      (
        MatrixAggregate(mat, mq),
        mq.typ,
        FastSeq(subsetMatrixTable(mat.typ, "global.g1", "global.g2", "NO_COL_KEY"), mq.typ),
      ),
      (
        MatrixAggregate(mat, mq),
        justA,
        FastSeq(subsetMatrixTable(mat.typ, "global.g1", "NO_COL_KEY"), justA),
      ),
    )
  }

  @ParameterizedTest
  def testAggregateMemo(
    ir: BaseIR,
    requestedType: BaseType,
    expected: IndexedSeq[BaseType],
  )(implicit ctx: ExecuteContext
  ): Unit =
    checkMemo(ir, requestedType, expected)

  def testRebuildFirstChildType()(implicit ctx: ExecuteContext)
    : IndexedSeq[(BaseIR, BaseType, BaseType)] =
    FastSeq(
      (
        TableFilter(tr, tableRefBoolean(tr.typ, "row.2")),
        subsetTable(tr.typ, "row.3"),
        subsetTable(tr.typ, "row.3", "row.2"),
      ), {
        val tmr = TableMapRows(tr, tableRefStruct(tr.typ, "row.2", "global.g1"))
        (
          tmr,
          subsetTable(tmr.typ, "row.foo"),
          subsetTable(tr.typ, "row.2", "global.g1", "row.3"),
        )
      }, {
        val tmr = TableMapRows(tr, tableRefStruct(tr.typ, "row.2", "global.g1"))
        (
          tmr,
          subsetTable(tmr.typ, "row.foo", "NO_KEY"),
          subsetTable(
            tr.typ,
            "row.2",
            "global.g1",
            "row.3",
            "NO_KEY",
          ), // FIXME: remove row.3 when TableRead is fixed
        )
      }, {
        val tmg = TableMapGlobals(tr, tableRefStruct(tr.typ.copy(key = FastSeq()), "global.g1"))
        (tmg, subsetTable(tmg.typ, "global.foo"), subsetTable(tr.typ, "global.g1"))
      }, {
        val tmg = tr.mapGlobals((_, _) =>
          makestruct("foo" -> ApplyAggOp(PrevNonnull())(tableRefBoolean(tr.typ, "row.2")))
        )
        (tmg, subsetTable(tmg.typ, "global.foo"), subsetTable(tr.typ, "row.2"))
      }, {
        val tmg = tr.mapGlobals((_, _) =>
          makestruct("foo" -> ApplyAggOp(PrevNonnull())(tableRefBoolean(tr.typ, "row.2")))
        )
        (tmg, subsetTable(tmg.typ, "global.foo", "NO_KEY"), subsetTable(tr.typ, "row.2"))
      },
      (
        TableAggregate(tr, ApplyAggOp(PrevNonnull())(tableRefBoolean(tr.typ, "row.2"))),
        TBoolean,
        subsetTable(tr.typ, "row.2"),
      ), {
        val tka = TableKeyByAndAggregate(
          tr,
          ApplyAggOp(PrevNonnull())(tableRefStruct(tr.typ, "row.2")),
          makestruct("bar" -> tableRefBoolean(tr.typ, "row.3")),
          None,
          1,
        )
        (tka, subsetTable(tka.typ, "row.foo"), subsetTable(tr.typ, "row.2", "row.3"))
      }, {
        val tabk = TableAggregateByKey(
          tr,
          ApplyAggOp(PrevNonnull())(Ref(TableIR.rowName, tr.typ.rowType).select("5")),
        )
        (tabk, subsetTable(tabk.typ, "row.3", "row.5"), subsetTable(tr.typ, "row.3", "row.5"))
      }, {
        val tmp = mapPartitions(tr, 0, 0) { (_, partition) =>
          partition.streamMap(row => makestruct("3" -> row.get("3"), "foo" -> row.get("2")))
        }
        (tmp, subsetTable(tmp.typ, "row.foo"), subsetTable(tr.typ, "row.3", "row.2"))
      }, {
        val contextType = TStruct("a" -> TInt32, "b" -> TString)
        val tg = tableGen(
          MakeStream(IndexedSeq(NA(contextType)), TStream(contextType)),
          NA(TStruct("g" -> TInt32)),
          RVDPartitioner.empty(TStruct.empty),
        )((context, _) => MakeStream(makestruct("x" -> context.get("a"))))
        (tg, subsetTable(tg.typ, "row.x"), TStream(TStruct("a" -> TInt32)))
      }, {
        val mfc = MatrixFilterCols(mr, matrixRefBoolean(mr.typ, "sa.c2"))
        (
          mfc,
          subsetMatrixTable(mfc.typ, "global.g1"),
          subsetMatrixTable(mr.typ, "global.g1", "sa.c2"),
        )
      }, {
        val mfr = MatrixFilterRows(mr, matrixRefBoolean(mr.typ, "global.g1", "va.r2"))
        (
          mfr,
          subsetMatrixTable(mfr.typ, "sa.c3", "va.r3"),
          subsetMatrixTable(mr.typ, "global.g1", "va.r2", "sa.c3", "va.r3"),
        )
      }, {
        val mfe = MatrixFilterEntries(mr, matrixRefBoolean(mr.typ, "sa.c2", "va.r2", "g.e1"))
        (
          mfe,
          subsetMatrixTable(mfe.typ, "global.g1"),
          subsetMatrixTable(mr.typ, "global.g1", "sa.c2", "va.r2", "g.e1"),
        )
      }, {
        val mmc = MatrixMapCols(mr, matrixRefStruct(mr.typ, "sa.c2"), Some(FastSeq("foo")))
        (
          mmc,
          subsetMatrixTable(mmc.typ, "global.g1", "g.e1", "sa.foo"),
          subsetMatrixTable(mr.typ, "global.g1", "sa.c2", "g.e1"),
        )
      }, {
        val mme = MatrixMapEntries(mr, matrixRefStruct(mr.typ, "sa.c2", "va.r2"))
        (
          mme,
          subsetMatrixTable(mme.typ, "global.g1", "g.foo"),
          subsetMatrixTable(mr.typ, "global.g1", "sa.c2", "va.r2"),
        )
      }, {
        val mmg = MatrixMapGlobals(mr, matrixRefStruct(mr.typ, "global.g1"))
        (
          mmg,
          subsetMatrixTable(mmg.typ, "global.foo", "g.e1", "va.r2"),
          subsetMatrixTable(mr.typ, "global.g1", "va.r2", "g.e1"),
        )
      }, {
        val ma = MatrixAggregateRowsByKey(
          mr,
          matrixRefStruct(mr.typ, "sa.c2"),
          matrixRefStruct(mr.typ, "global.g1"),
        )
        (
          ma,
          subsetMatrixTable(ma.typ, "va.foo", "g.foo"),
          subsetMatrixTable(mr.typ, "global.g1", "sa.c2"),
        )
      }, {
        val ma = MatrixAggregateColsByKey(
          mr,
          matrixRefStruct(mr.typ, "va.r2"),
          matrixRefStruct(mr.typ, "global.g1"),
        )
        (
          ma,
          subsetMatrixTable(ma.typ, "g.foo", "sa.foo"),
          subsetMatrixTable(mr.typ, "global.g1", "va.r2"),
        )
      },
      (
        MatrixAggregate(mr, ApplyAggOp(Collect())(matrixRefBoolean(mr.typ, "va.r2"))),
        TArray(TBoolean),
        subsetMatrixTable(mr.typ, "va.r2"),
      ),
      (bindIR(NA(ts))(x => x), subsetTS("b"), subsetTS("b")),
      (MakeArray(IndexedSeq(NA(ts)), TArray(ts)), TArray(subsetTS("b")), subsetTS("b")),
      (MakeStream(NA(ts)).take(2), TStream(subsetTS("b")), TStream(subsetTS("b"))),
      (MakeStream(NA(ts)).drop(2), TStream(subsetTS("b")), TStream(subsetTS("b"))),
      (MakeStream(NA(ts)).streamMap(x => x), TStream(subsetTS("b")), TStream(subsetTS("b"))),
      (MakeStream(NA(ts)).grouped(2), TStream(TStream(subsetTS("b"))), TStream(subsetTS("b"))),
      (
        MakeStream(NA(ts)).groupedByKey(FastSeq("a")),
        TStream(TStream(subsetTS("b"))),
        TStream(subsetTS("a", "b")),
      ),
      (
        MakeStream(NA(ts)).streamFlatMap(MakeStream(_)),
        TStream(subsetTS("b")),
        TStream(subsetTS("b")),
      ),
      /* Even though the type I requested wasn't required, NDArrays always have a required element
       * type. */
      (
        ndMap(ndArrayTS)(x => x),
        TNDArray(subsetTS("b"), Nat(1)),
        TNDArray(TStruct(("b", TInt64)), Nat(1)),
      ),
      (
        ToDict(MakeStream(makestruct("k" -> NA(ts), "v" -> NA(ts)))),
        TDict(subsetTS("a"), subsetTS("b")),
        TStream(TStruct("k" -> ts, "v" -> subsetTS("b"))),
      ),
      (
        GroupByKey(MakeStream(makestruct("k" -> NA(ts), "v" -> NA(ts)))),
        TDict(subsetTS("a"), TArray(subsetTS("b"))),
        TStream(TStruct("k" -> ts, "v" -> subsetTS("b"))),
      ),
    )

  @ParameterizedTest
  def testRebuildFirstChildType(
    ir: BaseIR,
    requestedType: BaseType,
    expectedChildType: BaseType,
  )(implicit ctx: ExecuteContext
  ): Unit =
    checkRebuild(ir, requestedType)(_.children.head.typ == expectedChildType)

  def testTableJoinElidedRebuild(): IndexedSeq[(TableIR, TableIR) => TableIR] =
    FastSeq(
      TableLeftJoinRightDistinct(_, _, "foo"),
      TableIntervalJoin(_, _, "foo", product = false),
    )

  @ParameterizedTest
  def testTableJoinElidedRebuild(join: (TableIR, TableIR) => TableIR)(implicit ctx: ExecuteContext)
    : Unit = {
    val tj = join(TableKeyBy(tab, ArraySeq("1")), TableKeyBy(tab, ArraySeq("3")))
    checkRebuild(tj, subsetTable(tj.typ, "row.1", "row.4"))(
      _.isInstanceOf[TableKeyBy]
    ) // no dependence on row.foo elides the join
  }

  @Test def testTableUnionRebuildUnifiesRowTypes(implicit ctx: ExecuteContext): Unit = {
    val mapExpr = InsertFields(
      Ref(TableIR.rowName, tr.typ.rowType),
      FastSeq("foo" -> tableRefBoolean(tr.typ, "row.3", "global.g1")),
    )
    val tmap = TableMapRows(tr, mapExpr)
    val tfilter = TableFilter(
      tmap,
      tableRefBoolean(tmap.typ, "row.2"),
    )
    val tunion = TableUnion(FastSeq(tfilter, tmap))
    checkRebuild(tunion, subsetTable(tunion.typ, "row.foo")) { tu =>
      val tf = tu.childrenSeq(0)
      val tm = tu.childrenSeq(1)
      tf.typ.rowType == tm.typ.rowType &&
      tu.typ == subsetTable(tunion.typ, "row.foo", "global.g1")
    }
  }

  @Test def testTableMultiWayZipJoinRebuildUnifiesRowTypes(implicit ctx: ExecuteContext): Unit = {
    val t1 = TableKeyBy(tab, ArraySeq("1"))
    val t2 = TableFilter(t1, tableRefBoolean(t1.typ, "row.2"))
    val t3 = TableFilter(t1, tableRefBoolean(t1.typ, "row.3"))
    val ts = ArraySeq(t1, t2, t3)
    val tmwzj = TableMultiWayZipJoin(ts, "data", "gbls")
    val childRType = subsetTable(t1.typ, "row.2", "global.g1")
    checkRebuild(tmwzj, subsetTable(tmwzj.typ, "row.data.2", "global.gbls.g1")) { t =>
      t.childrenSeq.forall(c => c.typ == childRType)
    }
  }

  @Test def testMatrixMapRowsRebuild(implicit ctx: ExecuteContext): Unit = {
    val mmr = MatrixMapRows(
      MatrixKeyRowsBy(mr, IndexedSeq.empty),
      matrixRefStruct(mr.typ, "va.r2"),
    )
    checkRebuild(mmr, subsetMatrixTable(mmr.typ, "global.g1", "g.e1", "va.foo")) { r =>
      r.child.asInstanceOf[MatrixKeyRowsBy].child.asInstanceOf[
        MatrixRead
      ].typ == subsetMatrixTable(mr.typ, "global.g1", "va.r2", "g.e1")
    }
  }

  @Test def testMatrixUnionRowsRebuild(implicit ctx: ExecuteContext): Unit = {
    val mat2 = MatrixLiteral(mType.copy(colKey = FastSeq()), mat.tl)
    checkRebuild(
      MatrixUnionRows(FastSeq(
        mat,
        MatrixMapCols(mat2, Ref(MatrixIR.colName, mat2.typ.colType), Some(FastSeq("ck"))),
      )),
      mat.typ.copy(colKey = FastSeq()),
    )(r => r.childrenSeq.forall(_.typ.colKey.isEmpty))
  }

  @Test def testMatrixUnionColsRebuild(implicit ctx: ExecuteContext): Unit = {
    def getColField(name: String) =
      GetField(Ref(MatrixIR.colName, mat.typ.colType), name)
    def childrenMatch(matrixUnionCols: MatrixUnionCols): Boolean =
      matrixUnionCols.left.typ.colType == matrixUnionCols.right.typ.colType &&
        matrixUnionCols.left.typ.entryType == matrixUnionCols.right.typ.entryType

    val wrappedMat = MatrixMapCols(
      mat,
      MakeStruct(IndexedSeq(
        ("ck", getColField("ck")),
        ("c2", getColField("c2")),
        ("c3", getColField("c3")),
      )),
      Some(FastSeq("ck")),
    )

    val wrappedMat2 = MatrixRename(
      wrappedMat,
      Map.empty,
      Map.empty,
      wrappedMat.typ.rowType.fieldNames.map(x => x -> (if (x == "rk") x else x + "_")).toMap,
      Map.empty,
    )

    val mucBothSame = MatrixUnionCols(wrappedMat, wrappedMat2, "inner")
    checkRebuild(mucBothSame, mucBothSame.typ)(_ == mucBothSame)
    checkRebuild(
      mucBothSame,
      mucBothSame.typ.copy(colType = TStruct(("ck", TString), ("c2", TInt32))),
    ) { rebuilt =>
      (mucBothSame.typ.rowType == rebuilt.typ.rowType) &&
      (mucBothSame.typ.globalType == rebuilt.typ.globalType) &&
      (rebuilt.typ.colType.fieldNames.toIndexedSeq == IndexedSeq("ck", "c2")) &&
      childrenMatch(rebuilt)
    }

    /* Since `mat` is a MatrixLiteral, it won't be rebuilt, will keep all fields. But wrappedMat is
     * a MatrixMapCols, so it will drop */
    /* unrequested fields. This test would fail without upcasting in the MatrixUnionCols rebuild
     * rule. */
    val muc2 = MatrixUnionCols(mat, wrappedMat2, "inner")
    checkRebuild(muc2, muc2.typ.copy(colType = TStruct(("ck", TString))))(childrenMatch)

  }

  @Test def testMatrixAnnotateRowsTableRebuild(implicit ctx: ExecuteContext): Unit = {
    val tl = TableLiteral(Interpret(MatrixRowsTable(mat), ctx), ctx.theHailClassLoader)
    val mart = MatrixAnnotateRowsTable(mat, tl, "foo", product = false)
    checkRebuild[MatrixIR](mart, subsetMatrixTable(mart.typ))(r =>
      r.isInstanceOf[MatrixLiteral]
    )
  }

  val ts = TStruct(
    "a" -> TInt32,
    "b" -> TInt64,
    "c" -> TString,
  )

  def subsetTS(fields: String*): TStruct = ts.filterSet(fields.toSet)._1

  @Test def testNARebuild(implicit ctx: ExecuteContext): Unit =
    checkRebuild(NA(ts), subsetTS("b"))(r => r.typ == subsetTS("b"))

  @Test def testIfRebuild(implicit ctx: ExecuteContext): Unit =
    checkRebuild(If(True(), NA(ts), NA(ts)), subsetTS("b")) { r =>
      r.cnsq.typ == subsetTS("b") && r.altr.typ == subsetTS("b")
    }

  @Test def testSwitchRebuild(implicit ctx: ExecuteContext): Unit =
    checkRebuild(Switch(I32(0), NA(ts), FastSeq(NA(ts))), subsetTS("b")) { r =>
      r.default.typ == subsetTS("b") &&
      r.cases(0).typ == subsetTS("b")
    }

  @Test def testCoalesceRebuild(implicit ctx: ExecuteContext): Unit =
    checkRebuild(Coalesce(FastSeq(NA(ts), NA(ts))), subsetTS("b"))(r =>
      r.values.forall(_.typ == subsetTS("b"))
    )

  @Test def testAggLetRebuild(implicit ctx: ExecuteContext): Unit = {
    checkRebuild(
      aggBindIR(NA(ref.typ))(foo => ApplyAggOp(Collect())(SelectFields(foo, IndexedSeq("a")))),
      TArray(subsetTS("a")),
      BindingEnv.empty.createAgg,
    ) { case Block(Seq(Binding(_, value, Scope.AGG)), _) =>
      value.typ == subsetTS("a")
    }
  }

  @Test def testStreamMergeRebuild(implicit ctx: ExecuteContext): Unit = {
    checkRebuild(
      StreamMultiMerge(
        IndexedSeq(
          MakeStream(IndexedSeq(NA(ts)), TStream(ts)),
          MakeStream(IndexedSeq(NA(ts)), TStream(ts)),
        ),
        FastSeq("a"),
      ),
      TStream(subsetTS("b")),
    )(r => r.typ == TStream(subsetTS("a", "b")))
  }

  @Test def testStreamZipRebuild(implicit ctx: ExecuteContext): Unit = {
    val a2 = st.deepCopy
    val a3 = st.deepCopy
    for (
      b <- Array(
        ArrayZipBehavior.ExtendNA,
        ArrayZipBehavior.TakeMinLength,
        ArrayZipBehavior.AssertSameLength,
      )
    ) {
      checkRebuild(
        zipIR(
          FastSeq(st, a2, a3),
          b,
        ) { case Seq(foo, bar, _) =>
          bindIRs(
            GetField(foo, "b"),
            GetField(bar, "a"),
          )(_ => False())
        },
        TStream(TBoolean),
        refEnv,
      ) { case r: StreamZip => r.as.length == 3 }
    }
    checkRebuild(
      zipIR(
        FastSeq(st, a2, a3),
        ArrayZipBehavior.AssumeSameLength,
      ) { case Seq(foo, bar, _) =>
        bindIRs(
          GetField(foo, "b"),
          GetField(bar, "a"),
        )(_ => False())
      },
      TStream(TBoolean),
      refEnv,
    ) { case r: StreamZip => r.as.length == 2 }
  }

  @Test def testMakeStructRebuild(implicit ctx: ExecuteContext): Unit =
    checkRebuild(
      MakeStruct(IndexedSeq("a" -> NA(TInt32), "b" -> NA(TInt64), "c" -> NA(TString))),
      subsetTS("b"),
    )(r => r == MakeStruct(IndexedSeq("b" -> NA(TInt64))))

  @Test def testInsertFieldsRebuild(implicit ctx: ExecuteContext): Unit = {
    checkRebuild(
      InsertFields(NA(TStruct("a" -> TInt32)), IndexedSeq("b" -> NA(TInt64), "c" -> NA(TString))),
      subsetTS("b"),
    )(r => r.fields == IndexedSeq("b" -> NA(TInt64)))

    /* Example needs to have field insertion that overwrites an unrequested field with a different
     * type. */
    val foo = Ref(freshName(), TStruct(("a", TInt32), ("b", TInt32)))
    val insertF = InsertFields(foo, IndexedSeq(("a", I64(8))))
    checkRebuild(
      insertF,
      TStruct(("b", TInt32)),
      BindingEnv.empty.bindEval(foo.name -> foo.typ),
    )(rebuilt => PruneDeadFields.isSupertype(rebuilt.typ, insertF.typ))
  }

  @Test def testMakeTupleRebuild(implicit ctx: ExecuteContext): Unit =
    checkRebuild(
      MakeTuple(IndexedSeq(0 -> I32(1), 1 -> F64(1.0), 2 -> NA(TString))),
      TTuple(FastSeq(TupleField(2, TString))),
    )(r => r == MakeTuple(IndexedSeq(2 -> NA(TString))))

  @Test def testSelectFieldsRebuild(implicit ctx: ExecuteContext): Unit =
    checkRebuild(SelectFields(NA(ts), IndexedSeq("a", "b")), subsetTS("b"))(r =>
      r.fields == IndexedSeq("b")
    )

  @Test def testCastRenameRebuild(implicit ctx: ExecuteContext): Unit = {
    checkRebuild(
      CastRename(
        NA(TArray(TStruct("x" -> TInt32, "y" -> TString))),
        TArray(TStruct("y" -> TInt32, "z" -> TString)),
      ),
      TArray(TStruct("z" -> TString)),
    )(r => r._typ == TArray(TStruct("z" -> TString)))
  }

  val ndArrayTS = MakeNDArray(
    MakeArray(ArraySeq(NA(ts)), TArray(ts)),
    MakeTuple(ArraySeq((0, I64(1L)))),
    True(),
    ErrorIDs.NO_ERROR,
  )

  @Test def testNDArrayMap2Rebuild(implicit ctx: ExecuteContext): Unit = {
    checkRebuild(ndMap2(ndArrayTS, ndArrayTS)((l, _) => l), TNDArray(subsetTS("b"), Nat(1))) {
      case ir: NDArrayMap2 =>
        ir.l.typ == TNDArray(TStruct(("b", TInt64)), Nat(1)) &&
        ir.r.typ == TNDArray(TStruct.empty, Nat(1))
    }
    checkRebuild(ndMap2(ndArrayTS, ndArrayTS)((_, r) => r), TNDArray(subsetTS("b"), Nat(1))) {
      case ir: NDArrayMap2 =>
        ir.l.typ == TNDArray(TStruct.empty, Nat(1)) &&
        ir.r.typ == TNDArray(TStruct(("b", TInt64)), Nat(1))
    }
  }

  @Test def testCDARebuild(implicit ctx: ExecuteContext): Unit = {
    val ctxT = TStruct("a" -> TInt32, "b" -> TString)
    val globT = TStruct("c" -> TInt64, "d" -> TFloat64)
    val x = cdaIR(
      NA(TStream(ctxT)),
      NA(globT),
      "test",
      NA(TString),
    )((ctx, glob) => MakeTuple.ordered(FastSeq(ctx, glob)))

    val selectedCtxT = ctxT.typeAfterSelectNames(ArraySeq("a"))
    val selectedGlobT = globT.typeAfterSelectNames(ArraySeq("c"))
    checkRebuild(x, TArray(TTuple(selectedCtxT, selectedGlobT))) { r =>
      r isAlphaEquiv cdaIR(
        NA(TStream(selectedCtxT)),
        NA(selectedGlobT),
        "test",
        NA(TString),
      )((ctx, glob) => MakeTuple.ordered(FastSeq(ctx, glob)))
    }
  }

  @Test def testTableCollectRebuild(implicit ctx: ExecuteContext): Unit = {
    val tc = TableCollect(TableKeyBy(tab, FastSeq()))
    checkRebuild[IR](tc, TStruct("global" -> TStruct("g1" -> TInt32))) {
      case r: MakeStruct => r.fields.head._2.isInstanceOf[TableGetGlobals]
    }

    checkRebuild[IR](tc, TStruct.empty)(r => r == MakeStruct(IndexedSeq()))
  }

  @Test def testIfUnification(implicit ctx: ExecuteContext): Unit = {
    val pred = False()
    val t = TStruct("a" -> TInt32, "b" -> TInt32)
    val pruneT = TStruct("a" -> TInt32)
    val cnsq = Ref(freshName(), t)
    val altr = NA(t)
    val ifIR = If(pred, cnsq, altr)
    val memo = Memo.empty[BaseType]
      .bind(pred, TBoolean)
      .bind(cnsq, pruneT)
      .bind(altr, pruneT)
      .bind(ifIR, pruneT)

    // should run without error!
    PruneDeadFields.rebuildIR(
      ctx,
      ifIR,
      BindingEnv.empty[Type].bindEval(freshName(), t),
      PruneDeadFields.RebuildMutableState(memo),
    ): Unit
  }

  def testIsSupertypeRequiredness() = ArraySeq[(Type, Type)](
    (TInt32, TInt32),
    (
      TStruct(
        "a" -> TInt32,
        "b" -> TArray(TInt64),
      ),
      TStruct(
        "a" -> TInt32,
        "b" -> TArray(TInt64),
      ),
    ),
    (TSet(TString), TSet(TString)),
  )

  @ParameterizedTest
  def testIsSupertypeRequiredness(t1: Type, t2: Type): Unit =
    assert(
      PruneDeadFields.isSupertype(t1, t2),
      s"""Failure, supertype relationship not met
         | supertype: ${t1.toPrettyString(true)}
         | subtype:   ${t2.toPrettyString(true)}""".stripMargin,
    )

  def testApplyAggOrScanOpRebuild() = FastSeq(false, true)

  @ParameterizedTest
  def testApplyAggOrScanOpRebuild(isScan: Boolean)(implicit ctx: ExecuteContext): Unit = {
    val x = Ref(freshName(), TInt32)
    val y = Ref(freshName(), TInt32)
    val env =
      if (isScan) BindingEnv.empty.createScan.bindScan(x.name -> x.typ, y.name -> y.typ)
      else BindingEnv.empty.createAgg.bindAgg(x.name -> x.typ, y.name -> y.typ)

    def applyOp(op: AggOp, initOpArgs: IR*)(seqOpArgs: IR*): IR =
      if (isScan) ApplyScanOp(op, initOpArgs: _*)(seqOpArgs: _*)
      else ApplyAggOp(op, initOpArgs: _*)(seqOpArgs: _*)

    def xy: IR = makestruct("x" -> x, "y" -> y)
    val justY = TStruct("y" -> TInt32)

    checkRebuild(applyOp(Collect())(xy), TArray(justY), env)(_.typ == TArray(justY))
    checkRebuild(applyOp(Take(), I32(1))(xy), TArray(justY), env)(_.typ == TArray(justY))
    checkRebuild(applyOp(PrevNonnull())(xy), justY, env)(_.typ == justY)
    checkRebuild(applyOp(TakeBy(), I32(1))(xy, xy), TArray(justY), env)(
      _.children.drop(1).toSeq == FastSeq(makestruct("y" -> y), xy)
    )
  }

  def testRebuildAccumulators(): IndexedSeq[(IR, Type, IndexedSeq[Type])] = {
    val eltType = TStruct("a" -> TInt32, "b" -> TInt32)
    val accType = TStruct("c" -> TInt32, "d" -> TInt32)
    val justC = TStruct("c" -> TInt32)
    val justD = TStruct("d" -> TInt32)
    val dictType = TDict(TInt32, eltType)
    val dictJustA = TDict(TInt32, justA)
    val chainType = TStruct("a" -> TInt32, "b" -> TInt32, "c" -> TInt32, "d" -> TInt32, "e" -> TInt32)
    def stream: IR = NA(TStream(eltType))
    def body(acc: IR, elt: IR): IR = makestruct("c" -> elt.get("a"), "d" -> acc.get("c"))
    def fold2: IR =
      fold2IR(stream, NA(accType)) { case (elt, Seq(acc)) => body(acc, elt) } {
        case Seq(acc) => acc
      }
    def loop(next: IR => IR): IR =
      tailLoop(TInt32, makestruct("a" -> I32(0), "b" -> I32(0))) { case (recur, Seq(x)) =>
        x.get("a").if_(x.get("a") > I32(10))(recur(FastSeq(next(x))))
      }
    FastSeq(
      (
        foldIR(stream, NA(accType))((acc, elt) => body(acc, elt)),
        justC,
        FastSeq(TStream(justA), justC, justC),
      ),
      (
        foldIR(stream, NA(accType))((acc, elt) => body(acc, elt)),
        justD,
        FastSeq(TStream(justA), accType, accType),
      ),
      (
        streamScanIR(stream, NA(accType))((acc, elt) => body(acc, elt)),
        TStream(justC),
        FastSeq(TStream(justA), justC, justC),
      ),
      (fold2, justC, FastSeq(TStream(justA), justC, justC, justC)),
      (fold2, justD, FastSeq(TStream(justA), accType, accType, accType)),
      (
        loop(x => makestruct("a" -> (x.get("a") + I32(1)), "b" -> I32(0))),
        TInt32,
        FastSeq(justA, null),
      ),
      (
        loop(x => makestruct("a" -> x.get("b"), "b" -> I32(0))),
        TInt32,
        FastSeq(aAndB, null),
      ),
      (
        foldIR(stream, Literal(dictType, Map(1 -> Row(1, 2))))((acc, _) => acc),
        dictJustA,
        FastSeq(TStream(empty), dictJustA, dictJustA),
      ),
      (
        tailLoop(TInt32, maketuple(I32(0), I32(1)))((_, xs) => xs.head.get(0)),
        TInt32,
        FastSeq(TTuple(FastSeq(TupleField(0, TInt32))), null),
      ),
      (
        foldIR(stream, NA(chainType)) { (acc, elt) =>
          makestruct(
            "a" -> elt.get("a"),
            "b" -> elt.get("b"),
            "c" -> acc.get("b"),
            "d" -> acc.get("c"),
            "e" -> I32(0),
          )
        },
        TStruct("d" -> TInt32),
        FastSeq(
          TStream(justB),
          TStruct("b" -> TInt32, "c" -> TInt32, "d" -> TInt32),
          TStruct("b" -> TInt32, "c" -> TInt32, "d" -> TInt32),
        ),
      ),
      (
        foldIR(stream, NA(chainType)) { (acc, elt) =>
          makestruct(
            "a" -> elt.get("a"),
            "b" -> acc.get("a"),
            "c" -> acc.get("b"),
            "d" -> acc.get("c"),
            "e" -> I32(0),
          )
        },
        TStruct("d" -> TInt32),
        FastSeq(TStream(justA), chainType, chainType),
      ),
    )
  }

  @ParameterizedTest
  def testRebuildAccumulators(
    ir: IR,
    requestedType: Type,
    expectedChildTypes: IndexedSeq[Type],
  )(implicit ctx: ExecuteContext
  ): Unit =
    checkRebuild(ir, requestedType) { rebuilt =>
      expectedChildTypes.zip(rebuilt.children).forall { case (t, c) =>
        t == null || c.asInstanceOf[IR].typ == t
      }
    }

  @Test def testCastToArrayDoesNotNarrowSet(implicit ctx: ExecuteContext): Unit = {
    val setType = TSet(TStruct("a" -> TInt32, "b" -> TString))

    def explodedA: IR =
      TableRange(1, 1)
        .mapRows { (_, row) =>
          row.insert(
            "s" -> CastToArray(
              Literal(setType, Set(RowSeq(1, "x"), RowSeq(1, "y")))
                .if_(row.get("idx") ceq I32(0))(NA(setType))
            )
          )
        }
        .explode("s")
        .mapRows((_, row) => makestruct("idx" -> row.get("idx"), "a" -> row.get("s", "a")))
        .keyBy(FastSeq())
        .collect

    val expected = unoptimized(Interpret[Row](_, explodedA))
    val pruned = PruneDeadFields(ctx, explodedA).asInstanceOf[IR]
    val actual = unoptimized(Interpret[Row](_, pruned))
    assert(actual == expected, s"\n${Pretty(ctx, pruned)}")
  }
}
