"""Synthetic risk and calendar boundaries only. No market files or remote calls."""
from dataclasses import replace
from decimal import Decimal as D
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

from backtest_review import exit_budget as exp, train_gate, train_budget, budget_summary, debit_window
from backtest_review import budget_followup
from backtest_review.replay_stages import Scan, screened
from hft_platform.arb import (ArbRiskConfig, ArbRiskGuard, CreationRedemptionEngine,
                              FeeSchedule, MultiAssetPortfolio, SubstituteFlag)
from test_arb_m3 import PCF, CROSS, LOCAL, ETF, REMOTE, STOCK, quote


def simulate(check, cap, tape=None, pcf=None):
    if pcf is None:
        pcf = replace(PCF, components=(CROSS,), max_cash_ratio=D(1))
    if tape is None:
        tape = [quote(ETF,"1.1","1.11"),quote(REMOTE,"9.99","10.01")]
    config = NS(fees={}, cross_market_create_cash=True, cross_market_redeem_cash=True,
                max_cash_ratio_enforce=True)
    params = dict(min_premium_bps=1, min_discount_bps=1, max_daily_rounds=1)
    raw,_ = Scan(exit_mode="legacy",**params).scan(tape,pcf,config)
    risk = ArbRiskConfig(max_unhedged_notional=D(cap))
    st = exp.EntryCheck("original",risk,check,exit_mode="residual",**params)
    st.candidates = screened(raw,"residual",FeeSchedule())
    return exp.BudgetSession(tape,pcf,MultiAssetPortfolio(10000),
        CreationRedemptionEngine(single_market_settlement_days=0),
        st,FeeSchedule(),ArbRiskGuard(risk),entry_latency_ns=5,resp_latency_ns=5,
        cr_latency_ns=5,equity_grid_ns=10).run()


class BudgetTests(TestCase):
    def test_followup_requires_all_batches_and_reconciles_legs(self):
        days = train_budget.WINDOWS[1][:3]
        arms = train_budget.ARMS
        source = {d:dict(daily={a:dict(order_rejections={}) for a in arms},
                         diagnostics={a:dict(openings={"one":{}}) for a in arms}) for d in days}
        items = [dict(day=d,arm=a,batches=0,legs=0,clock_only=0,groups={}) for d in days for a in arms]
        with self.assertRaisesRegex(ArithmeticError,"Missing batch"):
            budget_followup.check_batches(items[:-1],source)
        source[days[-1]]["daily"][arms[-1]]["order_rejections"]["max_unhedged_notional"] = 3
        group = dict(rejected_orders=3,count=1,projected="-5000001",net="-1",value="5000000")
        items[-1].update(batches=1,legs=3,clock_only=2,groups={"one":group})
        self.assertEqual(len(budget_followup.check_batches(items,source)),1)
        items[-1]["clock_only"]=3
        with self.assertRaisesRegex(ArithmeticError,"Batch totals"):
            budget_followup.check_batches(items,source)

    def test_debit_tracks_fills_between_signals_without_changing_first_order(self):
        def run(extra):
            tape = [quote(ETF,".89",".9"), quote(STOCK,"10","10.01"),
                    *extra,quote(STOCK,"10","10.01",200)]
            config = NS(fees={},cross_market_create_cash=True,cross_market_redeem_cash=True,
                        max_cash_ratio_enforce=True)
            params = dict(min_premium_bps=1,min_discount_bps=1,cooldown_ns=80)
            raw,_ = Scan(exit_mode="legacy",**params).scan(tape,PCF,config)
            risk = ArbRiskConfig(max_unhedged_notional=D(2000))
            strategy = debit_window.DebitEntry(risk,exit_mode="residual",**params)
            strategy.candidates = screened(raw,"residual",FeeSchedule())
            return debit_window.DebitSession(tape,PCF,MultiAssetPortfolio(10000),
                CreationRedemptionEngine(single_market_settlement_days=0),strategy,FeeSchedule(),
                ArbRiskGuard(risk),entry_latency_ns=5,resp_latency_ns=5,cr_latency_ns=5,
                equity_grid_ns=10).run()
        unchanged = run([])
        refreshed = run([quote(ETF,".89","1.1",150),quote(ETF,".89",".9",160)])
        self.assertEqual(unchanged.strategy.first_block["depth"]["forecast"],0)
        self.assertEqual(unchanged.strategy.daily_rounds,1)
        self.assertEqual(refreshed.strategy.daily_rounds,2)
        self.assertEqual(unchanged.trades_log,refreshed.trades_log[:2])

    def test_intermediate_rejection_updates_clock_but_last_uses_full_callback(self):
        strategy = exp.EntryCheck("original", ArbRiskConfig(), True, rejection_retry_ns=500)
        strategy.state = "SELLING_BASKET"
        strategy.arb_id = "round"
        strategy._pending = {"A","B"}
        session = object.__new__(exp.BudgetSession)
        session.strategy, session.now = strategy, 30
        event = NS(status="REJECTED",side="SELL",reason="max_unhedged_notional",
                   arrival_ts=0,symbol="A",tag="round:CHASE")
        with patch.object(exp.replay_stages.Replay,"_callback") as full:
            session._callback(strategy.on_order_event,event)
            full.assert_not_called()
            self.assertEqual(strategy._pending,{"B"})
            self.assertEqual(strategy.next_retry,530)
            self.assertEqual(strategy.clock_only,1)
            event.symbol = "B"
            session._callback(strategy.on_order_event,event)
            full.assert_called_once_with(strategy.on_order_event,event)

    def test_unfinished_window_cannot_be_scored(self):
        with self.assertRaisesRegex(ArithmeticError,"Incomplete pilot"):
            budget_summary.reconcile({"complete":False})

    def test_round_integrity(self):
        trade = dict.fromkeys(budget_summary.CASH,"0")
        trade.update(arb_id="one",direction="PREMIUM",start_ts=1,end_ts=2,etf_shares=100,net_pnl="1",
                     etf_cash_flow="3",fees_and_tax="2",pending_value="0")
        opening = dict(ts=1,power=100,net=-10,new_substitution=-5,after_exit=-15,warning=None)
        diagnostics = dict(openings={"one":opening},trades=[trade],parts={"new_rounds":"1"},exits={})
        def check():
            return list(budget_summary.trades("synthetic","budget",{"rounds":1},diagnostics))
        self.assertEqual(check()[0]["pnl"],1)
        opening["after_exit"] = -14
        with self.assertRaisesRegex(ArithmeticError,"Bad projection"):
            check()
        opening["after_exit"] = -15
        trade["net_pnl"] = "2"
        with self.assertRaisesRegex(ArithmeticError,"Trade P&L"):
            check()
        trade["net_pnl"] = "1"
        diagnostics["trades"].append(trade)
        with self.assertRaisesRegex(ArithmeticError,"Duplicate"):
            check()

    def test_avoid_unhedgeable_cash_creation(self):
        orig = simulate(False,900)
        case = orig.strategy.exits["ARB-0001"]["first"]["max_unhedged_notional"]
        self.assertEqual(case["projected"],-1000)
        self.assertEqual(case["available"],1000)
        self.assertEqual(orig.portfolio.positions[ETF].total(),1000)
        gated = simulate(True,900)
        self.assertEqual(gated.strategy.blocked,{"exit_limit":1})
        self.assertFalse(gated.orders_log or gated.cr_events_log or gated.strategy.openings)
        self.assertEqual(gated.strategy.daily_rounds,0)
        self.assertEqual(gated.portfolio.buying_power,10000)

    def test_equality_does_not_block(self):
        orig, gated = [simulate(check,1000) for check in (False,True)]
        self.assertEqual(gated.orders_log,orig.orders_log)
        self.assertEqual(gated.trades_log,orig.trades_log)
        self.assertEqual(gated.equity_curve,orig.equity_curve)
        self.assertEqual(gated.strategy.openings["ARB-0001"]["after_exit"],-1000)
        self.assertEqual(gated.trades_log[0]["qty"],1000)

    def test_later_price_shock_still_rejected(self):
        tape = [quote(ETF,"1.1","1.11"), quote(REMOTE,"9.99","10.01"),
                quote(REMOTE,"10.19","10.21",102)]
        # Only the intraday mark moves. Preserve the prior close used by the PCF ratio.
        tape[-1] = replace(tape[-1],payload=replace(tape[-1].payload,pre_close=D("9.99")))
        s = simulate(True,1000,tape)
        self.assertEqual(s.strategy.openings["ARB-0001"]["after_exit"],-1000)
        self.assertEqual(s.strategy.exits["ARB-0001"]["first"]["max_unhedged_notional"]["projected"],-1020)
        self.assertFalse(s.trades_log)

    def test_discount_unchanged(self):
        tape = [quote(ETF,".89",".9"),quote(STOCK,"10","10.01")]
        a,b = [simulate(check,2000,tape,PCF) for check in (False,True)]
        self.assertTrue(a.trades_log)
        self.assertEqual(a.trades_log,b.trades_log)
        self.assertFalse(b.strategy.blocked)

    def test_fixed_cash_is_not_exposure(self):
        components = {"fixed":replace(LOCAL, substitute_flag=SubstituteFlag.MUST),
                      "physical":LOCAL, "optional":CROSS}
        legs = {s:NS(cash=v) for s,v in zip(components,[10000,0,400])}
        outcome = exp.projection(D(-120),legs,components,D(1),1000)
        self.assertEqual(outcome["after_exit"],-520)
        self.assertEqual(outcome["after_creation"],480)

    def test_gate_before_calendar_or_data(self):
        with patch("arbbench.protocol.locks", return_value={"20260702"}):
            with self.assertRaisesRegex(ValueError, "unauthorized"):
                train_gate.recovery()
        for day in ("20260901","20260709"):
            expected = dict(day=day, halted=["suspended"],coverage=1)
            with self.assertRaises(ValueError):
                train_gate.copy_day(Path("absent"),day,expected)

    def test_reject_altered_receipt(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"summary.json"
            replay = dict(symbol=ETF,bbo_checked=1,bbo_matched=1,trades=1,engine_trades=1,
                          source_volume=10,engine_volume=10)
            known = {d:dict(halted=[],sha256={"a":"x"},rows={}) for d in train_gate.DAYS}
            data = {d:dict(known[d],status="verified",replay=dict(replay)) for d in known}
            def write():
                path.write_text(json.dumps(dict(run_id="mock",archive_sha="x",days=data)))
            with patch.object(train_gate,"recovery",return_value=(known,{})), patch.object(train_budget,"sha",return_value="x"):
                write()
                train_budget.admission(path,"mock")
                data["20260702"]["replay"]["engine_volume"] = 0
                write()
                with self.assertRaisesRegex(ValueError, "Replay drift"):
                    train_budget.admission(path,"mock")
