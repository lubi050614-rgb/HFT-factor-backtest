"""Synthetic paired experiments. No access to stored market data."""
from copy import deepcopy
from dataclasses import replace
from decimal import Decimal as D
from unittest import TestCase

from backtest_review import phase_stream as stream
from backtest_review import phase_report
from backtest_review.phase_size import StockEntry, clip, MODES
from hft_platform.arb.engine import AssetOrderIntent
from backtest_review.phase_policy import ARMS, Session, Signals, Strategy, threshold
from backtest_review.phase_run import account, finish_block, DAYS, BLOCKS, pilot
from hft_platform.arb import (ArbRiskConfig, ArbRiskGuard, ArbSession, CreationRedemptionEngine,
                               FeeSchedule, MultiAssetPortfolio, InstantArbStrategy)
from hft_platform.arb.feed import _l3_events, MarketEvent, QuoteBook
from test_arb_m3 import ETF, PCF, STOCK

MS = stream.MS
START = 5580*10**9
OPTIONS = dict(min_premium_bps=1,min_discount_bps=1,exit_mode="residual",rejection_retry_ns=5*10**9)


def tape(size=1500, premium=False):
    bid,ask = (11000,11100) if premium else (8900,9000)
    def order(i,side,p,q):
        return (START,i,"order",dict(exchange_order_id=i,order_code=side,
                                     order_type="0",price=p,volume=q))
    history = [order(1,"B",bid,size),order(2,"S",ask,size)]
    events = list(_l3_events(history,ETF,lambda *_:MS,True,True,[],None))
    for ts in [START,START+5000*MS,START+5050*MS]:
        quote = QuoteBook(STOCK,ts,ts+MS,((D("10"),100),),((D("10.01"),100),),D(10),D(10))
        events.append(MarketEvent(ts,ts+MS,STOCK,"quote",quote))
    return events


def params(p,st):
    return (PCF,p,CreationRedemptionEngine(single_market_settlement_days=0),st,FeeSchedule(),
            ArbRiskGuard(ArbRiskConfig(max_unhedged_notional=D(5000000))))


def simulate(events, capital=pilot.CAPITAL):
    sessions = [Session([],*params(MultiAssetPortfolio(capital),Strategy(arm,False,OPTIONS)),etf_mode="l3_fifo")
                for arm in ARMS]
    stream.run(sessions,events,Signals(sessions,OPTIONS).deliver)
    return dict(zip(ARMS,sessions))


class PhaseTests(TestCase):
    def test_clip_never_enlarges_order_or_rounds_up(self):
        order = AssetOrderIntent(STOCK,"SELL",D("9.98"),500)
        book = replace(tape()[2].payload,bids=((D("10"),150),(D("9.99"),120),(D("9.97"),600)))
        self.assertEqual(clip(order,book).qty,200)
        self.assertEqual(clip(replace(order,symbol=ETF),book).qty,500)
        self.assertEqual(clip(replace(order,qty=100),book).qty,100)
        self.assertEqual(clip(order,replace(book,bids=((D("10"),50),))),order)

    def test_sizing_preserves_parent_and_chases_remainder(self):
        pcf = replace(PCF,components=(replace(PCF.components[0],shares=300),))
        events = tape()
        sessions = [Session([],pcf,*params(MultiAssetPortfolio(pilot.CAPITAL),
                   StockEntry(k,OPTIONS))[1:],etf_mode="l3_fifo") for k in MODES]
        stream.run(sessions,events,Signals(sessions,OPTIONS).deliver)
        raw,sized = sessions
        self.assertGreater(sized.strategy.changed,0)
        self.assertEqual(sized.strategy.tasks,raw.strategy.tasks)
        task = sized.strategy.tasks["ARB-0001"]
        self.assertEqual((task["initial"],task["filled"],task["qty"]),(100,300,300))
        self.assertIsNotNone(task["completed"])
        self.assertLess(sum(sized.partial_orders.values()),sum(raw.partial_orders.values()))
        self.assertEqual(raw.portfolio.total_cash(),sized.portfolio.total_cash())

    def test_dates(self):
        self.assertEqual(len(set(DAYS)),22)
        self.assertFalse(set(DAYS)&set(pilot.DAYS))
        self.assertEqual(tuple(map(len,BLOCKS)),(5,3,1,7,4,2))

    def test_dynamic_is_bounded(self):
        for power,bp in [(11_000_000,1),(10_000_000,1),(7_500_000,D("1.5")),(0,3),(-1,3)]:
            self.assertEqual(threshold(power),bp)

    def test_original_engine_in_both_directions(self):
        for side in (False,True):
            with self.subTest(premium=side):
                events = tape(premium=side)
                reference = ArbSession(events,*params(MultiAssetPortfolio(pilot.CAPITAL),
                    InstantArbStrategy(**OPTIONS)),etf_mode="l3_fifo").run()
                baseline = simulate(events)["base"]
                self.assertTrue(reference.trades_log)
                self.assertEqual(baseline.trades_log,reference.trades_log)
                self.assertEqual(baseline.orders_log,reference.orders_log)
                self.assertEqual(baseline.equity_curve,reference.equity_curve)

    def test_pause_and_no_volume_reuse(self):
        s = simulate(tape())
        self.assertEqual(s["base"].etf_bought["ARB-0002"],500)
        self.assertTrue(s["pause"].strategy.paused)
        self.assertFalse(s["debit"].strategy.paused)
        self.assertEqual(s["debit"].strategy.daily_rounds,1)
        self.assertEqual(s["pause"].trades_log,s["debit"].trades_log)
        self.assertEqual(s["base"].portfolio.positions[ETF].total(),500)
        self.assertEqual(s["debit"].portfolio.positions[ETF].total(),0)

    def test_depth_and_cash_boundary(self):
        below = simulate(tape(1099))
        self.assertEqual(below["depth"].strategy.daily_rounds,0)
        self.assertEqual(below["debit"].strategy.daily_rounds,1)
        equal = simulate(tape(1100),1000500)
        self.assertEqual(equal["depth"].strategy.daily_rounds,1)
        self.assertEqual(equal["reserve"].strategy.daily_rounds,0)
        self.assertEqual(equal["reserve"].portfolio.buying_power,1000500)

    def test_ledger_and_tampering(self):
        sessions = simulate(tape())
        result = {"day":{k:account(s,MultiAssetPortfolio(pilot.CAPITAL),pilot.CAPITAL)
                         for k,s in sessions.items()}}
        accounts = {k:s.portfolio for k,s in sessions.items()}
        finish_block(result,accounts)
        changed = deepcopy(result)
        changed["day"]["base"]["daily"]["inventory_value"] += 1
        with self.assertRaisesRegex(ArithmeticError,"Window mismatch"):
            finish_block(changed,accounts)

    def test_pair_report_checks_counterfactual(self):
        sessions = simulate(tape())
        rows = {"day":{k:account(s,MultiAssetPortfolio(pilot.CAPITAL),pilot.CAPITAL)
                       for k,s in sessions.items()}}
        tables = phase_report.analyze(rows,(("day",),))
        self.assertTrue(tables["splits"][0]["triggered"])
        self.assertEqual(tables["splits"][0]["bought"],500)
        rows["day"]["pause"]["daily"]["paused"]=False
        with self.assertRaisesRegex(ArithmeticError,"Wrong pause state"):
            phase_report.analyze(rows,(("day",),))

    def test_wrong_threshold_or_missing_account_is_rejected(self):
        sessions = simulate(tape(3000))
        rows = {"day":{k:account(s,MultiAssetPortfolio(pilot.CAPITAL),pilot.CAPITAL)
                       for k,s in sessions.items()}}
        phase_report.analyze(rows,(("day",),))
        rows["day"]["dynamic"]["trades"][0]["bp"]=D(4)
        with self.assertRaisesRegex(ArithmeticError,"Threshold drift"):
            phase_report.analyze(rows,(("day",),))
        del rows["day"]["dynamic"]
        with self.assertRaisesRegex(ArithmeticError,"Missing arm"):
            phase_report.analyze(rows,(("day",),))
