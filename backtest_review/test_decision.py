"""Risk and label tests using synthetic events and portable training summaries."""
from collections import Counter
from dataclasses import FrozenInstanceError, replace
from datetime import date
from decimal import Decimal as D
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import json

from hft_platform.arb import MultiAssetPortfolio, CreationRedemptionEngine
from hft_platform.arb.portfolio import PendingSettlement
from hft_platform.arb.runner import _confirmations, apply_opening_confirmations
from backtest_review import decision_report as report, phase_stream as stream
from backtest_review.phase_policy import substitution_risk, Session, Signals, Strategy
from backtest_review.test_phase import ETF, STOCK, OPTIONS, params, tape, START, MS

DAY = date(2026,7,17)


def account():
    p = MultiAssetPortfolio(10000000)
    p.pending_settlements.append(PendingSettlement(
        "settle1","CREATE_CASH_SUB","cr1",ETF,STOCK,10,D(110),D(100),
        "2026-07-16","2026-07-17",direction="CREATE",advance=D(-110),
        advanced_on="2026-07-17",acceptance_no=42))
    return p


def record(**changes):
    r = dict(acceptance_no=42,trade_date="2026-07-16",symbol=STOCK,etf_symbol=ETF,
             shares=10,direction="CREATE",amount="120",visible_date="2026-07-17",
             payment_date="2026-07-20")
    return {**r,**changes}


def session(delay=0):
    pcf,*args = params(account(),Strategy("base",False,OPTIONS))
    return Session([],replace(pcf,trade_date=DAY.isoformat()),*args,
                   etf_mode="l3_fifo",cr_report_latency_ns=delay)


class RiskTests(TestCase):
    def test_immutable_gross_net_and_confirmed(self):
        p = account()
        item = p.pending_settlements[0]
        p.pending_settlements.extend([
            replace(item,kind="REDEEM_CASH_SUB",shares=5,direction="REDEEM"),
            replace(item,settled=True),replace(item,announced_amount=D(500))])
        book = tape()[2].payload
        view = substitution_risk(p,{STOCK:book},book.local_ts,MS)
        self.assertEqual((view.count,view.net,view.gross),(2,5*book.mark_price,15*book.mark_price))
        self.assertTrue(view.valid_at(book.local_ts))
        self.assertFalse(view.valid_at(book.local_ts+1))
        with self.assertRaises(FrozenInstanceError):
            view.net = D(1)

    def test_unpriced_is_never_flat(self):
        p = account()
        book = tape()[2].payload
        for market in ({}, {STOCK:replace(book,valid=False)},
                       {STOCK:replace(book,local_ts=START+2*MS)},
                       {STOCK:replace(book,exch_ts=START-1)},
                       {STOCK:replace(book,exch_ts=START+2*MS)}):
            view = substitution_risk(p,market,START+MS,MS)
            self.assertEqual((view.count,view.missing,view.net,view.gross),(1,1,None,None))
            self.assertFalse(view.valid_at(START+MS))

    def test_same_feed_separate_accounts_and_delayed_payment(self):
        a,b = session(),session()
        sessions = [a,b]
        stream.run(sessions,tape(),Signals(sessions,OPTIONS).deliver,
                   opening_confirmations={a:[record(),record()]})
        x,y = (s.strategy.opening_risk["ARB-0001"] for s in sessions)
        self.assertEqual((x.count,x.net),(0,0))
        self.assertEqual((y.count,y.net),(1,tape()[2].payload.mark_price*10))
        self.assertIsNone(b.portfolio.pending_settlements[0].announced_amount)
        item = a.portfolio.pending_settlements[0]
        self.assertEqual(item.announced_amount,-120)
        self.assertFalse(item.settled)
        a.cr_engine.settle_end_of_day(a.portfolio,None,{},"2026-07-20")
        self.assertTrue(item.settled)
        self.assertEqual(item.settled_amount,-120)
        self.assertEqual(sum(i["cr_id"]=="cr1" for i in a.portfolio.cash_ledger),1)

    def test_invalid_visibility_or_identity(self):
        for change in (dict(visible_date="2026-07-18"),dict(payment_date="2026-07-16"),
                       dict(shares=9),dict(acceptance_no=0),dict(amount="NaN")):
            p = account()
            with self.assertRaises(ValueError):
                apply_opening_confirmations([record(**change)],DAY,CreationRedemptionEngine(),p)
            self.assertIsNone(p.pending_settlements[0].announced_amount)

    def test_runner_and_stream_share_matching_rules(self):
        p,cr = account(),CreationRedemptionEngine()
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            _confirmations(path,DAY,cr,p)
            self.assertIsNone(p.pending_settlements[0].announced_amount)
            (path/"substitution_confirmations.json").write_text(json.dumps([record()]),encoding="utf8")
            _confirmations(path,DAY,cr,p)
        with self.assertRaisesRegex(ValueError,"Conflicting"):
            apply_opening_confirmations([record(amount="121")],DAY,cr,p)
        self.assertEqual(p.pending_settlements[0].announced_amount,-120)

    def test_delayed_cr_report_clock(self):
        s = session(3*MS)
        stream.run([s],tape(),Signals([s],OPTIONS).deliver)
        self.assertTrue(s.cr_events_log)
        self.assertTrue(all(e.ts-e.arrival_ts==3*MS for e in s.cr_events_log))


class LabelTests(TestCase):
    def test_feature_isolation_and_coverage(self):
        tables = report.build()
        labels = tables["labels"]
        self.assertEqual(len(labels),543)
        self.assertEqual(sum(bool(y["simulated_closed_pnl"]) for y in labels),228)
        self.assertEqual(sum(y["sub_estimates"] for y in labels),828)
        self.assertEqual(set(labels[0]) & set(tables["features"][0]),set(report.KEY)|{"seq"})
        for x,y in zip(tables["features"],labels,strict=True):
            self.assertEqual(report.key(x),report.key(y))
            if D(x["new_sub"])>0:
                self.assertFalse(y["simulated_closed_pnl"])
            if y["state"]=="unaccepted":
                self.assertEqual(y["actual_sub_qty"],"")
        self.assertEqual(Counter(y["state"] for y in labels)["unaccepted"],1)

    def test_date_required_and_duplicates_rejected(self):
        x = dict(day="20260702",arm="base",start="20260702",arb_id="ARB-0001")
        self.assertEqual(len(report.index([x,dict(x,day="20260703")])),2)
        with self.assertRaisesRegex(ValueError,"duplicate"):
            report.index([x,x])

    def test_portable_report_detects_changed_labels(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            report.save(root)
            self.assertEqual(report.verify(root)["rounds"],543)
            with (root/"labels.csv").open("a") as f:
                f.write("0")
            with self.assertRaises(ValueError):
                report.verify(root)
