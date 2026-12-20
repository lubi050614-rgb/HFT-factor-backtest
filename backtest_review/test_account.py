"""Synthetic delayed decisions and independent accounting checks."""
from dataclasses import replace
from decimal import Decimal as D
from unittest import TestCase

from backtest_review import account_report as ar, account_run as run
from backtest_review.test_phase import (MS, OPTIONS, START, MultiAssetPortfolio,
                                         params, stream, tape, simulate)


def replay(events,capital=10_000_000):
    sessions = []
    for name in run.ARMS:
        st = run.Entry(name,OPTIONS)
        st.session = run.Session([],*params(MultiAssetPortfolio(capital),st),etf_mode="l3_fifo")
        sessions.append(st.session)
    scan = run.Feed(sessions,OPTIONS)
    for s in sessions:
        s.strategy.feed = scan
    stream.run(sessions,events,scan.deliver)
    return dict(zip(run.ARMS,sessions))


def changed_quote(lag):
    events = tape(premium=True)[:3]
    e = events[-1]
    ts = START+lag
    q = replace(e.payload,exch_ts=ts,local_ts=ts+MS,bids=((D("11"),100),),asks=((D("11.1"),100),))
    events.append(replace(e,exch_ts=ts,local_ts=ts+MS,payload=q))
    return events


class ReplayTests(TestCase):
    def test_original_unchanged(self):
        for b in (True,False):
            actual = replay(tape(premium=b))
            expected = simulate(tape(premium=b))["base"]
            self.assertEqual(expected.trades_log,actual["base"].trades_log)
            self.assertEqual(expected.orders_log,actual["base"].orders_log)
            for arm,s in actual.items():
                for x in s.strategy.links.values():
                    self.assertEqual(x["send"]-x["trigger"],0 if arm in ("base","gap") else MS)

    def test_equal_wait_different_decision(self):
        sessions = replay(changed_quote(0))
        self.assertEqual(sessions["delay"].strategy.daily_rounds,1)
        self.assertEqual(sessions["fresh"].strategy.daily_rounds,0)
        self.assertEqual(sessions["fresh"].strategy.stats["declined"],1)
        self.assertFalse(sessions["fresh"].orders_log)
        self.assertFalse(sessions["fresh"].strategy.round_triggers)

    def test_no_future_market_at_deadline(self):
        for lag in (MS,2*MS):
            sessions = replay(changed_quote(lag))
            self.assertEqual(sessions["fresh"].strategy.daily_rounds,1)
            self.assertEqual(sessions["fresh"].orders_log,sessions["delay"].orders_log)

    def test_gap_only_changes_discount(self):
        events = tape()[:3]
        events[-1] = replace(events[-1],payload=replace(events[-1].payload,bids=((D(10),50),)))
        sessions = replay(events)
        for arm in run.ARMS:
            self.assertEqual(sessions[arm].strategy.daily_rounds,int("gap" not in arm))
        s = replay(tape(premium=True))
        self.assertEqual(s["fresh_gap"].orders_log,s["fresh"].orders_log)

    def test_reserve_only_on_private_view(self):
        sessions = replay(tape()[:3],1_000_001)
        self.assertEqual(sessions["fresh"].strategy.daily_rounds,1)
        self.assertEqual(sessions["fresh_cash"].strategy.daily_rounds,0)
        self.assertEqual(sessions["fresh_cash"].portfolio.cash_available,1_000_001)


class ReportingTests(TestCase):
    def test_exact_match_precedes_nearest_and_no_reuse(self):
        def r(n,t,b=False):
            return dict(seq=n,trigger=t,side=b)
        left = [r(1,10),r(2,10),r(3,13),r(4,3*10**9),r(5,21,True)]
        right = [r(2,10),r(6,12),r(7,10**9+10),r(8,3*10**9,True)]
        self.assertEqual(ar.align(left,right),dict(exact=1,shifted=2,added=2,missed=1))
        with self.assertRaisesRegex(ValueError,"clock drift"):
            ar.align([r(1,10)],[r(1,11)])

    def test_drawdown_or_concentration_disqualifies(self):
        from collections import Counter
        chunks = [Counter(start=str(i),day=str(i),pnl=p) for i,p in enumerate((4,6))]
        a = Counter(pnl=10,reference=2,fee_stress=3)
        def compare():
            return ar.contrast(a,Counter(),chunks,chunks)["screen"]
        self.assertTrue(compare())
        a["drawdown"]=1
        self.assertFalse(compare())
        a["drawdown"]=0
        chunks[0]["pnl"],chunks[1]["pnl"] = -1,11
        self.assertFalse(compare())

class ArchiveTests(TestCase):
    def test_all_accounts(self):
        result = ar.process()
        self.assertEqual(len(result["daily"]),192)
        self.assertEqual(len(result["blocks"]),48)
        self.assertEqual(len(result["opens"]),sum(t["rounds"] for t in result["totals"]))
        totals = {r["arm"]:r for r in result["totals"]}
        self.assertEqual(totals["base"]["pnl"],D("777842.26659674"))
        self.assertEqual(totals["base"]["extras"],9)
        self.assertEqual(totals["delay"]["extras"],9)
        self.assertEqual(totals["fresh"]["extras"],0)
        self.assertEqual(totals["fresh_gap"]["left_300"],D("3514117"))
        self.assertFalse(any(r["screen"] for r in result["comparisons"]))
        for row in result["comparisons"]:
            self.assertEqual(row["pnl"],sum(row[k] for k in ("inventory","announced","substitutions","new_rounds")))
            common = row["exact"]+row["shifted"]
            self.assertEqual(row["added"]+common,totals[row["arm"]]["rounds"])
            self.assertEqual(row["missed"]+common,totals[row["ref"]]["rounds"])

    def test_corrupt_clock_and_prior_rejected(self):
        import json
        data = json.loads((ar.OUT/"replay.json").read_text(encoding="utf8"))
        first = data["days"]["20260702"]["fresh"]["opens"][0]
        first["send"] = first["trigger"]
        with self.assertRaisesRegex(ValueError,"latency"):
            ar.accounts(data)
        data["protocol"] = "modified"
        with self.assertRaisesRegex(ValueError,"protocol"):
            ar.accounts(data)

    def test_page_rebuild(self):
        from backtest_review.account_view import render
        self.assertEqual((ar.OUT/"index.html").read_bytes(),render().encode())
