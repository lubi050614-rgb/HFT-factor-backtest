"""Causal capture tests on fabricated books, independent of NAS."""
from dataclasses import replace
from decimal import Decimal as D
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
import pyarrow.parquet as pq
from backtest_review import opportunity as op, opportunity_run as run, opportunity_report as report, phase_stream
from backtest_review.phase_policy import Strategy, Signals
from backtest_review.test_phase import OPTIONS, params, tape, STOCK, MS
from hft_platform.arb import MultiAssetPortfolio, SubstituteFlag


def paired(events, **settings):
    capital = settings.pop("capital",run.CAPITAL)
    allow = settings.pop("allow",False)
    opts = dict(OPTIONS,**settings)
    def make(mode):
        args = list(params(MultiAssetPortfolio(capital),Strategy(mode,False,opts)))
        if allow:
            c, = args[0].components
            args[0] = replace(args[0],components=(replace(c,substitute_flag=SubstituteFlag.ALLOW),))
        return op.AuditSession([],*args,etf_mode="l3_fifo")
    ctl,live = [[make(a) for a in ("base","dynamic")] for _ in range(2)]
    with TemporaryDirectory() as tmp:
        paths = [Path(tmp)/n for n in ("market","account")]
        m = op.Writer(paths[0],op.MARKET.split()+[s+k for s in ("p_","d_") for k in op.LEG.split()])
        a = op.Writer(paths[1],op.DECISIONS.split())
        try:
            ref = Signals(ctl,opts)
            obs = op.Watch(live,opts,m,a)
            phase_stream.run(ctl+live,events,lambda e:(ref.deliver(e),obs.deliver(e)))
        finally:
            m.close()
            a.close()
        for c,l in zip(ctl,live):
            x,y = [run.ph.account(s,MultiAssetPortfolio(capital),capital) for s in (c,l)]
            run.audit(c,l,x,y)
            run.detail(obs,l.strategy.arm,l,y)
        return tuple(pq.read_table(p).to_pylist() for p in paths)


class TestOpportunities(unittest.TestCase):
    def test_episode_id_and_reentry(self):
        group = op.Episodes()
        self.assertEqual([group.step(t,on,10) for t,on in
                          [(1,True),(1,True),(3,False),(3,True),(14,True)]],[1,1,0,2,3])
        group.decision("base","opened")
        group.step(16,True,10)
        group.decision("base","opened")
        self.assertEqual(group.summary()["taken"],{"base":1})

    def test_both_directions_and_cooldown(self):
        for premium in (False,True):
            m,a = paired(tape(premium=premium))
            self.assertEqual(len(m),4)
            self.assertEqual({r["direction"] for r in a},{op.SIDES[premium]})
            self.assertEqual([r["seq"] for r in m],[1,2,3,4])
            self.assertTrue(any(r["reason"] in ("busy","cooldown") for r in a))
            for r in a:
                self.assertEqual(r["ts"],m[r["seq"]-1]["ts"])
                self.assertEqual(bool(r["arb_id"]),r["reason"]=="opened")
                self.assertEqual(r["episode"],1)
            if not premium:
                self.assertTrue(any(r["reason"]=="debit" for r in a))

    def test_same_market_different_account(self):
        events = tape()
        high,x = paired(events)
        low,y = paired(events,capital=100)
        self.assertEqual(high,low)
        self.assertIn("opened",{r["reason"] for r in x})
        self.assertEqual({r["reason"] for r in y},{"power"})
        self.assertTrue(all(not r["arb_id"] for r in y))

    def test_cutoff_and_cap_do_not_suppress_tape(self):
        for k,v,reason in [("max_daily_rounds",0,"round_cap"),("close_cutoff_hhmmss",90000,"cutoff")]:
            m,a = paired(tape(),**{k:v})
            self.assertTrue(a)
            self.assertEqual({x["reason"] for x in a},{reason})
            self.assertEqual(m[-1]["d_band"],"above")

    def test_stale_and_insufficient_etf(self):
        m,a = paired(tape(size=900))
        self.assertFalse(a)
        self.assertEqual(m[-1]["d_band"],"etf_short")
        self.assertEqual(m[-1]["d_etf_qty"],900)
        m,a = paired(tape(),stale_ns=300*MS)
        self.assertEqual(m[-1]["d_band"],"stale_etf")
        self.assertEqual({r["seq"] for r in a},{2})

    def test_partial_exit_is_not_immediate_edge(self):
        events = tape()
        for j in range(2,len(events)):
            e = events[j]
            events[j] = replace(e,payload=replace(e.payload,bids=((D(10),50),)))
        m,a = paired(events)
        self.assertGreater(m[-1]["d_edge"],0)
        self.assertLess(m[-1]["d_immediate"],0)
        self.assertEqual(m[-1]["d_short_qty"],50)

    def test_optional_substitution_is_separate(self):
        events = tape(premium=True)
        for j in range(2,len(events)):
            e = events[j]
            events[j] = replace(e,payload=replace(e.payload,asks=()))
        m,a = paired(events,allow=True)
        self.assertEqual(m[-1]["p_sub_qty"],100)
        self.assertEqual(m[-1]["p_new_sub"],1000)
        self.assertEqual({r["reason"] for r in a},{"cash_ratio"})

    def test_old_exposure_never_uses_final_cost_or_future_price(self):
        item = NS(kind="CREATE_CASH_SUB",symbol=STOCK,settled=False,announced_amount=None,shares=10)
        session = NS(portfolio=NS(pending_settlements=[item]),strategy=NS(stale_ns=10))
        book = NS(mark_price=D("12.5"),exch_ts=1,valid=True)
        ctx = NS(now=10,market={STOCK:book})
        self.assertEqual(op.old_exposure(session,ctx),(125,0))
        ctx.now=12
        self.assertEqual(op.old_exposure(session,ctx),(None,1))
        item.announced_amount=D(77)
        self.assertEqual(op.old_exposure(session,ctx),(0,0))

    def test_archive_round_trip(self):
        counts = report.verify()
        self.assertEqual(counts,dict(days=32,accounts=54,opens=543,callbacks=27292058,decisions=752887))
        eps = [r for r in report.read(report.OUT,"episodes")
               if r["arm"]!="dynamic" and int(r["before_cutoff"])]
        self.assertEqual(len(eps),5703)
        self.assertEqual(sum(int(r["opens"])>0 for r in eps),254)
        self.assertEqual(sum(int(r["opens"]) for r in eps),256)
        self.assertEqual(sum(not int(r["opens"]) and r["first_reason"] in ("power","full_reserve")
                             for r in eps),4390)

    def test_timestamp_join_does_not_assign_pnl_to_missed_quotes(self):
        episodes = report.read(report.OUT,"episodes")
        self.assertFalse(set(report.POST).intersection(episodes[0]))
        for e in episodes:
            self.assertEqual(bool(e["opened_at"]),int(e["opens"])>0)
