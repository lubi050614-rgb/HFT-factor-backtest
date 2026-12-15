"""Audit counterexamples as permanent regressions."""
from dataclasses import replace
from datetime import datetime
from decimal import Decimal as D
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
import pyarrow as pa
import pyarrow.parquet as pq

from hft_platform.arb import (
    ArbRiskGuard, ArbRiskConfig, ArbSession, AssetOrderIntent, BaseArbStrategy,
    BasketOrderIntent, CreateIntent, CreationRedemptionEngine, HybridMatcher,
    InstantArbStrategy, MarketView, MultiAssetPortfolio, load_basket_events,
)
from test_arb_m2 import A, B, ETF, FEES, SINGLE, STOCK, OPTION, event, live, quote


def clock(t):
    return int(datetime.fromisoformat("2026-09-01T" + t + "+08:00").timestamp()) * 10**9


class Safety(unittest.TestCase):
    def test_missing_l3_never_sweeps_l2(self):
        with TemporaryDirectory() as tmp:
            pq.write_table(pa.table(dict(ts=[20260901100100000], wind_code=[ETF])),
                           Path(tmp)/"basket_quotes.parquet")
            with self.assertRaisesRegex(ValueError, "L3"):
                load_basket_events(tmp, SINGLE, etf_mode="l3_fifo")
        m = HybridMatcher(ETF, "l3_fifo")
        m.on_market_exchange(event(quote(ETF)))
        self.assertEqual(m.on_order_arrival(live(symbol=ETF), 120), ("REJECTED", []))

    def test_exchange_clock_and_price_cage(self):
        for end in ("11:30:00", "14:57:00", "15:00:00"):
            ts = clock(end)
            m = HybridMatcher(ETF)
            m.on_market_exchange(event(quote(ts=ts-2)))
            for t in (ts, ts+1):
                self.assertEqual(m.on_order_arrival(live(), t), ("REJECTED", []))
        for limit, symbol, is_etf in [(1000000,ETF,True), (300000,A,False)]:
            validate = HybridMatcher.validate_against_book
            self.assertIsNone(validate(quote(symbol),is_etf,"BUY",10,limit,"LIMIT",0))
            self.assertTrue(validate(quote(symbol),is_etf,"BUY",10,limit+100,"LIMIT",0))
        self.assertEqual(validate(quote(),False,"BUY",11,100,"LIMIT",0),"price_cage")

    def test_arrival_boundaries_and_delayed_cr_confirmation(self):
        for start in ("09:30:00","13:00:00"):
            t = clock(start)
            m = HybridMatcher(ETF)
            m.on_market_exchange(event(quote(ts=t)))
            self.assertEqual(m.on_order_arrival(live(),t-1)[0],"REJECTED")
            self.assertEqual(m.on_order_arrival(live(),t)[0],"FILLED")
        t = clock("11:30:00")
        m = HybridMatcher(ETF)
        m.on_market_exchange(event(quote(ts=t-10)))
        self.assertEqual(m.on_order_arrival(live(tif="LIMIT",price="9.99"),t-1)[0],"ACCEPTED")
        self.assertFalse(m.on_cancel_arrival(1,t))
        self.assertEqual(m.on_order_arrival(live(2),clock("13:00:00"))[0],"REJECTED")
        self.assertTrue(m.on_cancel_arrival(1,clock("13:00:00")))
        class Apply(BaseArbStrategy):
            def on_market(self,ctx,e):
                if e.exch_ts == t-10:
                    return CreateIntent(ETF,1)
                self.before = ctx.portfolio.get_bucket(ETF).total()
            def on_cr_event(self,ctx,e):
                self.after = ctx.portfolio.get_bucket(ETF).total()
        for arrival in (t-1,t,t+1):
            p = MultiAssetPortfolio(5000)
            p.seed_position(A,100)
            st = Apply()
            tape = [event(quote(ETF,ts=t-11,delay=0))]+[event(quote(ts=x,delay=0)) for x in (t-10,t+2)]
            s = ArbSession(tape, SINGLE,p,
                CreationRedemptionEngine(),st,FEES,ArbRiskGuard(),cr_latency_ns=arrival-t+10,
                cr_report_latency_ns=8).run()
            cr, = s.cr_events_log
            self.assertEqual((cr.arrival_ts,cr.ts),(arrival,arrival+8))
            self.assertEqual((st.before,st.after),(0,1000 if arrival<t else 0))
            self.assertEqual(cr.status,"ACCEPTED" if arrival<t else "REJECTED")

    def test_known_payables_block_reuse_before_due(self):
        p = MultiAssetPortfolio(1004)
        p.seed_position(A,100)
        cr = CreationRedemptionEngine()
        cr.create(p,SINGLE,1,{},1,FEES)
        cr.apply_pcf(p,replace(SINGLE,trade_date="2026-09-02",pre_date=SINGLE.trade_date,
                               actual_cash_component=D(100)))
        self.assertEqual((p.cash_available,p.known_topups,p.buying_power),(1002,98,904))
        self.assertFalse(p.reserve_order(1,A,False,"BUY",10,100,FEES))
        cr.settle_end_of_day(p,SINGLE,{},"20260903")
        self.assertEqual((p.cash_available,p.known_topups,p.buying_power),(904,0,904))

    def test_gross_limit_permits_unwind_and_caps_one_sided_fills(self):
        p = MultiAssetPortfolio(10000)
        p.seed_position(A,100)
        v = MarketView()
        v.update(quote())
        g = ArbRiskGuard(ArbRiskConfig(max_gross_notional=D(1000)))
        sale = AssetOrderIntent(A,"SELL",10,100)
        self.assertIsNone(g.check_budget(p,v,[sale]))
        self.assertEqual(g.check_budget(p,v,[sale,AssetOrderIntent(A,"BUY",10,100)]),
                         "max_gross_notional")

    def test_cross_product_both_directions_and_ratio_base(self):
        remote = replace(OPTION,is_cross_market=True,exchange="SSE",symbol="600001.SH")
        pc = replace(SINGLE,components=(remote,),nav_per_basket=D(2000),max_cash_ratio=D(".5"),
                     summary_cash_row=dict(fixed_cash_substitute=D(1100),redeem_cash_substitute=D(700)))
        for method in ("create","redeem"):
            def submit(pcf=pc,**options):
                p = MultiAssetPortfolio(5000)
                p.seed_position(ETF,1000)
                cr = CreationRedemptionEngine(enforce_redeem_ratio=True,redeem_discount=".3",**options)
                return getattr(cr,method)(p,pcf,1,{remote.symbol:D(10)},1,FEES)
            for gap in (-1,0,1):
                e = submit(replace(pc,nav_per_basket=D(2000+2*gap)))
                self.assertEqual(e.status,"REJECTED" if gap<0 else "ACCEPTED")
                self.assertEqual(e.terms_status,"SUMMARY_MATCH")
            self.assertEqual(submit(ratio_denominator="basket_reference").reason,"max_cash_ratio_exceeded")
            self.assertEqual(submit(ratio_scope="local").cash_ratio_amount,0)
            self.assertEqual(submit(replace(pc,summary_cash_row={})).terms_status,"UNVERIFIED")
            wrong = dict(fixed_cash_substitute=D(1),redeem_cash_substitute=D(2))
            self.assertEqual(submit(replace(pc,summary_cash_row=wrong)).reason,"remote_cash_mismatch")

    def test_interval_and_symmetric_haircut(self):
        m = HybridMatcher(ETF,l2_queue_model="strict",l2_sweep_fill_ratio=D(".7"))
        m.on_market_exchange(event(quote(ts=0,trade_count=0,acc_volume=0)))
        m.on_order_arrival(live(price="9.99",tif="LIMIT"),2999999999)
        self.assertFalse(m.on_market_exchange(event(quote(ts=3000000000,trade_count=1,acc_volume=200))))
        for i,side in enumerate(("BUY","SELL"),2):
            _,fills=m.on_order_arrival(live(i,side=side,price="10.01" if i==2 else "9.99"),3000000001)
            self.assertEqual(sum(f.qty for f in fills),70)

    def test_basket_hard_cap_no_partial_send(self):
        class Pair(BaseArbStrategy):
            def on_market(self,ctx,e):
                return BasketOrderIntent((AssetOrderIntent(A,"BUY",10.01,100),)*2)
        s=ArbSession([event(quote())],SINGLE,MultiAssetPortfolio(5000),CreationRedemptionEngine(),
                     Pair(),FEES,ArbRiskGuard(ArbRiskConfig(max_unhedged_notional=D(1500)))).run()
        self.assertEqual(s.risk_guard.orders,0)
        self.assertEqual([r.reason for r in s.orders_log],["max_unhedged_notional"]*2)

    def test_substitution_needs_confirmation_and_has_delta(self):
        p=MultiAssetPortfolio(5000)
        pcf=replace(SINGLE,components=(OPTION,),nav_per_basket=D(2000))
        cr=CreationRedemptionEngine()
        e=cr.create(p,pcf,1,{B:D(10)},1,FEES)
        p.apply_fill(ETF,True,"SELL",1,1000,FEES)
        v=MarketView()
        v.update(quote(B))
        self.assertEqual(ArbRiskGuard().signed_notional(p,pcf,v),-1000)
        before=p.total_equity({B:12})
        cr.settle_end_of_day(p,pcf,{B:D(12)},"20260904")
        item=p.pending_settlements[-1]
        self.assertFalse(item.settled)
        self.assertEqual(p.total_equity({B:12}),before)
        cr.confirm_substitution(p,e.cr_id,B,1150,"20260904","20260907")
        self.assertEqual(ArbRiskGuard().signed_notional(p,pcf,v),0)
        self.assertEqual(p.total_equity({B:13}),before+50)
        cr.settle_end_of_day(p,pcf,{},"20260907")
        self.assertTrue(item.settled)
        self.assertEqual(p.total_equity({B:13}),before+50)

    def test_funding_shortfall_is_a_liability(self):
        p=MultiAssetPortfolio(2)
        p.seed_position(A,100)
        cr=CreationRedemptionEngine()
        cr.create(p,SINGLE,1,{},1,FEES)
        cr.apply_pcf(p,replace(SINGLE,trade_date="2026-09-02",pre_date=SINGLE.trade_date))
        cr.settle_end_of_day(p,SINGLE,{},"20260903")
        self.assertEqual((p.cash_available,p.funding_shortfall,p.total_cash()),(0,1,-1))
        p.check_invariants()

    def test_strict_exit_and_marked_residual(self):
        ctx=type("Context",(),{"fee_schedule":FEES})()
        c=replace(STOCK,shares=1000)
        self.assertIsNone(InstantArbStrategy(exit_mode="strict")._stock(ctx,c,quote(),False))
        leg=InstantArbStrategy(exit_mode="residual",residual_haircut_bps=100)._stock(ctx,c,quote(),False)
        self.assertEqual((leg.executable_qty,leg.executable_value,leg.residual_qty),(100,999,900))
        self.assertLess(leg.value,9990)
