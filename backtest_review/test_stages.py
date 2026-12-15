"""No market files are opened. Compare cheap screening against direct strategy decisions."""
from dataclasses import replace
from decimal import Decimal as D
from types import SimpleNamespace
from unittest import TestCase

from arbbench import grid
from arbbench.sell import Routed
from backtest_review.replay_stages import Replay, Scan, screened
from hft_platform.arb import (ArbRiskConfig, ArbRiskGuard, CreationRedemptionEngine,
                              FeeSchedule, MultiAssetPortfolio)
from test_arb_m3 import ETF, STOCK, PCF, quote, simulate


class StageScreenTest(TestCase):
    def test_screened_reports_match_direct_replay(self):
        config = SimpleNamespace(fees={"cr_fixed_fee":".1"},cross_market_create_cash=True,
                                 cross_market_redeem_cash=True,max_cash_ratio_enforce=True)
        fees = FeeSchedule(**config.fees)
        params = dict(min_premium_bps=1,min_discount_bps=1)
        for tape in ([quote(ETF,"1.1","1.11"), quote(STOCK,"9.99","10"),
                      quote(STOCK,"10","10.01",102), quote(ETF,"1.09","1.10",150)],
                     [quote(ETF,".89",".9"), quote(STOCK,"10","10.01",qty=40),
                      quote(STOCK,"9.9","9.91",142,qty=60)]):
            raw,_ = Scan(exit_mode="legacy",**params).scan(tape,PCF,config)
            for mode in ("legacy","strict","residual"):
                with self.subTest(mode=mode, price=tape[0].payload.best_bid):
                    st = Routed("original",exit_mode=mode,**params)
                    st.candidates = screened(raw,mode,fees)
                    actual = Replay(tape,PCF,MultiAssetPortfolio(10000),
                                    CreationRedemptionEngine(single_market_settlement_days=0),
                                    st,fees,ArbRiskGuard(ArbRiskConfig(msg_fee=D(".01"))),
                                    entry_latency_ns=5,resp_latency_ns=5,cr_latency_ns=5,
                                    equity_grid_ns=10).run()
                    direct = simulate(tape,exit_mode=mode,**params)
                    self.assertEqual(actual.orders_log,direct.orders_log)
                    self.assertEqual(actual.trades_log,direct.trades_log)
                    self.assertEqual(actual.equity_curve,direct.equity_curve)
                    self.assertEqual(st.round_triggers,direct.strategy.round_triggers)
                    self.assertEqual([(e.direction,e.status,e.reason) for e in actual.cr_events_log],
                                     [(e.direction,e.status,e.reason) for e in direct.cr_events_log])

    def test_screen_matches_direct_for_stale_and_partial_exits(self):
        pc = replace(PCF,components=(replace(PCF.components[0],shares=1000),),nav_per_basket=D(10000))
        cfg = SimpleNamespace(fees={},cross_market_create_cash=True,cross_market_redeem_cash=True,
                              max_cash_ratio_enforce=True)
        params = dict(min_premium_bps=1,min_discount_bps=1,stale_ns=100)
        tape = [quote(STOCK,"10","10.01",100,qty=100),
                quote(ETF,"9.89","9.9",102),quote(ETF,"9.90","9.91",201),
                quote(STOCK,"10","10.01",203),quote(ETF,"10.2","10.3",204)]
        original,_ = Scan(exit_mode="legacy",**params).scan(tape,pc,cfg)
        self.assertNotIn(id(tape[2]),original)
        self.assertIn(id(tape[1]),original)
        self.assertIn(id(tape[-1]),original)
        for mode in ("strict","legacy","residual"):
            actual = screened(original,mode,FeeSchedule())
            direct,_ = grid.Scan(exit_mode=mode,**params).scan(tape,pc,cfg)
            self.assertEqual(actual.keys(),direct.keys())
            for key in direct:
                for x,y in zip(actual[key],direct[key],strict=True):
                    self.assertEqual((x.ts,x.premium,x.total,x.numerator,x.legs),
                                     (y.ts,y.premium,y.total,y.numerator,y.legs))
                    self.assertEqual(min(x.expiry.values()),min(y.expiry.values()))

