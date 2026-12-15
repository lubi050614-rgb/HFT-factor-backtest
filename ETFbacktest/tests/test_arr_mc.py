import unittest

import numpy as np

from hft_platform.arr_mc import (NS, estimate_day_arr, formula_daily_pnl, ground_truth,
                                 simulate_vectorized_mc, spearman)
from hft_platform.data import Market


def synthetic():
    start = 5580*NS  # 09:33 Shanghai
    def depth(b):
        return (((b,1000),),((round(b+.002,3),1000),))
    events = [Market(start+t*NS,start+t*NS,"quote",depth(b))
              for t,b in ((0,1.),(5,.998),(15,.998),(30,1.01),(45,1.01))]
    history = []
    def add(t,oid,side,price):
        history.append((start+t*NS,oid,"order",dict(exchange_order_id=oid,order_code=side,
                       order_type="0",price=price,volume=100)))
    def trade(t,tid,b,a):
        history.append((start+t*NS,tid,"trade",dict(trade_id=tid,price=10000,volume=100,
                       bid_order_id=b,ask_order_id=a,bs_flag="S",trade_code="0" if a else "C")))
    add(0,1,"B",10000)
    add(0,2,"S",10020)
    add(1,3,"B",10000)
    trade(2,4,1,0)
    add(3,5,"S",10000)
    trade(3,6,3,5)
    return events,history


class ARR(unittest.TestCase):
    def test_mc_unconstrained_converges_to_formula(self):
        # Bernoulli occupancy is 1-exp(-lambda), so the continuous formula
        # lies within sampling error only in a suitably sparse regime.
        p = dict(lam_buy=.002,lam_sell=.003,half_edge_buy=.01,half_edge_sell=.012,
                 as_buy=0.,as_sell=0.,fee_rate=0.,sigma_px=0.,mid_px=2.,qty=100,trading_seconds=600)
        m = simulate_vectorized_mc(**p,n_paths=4000,max_inventory_qty=None)
        tol = 3*m["std_pnl"]/np.sqrt(4000)
        self.assertLess(abs(m["mean_pnl"]-formula_daily_pnl(**p)["daily_pnl"]),tol)

    def test_mc_inventory_cap_reduces_fills_and_bounds_inventory(self):
        p = dict(lam_buy=.8,lam_sell=.01,half_edge_buy=.01,half_edge_sell=.01,as_buy=.001,
                 as_sell=.002,sigma_px=.001,mid_px=2.,qty=100,trading_seconds=100)
        m = simulate_vectorized_mc(**p,max_inventory_qty=500)
        self.assertLessEqual(m["max_abs_inv"],500)
        self.assertGreater(m["blocked_ratio"],0)
        self.assertLess(m["mean_fills"],simulate_vectorized_mc(**p,max_inventory_qty=None)["mean_fills"])

    def test_shadow_arr_estimator_on_synthetic_fifo(self):
        arr = estimate_day_arr(*synthetic())
        b = arr["offsets"][0]["B"]
        self.assertEqual(b["fill_count"],1)
        self.assertEqual(b["lam"],1/3)
        self.assertAlmostEqual(b["half_edge"],.001)
        self.assertAlmostEqual(b["as_px"][5],.002)
        self.assertAlmostEqual(b["half_edge"]-b["as_px"][5],.999-1.)
        self.assertEqual(arr["offsets"][1]["B"]["fill_count"],0)
        self.assertEqual(arr["offsets"][0]["S"]["alive_sec"],15)

    def test_symmetric_mm_ground_truth_pnl_invariance(self):
        rule = dict(type="etf",tick=.001,lot=100,multiplier=1)
        risk = dict(stale_ns=100*NS,max_position=100000,spread_burst_ticks=10,
                    spread_warn_ticks=4,depth_crit_ratio=.1,cooldown_ns=0)
        for base in (500,1000):
            g = ground_truth(*synthetic(),rule,risk,100,0,base_inventory=base)
            self.assertEqual(g["fills"],1)
            self.assertEqual(g["max_abs_net_inv"],100)
            self.assertAlmostEqual(g["daily_pnl"],100*(1.011-1.-.00006))

    def test_rank_ties(self):
        self.assertAlmostEqual(spearman([1,2,2],[0,1,2]),np.sqrt(.75))
        self.assertIsNone(spearman([1,1],[1,2]))

    def test_fifo_stops_buying_at_cap(self):
        # Eight successive prints can fill a new bid. Only the first five
        # may consume inventory headroom. Retain a nonzero ask throughout.
        events, template = synthetic()
        start = events[0].exch
        events = [Market(start+i*15*NS,start+i*15*NS,"quote",events[0].value)
                  for i in range(9)]
        history = [template[1]]
        for i in range(8):
            t = start+i*15*NS
            for delta, key, kind, row in template:
                if key==2:
                    continue
                row = row.copy()
                for field in ("exchange_order_id","trade_id","bid_order_id","ask_order_id"):
                    if row.get(field):
                        row[field] += 10*i
                history.append((t+delta-start,key+10*i,kind,row))
        rule = dict(type="etf",tick=.001,lot=100,multiplier=1)
        risk = dict(stale_ns=100*NS,max_position=100000,spread_burst_ticks=10,
                    spread_warn_ticks=4,depth_crit_ratio=.1,cooldown_ns=0)
        g = ground_truth(events,sorted(history),rule,risk,100,0)
        self.assertEqual(g["fills"],5)
        self.assertEqual(g["max_abs_net_inv"],500)

    def test_window_aligned_formula_and_mc_with_intraday_seasonality(self):
        base = dict(lam_buy=0., lam_sell=0., half_edge_buy=0., half_edge_sell=0.,
                    as_buy=0., as_sell=0., mid_px=2., qty=100, trading_seconds=450,
                    fee_rate=0., sigma_px=0., ttl_s=15)
        regimes = [dict(probes=10, fill_prob_buy=.8, fill_prob_sell=.1, half_edge_buy=.02,
                        half_edge_sell=.01, as_buy=.005, as_sell=.001),
                   dict(probes=20, fill_prob_buy=.1, fill_prob_sell=.6, half_edge_buy=.01,
                        half_edge_sell=.005, as_buy=.002, as_sell=.003)]
        p = dict(base, intraday_regimes=regimes)
        expected = formula_daily_pnl(**p)
        self.assertEqual(expected["expected_fills"], 23)
        self.assertAlmostEqual(expected["daily_pnl"], 16.9)
        mc = simulate_vectorized_mc(**p, max_inventory_qty=None, n_paths=6000)
        self.assertLess(abs(mc["mean_pnl"]-16.9), 4*mc["std_pnl"]/np.sqrt(6000))
        self.assertAlmostEqual(mc["mean_fills"], 23, delta=.15)
        single = dict(base, fill_prob_buy=1., fill_prob_sell=0., as_buy=.001)
        drift = simulate_vectorized_mc(**single, coupled_as=True, n_paths=2, max_inventory_qty=None)
        self.assertAlmostEqual(drift["mean_pnl"], -.001*100*sum(range(1, 31)))

    def test_markov_clustering_increases_inventory_risk(self):
        p = dict(lam_buy=0., lam_sell=0., half_edge_buy=.001, half_edge_sell=.001,
                 as_buy=0., as_sell=0., mid_px=1., qty=100, trading_seconds=1500, sigma_px=0.,
                 ttl_s=15, fill_prob_buy=.2, fill_prob_sell=.2, n_paths=3000)
        clustered = dict(p, markov_buy=(.9, .1), markov_sell=(.9, .1))
        iid = simulate_vectorized_mc(**p, max_inventory_qty=None)
        mc = simulate_vectorized_mc(**clustered, max_inventory_qty=None)
        self.assertAlmostEqual(mc["mean_fills"], 40., delta=1.)
        self.assertGreater(mc["mean_max_abs_inv"], 2*iid["mean_max_abs_inv"])
        self.assertGreater(simulate_vectorized_mc(**clustered, max_inventory_qty=500)["blocked_ratio"],
                           simulate_vectorized_mc(**p, max_inventory_qty=500)["blocked_ratio"])

    def test_microstructure_metrics_eta_gk_and_queue_regimes(self):
        events, history = synthetic()
        start = events[0].exch
        # Two eligible prints in the first window partially fill a 400-share bid.
        def order(sec, oid, side, px, volume):
            history.append((start+sec*NS, oid, "order", dict(exchange_order_id=oid,
                            order_code=side, order_type="0", price=px, volume=volume)))
        for i, (px, sign) in enumerate(((9990, "S"), (9980, "B"), (9990, "B"))):
            sec = (4, 16, 31)[i]
            oid = 10+3*i
            order(sec, oid, "B", px, 100)
            order(sec, oid+1, "S", px, 100)
            history.append((start+sec*NS, oid+2, "trade", dict(trade_id=oid+2, price=px, volume=100,
                            bid_order_id=oid, ask_order_id=oid+1, bs_flag=sign, trade_code="0")))
        order(14, 24, "B", 9950, 10)
        order(29, 25, "B", 9950, 500)
        events.extend([Market(start+60*NS, start+60*NS, "quote", events[0].value)])
        arr = estimate_day_arr(events, sorted(history), qty=400)
        b = arr["offsets"][0]["B"]
        self.assertAlmostEqual(b["eff_lam"], -np.log1p(-.125)/15)
        self.assertEqual((b["p_stay_fill"], b["p_enter_fill"]), (0., 0.))
        self.assertEqual((b["probe_count"], b["filled_qty_sum"], b["full_fill_count"]), (4, 200, 0))
        self.assertEqual(b["fill_prob"], .125)
        lo, hi = b["fill_prob_ci95"]
        self.assertAlmostEqual(lo, .01319, delta=.0001)
        self.assertAlmostEqual(hi, .604227, places=6)
        self.assertEqual([b["queue_regimes"][k]["probes"] for k in ("thin", "balanced", "thick")], [1, 1, 2])
        self.assertEqual(b["queue_regimes"]["balanced"]["fill_prob"], .5)
        self.assertEqual(b["intraday"]["open"]["fill_prob"], .125)
        shifted_events = list(events)
        shifted_events.insert(1, Market(start+4*NS, start+4*NS, "quote", events[1].value))
        shifted = estimate_day_arr(shifted_events, sorted(history), qty=400)["offsets"][0]["B"]
        # Half the shares traded before the 4s mid move, half after.
        self.assertAlmostEqual(shifted["as_px"][5], .002)
        self.assertAlmostEqual(shifted["post_fill_as_px"][5], .001)
        self.assertAlmostEqual(arr["eta"], .5)
        self.assertAlmostEqual(arr["sign_ac1"], .5)
        expected = 1.001*np.log(1.011/.999)/np.sqrt(120)
        self.assertAlmostEqual(arr["sigma_gk_px"], expected)
        self.assertAlmostEqual(arr["intraday_sigma_px"]["close"], expected)

    def test_through_print_with_older_queue_preserves_only_legacy_touch(self):
        events, history = synthetic()
        start = events[0].exch
        # A lower-priced print while the original bid is still resting cannot
        # fill our FIFO order. The original first-touch timer still stops here.
        history = history[:2]
        for oid, side in ((10, "B"), (11, "S")):
            history.append((start+NS, oid, "order", dict(exchange_order_id=oid,
                            order_code=side, order_type="0", price=9990, volume=100)))
        history.append((start+2*NS, 12, "trade", dict(trade_id=12, price=9990, volume=100,
                        bid_order_id=10, ask_order_id=11, bs_flag="S", trade_code="0")))
        b = estimate_day_arr(events[:3], history, qty=100)["offsets"][0]["B"]
        self.assertEqual((b["touch_count"], b["touch_alive_sec"]), (1, 2.))
        self.assertEqual((b["fill_count"], b["alive_sec"], b["filled_qty_sum"]), (0, 15., 0))
        self.assertEqual(b["lam"], 0)
