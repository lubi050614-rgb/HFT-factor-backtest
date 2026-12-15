import unittest
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from pydantic import ValidationError

from hft_platform import fast_engine as fast
from hft_platform.config import RiskConfig
from hft_platform.engine import Session
from hft_platform.fifo import build_l3_market_events
from hft_platform.ledger import Portfolio
from hft_platform.mm_strategy import ASOFIMM
from hft_platform.risk import aggregate_portfolio_compliance
from hft_platform.runner import read, run
from hft_platform.strategy import BaseStrategy, Cancel, OrderIntent
from tests.sample_day import generate
from tests.test_fast_engine import history
from tests.test_fast_strategy import Grid, MS, RISK, RULE, book_history

SECOND = 1_000_000_000
ROOT = Path(__file__).resolve().parents[1]
BUY = OrderIntent("BUY", 1.0, 100)
SELL = OrderIntent("SELL", 1.001, 100)


def make_session(rows, strategy, limits, *, base=500, entry=0, resp=MS, grid=5 * MS):
    events = build_l3_market_events(rows, price_special_orders=True, feed_latency_ns=0)
    cfg = dict(model="historical_fifo", price_special_orders=True, entry_latency_ns=entry,
               resp_latency_ns=resp, equity_grid_ns=grid)
    portfolio = Portfolio(50000)
    portfolio.inventory["BUY", "YD"] = base
    return Session(events, portfolio, strategy, RULE, cfg, dict(RISK, **limits), history=rows)


class RateLimits(unittest.TestCase):
    def test_max_position_includes_inflight_until_cancel_ack(self):
        s = self.direct(max_position=600)
        s.submit([BUY, Cancel(1), BUY])
        self.assertEqual(s.orders_sent,1)
        self.assertEqual(s.history[-1]["reason"],"max_position")

    def direct(self, **risk):
        s = make_session(book_history(), BaseStrategy(), risk)
        s.state = "NORMAL"
        return s

    def test_config_bounds(self):
        for key, value in (("max_msgs_per_sec", 0), ("max_daily_msgs", -1),
                           ("min_orders_for_cancel_ratio", 0), ("max_cancel_ratio", 0),
                           ("max_cancel_ratio", 1.001), ("msg_fee", -0.01)):
            with self.subTest(key=key), self.assertRaises(ValidationError):
                RiskConfig(**RISK, **{key: value})
        self.assertEqual(RiskConfig(**RISK).min_orders_for_cancel_ratio, 200)

    def test_sliding_window_boundary_and_gate_precedence(self):
        s = self.direct(max_msgs_per_sec=2, max_daily_msgs=4, max_cancel_ratio=1,
                        min_orders_for_cancel_ratio=1)
        s.submit([BUY, BUY, Cancel(1), Cancel(1), BUY])
        self.assertEqual(s.history[-1]["reason"], "rate_limit_1s")
        s.now += SECOND - 1
        s.submit([BUY])
        self.assertEqual(s.history[-1]["reason"], "rate_limit_1s")
        s.now += 1
        s.submit([BUY])
        self.assertEqual(s.history[-1]["status"], "PENDING_NEW")
        s.submit([BUY])
        self.assertEqual(s.history[-1]["reason"], "rate_limit_daily")
        self.assertEqual((s.orders_sent, s.cancels_sent, s.peak_1s_msgs, s.rate_limit_rejects),
                         (3, 1, 3, 3))

    def test_daily_exemptions_and_local_validation(self):
        s = self.direct(max_daily_msgs=1)
        s.submit([BUY, BUY, Cancel(1), SELL, OrderIntent("BUY", 1., 99)])
        self.assertEqual([r.get("reason", r["status"]) for r in s.history],
                         ["PENDING_NEW", "rate_limit_daily", "PENDING_CANCEL", "PENDING_NEW", "validation"])
        self.assertEqual((s.orders_sent, s.cancels_sent, s.rate_limit_rejects), (2, 1, 1))

    def test_cancel_ratio_threshold_and_minimum_sample(self):
        s = self.direct(max_cancel_ratio=0.5, min_orders_for_cancel_ratio=2)
        s.submit([BUY, Cancel(1), BUY, BUY, SELL])
        self.assertEqual([r.get("reason", r["status"]) for r in s.history],
                         ["PENDING_NEW", "PENDING_CANCEL", "PENDING_NEW", "cancel_ratio_limit", "PENDING_NEW"])

    def test_audit_fill_reports_exchange_cancels_and_fee(self):
        class Orders(BaseStrategy):
            sent = False

            def on_market(self, ctx, depth, trades):
                if not self.sent:
                    self.sent = True
                    return [OrderIntent("BUY", 1.001, 200, "IOC"), SELL, Cancel(2), SELL]

        def replay(fee):
            return make_session(book_history(), Orders(), {"msg_fee": fee}).run()

        paid, free = replay(0.1), replay(0)
        self.assertEqual(paid.compliance_metrics(), dict(
            orders_sent=3, cancels_sent=1, total_msgs=4, peak_1s_msgs=4,
            cancel_ratio=1/3, fill_to_order_ratio=2/3, rate_limit_rejects=0, msg_fee_total=0.4))
        self.assertEqual(free.p.equity(free.mark, RULE) - paid.p.equity(paid.mark, RULE),
                         Decimal("0.4"))
        self.assertEqual(paid.trades, free.trades)
        self.assertEqual(paid.curve[-1]["equity"], float(paid.p.equity(paid.mark, RULE)))

    def test_compiled_parity_with_each_gate_binding(self):
        for generic in (False, True):
            for reason, limits in (
                ("rate_limit_1s", dict(max_msgs_per_sec=1)),
                ("rate_limit_daily", dict(max_daily_msgs=1)),
                ("cancel_ratio_limit", dict(max_cancel_ratio=0.25)),
            ):
                with self.subTest(generic=generic, reason=reason):
                    risk = dict(max_msgs_per_sec=100, max_daily_msgs=100, max_cancel_ratio=1.,
                                min_orders_for_cancel_ratio=2, msg_fee=0.1)
                    risk.update(limits)
                    rows = book_history() if generic else history()
                    strategy = Grid() if generic else ASOFIMM(
                        100, 500, 500, l5_enabled=True, min_repost_ns=MS)
                    s = make_session(rows, strategy, risk, entry=0 if generic else 3 * MS,
                                     resp=MS if generic else 2 * MS)
                    args = dict(execution=s.cfg, risk=s.risk, feed_latency_ns=0, initial_cash=50000)
                    day = fast.build_fast_day_from_history(rows)
                    if generic:
                        actual = fast.run_fast_strategy(day, fast.jit_multi_level_grid, [100],
                                                       base_inventory=500, **args)
                    else:
                        actual = fast.run_fast_day(day, strategy=strategy, **args)
                    s.run()
                    self.assertIn(reason, [r.get("reason") for r in s.history])
                    self.assertEqual(actual["quotes_sent"], len(s.orders))
                    for key, value in s.compliance_metrics().items():
                        self.assertEqual(actual[key], value, key)
                    self.assertTrue(s.trades)
                    self.assertEqual(actual["trades"], [
                        {k: t.get(k, -1) for k in actual["trades"][0]} for t in s.trades])
                    pnl = s.p.cash - 50000 + (s.p.position - 500) * Decimal(str(s.mark))
                    self.assertEqual(actual["net_pnl"], float(pnl))

    def test_runner_summary_reconciliation(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            generate(base / "data")
            cfg = read(ROOT / "configs/runs/example.yaml")
            cfg["execution"]["rules_path"] = str(ROOT / "configs/rules/instruments.yaml")
            cfg["risk_guard"]["config_path"] = "risk.yaml"
            cfg["data"].update(raw_path_template="data", cache_dir="cache")
            cfg["output"]["dir"] = "out"
            (base / "run.yaml").write_text(yaml.safe_dump(cfg))
            results = []
            for fee in (0, 0.1):
                risk = dict(read(ROOT / "configs/risk/default.yaml"), msg_fee=fee)
                (base / "risk.yaml").write_text(yaml.safe_dump(risk))
                results.append(read(run(base / "run.yaml") / "summary.json")["models"])
            for model, paid in results[1].items():
                free = results[0][model]
                metrics = paid["compliance"]
                self.assertGreater(metrics["orders_sent"], 0)
                self.assertEqual(metrics["msg_fee_total"], metrics["total_msgs"] * 0.1)
                self.assertAlmostEqual(free["net_pnl"] - paid["net_pnl"], metrics["msg_fee_total"])
                self.assertEqual(paid["gross_pnl"], free["gross_pnl"])
                self.assertEqual(paid["reconciliation_difference"], 0)

    def test_portfolio_unsorted_streams_boundaries_and_breaches(self):
        result = aggregate_portfolio_compliance({"A": iter([SECOND, 0]), "B": [SECOND-1, 0], "C": []},
                                                max_1s=3, max_daily=4)
        self.assertEqual(result, dict(daily_total_msgs=4, peak_1s_msgs=3, breached_1s=False,
                                      reached_1s=True, reached_daily=True,
                                      breached_daily=False, per_symbol_msgs={"A": 2, "B": 2, "C": 0}))
        at_limit = aggregate_portfolio_compliance([[0] * 300, (n * SECOND for n in range(1, 19701))])
        self.assertEqual(at_limit["per_symbol_msgs"], {0: 300, 1: 19700})
        self.assertFalse(at_limit["breached_daily"] or at_limit["breached_1s"])
        self.assertTrue(at_limit["reached_daily"] and at_limit["reached_1s"])
        over = aggregate_portfolio_compliance([[0] * 301, (n * SECOND for n in range(1, 19701))])
        self.assertTrue(over["breached_daily"] and over["breached_1s"])
        self.assertEqual(aggregate_portfolio_compliance({})["peak_1s_msgs"], 0)
