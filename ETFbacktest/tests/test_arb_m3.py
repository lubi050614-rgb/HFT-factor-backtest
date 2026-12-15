"""Synthetic intraday and multi-day acceptance tests for the arbitrage runner."""

from dataclasses import replace
from datetime import datetime, timedelta
from decimal import Decimal as D
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import unittest

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from pydantic import ValidationError

from hft_platform import cli
from hft_platform.arb import (
    ArbRiskConfig, ArbRiskGuard, ArbRunConfig, ArbSession, CreationRedemptionEngine, FeeSchedule,
    InstantArbStrategy, MarketEvent, MultiAssetPortfolio, PCFComponent, PCFSnapshot, QuoteBook,
    SubstituteFlag, analyze_round_trips, compare_iopv_accuracy, load_arb_strategy, run_arb,
)

ETF, STOCK, REMOTE = "159915.SZ", "300001.SZ", "600001.SH"
LOCAL = PCFComponent(STOCK, "SZSE", 100, SubstituteFlag.FORBID, False)
CROSS = PCFComponent(REMOTE, "SSE", 100, SubstituteFlag.ALLOW, True, D(".1"))
PCF = PCFSnapshot(ETF, "SZSE", "2026-09-01", 1000, D(2), D(3), D(".8"), D(1000), (LOCAL,))
ENTRY = "hft_platform.arb.strategy:InstantArbStrategy"


def quote(symbol, bid, ask, ts=100, qty=1000, **kwargs):
    bids = ((D(bid), qty),) if bid else ()
    asks = ((D(ask), qty),) if ask else ()
    book = QuoteBook(symbol, ts, ts, bids, asks, D(bid or ask), D(bid or ask), **kwargs)
    return MarketEvent(ts, ts, symbol, "quote", book)


def simulate(events, pcf=PCF, **params):
    strategy = load_arb_strategy(dict(entry_point=ENTRY, params=params))
    return ArbSession(
        events, pcf, MultiAssetPortfolio(10000), CreationRedemptionEngine(single_market_settlement_days=0),
        strategy, FeeSchedule(cr_fixed_fee=".1"), ArbRiskGuard(ArbRiskConfig(msg_fee=D(".01"))),
        entry_latency_ns=5, resp_latency_ns=5, cr_latency_ns=5, equity_grid_ns=10,
    ).run()


class TestRounds(unittest.TestCase):
    def check_identity(self, session):
        rows = analyze_round_trips(session)
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertIsInstance(r["net_pnl"], D)
        self.assertEqual(r["net_pnl"], r["etf_cash_flow"] + r["stock_cash_flow"] + r["cr_cash_flow"]
                         + r["settlement_cash_flow"] + r["residual_mark_value"] - r["fees_and_tax"])
        self.assertEqual(r["net_pnl"], r["theoretical_edge"] - r["etf_slippage"] - r["basket_slippage"]
                         + r["cash_sub_pnl"] + r["legging_pnl"] - r["fees_and_tax"])
        self.assertEqual(r["net_pnl"], session.equity_curve[-1]["equity"] - 10000)
        return r

    def test_premium_tags_price_changes_and_cooldown(self):
        s = simulate([quote(ETF, "1.1", "1.11"), quote(STOCK, "9.99", "10"),
                      quote(STOCK, "10", "10.01", 102), quote(ETF, "1.09", "1.1", 112),
                      quote(ETF, "1.09", "1.1", 150)])
        self.assertEqual(s.strategy.state, "IDLE")
        self.assertEqual([t["tag"] for t in s.trades_log], ["ARB-0001:BASKET_BUY", "ARB-0001:ETF_SELL"])
        self.assertEqual([e.tag for e in s.cr_events_log], ["ARB-0001:CREATE"])
        self.assertTrue(all(o["tag"].startswith("ARB-0001:") for o in s.orders_log))
        self.assertEqual(s.strategy.round_triggers["ARB-0001"]["etf_price"], D("1.10"))
        r = self.check_identity(s)
        self.assertEqual(r["direction"], "PREMIUM")
        self.assertEqual((r["theoretical_edge"], r["basket_slippage"], r["etf_slippage"],
                          r["cash_sub_pnl"], r["legging_pnl"]), (98, 1, 10, 0, 0))

    def test_discount_partial_fill_chase_and_mark(self):
        events = [quote(ETF, ".89", ".9"), quote(STOCK, "10", "10.01", qty=40),
                  quote(STOCK, "9.9", "9.91", 142, qty=60)]
        s = simulate(events, exit_mode="legacy")
        self.assertEqual(s.strategy.state, "IDLE")
        self.assertEqual([e.tag for e in s.cr_events_log], ["ARB-0001:REDEEM"])
        self.assertEqual([(t["tag"], t["qty"]) for t in s.trades_log],
                         [("ARB-0001:ETF_BUY", 1000), ("ARB-0001:BASKET_SELL", 40), ("ARB-0001:CHASE", 60)])
        r = self.check_identity(s)
        self.assertEqual(r["direction"], "DISCOUNT")
        self.assertEqual((r["theoretical_edge"], r["legging_pnl"], r["cash_sub_pnl"]), (102, -6, 0))
        self.assertEqual(s.portfolio.fees["stamp_duty"], D("994") * D(".0005"))
        r = self.check_identity(simulate(events[:2], exit_mode="legacy"))
        self.assertEqual(r["residual_mark_value"], D("602.3"))
        self.assertEqual(r["pending_value"], 2)
        self.assertEqual(r["legging_pnl"], D(".3"))

    def test_partial_hedge_uses_exact_trigger_ladder(self):
        pcf = replace(PCF, components=(replace(LOCAL, shares=300),))
        book = quote(STOCK, "10", "10.01")
        ladder = ((D(10), 100), (D("9.99"), 200))
        opening = replace(book, payload=replace(book.payload, bids=ladder))
        s = simulate([quote(ETF, "2.5", "2.6"), opening, quote(STOCK, "10", "10.01", 102, qty=80)], pcf)
        r = self.check_identity(s)
        self.assertEqual(r["basket_slippage"], 0)
        self.assertEqual(r["legging_pnl"], D("3.1"))

    def test_cash_only_creation_and_pending_valuation(self):
        pcf = replace(PCF, components=(CROSS,), max_cash_ratio=D(1))
        events = [quote(ETF, "1.1", "1.11"), quote(REMOTE, "9.99", "10.01")]
        s = simulate(events, pcf)
        self.assertEqual([t["tag"] for t in s.trades_log], ["ARB-0001:ETF_SELL"])
        r = self.check_identity(s)
        self.assertEqual((r["pending_value"], r["cr_cash_flow"], r["cash_sub_pnl"]),
                         (D("98.9"), D("-1100.9"), 0))
        self.assertFalse(simulate(events, pcf, allow_cash_sub=False).cr_events_log)

    def test_limit_up_cash_sub_and_capped_ioc(self):
        optional = replace(LOCAL, symbol="300002.SZ", substitute_flag=SubstituteFlag.ALLOW,
                           premium_ratio=D(".1"))
        pcf = replace(PCF, components=(LOCAL, optional), nav_per_basket=D(2000))
        events = [quote(ETF, "2.1", "2.11", limit_down=D("2.099")),
                  quote(STOCK, "9.99", "10", limit_up=D("10.01")),
                  quote(optional.symbol, "10", None, limit_up=D(10))]
        s = simulate(events, pcf)
        self.assertEqual([o["price"] for o in s.orders_log if o["status"] == "PENDING_NEW"],
                         [D("10.01"), D("2.099")])
        self.assertEqual(s.cr_events_log[0].sub_deposit_frozen, 1100)
        self.assertEqual(self.check_identity(s)["cash_sub_pnl"], 0)
        self.assertFalse(simulate(events, replace(pcf, max_cash_ratio=D(".4"))).orders_log)
        self.assertFalse(simulate(events, pcf, allow_cash_sub=False).orders_log)

    def test_etf_sell_chase_and_daily_limit(self):
        events = [quote(ETF, "1.1", "1.11"), quote(STOCK, "9.99", "10"),
                  quote(ETF, "1.1", "1.11", 112, qty=400),
                  quote(ETF, "1.09", "1.1", 129), quote(ETF, "1.12", "1.13", 180)]
        s = simulate(events, cooldown_ns=0, max_daily_rounds=1)
        self.assertEqual(s.strategy.state, "IDLE")
        self.assertEqual([o["qty"] for o in s.trades_log], [100, 400, 600])
        self.assertEqual(s.trades_log[-1]["tag"], "ARB-0001:CHASE")
        self.assertEqual(self.check_identity(s)["legging_pnl"], -6)

    def test_cash_sub_on_partial_opening(self):
        local = replace(LOCAL, shares=300, substitute_flag=SubstituteFlag.ALLOW)
        pcf = replace(PCF, components=(local,), nav_per_basket=D(3000))
        events = [quote(ETF, "3.1", "3.11"), quote(STOCK, "9.99", "10"),
                  quote(STOCK, "9.99", "10", 102, qty=80)]
        s = simulate(events, pcf)
        self.assertEqual(s.cr_events_log[0].cash_substitutions[STOCK]["shares"], 220)
        r = self.check_identity(s)
        self.assertEqual((r["cash_sub_pnl"], r["basket_slippage"], r["legging_pnl"]), (D("1.1"), 0, 0))

    def test_no_duplicate_or_partial_opening_cr(self):
        events = [quote(ETF, ".89", ".90"), quote(STOCK, "10", "10.01"),
                  quote(ETF, ".89", ".90", 102, qty=500)]
        s = simulate(events)
        self.assertFalse(s.cr_events_log)
        self.assertEqual(s.strategy.state, "IDLE")
        self.assertEqual(self.check_identity(s)["residual_mark_value"], D("447.5"))
        self.assertFalse(simulate(events, enable_discount=False).trades_log)
        self.assertFalse(simulate(events, close_cutoff_hhmmss=80000).trades_log)
        self.assertFalse(simulate(events, max_daily_rounds=0).trades_log)
        self.assertFalse(simulate([events[0], quote(STOCK, "10", "10.01", 120)], stale_ns=5).trades_log)

    def test_iopv_skips_incomplete_and_zero(self):
        events = [quote(ETF, "1", "1.01", iopv=D(1)), quote(STOCK, "9.99", "10.01"),
                  quote(ETF, "1", "1.01", 110, iopv=D(0)), quote(ETF, "1", "1.01", 120, iopv=D(1)),
                  quote(ETF, "1", "1.01", 130, iopv=D("1.002"))]
        stats = compare_iopv_accuracy(iter(events), PCF)
        self.assertEqual(stats, dict(samples=2, mean_diff_bps=10, median_abs_diff_bps=10,
                                     p95_abs_diff_bps=19, max_abs_diff_bps=20))
        self.assertEqual(compare_iopv_accuracy(events, PCF, 1)["mean_diff_bps"], 20)
        self.assertIsNone(compare_iopv_accuracy([], PCF)["mean_diff_bps"])
        invalid = quote(STOCK, "9.99", "10.01", valid=False)
        self.assertEqual(compare_iopv_accuracy([invalid, events[-1]], PCF)["samples"], 0)


class TestArbRun(unittest.TestCase):
    def setup_run(self, root, cross):
        dates = ["2026-09-30", "2026-10-12" if cross else "2026-10-09"]
        calendar = ["2026-09-30", "2026-10-09", "2026-10-12", "2026-10-13", "2026-10-14"]
        pq.write_table(pa.table({"trade_date": calendar}), root / "calendar.parquet")
        for index, day in enumerate(dates):
            folder = root / ETF / day.replace("-", "")
            folder.mkdir(parents=True)
            pcf = replace(PCF, trade_date=day, components=(LOCAL, CROSS) if cross else (LOCAL,),
                          pre_date=dates[0] if index else None,
                          nav_per_basket=D(2000 if cross else 1000))
            (folder / "pcf.json").write_text(json.dumps(pcf.to_dict()), encoding="utf-8")
            start = datetime.fromisoformat(day + "T09:30:00+08:00")
            rows = []
            for symbol in pcf.all_symbols():
                price = 21000 if cross else 11000
                if symbol != ETF:
                    price = 100000 + (index * 1000 if symbol == REMOTE else 0)
                rows.append(dict(ts=start, wind_code=symbol, bid_price_1=price, ask_price_1=price + 100,
                                 bid_volume_1=2000, ask_volume_1=2000, pre_close=price, iopv=0))
            rows.append(dict(rows[0], ts=start + timedelta(seconds=1), iopv=20000 if cross else 10000))
            pq.write_table(pa.Table.from_pylist(rows), folder / "basket_quotes.parquet")
        return dict(
            data=dict(etf_symbol=ETF, dates=dates, basket_dir_template="{symbol}/{ymd}",
                      trading_calendar_path="calendar.parquet"),
            strategy=dict(entry_point=ENTRY, params=dict(max_daily_rounds=1)),
            execution=dict(initial_cash=10000, seed_positions={ETF: 100}, fees=dict(cr_fixed_fee=.1)),
            risk=dict(msg_fee=.01), output=dict(dir="out"),
        )

    def test_holiday_calendar_rollover_and_outputs(self):
        for cross in (False, True):
            with self.subTest(cross=cross), TemporaryDirectory() as tmp:
                root = Path(tmp)
                cfg = self.setup_run(root, cross)
                path = root / "run.yaml"
                path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
                output = run_arb(path)
                self.assertEqual(output.parent, root / "out")
                for name in ("orders", "trades", "cr_events", "round_trips", "equity_curve"):
                    table = pq.read_table(output / f"{name}.parquet")
                    self.assertEqual(set(table["trade_date"].to_pylist()), set(cfg["data"]["dates"]))
                rounds = pq.read_table(output / "round_trips.parquet").to_pylist()
                self.assertEqual([r["arb_id"] for r in rounds], ["ARB-0001", "ARB-0002"])
                self.assertEqual(rounds[0]["cash_sub_pnl"], -11 if cross else -1)
                cr = pq.read_table(output / "cr_events.parquet").to_pylist()
                settlements = json.loads(cr[0]["settlements"])
                self.assertEqual(len(settlements), 2 if cross else 1)
                self.assertEqual(settlements[0]["settled"], cross)
                self.assertTrue(all(x["settle_date"] == "2026-10-12" for x in settlements))
                if cross:
                    self.assertFalse(settlements[1]["settled"])
                    self.assertEqual(settlements[1]["advanced_on"], "2026-10-12")
                self.assertEqual(settlements[0]["announced_amount"], "-3")
                summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
                self.assertEqual(summary["reconciliation_diff"], 0)
                self.assertAlmostEqual(sum(float(r["net_pnl"]) for r in rounds), summary["net_pnl"])
                self.assertEqual(summary["settlements"], 1 if cross else 0)
                self.assertEqual(summary["payment_events"], 2 if cross else 0)
                self.assertEqual(summary["pending_settlements"], 3 if cross else 2)
                self.assertEqual(summary["unannounced_components"], 1)
                first, last = pq.read_table(output / "cash_attribution.parquet").to_pylist()
                self.assertEqual(first["restated_net_pnl"], first["asof_net_pnl"] - 1)
                self.assertEqual(last["announcement_pnl"], -1)
                self.assertIsNone(last["restated_net_pnl"])
                self.assertEqual(last["unannounced"], 1)
                self.assertEqual(summary["residual_positions"], {})
                self.assertEqual(summary["iopv_stats"]["samples"], 2)
                self.assertEqual(len(summary["config_hash"]), 64)
                report = (output / "report.md").read_text(encoding="utf-8")
                for label in ("IOPV", "ARB-0001", "印花税", "资金权益勾稽", "通过"):
                    self.assertIn(label, report)

    def test_clearing_only_and_actual_cost_do_not_leak(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = self.setup_run(root,True)
            cfg["data"].update(dates=["2026-09-30"],settlement_dates=["2026-10-09","2026-10-12","2026-10-13"])
            path = root / "run.yaml"
            path.write_text(yaml.safe_dump(cfg),encoding="utf8")
            pcf = root/ETF/"20261012"/"pcf.json"
            publication = root/ETF/"20261009"/"pcf.json"
            publication.parent.mkdir()
            publication.write_text(json.dumps(dict(json.loads(pcf.read_text(encoding="utf8")),
                                                    trade_date="2026-10-09")),encoding="utf8")
            pcf.unlink()
            reports = pcf.with_name("substitution_confirmations.json")
            snapshots = []
            for cost in (1010, 1250):
                reports.write_text(json.dumps([dict(visible_date="2026-10-12",payment_date="2026-10-13",
                    acceptance_no=1,trade_date="2026-09-30",symbol=REMOTE,etf_symbol=ETF,
                    direction="CREATE",shares=100,amount=cost)]),encoding="utf8")
                output = run_arb(path)
                summary = json.loads((output/"summary.json").read_text(encoding="utf8"))
                self.assertEqual(summary["reconciliation_diff"],0)
                self.assertIsNone(summary["annualized_return"])
                self.assertEqual((summary["pending_settlements"],summary["payment_events"]),(0,3))
                self.assertTrue(all(d["orders"]==0 for d in summary["daily"][1:]))
                ledger = pq.read_table(output/"cash_ledger.parquet").to_pylist()
                self.assertEqual(ledger[-1]["paid_on"],"2026-10-13")
                self.assertEqual(ledger[-1]["available_delta"],1100-cost)
                snapshots.append(summary["daily"])
            self.assertEqual(snapshots[0][:2],snapshots[1][:2])
            self.assertAlmostEqual(snapshots[0][-1]["equity"]-snapshots[1][-1]["equity"],240)

    def test_empty_outputs_and_validation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = self.setup_run(root, False)
            for field in ("execution", "output", "data", "strategy", "risk"):
                with self.assertRaises(ValidationError):
                    ArbRunConfig.model_validate({**cfg, field: dict(cfg[field], typo=True)})
            cfg["strategy"]["params"]["max_daily_rounds"] = 0
            cfg["output"].update(save_report=False, check_iopv=False)
            path = root / "run.yaml"
            path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            output = run_arb(path)
            self.assertFalse((output / "report.md").exists())
            self.assertIn("tag", pq.read_schema(output / "orders.parquet").names)
            self.assertEqual(pq.read_table(output / "round_trips.parquet").num_rows, 0)

    def test_skipped_advance_processed_on_due_date_without_reading_a_folder(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = self.setup_run(root,True)
            cfg["data"].update(dates=["2026-09-30"],settlement_dates=["2026-10-13"])
            path = root/"run.yaml"
            path.write_text(yaml.safe_dump(cfg),encoding="utf8")
            output = run_arb(path)
            summary = json.loads((output/"summary.json").read_text(encoding="utf8"))
            self.assertEqual(summary["daily"][1]["trade_date"],"2026-10-12")
            self.assertFalse(summary["daily"][1]["pcf_loaded"])
            self.assertEqual(summary["unannounced_components"],1)
            self.assertFalse(summary["research_checks_passed"])
            self.assertEqual(summary["pending_settlements"],2)
            self.assertEqual(pq.read_table(output/"cash_ledger.parquet")["paid_on"].to_pylist(),["2026-10-12"])

    def test_fifo_iopv_snapshots_do_not_replace_order_book(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = self.setup_run(root, False)
            cfg["data"].update(dates=["2026-09-30"], etf_mode="l3_fifo")
            folder = root / ETF / "20260930"
            orders = [dict(ts=20260930093000000, wind_code=ETF, exchange_order_id=i,
                           order_type="0", order_code=side, price=price, volume=2000)
                      for i, side, price in ((1, "B", 11200), (2, "S", 11300))]
            pq.write_table(pa.Table.from_pylist(orders), folder / "etf_order.parquet")
            trade = dict(ts=20260930093001000, wind_code=ETF, trade_id=3, bid_order_id=1,
                         ask_order_id=2, bs_flag="S", trade_code="0", price=11200, volume=100)
            pq.write_table(pa.Table.from_pylist([trade]), folder / "etf_trade.parquet")
            path = root / "run.yaml"
            path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            output = run_arb(path)
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["iopv_stats"]["samples"], 1)
            self.assertEqual(summary["reconciliation_diff"], 0)
            trades = pq.read_table(output / "trades.parquet").to_pylist()
            self.assertEqual(trades[-1]["price"], D("1.12"))
            self.assertEqual(summary["daily"][0]["coverage"][ETF]["max_gap_ns"],10**9)
            cfg["data"]["max_l3_gap_ns"] = 10**9-1
            path.write_text(yaml.safe_dump(cfg),encoding="utf8")
            with self.assertRaisesRegex(ValueError,"Insufficient L3 coverage"):
                run_arb(path)
            pq.write_table(pa.Table.from_pylist([dict(trade,bid_order_id=42)]), folder/"etf_trade.parquet")
            with self.assertRaisesRegex(ValueError,"Unresolved L3"):
                run_arb(path)

    def test_seed_marks_and_settlement_disabled(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = self.setup_run(root, True)
            cfg["execution"].update(seed_positions={REMOTE: 100}, settle_at_eod=False)
            cfg["output"].update(save_cr_events=False, save_trades=False, save_orders=False)
            path = root / "run.yaml"
            path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            output = run_arb(path)
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["seed_position_pnl"], 10)
            self.assertEqual(summary["settlements"], 0)
            self.assertEqual(summary["pending_settlements"], 4)
            self.assertEqual(summary["reconciliation_diff"], 0)
            self.assertEqual({p.name for p in output.glob("*.parquet")},
                             {"round_trips.parquet", "equity_curve.parquet", "cash_attribution.parquet",
                              "cash_ledger.parquet"})

    def test_cli_dispatch_and_examples(self):
        for command, target in (("run", "hft_platform.cli.run"), ("arb", "hft_platform.arb.runner.run_arb")):
            with patch(target) as runner, patch("sys.argv", ["hft-bt", command, "--config", "x.yaml"]), \
                    patch("builtins.print"):
                cli.main()
                runner.assert_called_once_with("x.yaml")
        for code in ("159915", "159919"):
            path = Path(__file__).resolve().parents[1] / "configs" / "runs" / f"arb_{code}.yaml"
            cfg = ArbRunConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
            self.assertIsInstance(load_arb_strategy(cfg.strategy.model_dump()), InstantArbStrategy)


if __name__ == "__main__":
    unittest.main()
