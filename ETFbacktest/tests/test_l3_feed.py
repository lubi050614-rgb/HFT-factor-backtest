import unittest
from dataclasses import replace
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from hft_platform.data import Market
from hft_platform.engine import Session
from hft_platform.fifo import HistoricalBook, build_l3_market_events
from hft_platform.ledger import Portfolio
from hft_platform.runner import read, run
from hft_platform.strategy import BaseStrategy
from sample_day import generate


NS = 10**9
MS = 10**6
OPEN = 5400 * NS
ROOT = Path(__file__).resolve().parents[1]


def order(ts, oid, side, price, kind="0"):
    return ts, oid, "order", dict(exchange_order_id=oid, order_code=side, order_type=kind,
                                  price=price, volume=100)


def execution(ts, tid, bid, ask, qty):
    return ts, tid, "trade", dict(trade_id=tid, bid_order_id=bid, ask_order_id=ask, volume=qty,
                                  trade_code="0" if bid and ask else "C", bs_flag="S", price=10000)


def opening():
    return [order(OPEN, 1, "B", 10000), order(OPEN, 2, "S", 10010)]


class L3FeedTests(unittest.TestCase):
    def test_zero_lookahead_prefix_invariance(self):
        t = OPEN + MS
        prefix = opening() + [execution(t, 3, 1, 2, 10), execution(t, 4, 1, 2, 15)]
        expected = build_l3_market_events(prefix)
        self.assertEqual(expected[1:], [
            Market(t, t+MS, "quote", (((1., 75),), ((1.001, 75),))),
            Market(t, t+MS, "trade", ("S", 1., 10), False, 3),
            Market(t, t+MS, "trade", ("S", 1., 15), False, 4)])
        for price, qty in ((9990, 5), (10010, 70)):
            history = prefix + [order(t+MS, 5, "B", price), execution(t+MS, 6, 5, 2, qty)]
            self.assertEqual([e for e in build_l3_market_events(iter(history)) if e.exch <= t], expected)

    def test_l10_matches_historical_book_and_suppresses_noop_quotes(self):
        rows = [order(OPEN, i+1, "B", 10000-i) for i in range(11)]
        rows += [order(OPEN, 12+i, "S", 10010+i) for i in range(11)]
        rows += [execution(OPEN+MS, 23, 11, 0, 50), execution(OPEN+2*MS, 24, 1, 12, 100)]
        events = build_l3_market_events(rows)
        quotes = {e.exch: e.value for e in events if e.kind == "quote"}
        self.assertEqual([e.exch for e in events if e.kind == "quote"], [OPEN, OPEN+2*MS])
        book = HistoricalBook()
        for ts, burst in groupby(rows, key=lambda r: r[0]):
            for _, _, kind, row in burst:
                book.apply(kind, row)
            expected = tuple(tuple((p/10000, q) for p, q in book.ladder(side, 10)) for side in ("B", "S"))
            self.assertEqual(quotes.get(ts, quotes[OPEN]), expected)
        shallow = build_l3_market_events(rows, depth_levels=1)
        self.assertEqual(shallow[0].value, tuple(side[:1] for side in quotes[OPEN]))

    def test_special_order_invalidates_and_recovers(self):
        for kind, price in (("1", 10000), ("0", 0)):
            with self.subTest(kind=kind, price=price):
                rows = opening() + [order(OPEN+MS, 3, "B", price, kind),
                                    execution(OPEN+2*MS, 4, 3, 2, 25),
                                    execution(OPEN+3*MS, 5, 3, 0, 75)]
                events = build_l3_market_events(rows)
                self.assertEqual([e.kind for e in events], ["quote", "invalid", "trade", "quote"])
                self.assertEqual(events[1], Market(OPEN+MS, OPEN+2*MS, "invalid", (), True))
                self.assertEqual(events[-1], Market(OPEN+3*MS, OPEN+4*MS, "quote",
                                                    (((1., 100),), ((1.001, 75),))))
                startup = [opening()[0], order(OPEN+MS, 2, "S", price, kind),
                           order(OPEN+2*MS, 3, "S", 10010), execution(OPEN+3*MS, 4, 0, 2, 100)]
                self.assertEqual([e.kind for e in build_l3_market_events(startup)], ["invalid", "quote"])

    def test_crossed_and_one_sided_transitions(self):
        rows = opening() + [order(OPEN+MS, 3, "B", 10010), execution(OPEN+2*MS, 4, 3, 0, 100),
                            execution(OPEN+3*MS, 5, 0, 2, 100), order(OPEN+4*MS, 6, "S", 10010)]
        events = build_l3_market_events(rows)
        self.assertEqual([e.kind for e in events], ["quote", "invalid", "quote", "invalid", "quote"])
        self.assertEqual(events[0].value, events[-1].value)

    def test_session_boundaries_and_feed_latency(self):
        for exchange, close in (("SZSE", 53820), ("CFFEX", 54000)):
            local_seconds = [34199, 34200, 41399, 41400, 46799, 46800, close-1, close]
            times = [(s-28800)*NS for s in local_seconds]
            rows = [order(times[0], 1, "B", 10000), order(times[0], 2, "S", 10010)]
            rows += [execution(t, 3+i, 1, 2, 1) for i, t in enumerate(times)]
            events = build_l3_market_events(rows, exchange=exchange, feed_latency_ns=0)
            self.assertEqual([e.exch for e in events if e.kind == "invalid"], [times[i] for i in (0, 3, 7)])
            for kind in ("quote", "trade"):
                self.assertEqual([e.exch for e in events if e.kind == kind], [times[i] for i in (1, 2, 5, 6)])
            self.assertEqual(events[1].value[0][0][1], 98)
            for lag in (0, MS//2, MS, 2*MS, 5*MS, 10*MS):
                self.assertEqual(build_l3_market_events(rows, exchange=exchange, feed_latency_ns=lag),
                                 [replace(e, local=e.exch+lag) for e in events])
        with self.assertRaises(ValueError):
            build_l3_market_events([], feed_latency_ns=-1)

    def test_strategy_sees_burst_only_on_local_delivery(self):
        observations = []

        class Observer(BaseStrategy):
            def on_market(self, ctx, depth, trades):
                observations.append((ctx.now, depth[0][0][1], trades))
                return ()

        history = opening() + [execution(OPEN+MS, 3, 1, 2, 20)]
        events = build_l3_market_events(history, feed_latency_ns=5*MS)
        Session(events, Portfolio(10000), Observer(), read(ROOT/"configs/rules/instruments.yaml")[0],
                dict(model="historical_fifo", entry_latency_ns=MS, resp_latency_ns=MS, equity_grid_ns=MS),
                read(ROOT/"configs/risk/default.yaml"), history=history).run()
        self.assertEqual(observations, [(OPEN+5*MS, 100, ()), (OPEN+6*MS, 80, ()),
                                        (OPEN+6*MS, 80, (("S", 1., 20),))])

    def test_runner_quote_source_l3_book_integration(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            generate(base)
            # The synthetic snapshots show 2.000/2.001. Give the FIFO book a distinct midpoint.
            for kind in ("order", "trade"):
                path = base / ("20250611-" + kind)
                table = pq.read_table(path)
                if kind == "order":
                    for name, vals in (("order_code", ["B", "S"]), ("order_type", ["0", "0"]),
                                       ("price", [10000, 10010])):
                        table = table.append_column(name, pa.array(vals))
                else:
                    table = table.append_column("trade_id", pa.array([3]))
                    table = table.set_column(table.schema.get_field_index("price"), "price", pa.array([10000]))
                pq.write_table(table, path)
            cfg = read(ROOT/"configs/runs/example.yaml")
            cfg["data"].update(quote_source="l3_book", raw_path_template=str(base), cache_dir="cache")
            del cfg["data"]["feed_latency_ns"]
            cfg["execution"].update(queue_models=["historical_fifo"], rules_path=str(ROOT/"configs/rules/instruments.yaml"))
            cfg["risk_guard"]["config_path"] = str(ROOT/"configs/risk/default.yaml")
            cfg["output"]["dir"] = "out"
            config_path = base/"run.yaml"
            config_path.write_text(yaml.safe_dump(cfg))
            out = run(config_path)
            self.assertEqual(read(out/"summary.json")["models"]["historical_fifo"]["reconciliation_difference"], 0)
            self.assertEqual(pq.read_table(out/"equity_curve.parquet")["mark"][-1].as_py(), 1.0005)
