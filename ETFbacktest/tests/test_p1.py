from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from hft_platform import etl
from hft_platform.data import load_day
from hft_platform.fifo import reconstruct
from hft_platform.fifo_audit import evaluate_eligibility
from replay_etf import morning
from test_etl import A, B, DAY, make_day


class TestP1(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.day = self.root / "raw" / DAY
        self.tables = make_day(self.day, optional=False)

    def test_same_ms_ordering_and_u1_stats(self):
        def rows(kind):
            return [r for r in self.tables[kind].to_pylist() if r["wind_code"] == A]

        orders = rows("order")
        trade = rows("trade")[0]
        trade["trade_id"] = 10
        quote = rows("quote")[-1]
        quote["ts"] = trade["ts"]
        orders[0]["order_type"] = "0"
        orders[1]["order_type"] = "0"
        orders.extend([dict(orders[0], ts=trade["ts"], exchange_order_id=5, price=0),
                       dict(orders[1], ts=trade["ts"], exchange_order_id=15, order_type="2")])
        for kind, records in (("order", orders), ("trade", [trade]), ("quote", [quote])):
            pq.write_table(pa.Table.from_pylist(records), self.day / f"{kind}.parquet")

        cfg = dict(raw_path_template=str(self.day), instrument=A, exchange="SZSE", feed_latency_ns=1)
        for mode, expected_ids in [(None, [5, 10, 15]), ("natural", [5, 10, 15]),
                                   ("order_first", [5, 15, 10]), ("trade_first", [10, 5, 15])]:
            for fifo in (False, True):
                with self.subTest(mode=mode, fifo=fifo):
                    config = dict(cfg, same_ms_order=mode) if mode else cfg
                    events, stats = load_day(config, self.root, DAY, fifo=fifo)
                    self.assertEqual(stats["same_ms_order"], mode or "natural")
                    self.assertEqual(stats["order_type_counts"], {"0": 3, "2": 1})
                    self.assertEqual(stats["special_orders"], 2)
                    self.assertEqual([e.kind for e in events], ["trade", "quote"]
                                     if mode == "trade_first" else ["quote", "trade"])
                    if fifo:
                        self.assertEqual([h[1] for h in stats["_fifo"][0]], [1, 2, *expected_ids])
        with self.assertRaisesRegex(ValueError, "Unsupported same_ms_order: unknown"):
            load_day(dict(cfg, same_ms_order="unknown"), self.root, DAY)

    def test_evaluate_eligibility_fifo_and_legacy(self):
        audit = dict(continuous=102, final_special_order=2, final_aligned=97,
                     final_confirmed_later=2, final_unresolved=1)
        days = {DAY: {"fifo_audit": audit}}
        ok, detail = evaluate_eligibility(days, has_fifo=True)
        self.assertTrue(ok)
        self.assertEqual(detail, dict(mode="fifo_audit", min_fifo_ratio=0.99, days={
            DAY: dict(evaluable=100, reproduced=99, ratio=0.99, final_special_order=2,
                      final_unresolved=1, eligible=True)}))
        days["below"] = {"fifo_audit": dict(audit, final_confirmed_later=1)}
        self.assertFalse(evaluate_eligibility(days, has_fifo=True)[0])
        self.assertTrue(evaluate_eligibility(days, has_fifo=True, min_fifo_ratio=0.98)[0])
        for stats in ({}, {"fifo_audit": dict(continuous=2, final_special_order=2)}):
            ok, detail = evaluate_eligibility({DAY: stats}, has_fifo=True)
            self.assertFalse(ok)
            self.assertEqual(detail["days"][DAY]["ratio"], 0.0)
        self.assertFalse(evaluate_eligibility({}, has_fifo=True)[0])
        legacy = {DAY: dict(intraday_checked=2, intraday_matched=2)}
        ok, detail = evaluate_eligibility(legacy, has_fifo=False)
        self.assertTrue(ok)
        self.assertEqual(detail["mode"], "snapshot_intraday")
        for stats in ({}, dict(intraday_checked=0, intraday_matched=0),
                      dict(intraday_checked=2, intraday_matched=1)):
            ok, detail = evaluate_eligibility(dict(legacy, bad=stats), has_fifo=False)
            self.assertFalse(ok)
            self.assertFalse(detail["days"]["bad"]["eligible"])

    def test_unified_path_resolution_replay_and_fifo(self):
        root = self.root / "layouts"
        (root / DAY).mkdir(parents=True)
        # Add higher-priority layouts successively. Distinct values expose wrong precedence.
        for layout, size in [("{table}.parquet", 101), ("{date}/{table}.parquet", 102),
                             ("{date}-{table}", 103)]:
            for kind, table in self.tables.items():
                rows = table.to_pylist()
                for row in rows:
                    row["ts"] = row["ts"].replace(hour=9)
                    if kind == "order":
                        row["volume"] = size
                    if kind == "quote":
                        row["bid_volume_1"] = size
                path = root / layout.format(date=DAY, table=kind)
                pq.write_table(pa.Table.from_pylist(rows), path)
            with self.subTest(layout=layout):
                book = reconstruct(root, DAY, A)
                self.assertEqual(book.stats["submitted_qty"], 2 * size)
                self.assertEqual(book.stats["trade_qty"], 45)
                frame = morning(root, DAY, A, "quote")
                self.assertEqual(frame["bid_volume_1"].tolist(), [size, size])
        for reader in (lambda: morning(self.root, DAY, A, "quote"),
                       lambda: reconstruct(self.root, DAY, A)):
            with self.assertRaisesRegex(FileNotFoundError, DAY):
                reader()

    def test_etl_continue_on_error(self):
        rows = self.tables["trade"].to_pylist()
        rows[0]["bid_order_id"] = 999
        pq.write_table(pa.Table.from_pylist(rows), self.day / "trade.parquet")
        next_day = "20260902"
        make_day(self.day.parent / next_day)
        output = self.root / "split"
        args = ["--input", str(self.day.parent), "--output", str(output), "--symbols", f"{A},{B}"]
        with self.assertRaisesRegex(ValueError, "order balance violation"):
            etl.main(args)
        for expected in ("wrote 1, skipped 0", "wrote 0, skipped 1"):
            report = StringIO()
            with redirect_stdout(report):
                self.assertEqual(etl.main([*args, "--continue-on-error"]), 0)
            self.assertIn(f"FAILED {DAY} {A}: {A} {DAY}: order balance violation for 999", report.getvalue())
            self.assertIn(f"{DAY}: {expected}", report.getvalue())
            self.assertIn("Total failures: 1", report.getvalue())
        self.assertFalse((output / A / DAY / "manifest.json").exists())
        for symbol, date in ((B, DAY), (A, next_day), (B, next_day)):
            manifest = json.loads((output / symbol / date / "manifest.json").read_text())
            self.assertTrue(manifest["reconciliation"]["verified"])
            self.assertEqual(manifest["status"], "ok")
