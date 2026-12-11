"""Exercise the splitter through both the library and the public command lines."""
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from hft_platform import etl
from hft_platform.data import load_day


DAY = "20260901"
A, B, OTHER = "159915.SZ", "159516.SZ", "510300.SH"
REPO = Path(__file__).resolve().parents[1]


def make_day(directory, optional=True):
    directory.mkdir(parents=True)
    start = datetime(2026, 9, 1, 1, 30)
    tables = {}
    for kind in ("order", "trade", "quote"):
        rows = []
        # Two mixed groups followed by an out-of-range group.
        for i, symbol in [(0, A), (0, B), (1, A), (1, B), (0, OTHER), (1, OTHER)]:
            ts = start + timedelta(milliseconds=2*i + (kind == "trade")*5)
            row = dict(wind_code=symbol, ts=ts)
            if kind == "order":
                row.update(exchange_order_id=i+1, order_code=["B", "S"][i], order_type="2",
                           price=20000+10*i, volume=100, order_no=-1)
            elif kind == "trade":
                row.update(trade_id=i+3, trade_code=["0", "C"][i], bs_flag="B",
                           price=20000, volume=[45, 55][i], ask_order_id=2,
                           bid_order_id=[1, 0][i], order_code="unused")
            else:
                row.update(price=20000, volume=45, amount=90, trade_count=i, acc_volume=45*i,
                           acc_amount=90*i, open=20000, high=20010, low=19990, pre_close=20000)
                for side, price in (("bid", 20000), ("ask", 20010)):
                    for j in range(1, 11):
                        row[f"{side}_price_{j}"] = price if j == 1 else 0
                        row[f"{side}_volume_{j}"] = 100 if j == 1 else 0
                row.update(iopv=-1, bs_flag="unused", avg_ask_price=0)
            if optional:
                row.update(local_ts=ts+timedelta(microseconds=1), seq=i, channel=4,
                           halted=False, limit_up=0, limit_down=0)
            rows.append(row)
        table = pa.Table.from_pylist(rows)
        n = table.schema.get_field_index("volume")
        table = table.set_column(n, "volume", table["volume"].cast(pa.int32()))
        tables[kind] = table
        pq.write_table(table, directory / f"{kind}.parquet", row_group_size=2)
    return tables


class TestETL(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.day = self.root / "raw" / DAY
        self.output = self.root / "out"
        self.tables = make_day(self.day)

    def split(self, symbols=(A, B), **kwargs):
        return etl.split_day(self.day, DAY, symbols, self.output, **kwargs)

    def test_split_metadata_manifest_and_loader_equivalence(self):
        manifests = self.split()
        self.assertEqual([m["symbol"] for m in manifests], [A, B])
        projected = self.root / "projected"
        projected.mkdir()
        for symbol, manifest in zip((A, B), manifests):
            dest = self.output / symbol / DAY
            self.assertEqual(json.loads((dest / "manifest.json").read_text()), manifest)
            self.assertEqual((manifest["date"], manifest["status"], manifest["price_scale"],
                              manifest["unit_note"]), (DAY, "ok", 10000, "inferred_shares_and_cny"))
            self.assertEqual(manifest["reconciliation"], dict(
                orders=2, prints=1, cancels=1, trade_volume=45, cancel_volume=55,
                last_quote_acc_volume=45, last_quote_trade_count=1, verified=True))
            for kind, table in self.tables.items():
                path = dest / f"{kind}.parquet"
                actual = pq.read_table(path)
                columns = [c for c in table.column_names if c not in
                           ({"order": {"order_no"}, "trade": {"order_code"},
                             "quote": {"iopv", "bs_flag", "avg_ask_price"}}[kind])]
                self.assertCountEqual(actual.column_names, columns)
                projection = table.select(actual.column_names)
                self.assertTrue(actual.equals(projection.filter(pa.compute.equal(table["wind_code"], symbol))))
                self.assertEqual(actual.schema.metadata, {
                    b"source_date": DAY.encode(), b"symbol": symbol.encode(), b"table": kind.encode(),
                    b"price_scale": b"10000", b"unit_note": b"inferred_shares_and_cny"})
                self.assertEqual(manifest["files"][kind], dict(rows=2, bytes=path.stat().st_size))
                pq.write_table(projection, projected / path.name)
            cfg = dict(instrument=symbol, exchange="SZSE", feed_latency_ns=10)
            for fifo in (False, True):
                def load(template):
                    return load_day(dict(cfg, raw_path_template=str(template)), self.root, DAY, fifo=fifo)
                result = load(self.output / symbol / "{ymd}")
                self.assertEqual(result, load(projected))
                events, stats = load(self.day)
                self.assertEqual(events, result[0])
                self.assertEqual(stats, result[1])

    def test_single_pass_and_statistics_fallback(self):
        for statistics in (True, False):
            for kind, table in self.tables.items():
                pq.write_table(table, self.day / f"{kind}.parquet", row_group_size=2,
                               write_statistics=statistics)
            original = pq.ParquetFile
            reads = []

            class CountingFile(original):
                def __init__(self, path):
                    super().__init__(path)
                    self.source = Path(path).suffix == ".parquet"

                def read_row_group(self, i, columns=None):
                    if self.source:
                        reads.append((i, tuple(columns)))
                    return super().read_row_group(i, columns=columns)

            with patch.object(etl.pq, "ParquetFile", CountingFile):
                self.split(skip_existing=False)
            expected = [(rg, tuple(cols + etl.OPTIONAL)) for cols in etl.REQUIRED.values()
                        for rg in range(2 if statistics else 3)]
            self.assertEqual(reads, expected)

    def test_skip_repair_and_overwrite(self):
        self.split((A,))
        self.assertEqual([m["symbol"] for m in self.split((A, B, B))], [B])
        with patch.object(pq, "ParquetFile", side_effect=AssertionError("unexpected scan")):
            self.assertEqual(self.split(), [])
        dest = self.output / A / DAY
        for bad in ("{", "[]", '{"status":"partial"}'):
            (dest / "manifest.json").write_text(bad)
            self.assertEqual([m["symbol"] for m in self.split()], [A])
        (dest / "trade.parquet").unlink()
        self.assertEqual([m["symbol"] for m in self.split()], [A])
        self.assertEqual(len(self.split(skip_existing=False)), 2)

    def test_failed_overwrite_preserves_output_and_cleans_parts(self):
        self.split((A,))
        dest = self.output / A / DAY
        before = {p.name: p.read_bytes() for p in dest.iterdir()}
        for kind, column, value, message in [
                ("trade", "bid_order_id", 999, "balance"),
                ("trade", "volume", 101, "balance"),
                ("quote", "acc_volume", 46, "end-of-day"),
                ("quote", "trade_count", 2, "end-of-day")]:
            with self.subTest(column=column):
                table = self.tables[kind]
                values = table[column].to_pylist()
                values[2] = value
                bad = table.set_column(table.schema.get_field_index(column), column,
                                       pa.array(values, type=table[column].type))
                path = self.day / f"{kind}.parquet"
                pq.write_table(bad, path)
                with self.assertRaisesRegex(ValueError, message):
                    self.split((A,), skip_existing=False)
                self.assertEqual(before, {p.name: p.read_bytes() for p in dest.iterdir()})
                pq.write_table(table, path)
        with self.assertRaisesRegex(ValueError, "No order rows"):
            self.split(("159999.SZ",))
        self.assertEqual(list(self.output.rglob("*.part")), [])
        pq.write_table(self.tables["quote"].drop(["open"]), self.day / "quote.parquet")
        with self.assertRaisesRegex(ValueError, "missing columns.*open"):
            self.split((B,))
        self.assertFalse((self.output / B / DAY / "manifest.json").exists())
        self.assertEqual(list(self.output.rglob("*.part")), [])

    def test_no_verify_and_missing_optional_columns(self):
        directory = self.root / "minimal"
        tables = make_day(directory, optional=False)
        quotes = tables["quote"]
        quotes = quotes.set_column(quotes.schema.get_field_index("trade_count"), "trade_count",
                                   pa.array([99]*len(quotes)))
        pq.write_table(quotes, directory / "quote.parquet")
        manifest, = etl.split_day(directory, DAY, [A], self.output, verify=False)
        summary = manifest["reconciliation"]
        self.assertFalse(summary["verified"])
        self.assertEqual((summary["prints"], summary["last_quote_trade_count"]), (1, 99))
        for kind in tables:
            schema = pq.read_schema(self.output / A / DAY / f"{kind}.parquet")
            self.assertFalse(set(etl.OPTIONAL).intersection(schema.names))

    def test_discovery_layouts_and_dates(self):
        raw = self.day.parent
        second = "20260902"
        for kind, table in self.tables.items():
            pq.write_table(table, raw / f"{second}-{kind}")
        self.assertEqual(etl.discover_days(raw), [(DAY, self.day), (second, raw)])
        self.assertEqual(etl.discover_days(raw, ["2026-09-02"]), [(second, raw)])
        self.assertEqual(etl.discover_days(self.day), [(DAY, self.day)])
        self.assertEqual(len(etl.split_day(raw, second, [A], self.output)), 1)
        direct = self.day.rename(raw / "arbitrary-name")
        self.assertEqual(etl.discover_days(direct), [(DAY, direct)])
        with self.assertRaisesRegex(ValueError, "Missing requested"):
            etl.discover_days(raw, ["20260903"])

    def test_top_etfs_cumulative_maxima_and_tiebreak(self):
        self.assertEqual([r["wind_code"] for r in etl.discover_top_sz_etfs(self.day, DAY, 5)], [A, B])
        rows = [(A, 100, 20, 3), (B, 300, 40, 3), ("510300.SH", 999, 999, 99),
                ("159001.SH", 999, 999, 99), ("15901.SZ", 999, 999, 99)]
        # Force a second streaming batch where A's counters are lower.
        rows = [rows[0]] * 65536 + rows[1:] + [(A, 1, 50, 1)]
        cols = dict(zip(("wind_code", "acc_amount", "acc_volume", "trade_count"), zip(*rows)))
        pq.write_table(pa.table(cols), self.day / "quote.parquet")
        self.assertEqual(etl.discover_top_sz_etfs(self.day, DAY, 2), [
            dict(wind_code=B, rows=1, acc_amount=300, acc_volume=40, trade_count=3),
            dict(wind_code=A, rows=65537, acc_amount=100, acc_volume=50, trade_count=3)])

    def test_command_lines(self):
        args = ["--input", str(self.day.parent), "--output", str(self.output),
                "--symbols", B, "--top-sz-etf", "2", "--dates", "2026-09-01",
                "--compression", "zstd"]
        for entry, extra, expected in [
                (["-m", "hft_platform.etl"], [], "wrote 2, skipped 0"),
                ([str(REPO / "tools/split_etf_data.py")], [], "wrote 0, skipped 2"),
                ([str(REPO / "tools/split_etf_data.py")], ["--overwrite", "--no-verify"],
                 "wrote 2, skipped 0")]:
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
            proc = subprocess.run([sys.executable, *entry, *args, *extra], env=env,
                                  capture_output=True, text=True, check=True)
            self.assertIn(expected, proc.stdout)
        with pq.ParquetFile(self.output / A / DAY / "order.parquet") as pf:
            self.assertEqual(pf.metadata.row_group(0).column(0).compression, "ZSTD")


if __name__ == "__main__":
    unittest.main()
