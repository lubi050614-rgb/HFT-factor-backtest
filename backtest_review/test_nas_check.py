"""Offline checks only. No historical market files or SSH access needed."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.parquet as pq

from ETFbacktest.tests.test_etl import make_day
from backtest_review import nas_check as probe


class NasCheck(unittest.TestCase):
    def test_offline_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            day = root / "source" / probe.DAY
            for kind, table in make_day(day).items():
                ts = table["ts"].cast(pa.timestamp("us", tz="Asia/Shanghai"))
                table = table.set_column(table.schema.get_field_index("ts"), "ts", ts)
                if kind == "quote":
                    for name in ("total_bid_volume", "total_ask_volume"):
                        table = table.append_column(name, pa.array([100] * table.num_rows))
                pq.write_table(table, day / (kind + ".parquet"))
            result = probe.verify_day(day, root / "run")
            self.assertEqual(result["panel_rows"], 2)
            self.assertEqual(result["replay"]["bbo_matched"], 2)
            self.assertEqual(result["replay"]["engine_trades"], 1)
            self.assertEqual(result["replay"]["engine_volume"], 45)
            self.assertTrue(result["audit"]["reconciliation"]["verified"])

    def test_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "probe.zip"
            probe.pack(path)
            with ZipFile(path) as z:
                self.assertIsNone(z.testzip())
                self.assertIn("hft_autofactor/etfbacktest_ingest.py", z.namelist())
                self.assertFalse(any(n.endswith(".parquet") for n in z.namelist()))

    def test_lock_blocks_dispatch_before_ssh(self):
        with patch("arbbench.protocol.locks", return_value={probe.DAY}), \
                patch("subprocess.check_output") as command:
            with self.assertRaisesRegex(ValueError, "unauthorized"):
                probe.dispatch("etf-srv", None)
            command.assert_not_called()
