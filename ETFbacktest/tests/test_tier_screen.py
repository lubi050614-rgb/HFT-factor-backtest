import tempfile
import unittest
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

from tools.benchmark_tiers import GRID, available_days, summarize


class TierScreenTests(unittest.TestCase):
    def test_incomplete_day_excluded(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for date in ("20260105","20260106"):
                dest = root/"202601"/date
                dest.mkdir(parents=True)
                for name in ("quote","order","trade"):
                    pq.write_table(pa.table({"x":[1]}),dest/(name+".parquet"))
            (dest/"trade.parquet").write_bytes(b"PAR1")
            ready,unavailable = available_days(root)
            self.assertEqual([p.name for p in ready],["20260105"])
            self.assertIn("20260106",unavailable)

    def test_ties_and_shared_cost(self):
        rows = [dict(offset=o,ttl=t,robust=0,fast=i,robust_s=2) for i,(o,t) in enumerate(GRID)]
        report = summarize([dict(rows=rows,common_s=10,fast_s=1)])
        cutoff = report["cutoffs"][0]
        self.assertEqual(report["full_s"],28)
        self.assertEqual(cutoff["pipeline_s"],17)
        self.assertEqual(len(cutoff["tie_inclusive_missed"]),6)
