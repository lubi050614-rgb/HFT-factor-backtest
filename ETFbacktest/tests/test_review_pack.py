import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from hft_platform.review_pack import build_review_pack


class ReviewPackTests(unittest.TestCase):
    def test_build_review_pack_structure_and_u1_u9_coverage(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root/"mm_v2_ablation_report.json"
            source.write_text(json.dumps({"variants": {"v2_l5": {"L2_base": {"Top-8": {
                "fees": {"0.6": {"pnl": 123.45, "sharpe": 1.5}}}}}}}))
            split = root/"split"
            folder = split/"TEST.SZ"/"20260901"
            folder.mkdir(parents=True)
            (folder/"manifest.json").write_text(json.dumps({"status": "ok", "reconciliation": {"verified": True}}))
            (folder.parent/"20260902").mkdir()
            dest = root/"review"
            build_review_pack(root, split, dest)
            pack = json.loads((dest/"review_pack.json").read_bytes())
            md = (dest/"REVIEW_SUMMARY.md").read_bytes()
            self.assertEqual(hashlib.sha256(md).hexdigest(), pack["summary_sha256"])
            self.assertEqual(len(pack["sections"]), 7)
            for i, title in enumerate(pack["sections"], 1):
                self.assertIn(f"## {i}. {title}", md.decode())
            for i in range(1, 10):
                self.assertIn(f"U{i}", pack["unknowns"])
                self.assertIn(f"|U{i}|", md.decode())
            self.assertIn("123.45", md.decode())
            self.assertEqual(pack["dataset"]["verified_symbol_days"], 1)
            self.assertEqual(pack["dataset"]["dropped"], ["20260902"])
            self.assertEqual(pack["sources"]["fast_tier"]["status"], "missing")
            self.assertIsNone(pack["dataset"]["u1"]["fraction"])
            source.unlink()
            build_review_pack(root, split, dest)
            self.assertNotIn("123.45", (dest/"REVIEW_SUMMARY.md").read_text(encoding="utf8"))

