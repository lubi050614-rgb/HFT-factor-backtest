"""Run the historical-FIFO comparison twice and verify the deliverables."""
import argparse
from collections import Counter
import json
from pathlib import Path

import pyarrow.parquet as pq

from hft_platform.runner import run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",default="configs/runs/fifo_comparison.yaml")
    args = parser.parse_args()
    one,two = (run(args.config).resolve() for _ in range(2))
    reports = []
    for folder in (one,two):
        report = json.loads((folder/"summary.json").read_text(encoding="utf8"))
        report.pop("timings")
        reports.append(report)
    if reports[0]!=reports[1]:
        raise ValueError("Core report differs")
    files = sorted(p.name for p in one.glob("*.parquet"))
    if files!=sorted(p.name for p in two.glob("*.parquet")):
        raise ValueError("Output names differ")
    for name in files:
        if not pq.read_table(one/name).equals(pq.read_table(two/name)):
            raise ValueError(f"Different rows in {name}")
    used = Counter()
    for r in pq.read_table(one/"trades.parquet").to_pylist():
        if r["model"]=="historical_fifo":
            if r["source_order_id"] is None:
                raise ValueError("Unattributed FIFO fill")
            if r["source_trade_id"] is not None:
                key = r["date"],r["source_trade_id"]
                used[key] += r["qty"]
                if used[key]>r["source_qty"]:
                    raise ValueError("Reused historical print volume")
    print(json.dumps(dict(runs=[str(one),str(two)],verified_tables=files,
                          fifo_prints=len(used),first_divergence=reports[0]["first_fill_divergence"]),indent=2))


if __name__=="__main__":
    main()
