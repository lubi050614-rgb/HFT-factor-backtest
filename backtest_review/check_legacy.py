"""Check quarantined L3 references against the legacy NAS converter."""
from pathlib import Path
import json
import sys
import pyarrow.parquet as pq
import polars as pl

from arbbench.panel import ETF,STORE
from arbbench.protocol import record


def run(run_id):
    if not run_id.isidentifier():
        raise ValueError("Expected archive identifier")
    output = Path("/mnt/nas/etfuser/etf_workspace/outputs")/run_id
    summary = json.loads((output/"summary.json").read_text())
    faults = summary["failures"]
    if not faults:
        return
    record("quarantined_legacy_refs","panel",list(faults))
    comparisons = {}
    for day in faults:
        folder = STORE/ETF/day
        trades = pl.read_parquet(folder/"etf_trade.parquet",columns=["bid_order_id","ask_order_id"])
        refs = pl.concat([trades["bid_order_id"],trades["ask_order_id"]]).unique().drop_nulls()
        refs = set(refs.to_list())-{0}
        ids = set(pl.read_parquet(folder/"etf_order.parquet",columns=["exchange_order_id"])
                  ["exchange_order_id"].to_list())
        old = Path("/mnt/nas/tickparquet/2026")/day[:6]/day/"order.parquet"
        old_ids = set(pq.read_table(old,columns=["exchange_order_id"],pre_buffer=False,
                                   filters=[("wind_code","=",ETF)])["exchange_order_id"].to_pylist())
        comparisons[day] = dict(missing_ids=len(refs-ids),missing_in_both=len(refs-ids-old_ids),
                                matching_order_ids=ids==old_ids,legacy_orders=len(old_ids),orders=len(ids))
        print(day,comparisons[day])
    summary["quarantine_check"] = comparisons
    (output/"summary.json").write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    run(sys.argv[1])
