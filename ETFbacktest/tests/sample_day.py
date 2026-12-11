"""Create a small, explicitly synthetic NAS-format day for smoke tests."""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def generate(root):
    root = Path(root)
    root.mkdir(parents=True,exist_ok=True)
    start = datetime(2025,6,11,9,30,tzinfo=timezone(timedelta(hours=8)))
    def row(ms,**fields):
        return dict(wind_code="159915.SZ",ts=start+timedelta(milliseconds=ms),**fields)
    tables = {"order":[row(0,exchange_order_id=i,volume=2000) for i in [1,2]],
              "trade":[row(10,trade_code="0",bs_flag="S",price=20000,volume=1200,bid_order_id=1,ask_order_id=2)],
              "quote":[]}
    for ms in (0,20,1000):
        quote = row(ms,acc_volume=1200 if ms else 0,trade_count=int(ms>0))
        for side,p in [("bid",20000),("ask",20010)]:
            for i in range(1,11):
                quote[f"{side}_price_{i}"] = p if i==1 else 0
                quote[f"{side}_volume_{i}"] = 1000 if i==1 else 0
        tables["quote"].append(quote)
    for kind,rows in tables.items():
        pq.write_table(pa.Table.from_pylist(rows),root/("20250611-"+kind))


if __name__=="__main__":
    generate(sys.argv[1])
