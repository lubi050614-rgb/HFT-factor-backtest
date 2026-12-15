"""Recover the damaged development days on the capped worker, never on the Windows client."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json
import shutil
import sys
import pyarrow as pa
import polars as pl

from arbbench.panel import ETF, TABLES, META, PCF, STORE, inspect, prepare_basket_day
from arbbench.protocol import PANEL, guard, record, validate, sha

DAYS = tuple(d for d in PANEL if d[4:6] in ("07","08"))
RAW = Path("/mnt/nas/tickparquet2/2026")
WORK = Path("/mnt/nas/etfuser/etf_workspace")


def extract(day, archive):
    guard("panel",[day])
    if any(inspect(RAW/day/(name+".parquet"))!="ok" for name in TABLES):
        raise ValueError("Incomplete parquet inputs")
    folder = STORE/ETF/day
    check = folder/"checked.json"
    if not (folder/"manifest.json").is_file():
        prepare_basket_day(ETF,day,RAW,PCF,META,STORE)
    m = validate(ETF,day,panel=True,allow_documented_halt=True)
    if m["unit_shares"]!=1000000 or not m["include_l3_etf"]:
        raise ValueError("Basket or model mismatch")
    orders = pl.read_parquet(folder/"etf_order.parquet",columns=["exchange_order_id"])
    trades = pl.read_parquet(folder/"etf_trade.parquet",columns=["trade_id","bid_order_id","ask_order_id"])
    ids = orders["exchange_order_id"]
    refs = pl.concat([trades["bid_order_id"],trades["ask_order_id"]]).drop_nulls().unique()
    refs = refs.filter(refs!=0)
    if ids.n_unique()!=len(ids) or trades["trade_id"].n_unique()!=trades.height:
        raise ValueError("Duplicate L3 ID")
    missing = refs.filter(~refs.is_in(ids.implode()))
    if len(missing):
        raise ValueError(f"{len(missing)} unresolved L3 order IDs, first {missing.min()}")
    if check.is_file() and json.loads(check.read_text())!=m:
        raise ValueError("Derived data changed")
    check.write_text(json.dumps(m,indent=2))
    dest = (archive/"halted" if m.get("halted_symbols") else archive)/ETF/day
    dest.mkdir(parents=True,exist_ok=True)
    for name,digest in m["hashes"].items():
        path = dest/name
        if not path.exists():
            shutil.copyfile(folder/name,path)
        if sha(path)!=digest:
            raise ValueError(f"Archive mismatch {name}")
    shutil.copyfile(check,dest/check.name)
    return dict(day=day,rows=m["row_counts"],coverage=m["component_coverage"],sha256=m["hashes"],
                halted=m.get("halted_symbols",[]))


def run(run_id):
    if not run_id.isidentifier():
        raise ValueError("Expected archive identifier")
    archive = WORK/"derived"/"arb_baskets"/run_id
    output = WORK/"outputs"/run_id
    output.mkdir(parents=True,exist_ok=True)
    record("recover_panel","panel",DAYS,archive=str(archive))
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    rows, errors = [], {}
    with ThreadPoolExecutor(max_workers=2) as workers:
        tasks = {workers.submit(extract,day,archive):day for day in DAYS}
        for task in as_completed(tasks):
            day = tasks[task]
            try:
                rows.append(task.result())
                print(day,"ok",len(rows),flush=True)
            except Exception as exc:
                errors[day] = repr(exc)
                print(day,repr(exc),flush=True)
    data = dict(archive=str(archive),valid=sum(not r["halted"] for r in rows),
                halted=sum(bool(r["halted"]) for r in rows),failures=errors,
                days=sorted(rows,key=lambda r:r["day"]))
    (output/"summary.json").write_text(json.dumps(data,indent=2))
    (output/"report.md").write_text(f"# 159915.SZ\n\n{data['valid']} complete, {data['halted']} halted, "
                                    f"{len(errors)} quarantined.\n")
    if errors:
        from backtest_review.check_legacy import run as check_legacy
        check_legacy(run_id)
        print("QUARANTINED",errors)
        raise ArithmeticError(errors)


if __name__=="__main__":
    run(sys.argv[1])
