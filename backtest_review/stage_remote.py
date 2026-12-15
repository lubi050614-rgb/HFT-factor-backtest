"""Lightweight companion archive for the workspace's isolated remote_run sync."""
from datetime import date
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json
import sys
import pyarrow.parquet as pq
import pyarrow as pa

from arbbench.protocol import record, locks, REF, ROOT, AF, BT, PANEL
from arbbench.panel import PCF, META, CAL, ETF, STORE
from backtest_review.replay_stages import WINDOWS, payload_digest
from arbbench.protocol import sha

repair = "--repair" in sys.argv
days = tuple(d for d in PANEL if d[4:6] in ("07","08")) if repair else sum(WINDOWS.values(),())+(REF,)


def pack():
    record("stage_sync","panel",days)
    if not repair:
        record("stage_sync","basket",[REF])
    with ZipFile(BT/"tools"/"arb_review_bundle.zip","x",compression=ZIP_DEFLATED) as z:
        for folder,modules in [
            ("arbbench","audit grid panel panel_run protocol sell sell_report"),
            ("microbench","protocol factors execution"),
            ("taskbench","tasks split"),
            ("backtest_review","replay_stages verify_cash paired recover_panel check_legacy")]:
            for name in modules.split():
                z.write(ROOT/folder/(name+".py"),folder+"/"+name+".py")
        for name in ("_locked_jsonl","explore/registry","ingest","config"):
            z.write(AF/"python"/"hft_autofactor"/(name+".py"),"hft_autofactor/"+name+".py")
        z.writestr("hft-autofactor/.local_out/explore/holdout_locks.jsonl",
                   json.dumps({"holdout_dates":sorted(locks())})+"\n")
        for day in (() if repair else days):
            f=STORE/ETF/day/"checked.json"
            meta = json.loads(f.read_text(encoding="utf8"))
            meta["feed_sha256"] = {}
            for name in ("basket_quotes.parquet","etf_order.parquet","etf_trade.parquet"):
                path = STORE/"p0_1"/ETF/day/name
                if sha(path)!=meta["hashes"][name]:
                    raise ValueError("Local reference changed")
                meta["feed_sha256"][name] = payload_digest(path)
            z.writestr(f.relative_to(ROOT).as_posix(),json.dumps(meta))
        z.write(CAL,CAL.relative_to(ROOT))
        for name in ("etf_cash_components","etf_components","instrument_stock"):
            path=(META if name=="instrument_stock" else PCF)/(name+"_2026.parquet")
            if name=="instrument_stock":
                table=pq.read_table(path,columns=["order_book_id","board_type","special_type"],
                                    filters=[("order_book_id","in",symbols)])
            else:
                dates = [date.fromisoformat(d) for d in days]
                if not pa.types.is_date(pq.read_schema(path).field("trade_date").type):
                    dates = [d.isoformat() for d in dates]
                filters = [[("order_book_id","=","159915.XSHE"),("trade_date","in",dates)]]
                if not repair:
                    filters.append([("order_book_id","in",["159919.XSHE","510300.XSHG"]),("trade_date","=",dates[-1])])
                table=pq.read_table(path,filters=filters,
                    pre_buffer=False)
                if name=="etf_components":
                    symbols=sorted(set(table["stock_code"].to_pylist()))
            buf = BytesIO()
            pq.write_table(table,buf)
            z.writestr(path.relative_to(ROOT).as_posix(),buf.getvalue())


if __name__=="__main__":
    pack()
