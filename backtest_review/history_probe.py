"""Inspect historical partition layout and volume semantics before admission."""
from backtest_review import nas_inventory as inv
from arbbench.protocol import ROOT
import sys,json,os,re
from pathlib import Path
from zipfile import ZipFile
import pyarrow.parquet as pq
import polars as pl

def pack(p):
    inv.pack(p)
    with ZipFile(p,"a") as z:
        z.write(__file__,"backtest_review/history_probe.py")

def probe(folder):
    x={}
    for k in inv.TABLES:
        path=folder/(k+".parquet")
        with pq.ParquetFile(path) as pf:
            idx=pf.schema.names.index("wind_code")
            stats=[pf.metadata.row_group(i).column(idx).statistics for i in range(pf.num_row_groups)]
            hits=[i for i,s in enumerate(stats) if not s or not s.has_min_max or s.min<="159915.SZ"<=s.max]
            x[k]=dict(cols=pf.schema.names,ts=str(pf.schema_arrow.field("ts").type),groups=len(stats),hits=len(hits))
            if len(hits)>50:continue
            f=pl.from_arrow(pf.read_row_groups(hits,use_threads=False)).filter(pl.col("wind_code")=="159915.SZ")
            x[k].update(rows=len(f),null=f["ts"].null_count(),first=str(f["ts"].min()),last=str(f["ts"].max()))
            if k=="quote":
                x[k]["end"]={n:str(f[n].drop_nulls()[-1]) for n in f.columns if n in ["acc_volume","trade_count","volume","halted","valid","last_price","acc_amount"] and f[n].drop_nulls().len()}
            if k=="trade":
                x[k]["sizes"]=f.group_by("trade_code").agg(pl.len(),pl.col("volume").sum()).to_dicts()
    return x

if __name__=="__main__":
    if "--remote" in sys.argv:
        tag=sys.argv[2]
        assert re.fullmatch("histprobe_[a-f0-9]{12}",tag) and ROOT==Path.home()/"projects/ETFbacktest/.tmp_disk"/tag and os.path.ismount(inv.NAS)
        dest=Path(sys.argv[4])/"outputs"/tag
        dest.mkdir()
        out={}
        locked=inv.blocked()
        for source in ("tickparquet2/2026/20260105","tickparquet2/2025/20250102","tickparquet/2025/202501/20250102","tickparquet/2024/202401/20240102"):
            assert inv.allowed(source[-8:],locked)
            out[source]=probe(inv.NAS/source)
            print(source,flush=True)
        (dest/"summary.json").write_text(json.dumps(out))
        (dest/"report.md").write_text("# Historical input probe")
    else:
        print(inv.dispatch_job("etf-srv",None,"histprobe","history_probe",pack))
