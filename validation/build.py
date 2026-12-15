import json
from pathlib import Path
import polars as pl
import numpy as np
from hft_autofactor import etfbacktest_ingest as ing
from microbench.protocol import (AF,BT,OUT,CACHE,DAYS,REF,TRAIN,PROFILES,SZ,guard,digest,dump)
from microbench.factors import specs
from microbench.execution import probes,replay,ORDER,TRADE,fe

HERE=Path(__file__).resolve().parent
ROOT=CACHE/'validation'
RESULT=HERE/'results'
NEW=('159363','159952','159934','159995','159740','159967','159992','159259','159567','159937')
AUX=('159629','159633','159919')
EXCLUDE=set(SZ+AUX+('159131','159361','159558','159570','159792','159949','159981','159985'))
CONC='conc_imb_z_300s'
DEPTH='depth5_delta_120s'
SPARSE='fullbook_imb_zvel_neg_extreme_15s'
PRIMARY=[(DEPTH,900,1),(SPARSE,900,-1),(CONC,60,1)]
watch=pl.read_csv(OUT/'maker_attribution.csv').filter(pl.col('quality_watch')&(pl.col('origin')!='v3'))
def candidates(kind):
    return sorted(watch.filter(pl.col('cohort')==kind)['name'].to_list())
BASE=candidates('sz')
IO=candidates('iopv')
NAMES=BASE+IO
assert (len(BASE),len(IO),len(set(NAMES)))==(155,12,167)

def check(date,forward=False):
    if not forward:
        guard(date)
        return
    from datetime import datetime
    datetime.strptime(date,'%Y%m%d')
    if len(date)!=8 or date<='20261020':
        raise ValueError('prospective dates must follow 20261020')
    for path in AF.glob('.local_out*/explore/holdout_locks.jsonl'):
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            if line.strip() and date in json.loads(line)['holdout_dates']:
                raise ValueError('locked '+date)

def inputs(src,root,date,codes):
    folder=root/'selected'/date
    folder.mkdir(exist_ok=True,parents=True)
    stats={}
    for name in ['order','trade','quote']:
        path=src/date/(name+'.parquet')
        target=folder/path.name
        df=pl.scan_parquet(path).filter(pl.col('wind_code').is_in([c+'.SZ' for c in codes])).collect()
        if set(df['wind_code'])!={c+'.SZ' for c in codes}: raise ValueError(str(path))
        if df['ts'].null_count() or df['ts'].dt.strftime('%Y%m%d').unique().to_list()!=[date]:
            raise ValueError('source timestamp/date mismatch '+str(path))
        df.write_parquet(target)
        stats[name]=[path.stat().st_size,df.height,digest(target)]
    panel=ing.build_day_parquet(folder,root/'features',instruments=codes,overwrite=True)
    return pl.read_parquet(panel).select(pl.exclude('^fwd_.*$')),stats

def encode(folder,code):
    tables=[]
    for name,cols in [('order',ORDER),('trade',TRADE)]:
        f=(pl.scan_parquet(folder/(name+'.parquet')).filter(pl.col('wind_code')==code+'.SZ')
           .select(pl.col('ts').dt.timestamp('ns'),*cols).collect())
        tables.append({c:f[c].to_numpy() for c in f.columns})
    return fe._encode(*tables,np.empty((0,2),np.int64))

def supplement(df,date,code):
    path=AF/'.local_out_iopv_74d'/'parquet'/('dt='+date)/'factors.parquet'
    fields=['iopv_premium','iopv_velocity','iopv_lead_60s','iopv_lead_300s']
    old=pl.read_parquet(path,columns=['instrument','ts_ms','mid_px',*fields]).filter(
        pl.col('instrument')==code).sort('ts_ms')
    if any(not old[c].equals(df[c]) for c in ['ts_ms','mid_px']):
        raise ValueError('IOPV alignment '+date+' '+code)
    return df.with_columns(old.select(fields).get_columns())

def build(src=BT/'202609',dates=DAYS,root=ROOT,forward=False):
    codes=SZ if forward else NEW+AUX
    if not forward:
        guard(REF)
        ranked=ing.discover_liquid_etfs(src/REF,top_n=100)
        assert tuple(c for c in ranked if c.startswith('159') and c not in EXCLUDE)[:10]==NEW
    funcs,meta=specs()
    orig=json.loads((OUT/'manifest.json').read_text(encoding='utf8'))
    assert all(meta[n]==orig[n] for n in NAMES+[SPARSE])
    for date in dates:
        check(date,forward)
        panel,stats=inputs(src,root,date,codes)
        print(date,'extracted',flush=True)
        for code in codes:
            target=root/'blocks'/(date+'_'+code)
            target.mkdir(parents=True,exist_ok=True)
            df=panel.filter(pl.col('instrument')==code).sort('ts_ms')
            if df.is_empty() or df['ts_ms'].n_unique()!=df.height: raise ValueError(code)
            ids=probes(df)
            if code in AUX: df=supplement(df,date,code)
            cols={}
            for name in (NAMES if code in AUX else BASE)+[SPARSE]:
                s=funcs[name](df).cast(pl.Float64)
                cols[name]=s[ids]
                if date==dates[0] and code in (codes[0],AUX[0]):
                    k=len(df)//3
                    np.testing.assert_allclose(s.head(k).to_numpy(),funcs[name](df.head(k)).to_numpy(),
                                               rtol=1e-7,atol=1e-10,equal_nan=True,err_msg=name)
            pl.DataFrame(dict(ts_ms=df['ts_ms'][ids],spread=(df['ask1_px']-df['bid1_px'])[ids],**cols)).write_parquet(target/'x.parquet')
            day=encode(root/'selected'/date,code)
            pl.concat([replay(date,code,df,ids,day,*p) for p in PROFILES]).write_parquet(target/'y.parquet')
            stats[code]=[len(ids),digest(target/'x.parquet'),digest(target/'y.parquet')]
            print(date,code,len(ids),flush=True)
        dump(root/'inputs'/(date+'.json'),stats)

if __name__=='__main__':
    build()
