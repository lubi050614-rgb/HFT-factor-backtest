"""A single explicit admission gate for inputs and derived caches."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from microbench.protocol import ROOT,AF,BT,CACHE,OUT,DAYS,REF,dump
from hft_autofactor._locked_jsonl import locked_file, append_entry

WORK=CACHE/'arbbench'
RESULT=ROOT/'arbbench'/'results'
CONFIGS=BT/'configs'/'runs'
SYMBOLS=('159915.SZ','159919.SZ')
ROLES={'basket':(REF,), 'legacy':DAYS, 'parity':(DAYS[0],)}
# Fixed 159915 development calendar. The original single-day regression stays isolated.
PANEL=tuple('2026'+m+d for m,dates in (
    ('06','01 02 03 04 05 08 09 10 11 12 15 16 17 18 22 23 24 25 26 29 30'),
    ('07','01 02 03 06 07 08 09 10 13 14 15 16 17 20 21 22 23 24 27 28 29 30 31'),
    ('08','03 04 05 06 07 10 11 12 13 14 17 18 19 20 21 24 25 26 27 28 31'),
    ('09','01 02 03 04 07 08 09 10 11 14')) for d in dates.split())
ROLES['panel']=PANEL
def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def locks():
    out=set()
    for log in AF.glob('.local_out*/explore/holdout_locks.jsonl'):
        if 'daily' in log.parent.parent.name:
            continue  # No daily data or caches accessible through this module.
        for row in log.read_text(encoding='utf-8-sig').splitlines():
            if row.strip():
                out.update(str(x).replace('-','') for x in json.loads(row)['holdout_dates'])
    return out

def guard(role,days):
    days=tuple(days)
    if not days or not set(days)<=set(ROLES.get(role,())) or locks().intersection(days):
        raise ValueError(f'unauthorized intraday read {role} {days}')
    return days

def record(task,role,days,**params):
    days=guard(role,days)
    RESULT.mkdir(parents=True,exist_ok=True)
    with locked_file(RESULT/'access.jsonl') as fh:
        append_entry(fh,dict(utc=datetime.now(timezone.utc).isoformat(),task=task,
                             role=role,dates=list(days),params=params))

def sample(symbol):
    guard('basket',[REF])
    if symbol not in SYMBOLS: raise ValueError(symbol)
    return WORK/'input'/symbol/REF

def output(symbol,kind):
    guard('basket',[REF])
    if symbol not in SYMBOLS or kind not in ('original','monitor','parallel'):
        raise ValueError((symbol,kind))
    return WORK/'runs'/REF/symbol/kind

def validate(symbol,day=REF,*,panel=False,allow_documented_halt=False):
    import polars as pl
    from hft_platform.arb.pcf import PCFSnapshot
    if panel:
        guard('panel',[day])
        if symbol!=SYMBOLS[0]: raise ValueError('unsupported panel ETF')
        folder=WORK/'panel'/symbol/day
    else:
        if day!=REF: raise ValueError('use the panel for other dates')
        folder=sample(symbol)
    if list(folder.glob('*.part')): raise ValueError('unfinished transfer')
    meta=json.loads((folder/'manifest.json').read_text(encoding='utf8'))
    pcf=PCFSnapshot.from_dict(json.loads((folder/'pcf.json').read_text(encoding='utf8')))
    if any(x.replace('-','')!=day for x in [pcf.trade_date,meta['trade_date']]) or not (
          symbol==pcf.etf_symbol==meta['etf_symbol'] and pcf.unit_shares>0):
        raise ValueError('PCF or manifest mismatch')
    covered=set()
    files={'quote':'basket_quotes.parquet'}
    if meta['include_l3_etf']: files.update(order='etf_order.parquet',trade='etf_trade.parquet')
    for key,f in files.items():
        path=folder/f
        before=path.stat()
        frame=pl.read_parquet(path,columns=['wind_code','ts'])
        t=frame['ts']
        if (t.dtype.time_zone!='Asia/Shanghai' or t.null_count() or t.dt.date().n_unique()!=1
            or t.min().strftime('%Y%m%d')!=day or frame.height!=meta['row_counts'][key]
            or before.st_mtime_ns!=path.stat().st_mtime_ns):
            raise ValueError(f'invalid {path}')
        codes=set(frame['wind_code'])
        if key=='quote': covered=codes
        elif codes!={symbol}: raise ValueError(f'bad ticker {path}')
    required={symbol}|{c.symbol for c in pcf.components if c.shares and c.symbol!='159900'}
    missing = required-covered
    if missing:
        # 300567 issuer notices 2026-086 and 2026-089. Archive-only permission.
        if not (allow_documented_halt and panel and missing=={'300567.SZ'}
                and day in ('20260709','20260710','20260713','20260714','20260715')):
            raise ValueError(f'missing {missing}')
        meta.update(halted_symbols=sorted(missing),full_basket_eligible=False)
    return dict(meta,unit_shares=pcf.unit_shares,timezone='Asia/Shanghai',
                hashes={p.name:sha(p) for p in [folder/f for f in (*files.values(),'pcf.json','manifest.json')]})
