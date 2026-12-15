"""Cross-check actual order allocation against ETFbacktest's event loop."""
from unittest.mock import patch
import shutil
import polars as pl
from microbench import check_engine
from microbench.protocol import DAYS, PROFILES, guard, dump
from .build import encode, ROOT, RESULT, NEW, AUX

def verify():
    date=DAYS[0]
    guard(date)
    folder=ROOT/'selected'/date
    target=ROOT/'replay'/(NEW[0]+'.SZ')/date
    target.mkdir(parents=True,exist_ok=True)
    for table in ('order','trade','quote'):
        f=table+'.parquet'
        pl.read_parquet(folder/f).filter(pl.col('wind_code')==NEW[0]+'.SZ').write_parquet(target/f)
    (ROOT/'execution').mkdir(exist_ok=True)
    rows=[]
    with patch.object(check_engine,'CACHE',ROOT):
        for code in (NEW[0],NEW[-1],AUX[0]):
            key=f'{date}_{code}'
            shutil.copyfile(ROOT/'blocks'/key/'y.parquet',ROOT/'execution'/(key+'.parquet'))
            day=encode(folder,code)
            for profile in PROFILES:
                row=check_engine.compare(day,date,code,*profile)
                print(row,flush=True)
                rows.append(row)
    dump(RESULT/'parity.json',rows)
    assert all(r['submitted']>0 and not r['mismatch'] for r in rows)

if __name__=='__main__': verify()
