"""Record reproducibility metadata and enforce the scope of the development study."""
import json
import sys
from pathlib import Path
import numpy as np
import polars as pl
import numba
from .protocol import AF, BT, CACHE, DAYS, TRAIN, TEST, OUT, SZ, digest, dump, guard


def verify(ok, message):
    if not ok:
        raise ValueError(message)


def run():
    rows = []
    for date in DAYS:
        guard(date)
        for code in SZ:
            d = pl.read_parquet(CACHE/'execution'/f'{date}_{code}.parquet')
            key = ['ts_ms','delay_ms','size','side']
            verify(not d.select(key).is_duplicated().any(),'duplicate probes')
            verify(d['filled'].min()>=0 and (d['filled']<=d['size']).all(),'bad fill volume')
            verify(not ((d['queue']<0)&(d['filled']>0)).any(),'fill after reject')
            for (delay,size),g in d.partition_by(['delay_ms','size'],as_dict=True).items():
                valid = g.filter(pl.col('tk_done60')>=0)
                rows.append(dict(date=date,code=code,delay=delay,size=size,
                    planned=g.height,filled=int((g['filled']>0).sum()),
                    partial=int(((g['filled']>0)&(g['filled']<size)).sum()),
                    incomplete_entry=int((g['entry_qty']<size).sum()),
                    incomplete_exit=int(((valid['tk_done60']<valid['entry_qty'])|
                                         (valid['mk_done60']<valid['filled'])).sum())))
    pl.DataFrame(rows).write_csv(OUT/'probe_counts.csv')
    parity = json.loads((OUT/'parity.json').read_text(encoding='utf8'))
    verify(len(parity)==30 and all(p['mismatch']==0 and p['submitted']>0 for p in parity),
           'recheck original engine parity')
    review = pl.read_csv(OUT/'review.csv')
    verify(review.filter(pl.col('origin')!='v3').height==469,'inventory incomplete')
    strategy = pl.read_csv(OUT/'strategy.csv')
    verify(strategy.height==len(SZ)*len(TEST)*8,'missing strategy day')
    results = {p.name:digest(p) for p in sorted(OUT.iterdir())
               if p.suffix in ('.json','.csv') and p.name!='audit.json'}
    root = Path(__file__).parent
    code = {p.name:digest(p) for p in sorted(root.glob('*.py'))}
    for p in [root/'DESIGN.md',BT/'src/hft_platform/fast_engine.py',
              AF/'python/hft_autofactor/etfbacktest_ingest.py',
              AF/'python/hft_autofactor/explore/screen.py', AF/'library/candidates.json']:
        code[p.name] = digest(p)
    dump(OUT/'audit.json',dict(train=TRAIN,development_test=TEST,code=code,results=results,
        python=sys.version,polars=pl.__version__,numpy=np.__version__,numba=numba.__version__))
    print('Verified',len(rows),'symbol-day profiles and',len(results),'result files')


if __name__=='__main__':
    run()
