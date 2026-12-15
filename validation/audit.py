"""Reconcile all clocks, sampled inputs, totals, matched quality and invariant paired arms."""
import json
import numpy as np
import polars as pl
from .build import ROOT,RESULT,NEW,AUX,DAYS,CONC,guard,digest,dump,PROFILES

def audit():
    meta=json.loads((RESULT/'inputs.json').read_text())
    probe_count=0
    for d in DAYS:
        guard(d)
        for f in ['order','trade','quote']:
            path=ROOT/'selected'/d/(f+'.parquet')
            assert digest(path)==meta[d][f][-1]
            ts=pl.read_parquet(path,columns=['ts'])['ts']
            assert not ts.null_count() and ts.dt.date().unique().dt.strftime('%Y%m%d').to_list()==[d]
        for c in NEW+AUX:
            folder=ROOT/'blocks'/(d+'_'+c)
            x,y=folder/'x.parquet',folder/'y.parquet'
            n,hx,hy=meta[d][c]
            assert digest(x)==hx and digest(y)==hy
            t=pl.read_parquet(x,columns=['ts_ms'])['ts_ms'].to_numpy()
            assert len(t)==n and np.all(np.diff(t)>=15000)
            yy=pl.read_parquet(y)
            assert yy.height==len(PROFILES)*2*n
            assert yy.select(((pl.col('filled')<0)|(pl.col('filled')>pl.col('size'))).any()).item()==False
            probe_count+=n
    s=pl.read_csv(RESULT/'summary.csv')
    for g in s.partition_by(['cohort','delay','size','cool']):
        a=g.filter(pl.col('name')==CONC).row(0,named=True)
        for r in g.filter(pl.col('name').str.starts_with('side_')).iter_rows(named=True):
            assert r['n']==a['n']
    diff=s['gain']-s['quality']-(s['fill']-s['ref_fill']/s['n'])*s['matched_cond']
    assert diff.abs().max()<1e-5
    blocks=pl.read_parquet(RESULT/'blocks.parquet')
    assert blocks['n'].equals(blocks['priced'])
    assert pl.read_csv(RESULT/'increments.csv').height==322
    p=pl.read_csv(RESULT/'groups.csv')
    assert p.height==167 and p['name'].n_unique()==167
    assert set(p['representative'])==set(p.filter(pl.col('keep'))['name'])
    result=dict(days=len(DAYS),instruments=len(NEW+AUX),probes=probe_count,
                virtual_orders=probe_count*len(PROFILES)*2,max_residual=diff.abs().max(),
                unpriced_maker=0,hashes={p.name:digest(p) for p in RESULT.glob('*.csv')})
    dump(RESULT/'checks.json',result)
    print(probe_count,'probes checked')

if __name__=='__main__': audit()
