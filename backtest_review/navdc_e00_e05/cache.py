import pandas as pd, numpy as np, pyarrow.parquet as pq, json, os
from pathlib import Path
E=Path('/mnt/nas/bdeng/hft/experiments')
R=E.parent/'data/etf_pcf/releases'
F=E/'20261218_nav_index/out'
I=E/'20261218_implied_dc/out'
P=E/'20261219_arb_cells/out'
O=Path(os.environ['OUT'])
def read(fn,end=20260828):
 return pd.read_parquet(F/(fn+'.parquet'),filters=[('T','>=',20260701),('T','<=',end)])

import shutil
def cp(src,dst):
 if not Path(dst).is_file():shutil.copyfile(src,dst)
for nm in ('panel','final','dc_estimate','dividend'):
 target=Path(nm+'.parquet')
 if not target.exists():read(nm).to_parquet(target,index=False)
days=sorted(pd.read_parquet('panel.parquet',columns=['T'])['T'].unique().tolist())+[20260831]
assert len(days)==44
for month in [202607,202608]:
 cp(I/f'idx1m/{month}.parquet',f'idx{month}.parquet')
if not Path('prices.parquet').exists():
 pd.read_parquet(E/'20261215_pcf_cash/out/cache/prices_rq.parquet',filters=[('date','>=',20260701),('date','<=',20260828)]).to_parquet('prices.parquet',index=False)
for i,d in enumerate(days):
 for k in ['INFO','COMPONENT']:
  fn=f'{d}_{k}.parquet'
  cp(R/str(d)/fn,fn)
 if d!=20260831:
  cp(I/f'px1m_lag/day_{d}.npz',f'px{d}.npz')
  cp(P/f'impm/imp_{d}.npz',f'imp{d}.npz')
  cp(I/f'px1m/day_{d}.npz',f'raw{d}.npz')
 if i%10==0:print(d,flush=True)
print('complete')
