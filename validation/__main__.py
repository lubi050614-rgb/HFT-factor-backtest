"""Standalone launcher with explicit, disjoint forward dates."""
import argparse
import os
import sys
from pathlib import Path
from hashlib import sha256

def main():
    root=Path(__file__).resolve().parents[1]
    for item in ['hft-autofactor/python','ETFbacktest/src','ETFbacktest/.hft-runtime']:
        sys.path.insert(0,str(root/item))
    os.environ.update(NUMBA_CACHE_DIR=str(root/'.bench-cache/numba'),POLARS_MAX_THREADS='3',
                      OPENBLAS_NUM_THREADS='1',NUMBA_NUM_THREADS='1',OMP_NUM_THREADS='1')
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['test','freeze','build','verify','evaluate','all','forward','stats','audit'])
    parser.add_argument('--src',type=Path)
    parser.add_argument('--dates',nargs='+')
    args=parser.parse_args()
    from .build import ROOT,RESULT,build,check,DAYS,dump
    from .freeze import fit
    from .evaluate import evaluate
    from .stats import study
    import polars as pl
    stage=args.stage
    if stage in ('all','test'):
        from .tests import run
        run()
    if stage in ('all','freeze'): fit()
    if stage in ('all','build'): build()
    if stage in ('all','verify'):
        from .verify import verify
        verify()
    if stage in ('all','evaluate'): study(evaluate())
    if stage=='stats':
        for date in DAYS: check(date)
        study(pl.read_parquet(RESULT/'blocks.parquet'))
    if stage in ('audit','all'):
        from .audit import audit
        audit()
    if stage=='forward':
        if not args.src or not args.dates or sorted(set(args.dates))!=args.dates:
            parser.error('provide --src and distinct ascending --dates')
        for d in args.dates: check(d,True)
        run_id='forward_'+sha256(','.join(args.dates).encode()).hexdigest()[:12]
        folder=ROOT/run_id
        out=RESULT/run_id
        if (out/'blocks.parquet').exists(): parser.error('this run already has outcomes')
        if not (ROOT/'freeze.npz').exists(): parser.error('run freeze on original training cache first')
        dump(out/'plan.json',dict(dates=args.dates,source=str(args.src.resolve())))
        build(args.src,args.dates,folder,True)
        study(evaluate(folder,args.dates,out,True),out)
        print(out)

if __name__=='__main__': main()
