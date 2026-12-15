"""Run with the project's existing Python 3.11 runtime, from workspace root."""
import argparse
from pathlib import Path
import os
import sys

def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['registry','original','monitor','audit','terms','parity','tests',
                                   'verify','all','stage-inputs','grid','grid-report','sell','sell-report',
                                   'panel-audit','panel-prepare','panel-run','panel-replay','panel-report','panel-tests','panel'])
    args=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    for path in ['hft-autofactor/python','ETFbacktest','ETFbacktest/src','ETFbacktest/.hft-runtime']:
        sys.path.insert(0,str(root/path))
    os.environ.update(POLARS_MAX_THREADS='3',NUMBA_NUM_THREADS='1',OMP_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1',NUMBA_CACHE_DIR=str(root/'.bench-cache/numba'))
    from .protocol import SYMBOLS,REF,record,WORK,BT,sample,validate
    if args.stage.startswith('panel'):
        os.environ['POLARS_MAX_THREADS']='1'
        from . import panel,panel_run,panel_report
        if args.stage=='panel-tests':
            import unittest
            from . import panel_tests
            suite=unittest.defaultTestLoader.loadTestsFromModule(panel_tests)
            if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
                raise SystemExit(1)
        if args.stage=='panel-audit':
            panel.audit()
        if args.stage in ('panel','panel-prepare'):
            panel.stage()
        if args.stage in ('panel','panel-run'):
            panel_run.run()
            panel_run.run(flow=True)
        if args.stage in ('panel','panel-replay'):
            from . import panel_replay
            panel_replay.run()
        if args.stage in ('panel','panel-report'):
            panel_report.run()
        return
    if args.stage in ('sell','sell-report'):
        from . import sell,sell_report
        if args.stage=='sell':
            for case in ('base','depth'):
                sell.run(case)
        sell_report.run()
        return
    if args.stage in ('grid','grid-report'):
        from . import grid, grid_check, grid_report
        if args.stage == 'grid':
            for case in ('base','stress'):
                grid.run(case)
                grid_check.check(case)
            for case in ('depth','jitter'):
                grid_check.check(case)
        grid_report.run()
        return
    if args.stage=='stage-inputs':
        import shutil
        record('stage-inputs','basket',[REF])
        for symbol in SYMBOLS:
            target=sample(symbol)
            target.mkdir(parents=True,exist_ok=True)
            src=BT/'data/arb_baskets'/symbol/REF
            for f in ('manifest.json','pcf.json','basket_quotes.parquet','etf_order.parquet','etf_trade.parquet'):
                if (src/f).is_file(): shutil.copyfile(src/f,target/f)
            validate(symbol)
        shutil.copyfile(BT/'data/meta/trading_calendar_2026.parquet',WORK/'input/trading_calendar_2026.parquet')
        return
    steps={'all':['tests','registry','original','monitor','terms','parity','audit'],
           'verify':['tests','audit']}.get(args.stage,[args.stage])
    for stage in steps:
        if stage=='tests':
            from .tests import run
            run()
        elif stage=='registry':
            from .registry import load
            load()
        elif stage in ('original','monitor'):
            from .run import run
            for symbol in SYMBOLS: run(symbol,stage)
        elif stage=='terms':
            from .terms import diagnostic
            for symbol in SYMBOLS: diagnostic(symbol)
        elif stage=='parity':
            from .parity import audit
            audit()
        elif stage=='audit':
            from .audit import audit,verify_all
            if args.stage=='audit': audit()
            else: verify_all()

if __name__=='__main__': main()
