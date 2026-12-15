"""Portable launcher using existing project runtimes, no package installation."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['all','evaluate','test'])
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    paths = [root/'ETFbacktest/.hft-runtime',root/'ETFbacktest/src',root/'hft-autofactor/python']
    env.update(PYTHONPATH=os.pathsep.join(map(str,paths)),NUMBA_CACHE_DIR=str(root/'.bench-cache/numba'),
               POLARS_MAX_THREADS='3',OPENBLAS_NUM_THREADS='1',NUMBA_NUM_THREADS='1',OMP_NUM_THREADS='1')
    modules = ['tests']
    if args.stage=='all':
        modules.extend(['prepare','factors','supplement','execution','check_engine'])
    if args.stage!='test':
        modules.extend(['evaluate','legacy','report','diagnostics','strategy','audit'])
    for mod in modules:
        subprocess.run([sys.executable,'-B','-X','utf8','-m','microbench.'+mod],
                       cwd=root,env=env,check=True)


if __name__=='__main__':
    main()
