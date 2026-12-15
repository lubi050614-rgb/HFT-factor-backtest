"""Run stages under the local project runtime from the workspace root."""
from pathlib import Path
import os
import argparse
import subprocess
import sys

STAGES = ('tests','tasks','scores','parity','continuous','verify')
SPLIT = ('split_tests','split','split_flow','split_report')
RECOVERY = ('recovery_tests','recovery','recovery_report')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=(*STAGES,*SPLIT,*RECOVERY,'all','split-all','recovery-all'))
    stage = parser.parse_args().stage
    root = Path(__file__).resolve().parents[1]
    paths = [root/'ETFbacktest/.hft-runtime',root/'ETFbacktest/src',root/'hft-autofactor/python']
    env = dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,paths)),
               NUMBA_CACHE_DIR=str(root/'.bench-cache/numba'),NUMBA_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1',POLARS_MAX_THREADS='3',OMP_NUM_THREADS='1')
    stages = {'all':STAGES,'split-all':SPLIT,'recovery-all':RECOVERY}.get(stage,[stage])
    for mod in stages:
        subprocess.run([sys.executable,'-B','-X','utf8','-m','taskbench.'+mod],
                       cwd=root,env=env,check=True)


if __name__=='__main__':
    main()
