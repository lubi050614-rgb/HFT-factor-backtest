#!/usr/bin/env bash
# Memory- and CPU-capped runner for any CLI/Agent executing experiments directly on 8.133.
# Defaults: MemoryHigh=3G, MemoryMax=4G, CPUQuota=400%, nice=19, ionice=idle, local-SSD TMPDIR/NUMBA_CACHE_DIR.
set -euo pipefail

if [ "$#" -lt 1 ]; then
    echo "Usage: MEMORY_MAX=4G MEMORY_HIGH=3G CPU_QUOTA=400% $0 <command> [args...]" >&2
    exit 2
fi

REPO_ROOT="${ETF_REPO_ROOT:-/home/etfuser/projects/ETFbacktest}"
MEMORY_HIGH="${MEMORY_HIGH:-3G}"
MEMORY_MAX="${MEMORY_MAX:-4G}"
CPU_QUOTA="${CPU_QUOTA:-400%}"
JOB_UNIT="etf-local-$(date +%Y%m%d_%H%M%S)-$$"

mkdir -p "$REPO_ROOT/.tmp_disk" "$REPO_ROOT/.numba_cache"
cd "$REPO_ROOT"

export TMPDIR="$REPO_ROOT/.tmp_disk"
export TEMP="$REPO_ROOT/.tmp_disk"
export TMP="$REPO_ROOT/.tmp_disk"
export NUMBA_CACHE_DIR="$REPO_ROOT/.numba_cache"
export PATH="$REPO_ROOT/.venv/bin:$PATH"
export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT:$REPO_ROOT/tools:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

exec systemd-run --user --scope --unit="$JOB_UNIT" \
    -p "MemoryHigh=$MEMORY_HIGH" \
    -p "MemoryMax=$MEMORY_MAX" \
    -p "CPUQuota=$CPU_QUOTA" \
    nice -n 19 ionice -c 3 "$@"
