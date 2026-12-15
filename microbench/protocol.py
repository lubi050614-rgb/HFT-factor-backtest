"""Fixed development experiment. No automatic search for 'available' trading dates."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
AF, BT = ROOT / 'hft-autofactor', ROOT / 'ETFbacktest'
CACHE = ROOT / '.bench-cache'
OUT = ROOT / 'microbench' / 'results'
TRAIN = ('20260902','20260903','20260904','20260907')
TEST = ('20260909','20260910','20260911','20260914')
DAYS = TRAIN + TEST
REF = '20260901'
SZ = ('159915','159352','159338','159516','159845')
CODES = SZ + ('588000',)
HORIZONS = (15, 60, 900)
# (exchange arrival after snapshot in ms, shares)
PROFILES = ((50,1000),(500,1000),(50,10000))
TTL_MS = 5000
FEE = 0.9
TAIL = .05
SEED = 20261214


def guard(date):
    if date not in (*DAYS, REF):
        raise ValueError(f'outside fixed development sample: {date}')
    # The separate daily-frequency branch is never read.
    for log in AF.glob('.local_out*/explore/holdout_locks.jsonl'):
        if 'daily' in log.parent.parent.name:
            continue
        for line in log.read_text(encoding='utf-8-sig').splitlines():
            if line.strip() and date in json.loads(line)['holdout_dates']:
                raise ValueError(f'locked date {date}')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf8')
