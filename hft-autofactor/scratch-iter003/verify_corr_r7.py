"""Verify new pre-rank Spearman reproduces old per-pair Spearman on round 7.

Read-only: diffs new-logic rho vs the existing iter003_round7/corr.json over
ALL pairs (incl. library x library) so the only numerical change (rank once
per column vs rank per pair) is directly measured. Reports max/mean |delta rho|
and any pairs that flip across the |rho|=0.85 dedup gate.
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

PANELS = Path("/data/factor_lzt/prod/explore/panels")
OLD = json.loads(
    Path("/data/factor_lzt/prod/iterations/iter003_round7/corr.json").read_text("utf-8")
)
names = OLD["names"]
old = {frozenset((p["a"], p["b"])): p["rho"] for p in OLD["pairs"]}
print(f"names={len(names)} old_pairs={len(OLD['pairs'])}", flush=True)


def load(n):
    parts = []
    for f in sorted((PANELS / n).glob("dt=*.parquet")):
        d = pl.read_parquet(f)
        if "date" not in d.columns:
            d = d.with_columns(pl.lit(f.parent.name.split("=")[-1]).alias("date"))
        parts.append(
            d.select(["date", "ts_ms", n]).with_columns(
                pl.col("date").cast(pl.Utf8), pl.col("ts_ms").cast(pl.Int64)
            )
        )
    return pl.concat(parts, how="vertical")


t0 = time.time()
wide = None
for n in names:
    wide = load(n) if wide is None else wide.join(load(n), on=["date", "ts_ms"], how="inner")
wide = wide.sort(["date", "ts_ms"])
print(f"wide {wide.height} rows x {wide.width} cols  [load+join {time.time()-t0:.1f}s]", flush=True)

t1 = time.time()
ranked = wide.select(
    [pl.col(n).rank(method="average").cast(pl.Float64).alias(n) for n in names]
).to_numpy()
print(f"pre-rank {time.time()-t1:.1f}s", flush=True)

idx = [(i, j) for i in range(len(names)) for j in range(i + 1, len(names))]


def rho(ij):
    i, j = ij
    x = ranked[:, i]
    y = ranked[:, j]
    m = np.isfinite(x) & np.isfinite(y)
    n = int(m.sum())
    if n < 1000:
        return i, j, float("nan"), n
    xr = x[m] - x[m].mean()
    yr = y[m] - y[m].mean()
    den = (float((xr * xr).sum()) * float((yr * yr).sum())) ** 0.5
    return i, j, (float("nan") if den <= 0 else float((xr * yr).sum() / den)), n


t2 = time.time()
res = []
with ThreadPoolExecutor(max_workers=4) as ex:
    for r in ex.map(rho, idx):
        res.append(r)
print(f"pair compute {len(idx)} pairs {time.time()-t2:.1f}s  (total {time.time()-t0:.1f}s)", flush=True)

deltas = []
flips = []
maxd = 0.0
for i, j, rv, _ in res:
    key = frozenset((names[i], names[j]))
    ov = old.get(key)
    if ov is None or ov != ov or rv != rv:
        continue
    d = abs(rv - ov)
    deltas.append(d)
    if d > maxd:
        maxd = d
    if (abs(rv) >= 0.85) != (abs(ov) >= 0.85):
        flips.append((names[i], names[j], ov, rv))

deltas = np.array(deltas)
print("\n=== diff vs old per-pair Spearman ===", flush=True)
print(f"compared {len(deltas)} pairs", flush=True)
print(f"max  |drho| = {maxd:.4f}", flush=True)
print(f"mean |drho| = {deltas.mean():.5f}", flush=True)
print(f"p95  |drho| = {np.percentile(deltas, 95):.4f}", flush=True)
print(f"pairs flipping across |rho|=0.85 gate: {len(flips)}", flush=True)
for a, b, o, nw in flips[:20]:
    print(f"  {a} x {b}: old={o:+.3f} new={nw:+.3f}", flush=True)
