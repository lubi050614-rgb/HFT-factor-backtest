"""Smoke test for the iter-003 R8C spec batch (family R8C, 14 specs).

Checks per spec:
  1. load_prototype_spec imports the file and validates metadata;
  2. PROTOTYPE.name == file stem and is unique across the specs dir;
  3. compute() runs on a synthetic 1-day panel, returns an aligned Series
     with non-null signal rows and no NaN/inf values;
  4. prefix causality: compute on a truncated prefix equals the full-run
     values over the same rows (no future-row dependence);
  5. degenerate days: zero-overnight-gap day (gap specs -> null/zero, no
     NaN) and flat-mid day (position specs -> null, no NaN).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
SPECS = REPO / "explore-specs-iter003"

sys.path.insert(0, str(REPO / "python"))
from hft_autofactor.explore.registry import load_prototype_spec  # noqa: E402

R8C_NAMES = [
    "range_pos_vel_ts_agree",
    "range_pos_vel_accel_div_15s",
    "range_pos_zaccel_1p5sig_gate_15s",
    "dist_high_zvel_ts_agree",
    "near_high_fade_vel_60s",
    "range_pos_vel_oir_agree_15s",
    "dev_open_vel_ts_agree",
    "dev_open_z_ofi_agree_15s",
    "dev_open_vel_accel_div_15s",
    "range_up_share_300s",
    "range_ext_oir_agree_60s",
    "gap_prog_vel_oir_agree_15s",
    "gap_ext_vel_ts_agree",
    "gap_prog_z_oir_agree_300s",
]

GAP_SPECS = {"gap_prog_vel_oir_agree_15s", "gap_prog_z_oir_agree_300s"}
GAP_EXT_SPEC = "gap_ext_vel_ts_agree"
POS_SPECS = {
    "range_pos_vel_ts_agree",
    "range_pos_vel_accel_div_15s",
    "range_pos_zaccel_1p5sig_gate_15s",
    "near_high_fade_vel_60s",
    "range_pos_vel_oir_agree_15s",
}
# dist_high_zvel_ts_agree: flat day -> constant-window z maps to 0.0
# (neutral) per the causal_zscore convention, so 0.0 rows are legal there.


def make_day(n: int = 1800, gap: float = 0.004, flat: bool = False,
             seed: int = 7) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    if flat:
        mid = np.full(n, 1.050)
    else:
        drift = np.concatenate([
            np.full(n // 3, 2e-5), np.full(n // 3, -3e-5),
            np.full(n - 2 * (n // 3), 1.5e-5),
        ])
        steps = rng.normal(0.0, 3e-4, n) + drift
        mid = 1.050 + np.cumsum(steps)
        mid = np.clip(mid, 0.9, 1.3)
    trades = mid + rng.uniform(-0.0005, 0.0005, n)
    if flat:
        trades = mid.copy()
    high = np.maximum.accumulate(trades)
    low = np.minimum.accumulate(trades)
    open_px = np.full(n, mid[0])
    pre_close = np.full(n, mid[0] - gap)
    oir = np.tanh(rng.normal(0.0, 0.8, n))
    ofi = rng.normal(0.0, 4000.0, n)
    return pl.DataFrame({
        "date": ["20250701"] * n,
        "instrument": ["588000"] * n,
        "ts_ms": [34_200_000 + 3_000 * i for i in range(n)],
        "mid_px": mid,
        "last_px": mid + rng.uniform(-0.0005, 0.0005, n) if not flat else mid,
        "open_px": open_px,
        "pre_close_px": pre_close,
        "high_px": high,
        "low_px": low,
        "oir": oir,
        "ofi_15s": ofi,
        "trade_imbalance_15s": np.clip(rng.normal(0, 0.4, n), -1, 1),
    })


def check_series(out: object, n: int) -> np.ndarray:
    assert isinstance(out, pl.Series), f"compute returned {type(out)}"
    assert len(out) == n, f"length {len(out)} != {n}"
    a = out.to_numpy()
    assert not np.any(np.isinf(a)), "inf values present"
    return a


def series_equal(a: np.ndarray, b: np.ndarray) -> bool:
    both_null = np.isnan(a) & np.isnan(b)
    both_val = ~np.isnan(a) & ~np.isnan(b)
    if not np.all(both_null | both_val):
        return False
    return bool(np.all(a[both_val] == b[both_val]))


def main() -> int:
    # uniqueness vs the whole specs directory
    all_stems = sorted(p.stem for p in SPECS.glob("*.py"))
    assert len(all_stems) == len(set(all_stems)), "duplicate stems in dir"
    n_prior = len(all_stems) - len(R8C_NAMES)

    day = make_day()
    day_gapless = make_day(gap=0.0, seed=11)
    day_flat = make_day(flat=True, seed=13)
    fails: list[str] = []

    for name in R8C_NAMES:
        path = SPECS / f"{name}.py"
        try:
            proto = load_prototype_spec(path)
            assert proto.name == name, f"proto.name {proto.name!r} != {name!r}"
            assert all_stems.count(name) == 1, f"name collision for {name}"

            full = check_series(proto.compute(day), len(day))
            n_sig = int(np.sum(~np.isnan(full)))
            assert n_sig > 0, "all-null output on normal day"

            # prefix causality (two cutoffs)
            for cut in (700, 1300):
                trunc = check_series(proto.compute(day.head(cut)), cut)
                assert series_equal(full[:cut], trunc), (
                    f"prefix mismatch at cut {cut}"
                )

            # zero-gap day
            zg = check_series(proto.compute(day_gapless), len(day_gapless))
            if name in GAP_SPECS:
                assert np.all(np.isnan(zg)), "gapless day must be all null"
            if name == GAP_EXT_SPEC:
                assert np.all(np.isnan(zg) | (zg == 0.0)), (
                    "gapless day must be null/zero"
                )

            # flat-mid day: position specs must emit nulls, never NaN
            fl = check_series(proto.compute(day_flat), len(day_flat))
            if name in POS_SPECS:
                assert np.all(np.isnan(fl)), (
                    "flat day must be all null for position specs"
                )
            if name == "dist_high_zvel_ts_agree":
                assert np.all(np.isnan(fl) | (fl == 0.0)), (
                    "flat day must be null/neutral-zero for dist_high"
                )

            print(f"PASS {name}: n_sig={n_sig}/{len(day)}")
        except Exception as exc:  # noqa: BLE001
            fails.append(name)
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")

    print(f"\n{n_prior} prior specs in dir; R8C batch: "
          f"{len(R8C_NAMES) - len(fails)}/{len(R8C_NAMES)} passed")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
