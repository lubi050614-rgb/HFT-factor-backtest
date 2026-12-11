"""Smoke test for the iter-003 R9C spec batch (family R9C, 14 specs).

Cross-level lag structure -- deeper lags, term structure, reverse leads.

Checks per spec:
  1. load_prototype_spec imports the file and validates metadata;
  2. PROTOTYPE.name == file stem and is unique across the specs dir;
  3. compute() runs per (date) part of a synthetic multi-day 3s-grid panel,
     returns an aligned Series with non-null signal rows, no NaN/inf;
  4. prefix causality: compute on a truncated prefix equals the full-run
     values over the same rows (no future-row dependence);
  5. degenerate days: empty-book day (all-null/zero, no NaN) and flat-book
     day (all-neutral, no NaN).
Also validates the R9C manifest (family, columns, horizons).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
SPECS = REPO / "explore-specs-iter003"
MANIFEST = REPO / "scratch-iter003" / "manifest_iter003_R9C.json"

sys.path.insert(0, str(REPO / "python"))
from hft_autofactor.explore.registry import load_prototype_spec  # noqa: E402

R9C_NAMES = [
    "fbi_lead30_oir_zvel_diff_15s",
    "fbi_lead60_oir_zvel_diff_15s",
    "fbi_lead_term_structure_15s",
    "fbi_lag_reversal_persist_60s",
    "touchconc_lead_fbi_zvel_15s",
    "oir_lead_fbi_zvel_diff_15s",
    "fbi_lead_x_oir_agree",
    "fbi_lead_extreme_1p5sig_15s",
    "fbi_lead_ts_agree",
    "deep_zvel_persistence_60s",
    "fbi_lead_x_premium_div",
    "touch_deep_veldiff_change_15s",
    "fbi_lead_x_ofi15_agree",
    "lead_regime_share_300s",
]

# The full wide-table column set (base 14 + engine 12 + wishlist + channel),
# minus label columns (fwd_*), which prototypes are forbidden to read.
WIDE_COLUMNS = {
    "ask1_px", "ask1_qty", "ask_orders5", "avg_trade_size_60s",
    "bid1_px", "bid1_qty", "bid_orders5", "book_event_intensity_60s",
    "book_slope", "buy_vol_60s", "cancel_ratio_60s", "channel",
    "cum_trade_vol", "date", "depth_ask5", "depth_bid5", "exchange",
    "flags", "high_px", "instrument", "iopv_premium", "iopv_velocity",
    "large_trade_net_share_60s", "large_trade_share_60s", "last_px",
    "low_px", "microprice_dev", "mid_px", "n_trades_60s", "ofi_15s",
    "ofi_30s", "ofi_60s", "oir", "open_px", "order_arrival_60s",
    "pre_close_px", "quoted_spread_ticks", "rv_300s", "rv_60s",
    "sell_vol_60s", "snap_seq", "total_ask_vol", "total_bid_vol",
    "trade_gap_ms", "trade_imbalance_15s", "trade_imbalance_30s",
    "trade_imbalance_60s", "ts_ms", "wdi",
}
VALID_HORIZONS = {"15s", "30s", "60s", "300s", "900s"}
REQUIRED_KEYS = {"name", "family", "hypothesis", "columns_used",
                 "target_horizons"}


def make_day(date: str, n: int = 2000, seed: int = 7,
             zero_book: bool = False, flat: bool = False) -> pl.DataFrame:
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
    spread = 0.001
    bid1 = mid - spread / 2.0
    ask1 = mid + spread / 2.0
    if zero_book:
        bid1_qty = np.zeros(n)
        ask1_qty = np.zeros(n)
        depth_bid5 = np.zeros(n)
        depth_ask5 = np.zeros(n)
        total_bid = np.zeros(n)
        total_ask = np.zeros(n)
    elif flat:
        bid1_qty = np.full(n, 1000.0)
        ask1_qty = np.full(n, 1000.0)
        depth_bid5 = np.full(n, 2500.0)
        depth_ask5 = np.full(n, 2500.0)
        total_bid = np.full(n, 8000.0)
        total_ask = np.full(n, 8000.0)
    else:
        bid1_qty = rng.uniform(100.0, 5000.0, n)
        ask1_qty = rng.uniform(100.0, 5000.0, n)
        depth_bid5 = bid1_qty * rng.uniform(1.5, 4.0, n)
        depth_ask5 = ask1_qty * rng.uniform(1.5, 4.0, n)
        total_bid = depth_bid5 * rng.uniform(1.5, 6.0, n)
        total_ask = depth_ask5 * rng.uniform(1.5, 6.0, n)
    if flat:
        oir = np.zeros(n)
        ofi = np.zeros(n)
        iopv_vel = np.zeros(n)
    else:
        oir = np.tanh(rng.normal(0.0, 0.8, n))
        ofi = rng.normal(0.0, 4000.0, n)
        iopv_vel = rng.normal(0.0, 2e-5, n)
    trades = mid if flat else mid + rng.uniform(-0.0005, 0.0005, n)
    high = np.maximum.accumulate(trades)
    low = np.minimum.accumulate(trades)
    open_px = np.full(n, mid[0])
    pre_close = np.full(n, mid[0] - 0.004)
    pos = rng.uniform(0.0, 1.0, n)
    return pl.DataFrame({
        "date": [date] * n,
        "exchange": ["SSE"] * n,
        "instrument": ["588000"] * n,
        "channel": [1] * n,
        "ts_ms": [34_200_000 + 3_000 * i for i in range(n)],
        "snap_seq": list(range(n)),
        "flags": [0] * n,
        "mid_px": mid,
        "last_px": trades,
        "bid1_px": bid1,
        "ask1_px": ask1,
        "bid1_qty": bid1_qty,
        "ask1_qty": ask1_qty,
        "depth_bid5": depth_bid5,
        "depth_ask5": depth_ask5,
        "open_px": open_px,
        "high_px": high,
        "low_px": low,
        "pre_close_px": pre_close,
        "quoted_spread_ticks": np.full(n, 1),
        "microprice_dev": rng.normal(0.0, 1e-4, n),
        "oir": oir,
        "wdi": np.tanh(rng.normal(0.0, 0.8, n)),
        "book_slope": rng.normal(0.0, 0.2, n),
        "iopv_premium": rng.normal(0.0, 5e-4, n),
        "iopv_velocity": iopv_vel,
        "rv_60s": np.abs(rng.normal(1e-6, 5e-7, n)),
        "rv_300s": np.abs(rng.normal(2e-6, 8e-7, n)),
        "ofi_15s": ofi,
        "ofi_30s": ofi * rng.uniform(0.8, 1.2, n),
        "ofi_60s": ofi * rng.uniform(0.8, 1.2, n),
        "trade_imbalance_15s": np.clip(rng.normal(0, 0.4, n), -1, 1),
        "trade_imbalance_30s": np.clip(rng.normal(0, 0.4, n), -1, 1),
        "trade_imbalance_60s": np.clip(rng.normal(0, 0.4, n), -1, 1),
        "buy_vol_60s": np.abs(rng.normal(5000, 2000, n)),
        "sell_vol_60s": np.abs(rng.normal(5000, 2000, n)),
        "order_arrival_60s": np.abs(rng.normal(50, 20, n)),
        "cancel_ratio_60s": rng.uniform(0, 1, n),
        "avg_trade_size_60s": np.abs(rng.normal(500, 200, n)),
        "n_trades_60s": np.abs(rng.normal(30, 10, n)),
        "large_trade_share_60s": rng.uniform(0, 1, n),
        "large_trade_net_share_60s": np.clip(rng.normal(0, 0.3, n), -1, 1),
        "trade_gap_ms": np.abs(rng.normal(500, 300, n)),
        "cum_trade_vol": np.cumsum(np.abs(rng.normal(1000, 400, n))),
        "total_bid_vol": total_bid,
        "total_ask_vol": total_ask,
        "bid_orders5": np.abs(rng.normal(20, 8, n)),
        "ask_orders5": np.abs(rng.normal(20, 8, n)),
        "book_event_intensity_60s": np.abs(rng.normal(10, 4, n)),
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


def check_manifest() -> list[str]:
    errs: list[str] = []
    if not MANIFEST.exists():
        return [f"manifest missing: {MANIFEST}"]
    with open(MANIFEST, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list) or len(data) != 14:
        errs.append(f"manifest must be a list of 14, got {type(data)} "
                    f"len={len(data) if hasattr(data, '__len__') else '?'}")
        return errs
    seen = set()
    for i, entry in enumerate(data):
        keys = set(entry.keys())
        if keys != REQUIRED_KEYS:
            errs.append(f"entry {i}: keys {sorted(keys)} != required "
                        f"{sorted(REQUIRED_KEYS)}")
        if entry.get("family") != "R9C":
            errs.append(f"entry {i}: family {entry.get('family')!r} != 'R9C'")
        name = entry.get("name")
        if name not in R9C_NAMES:
            errs.append(f"entry {i}: name {name!r} not in R9C spec names")
        if name in seen:
            errs.append(f"entry {i}: duplicate manifest name {name!r}")
        seen.add(name)
        cols = entry.get("columns_used", [])
        bad = [c for c in cols if c not in WIDE_COLUMNS]
        if bad:
            errs.append(f"entry {i} ({name}): columns not in wide table: {bad}")
        if any(c.startswith("fwd_") for c in cols):
            errs.append(f"entry {i} ({name}): uses fwd_* label column")
        hor = entry.get("target_horizons", [])
        badh = [h for h in hor if h not in VALID_HORIZONS]
        if badh or not hor:
            errs.append(f"entry {i} ({name}): bad horizons {hor}")
    missing = set(R9C_NAMES) - seen
    if missing:
        errs.append(f"manifest missing specs: {sorted(missing)}")
    return errs


def main() -> int:
    # uniqueness vs the whole specs directory
    all_stems = sorted(p.stem for p in SPECS.glob("*.py"))
    assert len(all_stems) == len(set(all_stems)), "duplicate stems in dir"
    n_prior = len(all_stems) - len(R9C_NAMES)

    day1 = make_day("20250701", seed=7)
    day2 = make_day("20250702", seed=9)
    day_zero = make_day("20250703", seed=11, zero_book=True)
    day_flat = make_day("20250704", seed=13, flat=True)
    panel = pl.concat([day1, day2])
    fails: list[str] = []

    for name in R9C_NAMES:
        path = SPECS / f"{name}.py"
        try:
            proto = load_prototype_spec(path)
            assert proto.name == name, f"proto.name {proto.name!r} != {name!r}"
            assert all_stems.count(name) == 1, f"name collision for {name}"

            # multi-day: run compute per (date) part
            n_sig_tot = 0
            for d in ("20250701", "20250702"):
                part = panel.filter(pl.col("date") == d)
                out = check_series(proto.compute(part), len(part))
                n_sig = int(np.sum(~np.isnan(out)))
                assert n_sig > 0, f"all-null output on day {d}"
                n_sig_tot += n_sig

            # prefix causality on day1 (two cutoffs)
            full = check_series(proto.compute(day1), len(day1))
            for cut in (900, 1600):
                trunc = check_series(proto.compute(day1.head(cut)), cut)
                assert series_equal(full[:cut], trunc), (
                    f"prefix mismatch at cut {cut}"
                )

            # empty-book day: all null/neutral, never NaN-as-signal / inf
            zo_out = check_series(proto.compute(day_zero), len(day_zero))
            assert np.all(np.isnan(zo_out) | (zo_out == 0.0)), (
                "empty-book day must be all null/zero"
            )

            # flat-book day: neutral (0.0) or null, no NaN signal
            fl_out = check_series(proto.compute(day_flat), len(day_flat))
            assert np.all(np.isnan(fl_out) | (fl_out == 0.0)), (
                "flat-book day must be all null/zero"
            )

            print(f"PASS {name}: n_sig={n_sig_tot}/{len(panel)}")
        except Exception as exc:  # noqa: BLE001
            fails.append(name)
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")

    # manifest validation
    merrs = check_manifest()
    if merrs:
        print("\nMANIFEST ERRORS:")
        for e in merrs:
            print("  " + e)
        fails.append("__manifest__")
    else:
        print("MANIFEST OK (14 entries, family R9C, columns/horizons valid)")

    print(f"\n{n_prior} prior specs in dir; R9C batch: "
          f"{len(R9C_NAMES) - len([f for f in fails if f != '__manifest__'])}"
          f"/{len(R9C_NAMES)} specs passed"
          + ("" if not merrs else " [+ manifest errors]"))
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
