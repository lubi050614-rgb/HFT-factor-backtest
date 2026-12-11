"""Smoke test for the iter-003 R9D spec batch (family R9D, 14 specs).

Anchor agree-gate extension: range position / deviation-from-open under
flow-confirmation gates. Checks per spec:
  1. load_prototype_spec imports the file and validates metadata;
  2. PROTOTYPE.name == file stem and is unique across the specs dir;
  3. compute() runs per part on a synthetic MULTI-DAY 3s-grid panel
     (including a flat-range day to test the zero-range guard), returns an
     aligned Series with non-null signal rows and no NaN/inf values;
  4. prefix causality: compute on a truncated prefix equals the full-run
     values over the same rows (no future-row dependence);
  5. flat-range day discipline: position-based specs emit all null;
     dev-from-open specs emit null/zero only (never NaN);
  6. warm-up discipline: row 0 null, at least some warm-up nulls;
  7. manifest cross-check: 14 entries, EXACT key set, family R9D, name
     order, columns_used subset of the wide table, legal horizons.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
SPECS = REPO / "explore-specs-iter003"

sys.path.insert(0, str(REPO / "python"))
from hft_autofactor.explore.registry import load_prototype_spec  # noqa: E402

R9D_NAMES = [
    "dev_open_vel_x_oir_agree_15s",
    "range_pos_vel_x_ofi15_agree_15s",
    "dev_open_vel_x_ofi15_agree_15s",
    "range_pos_vel_triple_agree_15s",
    "range_pos_accel_x_oir_agree_15s",
    "dev_open_zaccel_x_oir_agree_15s",
    "range_pos_vel_x_oir_div_15s",
    "dev_open_vel_x_oir_div_15s",
    "range_pos_vel_x_ti15_agree_15s",
    "range_pos_vel_decay_x_oir_agree_15s",
    "dev_open_z_x_ti15_agree_15s",
    "anchor_conflict_dur_60s",
    "range_pos_vel_3scale_agree",
    "range_pos_breakout_confirm_15s",
]

# flat-range day must be ALL NULL for these (position undefined when
# cum_max - cum_min == 0)
POS_SPECS = {
    "range_pos_vel_x_ofi15_agree_15s",
    "range_pos_vel_triple_agree_15s",
    "range_pos_accel_x_oir_agree_15s",
    "range_pos_vel_x_oir_div_15s",
    "range_pos_vel_x_ti15_agree_15s",
    "range_pos_vel_decay_x_oir_agree_15s",
    "anchor_conflict_dur_60s",
    "range_pos_vel_3scale_agree",
    "range_pos_breakout_confirm_15s",
}
# flat-range day must be null-or-zero (dev-from-open is constantly 0;
# z-scores of constants map to 0.0 per the causal_zscore convention)
DEV_SPECS = {
    "dev_open_vel_x_oir_agree_15s",
    "dev_open_vel_x_ofi15_agree_15s",
    "dev_open_zaccel_x_oir_agree_15s",
    "dev_open_vel_x_oir_div_15s",
    "dev_open_z_x_ti15_agree_15s",
}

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
LEGAL_HORIZONS = {"15s", "30s", "60s", "300s", "900s"}


def make_day(date: str, n: int = 1800, flat: bool = False,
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
    trades = mid.copy() if flat else mid + rng.uniform(-0.0005, 0.0005, n)
    high = np.maximum.accumulate(trades)
    low = np.minimum.accumulate(trades)
    return pl.DataFrame({
        "date": [date] * n,
        "instrument": ["588000"] * n,
        "ts_ms": [34_200_000 + 3_000 * i for i in range(n)],
        "mid_px": mid,
        "last_px": trades,
        "open_px": np.full(n, mid[0]),
        "pre_close_px": np.full(n, mid[0] - 0.004),
        "high_px": high,
        "low_px": low,
        "oir": np.tanh(rng.normal(0.0, 0.8, n)),
        "ofi_15s": rng.normal(0.0, 4000.0, n),
        "trade_imbalance_15s": np.clip(rng.normal(0, 0.4, n), -1, 1),
    })


def check_series(out: object, n: int) -> np.ndarray:
    """Assert aligned Series with finite non-null values; return numpy view.

    Nulls map to NaN in the numpy view; actual NaN leakage inside
    non-null values is caught via drop_nulls + isfinite.
    """
    assert isinstance(out, pl.Series), f"compute returned {type(out)}"
    assert len(out) == n, f"length {len(out)} != {n}"
    f = out.cast(pl.Float64)
    vals = f.drop_nulls().to_numpy()
    assert np.all(np.isfinite(vals)), "non-finite values in non-null rows"
    return f.to_numpy()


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
    n_prior = len(all_stems) - len(R9D_NAMES)

    day1 = make_day("20250701", seed=7)
    day2 = make_day("20250702", seed=8)
    day_flat = make_day("20250703", flat=True, seed=13)
    panel = pl.concat([day1, day2, day_flat])
    parts = {key[0]: g for key, g in panel.group_by("date", maintain_order=True)}

    fails: list[str] = []
    for name in R9D_NAMES:
        path = SPECS / f"{name}.py"
        try:
            proto = load_prototype_spec(path)
            assert proto.name == name, f"proto.name {proto.name!r} != {name!r}"
            assert all_stems.count(name) == 1, f"name collision for {name}"

            # multi-day per-part run
            outs = {}
            for d, g in parts.items():
                outs[d] = check_series(proto.compute(g), len(g))
            n_sig = int(sum(np.sum(~np.isnan(v)) for v in outs.values()))
            n_sig_normal = int(
                np.sum(~np.isnan(outs["20250701"]))
                + np.sum(~np.isnan(outs["20250702"]))
            )
            assert n_sig_normal > 0, "all-null output on normal days"

            # warm-up discipline: row 0 null, some warm-up nulls overall
            for d, v in outs.items():
                assert np.isnan(v[0]), f"row 0 not null on {d} (warm-up leak)"
            assert n_sig < sum(len(v) for v in outs.values()), (
                "no warm-up nulls at all (suspicious)"
            )

            # prefix causality on day1 (two cutoffs)
            full1 = outs["20250701"]
            for cut in (700, 1300):
                trunc = check_series(proto.compute(day1.head(cut)), cut)
                assert series_equal(full1[:cut], trunc), (
                    f"prefix mismatch at cut {cut}"
                )

            # flat-range day discipline
            fl = outs["20250703"]
            if name in POS_SPECS:
                assert np.all(np.isnan(fl)), (
                    "flat day must be all null for position specs"
                )
            if name in DEV_SPECS:
                assert np.all(np.isnan(fl) | (fl == 0.0)), (
                    "flat day must be null/zero for dev-from-open specs"
                )

            print(f"PASS {name}: n_sig={n_sig}/{len(panel)} "
                  f"(normal days {n_sig_normal})")
        except Exception as exc:  # noqa: BLE001
            fails.append(name)
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")

    # manifest cross-check
    man_path = REPO / "scratch-iter003" / "manifest_iter003_R9D.json"
    try:
        man = json.loads(man_path.read_text(encoding="utf-8"))
        keys = {"name", "family", "hypothesis", "columns_used",
                "target_horizons"}
        assert isinstance(man, list) and len(man) == 14, (
            f"want 14 entries, got {len(man)}"
        )
        assert [e["name"] for e in man] == R9D_NAMES, (
            "manifest names/order mismatch vs spec list"
        )
        for e in man:
            assert set(e) == keys, (
                f"{e.get('name')}: key set {set(e)} != required {keys}"
            )
            assert e["family"] == "R9D", f"{e['name']}: family != R9D"
            assert e["hypothesis"].strip(), f"{e['name']}: empty hypothesis"
            assert e["columns_used"], f"{e['name']}: empty columns_used"
            extra = set(e["columns_used"]) - WIDE_COLUMNS
            assert not extra, f"{e['name']}: columns not in wide table: {extra}"
            assert "microprice_dev" not in e["columns_used"], (
                f"{e['name']}: microprice_dev base forbidden"
            )
            assert "wdi" not in e["columns_used"], (
                f"{e['name']}: wdi base forbidden"
            )
            bad_h = set(e["target_horizons"]) - LEGAL_HORIZONS
            assert e["target_horizons"] and not bad_h, (
                f"{e['name']}: illegal horizons {bad_h or 'EMPTY'}"
            )
        print("[PASS] manifest_iter003_R9D.json (14 entries, exact keys, "
              "family, name order, columns, horizons)")
    except Exception as exc:  # noqa: BLE001
        fails.append("__manifest__")
        print(f"FAIL __manifest__: {type(exc).__name__}: {exc}")

    print(f"\n{n_prior} prior specs in dir; R9D batch: "
          f"{len(R9D_NAMES) - len(fails)}/{len(R9D_NAMES)} passed")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
