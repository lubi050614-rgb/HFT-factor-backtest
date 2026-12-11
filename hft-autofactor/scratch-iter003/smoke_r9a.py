"""Smoke test for iter-003 R9A specs (14 premium-velocity time-structure forms).

Per spec: registry load (metadata/name validation, proto.name == file stem),
compute() on EACH day-part of a synthetic 2-day 3s-grid panel, per-part
length/finiteness/warm-up/coverage checks, a per-part causality prefix probe
(lookahead discipline), gated-zero checks, and a fwd_-usage source scan.
Then a manifest cross-check (14 entries, exact keys, family, column subsets).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
SPEC_DIR = REPO / "explore-specs-iter003"

sys.path.insert(0, str(REPO / "python"))
from hft_autofactor.explore.registry import load_prototype_spec  # noqa: E402

NAMES = [
    "premium_vel_momentum_60s",
    "premium_vel_decay_15s",
    "premium_vel_3scale_agree",
    "premium_zaccel_x_oir_agree",
    "premium_vel_x_ofi30_agree",
    "premium_vel_x_ofi60_agree",
    "premium_div_x_ofi15_agree",
    "premium_vel_extreme_1p5sig_x_oir_agree",
    "premium_vel_x_oir_agree_decay",
    "premium_vel_accel_div_15s",
    "premium_vel_oir_agree_share_300s",
    "premium_vel_accel_div_60s",
    "premium_vel_x_ti30_agree",
    "premium_momentum_x_oir_agree",
]

#: specs whose economic gate must produce EXACT zeros on conflict rows
GATED = {
    "premium_vel_3scale_agree",
    "premium_zaccel_x_oir_agree",
    "premium_vel_x_ofi30_agree",
    "premium_vel_x_ofi60_agree",
    "premium_div_x_ofi15_agree",
    "premium_vel_extreme_1p5sig_x_oir_agree",
    "premium_vel_x_oir_agree_decay",
    "premium_vel_x_ti30_agree",
    "premium_momentum_x_oir_agree",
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
ALLOWED_HORIZONS = {"15s", "30s", "60s", "300s", "900s"}


def make_day(n: int, seed: int, date: str, ts0: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    prem = np.cumsum(rng.normal(0.0, 0.25, n))           # bps random walk
    vel = np.diff(prem, prepend=prem[0]) / 3.0 + rng.normal(0, 0.02, n)
    return pl.DataFrame(
        {
            "date": [date] * n,
            "ts_ms": ts0 + np.arange(n, dtype=np.int64) * 3000,
            "iopv_premium": prem,
            "iopv_velocity": vel,
            "oir": np.clip(rng.normal(0.0, 0.35, n), -0.99, 0.99),
            "ofi_15s": np.cumsum(rng.normal(0.0, 50.0, n)) % 5000 - 2500,
            "ofi_30s": np.cumsum(rng.normal(0.0, 70.0, n)) % 7000 - 3500,
            "ofi_60s": np.cumsum(rng.normal(0.0, 100.0, n)) % 10000 - 5000,
            "trade_imbalance_15s": np.clip(rng.normal(0, 0.4, n), -1, 1),
            "trade_imbalance_30s": np.clip(rng.normal(0, 0.4, n), -1, 1),
            "trade_imbalance_60s": np.clip(rng.normal(0, 0.4, n), -1, 1),
        }
    )


def make_panel(rows_per_day: int = 4800) -> pl.DataFrame:
    d1 = make_day(rows_per_day, 910, "20260105", 34_200_000)   # 09:30 open
    d2 = make_day(rows_per_day, 911, "20260106", 34_200_000)
    return pl.concat([d1, d2], how="vertical")


def check_part(name: str, s: object, n: int, gated: bool) -> list[str]:
    """Return a list of failure messages for one day-part (empty = pass)."""
    fails: list[str] = []
    if not isinstance(s, pl.Series):
        try:
            s = pl.Series(values=np.asarray(s))
        except Exception as exc:  # pragma: no cover
            return [f"compute() returned non-convertible {type(s)}: {exc}"]
    if len(s) != n:
        return [f"length {len(s)} != part {n}"]
    f = s.cast(pl.Float64)
    vals = f.drop_nulls().to_numpy()
    if vals.size == 0:
        fails.append("all-null output")
    else:
        if not np.all(np.isfinite(vals)):
            fails.append(f"{int((~np.isfinite(vals)).sum())} non-finite values")
        if vals.size < 0.5 * n:
            fails.append(f"coverage too low: {vals.size}/{n} non-null")
        if gated and not (vals == 0.0).any():
            fails.append("gated spec produced no exact-zero conflict rows")
    if f[0] is not None and not (isinstance(f[0], float) and np.isnan(f[0])):
        fails.append("row 0 not null (warm-up leak)")
    if f.null_count() == 0:
        fails.append("no warm-up nulls at all (suspicious)")
    return fails


def main() -> int:
    panel = make_panel()
    parts = panel.group_by("date", maintain_order=True)
    failures: dict[str, list[str]] = {}
    for name in NAMES:
        errs: list[str] = []
        src = (SPEC_DIR / f"{name}.py").read_text(encoding="utf-8")
        if "fwd_" in src:
            errs.append("source references forbidden fwd_* labels")
        try:
            proto = load_prototype_spec(SPEC_DIR / f"{name}.py")
        except Exception as exc:
            failures[name] = [f"load failed: {exc}"]
            print(f"[FAIL] {name}: load failed: {exc}")
            continue
        if proto.name != name:
            errs.append(f"PROTOTYPE.name={proto.name!r} != file stem {name!r}")
        for date, part in parts:
            tag = f"day={date}"
            try:
                out = proto.compute(part)
            except Exception as exc:
                errs.append(f"{tag}: compute raised: {exc!r}")
                continue
            errs += [f"{tag}: {e}" for e in
                     check_part(name, out, len(part), name in GATED)]
            else_ok = not any(e.startswith(tag) for e in errs)
            if else_ok:
                # causality prefix probe on this part
                m = len(part) // 2
                try:
                    pref = proto.compute(part.head(m))
                    if not isinstance(pref, pl.Series):
                        pref = pl.Series(values=np.asarray(pref))
                    full_head = out.cast(pl.Float64).head(m)
                    if not pref.cast(pl.Float64).equals(
                        full_head, null_equal=True
                    ):
                        diff = (
                            pref.cast(pl.Float64) - full_head
                        ).abs().drop_nulls()
                        errs.append(
                            f"{tag}: causality prefix mismatch: max|diff|="
                            f"{diff.max() if len(diff) else 'n/a'}"
                        )
                except Exception as exc:
                    errs.append(f"{tag}: prefix probe raised: {exc!r}")
        failures[name] = errs
        status = "PASS" if not errs else "FAIL: " + "; ".join(errs)
        print(f"[{status}] {name}")

    # manifest cross-check
    man_path = REPO / "scratch-iter003" / "manifest_iter003_R9A.json"
    try:
        man = json.loads(man_path.read_text(encoding="utf-8"))
        keys = {"name", "family", "hypothesis", "columns_used",
                "target_horizons"}
        assert isinstance(man, list) and len(man) == 14, \
            f"want 14 entries, got {len(man)}"
        mnames = [e["name"] for e in man]
        assert mnames == NAMES, "manifest names/order mismatch vs spec list"
        for e in man:
            assert set(e) == keys, \
                f"{e.get('name')}: keys {sorted(set(e) ^ keys)} wrong"
            assert e["family"] == "R9A", f"{e['name']}: family != R9A"
            assert isinstance(e["columns_used"], list) and e["columns_used"], \
                f"{e['name']}: columns_used empty"
            bad = set(e["columns_used"]) - WIDE_COLUMNS
            assert not bad, f"{e['name']}: columns not in wide table: {bad}"
            assert not any(c.startswith("fwd_") for c in e["columns_used"]), \
                f"{e['name']}: fwd_* column in columns_used"
            th = e["target_horizons"]
            assert isinstance(th, list) and th, f"{e['name']}: no horizons"
            badh = set(th) - ALLOWED_HORIZONS
            assert not badh, f"{e['name']}: invalid horizons {badh}"
        print("[PASS] manifest_iter003_R9A.json "
              "(14 entries, exact keys, family, names, columns, horizons)")
    except Exception as exc:
        failures["__manifest__"] = [str(exc)]
        print(f"[FAIL] manifest: {exc}")

    n_fail = sum(1 for v in failures.values() if v)
    print(f"\n{len(NAMES) - n_fail}/{len(NAMES)} specs passed smoke test")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
