"""Smoke test for iter-003 R8B specs (14 premium/IOPV conditional dynamics).

Per spec: registry load (metadata/name validation), compute() on a synthetic
4800-row day, length/finiteness/warm-up checks, and a causality prefix probe.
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
    "premium_vel_x_oir_agree",
    "premium_vel_x_ofi15_agree",
    "premium_vel_x_ti60_agree",
    "premium_vel_x_oir_div",
    "premium_stale_flow_ext",
    "premium_flow_zgap_60s",
    "premium_zaccel_ts_agree",
    "premium_vel_ts_agree",
    "premium_zaccel_x_ofi15_agree",
    "premium_zext_x_spreadwide",
    "premium_vel_x_spreadnarrow",
    "premium_zext_x_spreadnarrow",
    "premium_vel_x_ti15_agree",
    "premium_vel_15x60_agree",
]


def make_panel(n: int = 4800, seed: int = 810) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    prem = np.cumsum(rng.normal(0.0, 0.25, n))          # bps random walk
    vel = np.diff(prem, prepend=prem[0]) / 3.0 + rng.normal(0, 0.02, n)
    spread = rng.integers(1, 6, n)                      # ticks 1..5
    return pl.DataFrame(
        {
            "iopv_premium": prem,
            "iopv_velocity": vel,
            "oir": np.clip(rng.normal(0.0, 0.35, n), -0.99, 0.99),
            "ofi_15s": np.cumsum(rng.normal(0.0, 50.0, n)) % 5000 - 2500,
            "ofi_60s": np.cumsum(rng.normal(0.0, 100.0, n)) % 10000 - 5000,
            "trade_imbalance_15s": np.clip(rng.normal(0, 0.4, n), -1, 1),
            "trade_imbalance_60s": np.clip(rng.normal(0, 0.4, n), -1, 1),
            "quoted_spread_ticks": spread,
        }
    )


def check_series(name: str, s: object, n: int) -> list[str]:
    """Return a list of failure messages (empty = pass)."""
    fails: list[str] = []
    if not isinstance(s, pl.Series):
        try:
            s = pl.Series(values=np.asarray(s))
        except Exception as exc:  # pragma: no cover
            return [f"compute() returned non-convertible {type(s)}: {exc}"]
    if len(s) != n:
        fails.append(f"length {len(s)} != panel {n}")
        return fails
    f = s.cast(pl.Float64)
    vals = f.drop_nulls().to_numpy()
    if vals.size == 0:
        fails.append("all-null output")
    else:
        if not np.all(np.isfinite(vals)):
            fails.append(f"{int((~np.isfinite(vals)).sum())} non-finite values")
    if f[0] is not None and not (isinstance(f[0], float) and np.isnan(f[0])):
        fails.append("row 0 not null (warm-up leak)")
    if f.null_count() == 0:
        fails.append("no warm-up nulls at all (suspicious)")
    return fails


def main() -> int:
    panel = make_panel()
    n = len(panel)
    m = n // 2
    failures: dict[str, list[str]] = {}
    for name in NAMES:
        errs: list[str] = []
        try:
            proto = load_prototype_spec(SPEC_DIR / f"{name}.py")
        except Exception as exc:
            failures[name] = [f"load failed: {exc}"]
            continue
        if proto.name != name:
            errs.append(f"PROTOTYPE.name={proto.name!r} != file stem {name!r}")
        try:
            out = proto.compute(panel)
            errs += check_series(name, out, n)
        except Exception as exc:
            errs.append(f"compute raised: {exc!r}")
        else:
            # causality prefix probe: compute on prefix == prefix of compute
            try:
                pref = proto.compute(panel.head(m))
                if not isinstance(pref, pl.Series):
                    pref = pl.Series(values=np.asarray(pref))
                full_head = out.cast(pl.Float64).head(m)
                if not pref.cast(pl.Float64).equals(full_head, null_equal=True):
                    diff = (pref.cast(pl.Float64) - full_head).abs().drop_nulls()
                    errs.append(
                        "causality prefix mismatch: max|diff|="
                        f"{diff.max() if len(diff) else 'n/a'}"
                    )
            except Exception as exc:
                errs.append(f"prefix probe raised: {exc!r}")
        failures[name] = errs
        status = "PASS" if not errs else "FAIL: " + "; ".join(errs)
        print(f"[{status}] {name}")

    # manifest cross-check
    man_path = REPO / "scratch-iter003" / "manifest_iter003_R8B.json"
    try:
        man = json.loads(man_path.read_text(encoding="utf-8"))
        keys = {"name", "family", "hypothesis", "columns_used", "target_horizons"}
        assert isinstance(man, list) and len(man) == 14, f"want 14 entries, got {len(man)}"
        mnames = [e["name"] for e in man]
        assert mnames == NAMES, "manifest names/order mismatch vs spec list"
        for e in man:
            assert keys <= set(e), f"missing keys in {e.get('name')}: {keys - set(e)}"
            assert e["family"] == "R8B"
        print("[PASS] manifest_iter003_R8B.json (14 entries, keys, family, name order)")
    except Exception as exc:
        failures["__manifest__"] = [str(exc)]
        print(f"[FAIL] manifest: {exc}")

    n_fail = sum(1 for v in failures.values() if v)
    print(f"\n{len(NAMES) - n_fail}/{len(NAMES)} specs passed smoke test")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
