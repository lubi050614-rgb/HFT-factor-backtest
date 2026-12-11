"""Smoke test for iter-003 R18C specs (14 specs: lens-GATE form expansion --
the pure 0/1 regime-indicator interaction that beat double-weighting in R17,
ported to never-gated carriers across the four trade-behavior lenses).

odd_wdi_quad_dur gates (ltns/ltshare/tradegap), five_one_consensus
xwin-persist KING gates (ltns/ltshare), fbi_lead premiumlevel dur lineage
gates (ltns/ltshare), touchconc fade dur 150s gates (ltns/ntrades),
oir/ofi fbi meanrun ltshare gates, five_one_odd ltshare-lens ntrades gate,
touchconc ofi-agree ntrades gate, wdi fade dur 60s tradegap gate.

Synthetic multi-day 3s-grid panel with all four trade-behavior lens columns
(large_trade_net_share_60s, large_trade_share_60s, n_trades_60s,
trade_gap_ms) plus iopv_premium; per spec: registry load (metadata/name
validation, proto.name == file stem), compute() on each (date) part with
length/NaN/warm-up discipline checks, exact-zero gate rows + nonzero
ignition per day, gate density nonzero-but-partial (pooled), a per-part
causality prefix probe, a non-constant panel check, exact gate-string
verification (split + criteria), plus manifest cross-check and a global
name-uniqueness scan.
"""
from __future__ import annotations

import ast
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
    "odd_wdi_quad_dur_ltns_gate",
    "odd_wdi_quad_dur_ltshare_gate",
    "odd_wdi_quad_dur_tradegap_gate",
    "five_one_consensus_xwin_persist_dur_ltns_gate",
    "five_one_consensus_xwin_persist_dur_ltshare_gate",
    "fbi_lead_premiumlevel_quad_dur_ltns_gate",
    "fbi_lead_premiumlevel_quad_dur_ltshare_gate",
    "touchconc_zext_fade_dur_150s_ltns_gate",
    "touchconc_zext_fade_dur_150s_ntrades_gate",
    "oir_fbi_zvel_agree_meanrun_ltshare_gate",
    "ofi_fbi_zvel_agree_meanrun_ltshare_gate",
    "five_one_odd_consensus_dur_ltshare_ntrades_gate",
    "touchconc_zext_ofi_agree_dur_ntrades_gate",
    "wdi_zext_fade_dur_60s_tradegap_gate",
]

# ALL 14 are lens-gate specs: carrier x 1[|z_300(lens)| >= 1.0], exact zero
# outside regime rows.
GATED = set(NAMES)

# runner-baked gate strings; must appear verbatim in every mechanism
GATE_SPLIT = "train 55d / OOS 10d + 1d embargo, purged day-blocked walk-forward"
GATE_CRITERIA = (
    "RankIC-primary: per horizon IS+OOS Newey-West |t|>=2.0, retention>=0.5 "
    "same sign, |IS mean IC|>=0.03 and |OOS mean IC|>=0.03; panel "
    "|Spearman|<=0.85; pooled dedup |Spearman|<=0.85."
)

WARMUP_MIN = 99  # a single 100-row trailing window nulls rows 0..98

WIDE_COLS = {
    "ask1_px", "ask1_qty", "ask_orders5", "avg_trade_size_60s", "bid1_px",
    "bid1_qty", "bid_orders5", "book_event_intensity_60s", "book_slope",
    "buy_vol_60s", "cancel_ratio_60s", "channel", "cum_trade_vol", "date",
    "depth_ask5", "depth_bid5", "exchange", "flags", "high_px",
    "instrument", "iopv_premium", "iopv_velocity",
    "large_trade_net_share_60s", "large_trade_share_60s", "last_px",
    "low_px", "microprice_dev", "mid_px", "n_trades_60s", "ofi_15s",
    "ofi_30s", "ofi_60s", "oir", "open_px", "order_arrival_60s",
    "pre_close_px", "quoted_spread_ticks", "rv_300s", "rv_60s",
    "sell_vol_60s", "snap_seq", "total_ask_vol", "total_bid_vol",
    "trade_gap_ms", "trade_imbalance_15s", "trade_imbalance_30s",
    "trade_imbalance_60s", "ts_ms", "wdi",
}
VALID_HORIZONS = {"15s", "30s", "60s", "300s", "900s"}


def make_day(date: str, n: int, seed: int) -> pl.DataFrame:
    """One synthetic 3s-grid day driven by a latent AR(1) pressure."""
    rng = np.random.default_rng(seed)
    p = np.zeros(n)
    eps = rng.normal(0.0, 0.30, n)
    for t in range(1, n):
        p[t] = 0.97 * p[t - 1] + eps[t]

    oir = np.clip(p + rng.normal(0.0, 0.25, n), -0.99, 0.99)
    wdi = np.clip(0.9 * p + rng.normal(0.0, 0.25, n), -0.99, 0.99)

    # touch concentration shares (correlated with pressure, in (0.05, 0.95))
    bshare = np.clip(0.35 + 0.10 * p + rng.normal(0.0, 0.12, n), 0.05, 0.95)
    ashare = np.clip(0.35 - 0.10 * p + rng.normal(0.0, 0.12, n), 0.05, 0.95)

    # deep book: full-book imbalance follows pressure
    imb = np.clip(0.8 * p + rng.normal(0.0, 0.25, n), -0.95, 0.95)
    liq = rng.lognormal(8.0, 0.3, n)
    tb = liq * (1.0 + imb) / 2.0
    ta = liq * (1.0 - imb) / 2.0

    # depth5 = fraction of total; touch = share of depth5
    db = tb * rng.uniform(0.30, 0.70, n)
    da = ta * rng.uniform(0.30, 0.70, n)
    bq = db * bshare
    aq = da * ashare

    ofi15 = 400.0 * p + rng.normal(0.0, 250.0, n)
    iopv_vel = 0.02 * p + rng.normal(0.0, 0.02, n)
    iopv_prem = 0.002 * p + rng.normal(0.0, 0.0015, n)

    # the four R18C trade-behavior lens columns
    ltns = np.clip(0.40 * np.tanh(p) + rng.normal(0.0, 0.25, n), -0.99, 0.99)
    ltshare = np.clip(0.30 + 0.12 * np.tanh(p) + rng.normal(0.0, 0.10, n), 0.02, 0.98)
    ntrades = np.exp(5.0 + 0.35 * rng.normal(0.0, 1.0, n) + 0.30 * p)
    tradegap = np.exp(7.0 + 0.45 * rng.normal(0.0, 1.0, n) - 0.25 * p)

    # mid-price random walk loosely driven by pressure; open fixed at mid[0]
    steps = rng.normal(0.0, 3.0e-4, n) + 5.0e-5 * np.tanh(p)
    steps[0] = 0.0
    mid = 1.050 + np.cumsum(steps)
    open_px = np.full(n, mid[0])

    ts = 34_200_000 + np.arange(n, dtype=np.int64) * 3_000  # 09:30:00 + 3s grid
    return pl.DataFrame(
        {
            "date": [date] * n,
            "ts_ms": ts,
            "iopv_velocity": iopv_vel,
            "iopv_premium": iopv_prem,
            "oir": oir,
            "wdi": wdi,
            "large_trade_net_share_60s": ltns,
            "large_trade_share_60s": ltshare,
            "n_trades_60s": ntrades,
            "trade_gap_ms": tradegap,
            "bid1_qty": bq,
            "ask1_qty": aq,
            "depth_bid5": db,
            "depth_ask5": da,
            "total_bid_vol": tb,
            "total_ask_vol": ta,
            "ofi_15s": ofi15,
            "mid_px": mid,
            "open_px": open_px,
        }
    )


def make_panel(n_per_day: int = 4200) -> pl.DataFrame:
    return pl.concat(
        [
            make_day("20260701", n_per_day, seed=1801),
            make_day("20260702", n_per_day, seed=1802),
        ]
    )


def check_part_series(name: str, s: object, n: int) -> list[str]:
    """Length / NaN / warm-up / gate discipline for one part output."""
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
    elif not np.all(np.isfinite(vals)):
        fails.append(f"{int((~np.isfinite(vals)).sum())} non-finite values")
    if f.null_count() < WARMUP_MIN:
        fails.append(f"only {f.null_count()} nulls (< {WARMUP_MIN} warm-up)")
    first = f[0]
    if first is not None and not (isinstance(first, float) and np.isnan(first)):
        fails.append("row 0 not null (warm-up leak)")
    if name in GATED and vals.size:
        n_zero = int((vals == 0.0).sum())
        n_nonzero = int((vals != 0.0).sum())
        if n_zero == 0:
            fails.append("gate never closed (no exact-zero rows)")
        if n_nonzero == 0:
            fails.append("gate never opened (0 nonzero rows)")
    return fails


def gate_density(s: pl.Series) -> tuple[float, int, int]:
    """(fraction of non-null rows that are nonzero, n_nonzero, n_zero)."""
    f = s.cast(pl.Float64)
    vals = f.drop_nulls().to_numpy()
    if vals.size == 0:
        return 0.0, 0, 0
    nz = int((vals != 0.0).sum())
    return nz / vals.size, nz, int((vals == 0.0).sum())


def main() -> int:
    panel = make_panel()
    parts = [g.sort("ts_ms") for g in panel.partition_by("date")]
    print(f"panel: {len(panel)} rows, {len(parts)} day-parts "
          f"({[len(pt) for pt in parts]})")

    failures: dict[str, list[str]] = {}
    for name in NAMES:
        errs: list[str] = []
        pooled: list[np.ndarray] = []
        densities: list[float] = []
        try:
            proto = load_prototype_spec(SPEC_DIR / f"{name}.py")
        except Exception as exc:
            failures[name] = [f"load failed: {exc}"]
            print(f"[FAIL] {name}: load failed: {exc}")
            continue
        if proto.name != name:
            errs.append(f"PROTOTYPE.name={proto.name!r} != file stem {name!r}")
        # runner-baked gate strings must appear verbatim in the mechanism
        if GATE_SPLIT not in proto.mechanism:
            errs.append("mechanism missing exact split string")
        if GATE_CRITERIA not in proto.mechanism:
            errs.append("mechanism missing exact criteria string")
        for di, part in enumerate(parts):
            n = len(part)
            m = n // 2
            try:
                out = proto.compute(part)
                errs += [f"d{di}: {e}" for e in check_part_series(name, out, n)]
            except Exception as exc:
                errs.append(f"d{di}: compute raised: {exc!r}")
                continue
            if not isinstance(out, pl.Series):
                out = pl.Series(values=np.asarray(out))
            pooled.append(out.cast(pl.Float64).drop_nulls().to_numpy())
            if name in GATED:
                dens, nz, nzr = gate_density(out)
                densities.append(dens)
                if nz == 0:
                    errs.append(f"d{di}: gate never opened (0 nonzero rows)")
                if nzr == 0:
                    errs.append(f"d{di}: gate never closed (0 zero rows)")
            # causality prefix probe on the part
            try:
                pref = proto.compute(part.head(m))
                if not isinstance(pref, pl.Series):
                    pref = pl.Series(values=np.asarray(pref))
                full_head = out.cast(pl.Float64).head(m)
                if not pref.cast(pl.Float64).equals(full_head, null_equal=True):
                    diff = (pref.cast(pl.Float64) - full_head).abs().drop_nulls()
                    errs.append(
                        f"d{di}: causality prefix mismatch: max|diff|="
                        f"{diff.max() if len(diff) else 'n/a'}"
                    )
            except Exception as exc:
                errs.append(f"d{di}: prefix probe raised: {exc!r}")
        # non-constant panel check (constant panel = -1.0 NaN-corr sentinel
        # = implementation death on the server)
        allv = np.concatenate(pooled) if pooled else np.array([])
        if allv.size > 0 and float(np.std(allv)) == 0.0:
            errs.append("constant panel output (no rank information)")
        # gate density must be nonzero-but-partial pooled: not all-zero,
        # not all-pass
        if allv.size > 0:
            frac_nz = float((allv != 0.0).sum()) / allv.size
            if frac_nz == 0.0:
                errs.append("pooled gate density all-zero")
            elif frac_nz == 1.0:
                errs.append("pooled gate density all-pass (no zero mass)")
        failures[name] = errs
        dens = f" gate-density/day={['%.3f' % d for d in densities]}" if densities else ""
        status = "PASS" if not errs else "FAIL: " + "; ".join(errs)
        print(f"[{status}] {name}{dens}")

    # global name uniqueness across the whole spec directory
    try:
        seen: dict[str, str] = {}
        dupes: list[str] = []
        for path in sorted(SPEC_DIR.glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            pname = None
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name) and tgt.id == "PROTOTYPE":
                            call = node.value
                            if isinstance(call, ast.Call):
                                for kw in call.keywords:
                                    if (kw.arg == "name"
                                            and isinstance(kw.value, ast.Constant)):
                                        pname = kw.value.value
            if pname is None:
                dupes.append(f"{path.name}: no PROTOTYPE name found")
                continue
            if pname in seen:
                dupes.append(f"name '{pname}' in {seen[pname]} AND {path.name}")
            seen[pname] = path.name
        for n0 in NAMES:
            if n0 not in seen:
                dupes.append(f"batch name {n0} missing from directory scan")
        if dupes:
            failures["__uniqueness__"] = dupes
            for d in dupes:
                print(f"[FAIL] uniqueness: {d}")
        else:
            print(f"[PASS] name uniqueness ({len(seen)} unique prototype names)")
    except Exception as exc:
        failures["__uniqueness__"] = [str(exc)]
        print(f"[FAIL] uniqueness scan: {exc}")

    # manifest cross-check
    man_path = REPO / "scratch-iter003" / "manifest_iter003_R18C.json"
    try:
        man = json.loads(man_path.read_text(encoding="utf-8"))
        keys = {"name", "family", "hypothesis", "columns_used", "target_horizons"}
        assert isinstance(man, list) and len(man) == 14, \
            f"want 14 entries, got {len(man) if isinstance(man, list) else type(man)}"
        assert [e["name"] for e in man] == NAMES, \
            "manifest names/order mismatch vs spec list"
        for e in man:
            assert set(e.keys()) == keys, \
                f"{e.get('name')}: keys {sorted(e.keys())} != required {sorted(keys)}"
            assert e["family"] == "R18C", f"{e['name']}: family != R18C"
            assert isinstance(e["hypothesis"], str) and e["hypothesis"].strip()
            assert isinstance(e["columns_used"], list) and e["columns_used"], \
                f"{e['name']}: empty columns_used"
            bad = set(e["columns_used"]) - WIDE_COLS
            assert not bad, f"{e['name']}: columns not in wide table: {bad}"
            assert "fwd_" not in json.dumps(e["columns_used"])
            assert isinstance(e["target_horizons"], list) and e["target_horizons"]
            badh = set(e["target_horizons"]) - VALID_HORIZONS
            assert not badh, f"{e['name']}: invalid horizons {badh}"
        print("[PASS] manifest_iter003_R18C.json (14 entries, exact keys, family, "
              "name order, columns subset, horizons)")
    except Exception as exc:
        failures["__manifest__"] = [str(exc)]
        print(f"[FAIL] manifest: {exc}")

    n_fail = sum(1 for v in failures.values() if v)
    total = len(NAMES) + 2  # specs + uniqueness + manifest
    print(f"\n{total - n_fail}/{total} checks passed "
          f"({len(NAMES) - sum(1 for n0 in NAMES if failures.get(n0))}/14 specs)")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
