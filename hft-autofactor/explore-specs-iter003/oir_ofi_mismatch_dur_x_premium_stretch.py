"""Explore-lane prototype spec (iter-003 R10, family R10C).

oir_ofi_mismatch_dur_x_premium_stretch: ofi-signed resting-vs-live mismatch
share emitted ONLY when the premium LEVEL is stretched (|z_300(iopv_premium)|
>= 1.5) -- which way live flow points while the gap is stretched decides the
AP resolution direction.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing window for z AND mismatch share
GATE = 1.5   # |z_300(iopv_premium)| stretch threshold


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """ofi-signed oir-vs-ofi mismatch share x stretch gate; else 0.0."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    mm = (zo.sign() != zf.sign()).cast(pl.Float64)
    share = mm.rolling_mean(window_size=W, min_samples=W)
    zp = _z(pl.col("iopv_premium"), W)
    gate = (zp.abs() >= GATE).cast(pl.Float64)
    return part.select((share * zf.sign() * gate).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_ofi_mismatch_dur_x_premium_stretch",
    mechanism=(
        "Flow direction while the gap is stretched: the ofi-signed resting-vs-"
        "live mismatch share (oir z-sign vs ofi_15s z-sign disagreement, as in "
        "oir_ofi_mismatch_dur) emitted ONLY when the premium level is stretched "
        "(|z_300(iopv_premium)| >= 1.5); non-stretched rows exactly 0.0. When a "
        "large premium gap exists and the resting book has been disagreeing with "
        "live order flow for minutes, the direction live flow is pulling decides "
        "which way the AP restoration resolves the gap: flow pointing WITH the "
        "gap says demand still feeds the displacement (gap holds/extends), flow "
        "pointing AGAINST the gap says restoration is already pulling it closed. "
        "Conditioning the flow-layer mismatch on a premium stretch concentrates "
        "the sample on the rows where restoration economics are active and "
        "differentiates this from the ungated oir_ofi_mismatch_dur. Value carries "
        "the ofi sign; predicted positive RankIC. Warm-up null, regime-gated rows "
        "exactly zero."
    ),
    info_set="iopv_premium, oir, ofi_15s",
    inspiration=(
        "iter-003 R10C family brief: regime-gating the resting-vs-live flow "
        "mismatch duration onto stretched-premium rows (|z|>=1.5) -- the live-"
        "flow direction decides AP gap-resolution direction."
    ),
    compute=compute,
)
