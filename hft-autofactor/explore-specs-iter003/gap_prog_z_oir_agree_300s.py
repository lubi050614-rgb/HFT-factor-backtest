"""Explore-lane prototype spec (iter-003 R8, family R8C).

gap_prog_z_oir_agree_300s: gap-progress REGIME SURPRISE confirmed by touch
flow: z_300 of the gap-progress ratio r emitted only when its sign matches
the touch pressure in the gap direction, amplified by |oir|. Level-regime
branch of the gap dynamics (vs the velocity branch
gap_prog_vel_oir_agree_15s). Days without a real overnight gap are null.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100       # 100 x 3s rows = 300s trailing z window
EPS_GAP = 1e-3  # below ~1 tick of overnight gap the regime is undefined


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """z_r * |oir| when sign(z_r)==sign(oir*sign(gap)), else 0.

    Warm-up (300s z window) and gapless-day rows null. z_r > 0 means the
    gap is holding / extending RELATIVE to the recent regime; z_r < 0
    means it is filling relative to the recent regime.
    """
    gap = pl.col("open_px") - pl.col("pre_close_px")
    valid = gap.abs() >= EPS_GAP
    r = (
        pl.when(valid)
        .then((pl.col("mid_px") - pl.col("pre_close_px")) / gap)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )
    z_r = _z(r, W)
    flow_dir = pl.col("oir") * gap.sign()
    agree = (z_r.sign() == flow_dir.sign()).cast(pl.Float64)
    raw = z_r * flow_dir.abs() * agree
    out = (
        pl.when(valid)
        .then(raw)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )
    return part.select(out.alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="gap_prog_z_oir_agree_300s",
    mechanism=(
        "Flow-confirmed gap-regime state: the trailing-300s z of the gap-"
        "progress ratio r = (mid - pre_close)/(open - pre_close) says "
        "whether the overnight repricing is holding/EXTENDING versus "
        "recently, or actively being GIVEN BACK, in regime-surprise "
        "units. Gated on touch agreement: a holding/extension regime "
        "confirmed by touch pressure in the gap direction is a ratified "
        "overnight move (quotes and progress state align -- persistence "
        "expected); a filling regime confirmed by anti-gap touch "
        "pressure is a quote-supported fill (fill pressure expected to "
        "continue into the pre-close magnet). Conflict cells -- progress "
        "state drifting one way while the touch leans the other -- are "
        "exactly zero: those are the unstable rows where one leg is "
        "about to snap the other back. The z-transform (vs the raw level "
        "that died IS-dead as gap_fill_ratio in round 3) removes the "
        "per-day baseline: a gap that has sat at r = 0.9 all morning is "
        "z-neutral even though far from filled; the signal is the "
        "UNUSUALNESS of the current progress, the only part with short-"
        "horizon information. Gapless days have no regime and are null."
    ),
    info_set="mid_px, open_px, pre_close_px, oir",
    inspiration=(
        "iter-003 R8C family brief direction 5 (gap-fill vs gap-extend "
        "regimes conditioned on intraday flow); round-3 death of the raw "
        "gap_fill_ratio level motivated the regime-z transform; "
        "agreement gating per the round-5 interaction lessons; level-"
        "state companion of gap_prog_vel_oir_agree_15s."
    ),
    compute=compute,
)
