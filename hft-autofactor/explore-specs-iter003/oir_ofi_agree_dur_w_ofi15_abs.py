"""Explore-lane prototype spec (iter-003 R12, family R12D).

oir_ofi_agree_dur_w_ofi15_abs: flow-conviction-scaled form of the admitted
oir_ofi_agree_dur -- the dual-flow agreement duration weighted continuously
by |z_300(ofi_15s)|; algebraically the agree share times the signed flow z.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND agreement share


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """sign(ofi z) x |z_300(ofi_15s)| x agreement share; warm-up null."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    agree = (zo.sign() == zf.sign()).cast(pl.Float64)
    share = agree.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * zf.sign() * zf.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_ofi_agree_dur_w_ofi15_abs",
    mechanism=(
        "Flow-conviction-scaled dual-flow continuation: the admitted "
        "oir_ofi_agree_dur -- trailing-300s share of rows where the resting "
        "oir z-sign and the live ofi_15s z-sign agree, signed by the flow "
        "-- multiplied by |z_300(ofi_15s)|; algebraically the agreement "
        "share times the signed z_300 of flow. The continuation claim is "
        "the parent's (demand stacked on both the posted book and the live "
        "stream), scaled by the live stream's extremity: agreement during "
        "an extreme flow regime is trend-with-fuel, agreement during tepid "
        "flow is chop. This keeps the frequency share and scales rows "
        "(champion w_oir_abs recipe), explicitly NOT the round-11-dead "
        "oir_ofi_agree_ext_dur frequency-to-extremity reweighting of the "
        "aggregate pair share. Predicted positive RankIC at 15-900s; "
        "clone risk against the parent is the stated falsifier. Warm-up "
        "null, never zero-filled."
    ),
    info_set="oir, ofi_15s",
    inspiration=(
        "iter-003 R12D brief direction 7: port the round-11 w_oir_abs "
        "magnitude-weighting recipe onto the admitted oir_ofi_agree_dur, "
        "weighting by the live flow leg's extremity."
    ),
    compute=compute,
)
