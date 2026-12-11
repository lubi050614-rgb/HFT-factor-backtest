"""Explore-lane prototype spec (iter-003 R10, family R10C).

oir_ofi_mismatch_dur: trailing 300s SHARE of rows where the resting-book
regime z-sign (oir) and the live order-flow z-sign (ofi_15s) DISAGREE,
signed by the fast order-flow direction -- stale quotes vs live flow.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND mismatch share


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """sign(ofi z) x trailing share of oir-vs-ofi sign mismatch; warm-up null."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    mm = (zo.sign() != zf.sign()).cast(pl.Float64)
    share = mm.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * zf.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_ofi_mismatch_dur",
    mechanism=(
        "Persistent resting-vs-live disagreement regime: the trailing-300s "
        "SHARE of rows where the oir z-sign (resting top-of-book imbalance, "
        "the slow quoting regime) and the ofi_15s z-sign (fast order-flow "
        "imbalance, the live stream of order deltas) disagree, signed by the "
        "order-flow direction. oir measures where resting interest is posted; "
        "ofi_15s measures where new orders are actually hitting. When the two "
        "point opposite ways for minutes, the displayed resting book is stale "
        "relative to live flow -- quotes left behind by the current order "
        "stream. The executable/live layer is the order flow itself (it is "
        "what trades), so the mismatch resolves in the direction live flow is "
        "pulling. This ports the admitted premium_conc_mismatch_dur recipe "
        "(duration/share of cross-layer sign mismatch, signed by the "
        "executable layer) onto the resting-vs-live order pair. Share form is "
        "essential: an instantaneous disagreement is noise, a multi-minute one "
        "is a regime. Predicted positive RankIC at 15-900s; warm-up null, "
        "never zero-filled."
    ),
    info_set="oir, ofi_15s",
    inspiration=(
        "iter-003 R10C family brief: porting the admitted "
        "premium_conc_mismatch_dur duration/share recipe across layer pairs; "
        "resting oir regime vs live ofi_15s order flow, signed by the fast "
        "(executable) layer."
    ),
    compute=compute,
)
