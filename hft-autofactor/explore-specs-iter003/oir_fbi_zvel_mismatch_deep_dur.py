"""Explore-lane prototype spec (iter-003 R11, family R11B).

oir_fbi_zvel_mismatch_deep_dur: deep-dominant touch-vs-deep velocity
mismatch duration -- the trailing-300s share of rows where the two velocity
signs disagree AND the deep layer is racing harder, signed by the DEEP
direction (does committed deep capital lead resolution?).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND mismatch share
LAG = 5  # 5 x 3s rows = 15s velocity lookback


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _fullbook_imb() -> pl.Expr:
    """(total_bid - total_ask)/(total_bid + total_ask); null on empty book."""
    tb = pl.col("total_bid_vol").cast(pl.Float64)
    ta = pl.col("total_ask_vol").cast(pl.Float64)
    den = tb + ta
    return (
        pl.when(den > 0.0)
        .then((tb - ta) / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """sign(deep vel) x share of deep-dominant velocity mismatch rows."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(LAG)  # touch (oir) z-velocity
    vf = zf - zf.shift(LAG)  # full-book z-velocity
    deep_dom = ((vo.sign() != vf.sign()) & (vf.abs() > vo.abs())).cast(pl.Float64)
    share = deep_dom.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * vf.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_fbi_zvel_mismatch_deep_dur",
    mechanism=(
        "Deep-signed, deep-dominant velocity split: the trailing-300s SHARE "
        "of rows where the touch z-velocity (oir z diff 5) and the full-book "
        "z-velocity (fbi z diff 5) point opposite ways AND the deep layer's "
        "velocity magnitude is the larger of the two, signed by the DEEP "
        "velocity direction. The admitted oir_fbi_zvel_mismatch_dur signs "
        "every mismatch by the touch on the premise that the executable tip "
        "leads resolution; this variant isolates the subsample where the "
        "committed deep inventory is rebuilding harder than the tip is "
        "migrating, and signs it by the deep layer, testing the rival "
        "hypothesis: deep queue capital is slower to post and costlier to "
        "fake, so when it dominates a multi-minute split it may be the "
        "informed side. Positive RankIC would mean deep capital leads "
        "resolution; negative would confirm touch-anchoring. Distinct sample "
        "AND distinct signer keep it far from the parent. Warm-up null, "
        "never zero-filled."
    ),
    info_set="oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R11B direction 4: signed-by-deep variant of the admitted "
        "round-10 oir_fbi_zvel_mismatch_dur -- restricted to deep-dominant "
        "rows to test whether committed deep capital leads resolution."
    ),
    compute=compute,
)
