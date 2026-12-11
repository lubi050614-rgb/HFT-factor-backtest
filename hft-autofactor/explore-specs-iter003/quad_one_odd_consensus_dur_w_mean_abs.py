"""Explore-lane prototype spec (iter-003 R13, family R13C).

quad_one_odd_consensus_dur_w_mean_abs: conviction-scaled form of the admitted
quad_one_odd_consensus_dur -- the 1-vs-3 single-dissent share weighted by the
mean |z_300| across the three AGREEING consensus layers (breadth of stretch,
not just the single most extreme member).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 100 x 3s rows = 300s trailing window for z AND one-odd share
LAG = 5   # 5 x 3s rows = 15s velocity lookback


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _touch_conc_asym() -> pl.Expr:
    """bid1/depth5_bid - ask1/depth5_ask; null when a top-5 side is empty."""
    bq = pl.col("bid1_qty").cast(pl.Float64)
    aq = pl.col("ask1_qty").cast(pl.Float64)
    db = pl.col("depth_bid5").cast(pl.Float64)
    da = pl.col("depth_ask5").cast(pl.Float64)
    tb_share = pl.when(db > 0.0).then(bq / db).otherwise(pl.lit(None, dtype=pl.Float64))
    ta_share = pl.when(da > 0.0).then(aq / da).otherwise(pl.lit(None, dtype=pl.Float64))
    return tb_share - ta_share


def compute(part: pl.DataFrame) -> pl.Series:
    """consensus sign x trio mean |z| x one-odd share; warm-up null."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zp = _z(pl.col("iopv_velocity"), W)
    so, sf, st, sp = zo.sign(), zf.sign(), vc.sign(), zp.sign()
    zvc = _z(vc, W)
    oir_odd = ((sf == st) & (sf == sp) & (so != sf))
    ofi_odd = ((so == st) & (so == sp) & (sf != so))
    tou_odd = ((so == sf) & (so == sp) & (st != so))
    iop_odd = ((so == sf) & (so == st) & (sp != so))
    one_odd = (oir_odd | ofi_odd | tou_odd | iop_odd).cast(pl.Float64)
    consensus = (
        pl.when(oir_odd).then(sf)
        .when(ofi_odd).then(so)
        .when(tou_odd).then(so)
        .when(iop_odd).then(so)
        .otherwise(pl.lit(0.0))
    )
    # breadth of conviction: MEAN |z| over the three agreeing layers
    tri_mean = (
        pl.when(oir_odd).then((zf.abs() + zvc.abs() + zp.abs()) / 3.0)
        .when(ofi_odd).then((zo.abs() + zvc.abs() + zp.abs()) / 3.0)
        .when(tou_odd).then((zo.abs() + zf.abs() + zp.abs()) / 3.0)
        .when(iop_odd).then((zo.abs() + zf.abs() + zvc.abs()) / 3.0)
        .otherwise(pl.lit(0.0))
    )
    share = one_odd.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * consensus * tri_mean).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="quad_one_odd_consensus_dur_w_mean_abs",
    mechanism=(
        "Breadth-scaled supermajority consensus: the admitted "
        "quad_one_odd_consensus_dur (1-vs-3 single-dissent share, signed by "
        "the three-layer consensus) multiplied by the MEAN |z_300| across "
        "the three AGREEING layers. The round-12 champion used the MAX of "
        "the agreeing pair on the odd-oir base; here the aggregator is the "
        "mean over the trio, on the aggregate consensus base. Mean versus "
        "max separates two commitment textures: the max rewards one hero "
        "layer stretched far, while the mean rewards ALL THREE consensus "
        "members being moderately stretched together -- the broad-based "
        "agreement that is harder to attribute to one noisy tail and more "
        "likely to be genuine multi-source conviction. If the dissenter "
        "concedes fastest against a BROAD commitment, this carries POSITIVE "
        "RankIC and decorrelates from the max-weighted twin. Warm-up null, "
        "never zero-filled."
    ),
    info_set="oir, ofi_15s, iopv_velocity, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R13C direction (b): conviction-scaled consensus -- an "
        "alternative aggregator (mean over the trio) to the round-12 max "
        "recipe, kept on the consensus base away from the odd-oir wall."
    ),
    compute=compute,
)
