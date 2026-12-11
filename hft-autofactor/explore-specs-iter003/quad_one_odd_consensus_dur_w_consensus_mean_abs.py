"""Explore-lane prototype spec (iter-003 R13, family R13D).

quad_one_odd_consensus_dur_w_consensus_mean_abs: conviction-scaled form of
the admitted quad_one_odd_consensus_dur -- the four-layer single-dissent
consensus duration weighted by the MEAN |z_300| of the three agreeing
layers (consensus strength).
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
    """sign(consensus) x mean |z| of agreeing trio x one-odd share."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zp = _z(pl.col("iopv_velocity"), W)
    so, sf, st, sp = zo.sign(), zf.sign(), vc.sign(), zp.sign()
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
    share = one_odd.rolling_mean(window_size=W, min_samples=W)
    # consensus strength: mean |z| of the three agreeing layers
    mag_sum = zo.abs() + zf.abs() + vc.abs() + zp.abs()
    odd_mag = (
        pl.when(oir_odd).then(zo.abs())
        .when(ofi_odd).then(zf.abs())
        .when(tou_odd).then(vc.abs())
        .when(iop_odd).then(zp.abs())
        .otherwise(pl.lit(0.0))
    )
    consensus_mag = (mag_sum - odd_mag) / 3.0
    return part.select((share * consensus * consensus_mag).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="quad_one_odd_consensus_dur_w_consensus_mean_abs",
    mechanism=(
        "Conviction-scaled four-layer single-dissent consensus: the "
        "admitted quad_one_odd_consensus_dur (15s +0.1147, t 23.7, panel "
        "rho only 0.27 -- the most independent duration in the library "
        "cluster) -- trailing-300s share of rows where EXACTLY ONE of "
        "oir, ofi_15s, touch-conc z-velocity and iopv_velocity z "
        "dissents, signed by the three-layer consensus -- multiplied by "
        "the MEAN |z_300| of the three AGREEING layers. The parent asks "
        "how long the market spent in a clean one-against-three state; "
        "the weighting asks whether a consensus STRETCHED across all "
        "three agreeing layers -- resting, live and executable/arbitrage "
        "queues all far out on the same tail -- is the version the lone "
        "dissenter must concede hardest and fastest. New weighting "
        "functional (mean of agreeing magnitudes, dual of the admitted "
        "w_agree_max_abs recipe). Predicted positive RankIC like the "
        "parent at 15-900s; warm-up null."
    ),
    info_set="oir, ofi_15s, iopv_velocity, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R13D brief direction (a): port conviction-weighting to "
        "the admitted four-layer consensus duration, weighting by the "
        "strength of the agreeing trio."
    ),
    compute=compute,
)
