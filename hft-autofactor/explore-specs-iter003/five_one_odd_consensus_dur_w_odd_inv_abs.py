"""Explore-lane prototype spec (iter-003 R14, family R14C).

five_one_odd_consensus_dur_w_odd_inv_abs: the admitted five-layer
single-dissent consensus duration weighted by the WEAKNESS of the lone
dissenter, 1/(1+|z_odd|) -- inverse minority conviction, an untested
weighting dimension (a weak lone dissenter = a cleaner supermajority).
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
    """sign(consensus) x 1/(1+|z_odd|) x one-odd share."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zp = _z(pl.col("iopv_velocity"), W)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sp, sw = zo.sign(), zf.sign(), vc.sign(), zp.sign(), zw.sign()
    oir_odd = ((sf == st) & (sf == sp) & (sf == sw) & (so != sf))
    ofi_odd = ((so == st) & (so == sp) & (so == sw) & (sf != so))
    tou_odd = ((so == sf) & (so == sp) & (so == sw) & (st != so))
    iop_odd = ((so == sf) & (so == st) & (so == sw) & (sp != so))
    wdi_odd = ((so == sf) & (so == st) & (so == sp) & (sw != so))
    one_odd = (oir_odd | ofi_odd | tou_odd | iop_odd | wdi_odd).cast(pl.Float64)
    consensus = (
        pl.when(oir_odd).then(sf)
        .when(ofi_odd).then(so)
        .when(tou_odd).then(so)
        .when(iop_odd).then(so)
        .when(wdi_odd).then(so)
        .otherwise(pl.lit(0.0))
    )
    share = one_odd.rolling_mean(window_size=W, min_samples=W)
    odd_mag = (
        pl.when(oir_odd).then(zo.abs())
        .when(ofi_odd).then(zf.abs())
        .when(tou_odd).then(vc.abs())
        .when(iop_odd).then(zp.abs())
        .when(wdi_odd).then(zw.abs())
        .otherwise(pl.lit(0.0))
    )
    odd_weakness = pl.lit(1.0) / (pl.lit(1.0) + odd_mag)
    return part.select((share * consensus * odd_weakness).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="five_one_odd_consensus_dur_w_odd_inv_abs",
    mechanism=(
        "Minority-conviction weighting on the five-layer supermajority: "
        "the admitted five_one_odd_consensus_dur (15s +0.1474, t 28.0) "
        "weighted by the WEAKNESS of the lone dissenter, 1/(1+|z_odd|) -- "
        "the inverse of the dissenter's conviction. A supermajority whose "
        "single opposing layer is ITSELF weak (z near neutral) faces no "
        "substantive resistance anywhere: that is the cleanest, most "
        "committed form of the 4-vs-1 state, while a strong lone dissenter "
        "is the seed of a genuine contested front. The sign stays the "
        "four-layer consensus direction. Every previous conviction weight "
        "multiplied by an INCREASING magnitude of a belief axis; this is "
        "the decreasing dual applied to the minority axis, an untested "
        "dimension. Predicted POSITIVE RankIC at 15-900s if weak dissent "
        "marks the cleaner state; warm-up null."
    ),
    info_set="oir, ofi_15s, iopv_velocity, wdi, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R14C brief direction (a-ii): five_one weighting by the "
        "magnitude of the lone dissenter -- weak lone dissent as a cleaner "
        "supermajority (inverse-conviction weight, sign stays consensus)."
    ),
    compute=compute,
)
