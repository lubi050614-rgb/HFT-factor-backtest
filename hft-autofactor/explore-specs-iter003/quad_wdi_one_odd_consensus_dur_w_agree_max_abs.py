"""Explore-lane prototype spec (iter-003 R15, family R15B).

quad_wdi_one_odd_consensus_dur_w_agree_max_abs: agree_max_abs belief
weighting ported onto the wdi quartet carrier -- the R13-admitted deep-book
four-layer single-dissent consensus duration weighted by the MAX conviction
magnitude among the three AGREEING layers.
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
    """sign(3-layer consensus) x max |z| of agreeing trio x one-odd share."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zvc = _z(vc, W)  # touch layer belief = extremeness of its migration
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sw = zo.sign(), zf.sign(), vc.sign(), zw.sign()
    oir_odd = ((sf == st) & (sf == sw) & (so != sf))
    ofi_odd = ((so == st) & (so == sw) & (sf != so))
    tou_odd = ((so == sf) & (so == sw) & (st != so))
    wdi_odd = ((so == sf) & (so == st) & (sw != so))
    one_odd = (oir_odd | ofi_odd | tou_odd | wdi_odd).cast(pl.Float64)
    consensus = (
        pl.when(oir_odd).then(sf)
        .when(ofi_odd).then(so)
        .when(tou_odd).then(so)
        .when(wdi_odd).then(so)
        .otherwise(pl.lit(0.0))
    )
    share = one_odd.rolling_mean(window_size=W, min_samples=W)
    agree_max = (
        pl.when(oir_odd).then(pl.max_horizontal(zf.abs(), zvc.abs(), zw.abs()))
        .when(ofi_odd).then(pl.max_horizontal(zo.abs(), zvc.abs(), zw.abs()))
        .when(tou_odd).then(pl.max_horizontal(zo.abs(), zf.abs(), zw.abs()))
        .when(wdi_odd).then(pl.max_horizontal(zo.abs(), zf.abs(), zvc.abs()))
        .otherwise(pl.lit(0.0))
    )
    return part.select((share * consensus * agree_max).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="quad_wdi_one_odd_consensus_dur_w_agree_max_abs",
    mechanism=(
        "Belief-weighting law is CARRIER-DEPENDENT: on the quad-consensus "
        "carriers consensus_mean_abs won three rounds running (R11-R13), "
        "but on the five-layer supermajority carrier agree_max_abs won in "
        "R14 -- when there is an explicit dissenter, the agreeing bloc's "
        "single most extreme conviction axis matters most. This ports the "
        "WINNING five-layer functional onto the wdi quartet carrier "
        "(quad_wdi_one_odd_consensus_dur, whose mean-abs port was "
        "admitted at t 17.5 in R14): the trailing-300s share of exact "
        "one-of-four dissent rows among {resting oir, live ofi_15s, "
        "executable touch-conc z-velocity, deep wdi z}, signed by the "
        "three-layer consensus, weighted by the MAX |z_300| of the "
        "agreeing trio (touch measured by migration extremeness, "
        "z-of-z-velocity -- a belief magnitude, never a raw velocity "
        "magnitude). Is max better or worse than mean on the wdi "
        "carrier? Predicted POSITIVE RankIC at 15-900s; dedup vs the "
        "admitted mean-weighted sibling is the primary death channel. "
        "Warm-up null, exact zero outside one-odd rows."
    ),
    info_set="oir, ofi_15s, wdi, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R15B brief direction (a): AGREE_MAX_ABS second "
        "generation -- port agree_max_abs weighting onto the "
        "quad_wdi_one_odd_consensus_dur carrier (the consensus_mean_abs "
        "port there was admitted at t 17.5)."
    ),
    compute=compute,
)
