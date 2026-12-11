"""Explore-lane prototype spec (iter-003 round 14, family R14D).

fbi_lead_accel_quad_dur_w_accel_abs: NEGATIVE-SIGN chain port -- duration
analog of the admitted accel quad: trailing-300s share of rows where the
building acceleration of the deep-lead gap sign is shared by oir, ofi_15s
and touchconc, signed by the acceleration and weighted by |acceleration|.
Negative RankIC expected like the champion-base sibling.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window AND gate-state share
VEL = 5    # 5 x 3s rows = 15s velocity lookback / accel differencing
LEAD = 5   # 5 x 3s rows = 15s lead/lag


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
    """sign(acc) x |acc| x trailing share of quad-agree rows."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    acc = _z(lead15.diff(VEL), W)              # 15s acceleration of the lead
    agree = (
        (acc.sign() == zo.sign())
        & (acc.sign() == zof.sign())
        & (acc.sign() == zc.sign())
    ).cast(pl.Float64)
    share = agree.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * acc.sign() * acc.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_accel_quad_dur_w_accel_abs",
    mechanism=(
        "Sustained acceleration-confirmed building, duration-purified: "
        "the trailing-300s SHARE of rows where the building acceleration "
        "of the deep-lead gap (15s difference of lead15, z-scored -- the "
        "admitted accel quad base) sign is shared simultaneously by the "
        "oir regime, the ofi_15s flow and the touch-concentration "
        "display, signed by the acceleration and weighted by "
        "|acceleration|. The champion-base sibling of this construction "
        "(fbi_lead_quad_dur_w_lead_abs) realized a significant NEGATIVE "
        "RankIC (-0.1208 at 15s) and replaced the negative "
        "fbi_lead_ts_agree: duration weighting purifies the LATE-STAGE "
        "episodes of the purified R6 ts_agree lineage. Minutes of "
        "unbroken four-layer agreement on a building lead mark a "
        "widening that has already been front-run by every observable "
        "layer -- the marginal builder is late, and the episode reverts "
        "against the acceleration sign. Predicted NEGATIVE RankIC at "
        "15-300s; warm-up null, never zero-filled."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, bid1_qty, "
        "ask1_qty, depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R14D brief direction (c): fbi_lead duration "
        "negative-sign chain -- port the admitted lead-abs-weighted quad "
        "duration (fbi_lead_quad_dur_w_lead_abs) to the accel quad base."
    ),
    compute=compute,
)
