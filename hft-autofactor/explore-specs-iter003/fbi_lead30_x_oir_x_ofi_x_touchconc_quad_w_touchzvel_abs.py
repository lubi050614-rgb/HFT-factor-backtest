"""Explore-lane prototype spec (iter-003 R13, family R13A).

fbi_lead30_x_oir_x_ofi_x_touchconc_quad_w_touchzvel_abs: conviction-scaled
form of the 30s-lag quad -- the four-layer agreement further weighted by the
magnitude of the touch-concentration z-VELOCITY, so fresh executable piling
enters the conviction while static display earns no extra weight.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
VEL = 5     # 5 x 3s rows = 15s velocity lookback
LEAD = 10   # 10 x 3s rows = 30s lead/lag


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
    """30s quad further scaled by |touch-conc z-velocity|."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zc = _z(_touch_conc_asym(), W)
    zof = _z(pl.col("ofi_15s"), W)
    vo = zo - zo.shift(VEL)                      # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)    # deep z-velocity 30s ago
    lead30 = _z(vf_lag - vo, W)
    agree = (
        (lead30.sign() == zo.sign())
        & (lead30.sign() == zc.sign())
        & (lead30.sign() == zof.sign())
    ).cast(pl.Float64)
    quad = lead30 * zo.abs() * zc.abs() * zof.abs() * agree
    zvel_c = (zc - zc.shift(VEL)).abs()          # display-layer freshness
    return part.select((quad * zvel_c).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead30_x_oir_x_ofi_x_touchconc_quad_w_touchzvel_abs",
    mechanism=(
        "Freshness-conviction on the slow quad: the admitted 30s-lag quad "
        "(deep-lead gap ratified by oir regime, ofi_15s flow and "
        "touch-concentration display, weighted by all three magnitudes) "
        "multiplied once more by the magnitude of the touch-concentration "
        "z-VELOCITY. The level leg says executable thickness is piled; "
        "the velocity leg says it is piling NOW. A half-minute-old "
        "reserve program still ratified while best-price thickness is "
        "actively migrating is mid-propagation and should continue; the "
        "same agreement under a static display may already be exhausted. "
        "Unlike the w_oir_abs recipe (regime axis, admitted at t 32.1 on "
        "this base), this weight emphasizes the FAST kinetic of the "
        "display leg without any discrete cutoff. Predicted positive "
        "RankIC at 15-300s; watchlist risk vs the parent quad is the "
        "expected death channel per the R12 weighted-vs-parent pattern."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, bid1_qty, "
        "ask1_qty, depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R13A brief direction (b): conviction-weighting beyond "
        "w_oir_abs -- |touchzvel| weight, one weight per base (here the "
        "admitted fbi_lead30 quad)."
    ),
    compute=compute,
)
