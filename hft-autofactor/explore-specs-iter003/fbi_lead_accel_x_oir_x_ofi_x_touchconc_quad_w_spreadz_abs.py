"""Explore-lane prototype spec (iter-003 R13, family R13A).

fbi_lead_accel_x_oir_x_ofi_x_touchconc_quad_w_spreadz_abs: conviction-scaled
form of the admitted acceleration quad -- the four-layer agreement further
weighted by |z_300(quoted_spread_ticks)|, concentrating the signal in
unusual liquidity states.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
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
    """accel quad further scaled by |z_300(quoted_spread_ticks)|."""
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
    quad = acc * zo.abs() * zof.abs() * zc.abs() * agree
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select((quad * zsp.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_accel_x_oir_x_ofi_x_touchconc_quad_w_spreadz_abs",
    mechanism=(
        "Liquidity-state conviction on the acceleration quad: the admitted "
        "accel quad (15s acceleration of the deep-lead gap ratified by "
        "oir, ofi_15s and touch-concentration -- the R12 round t-champion "
        "at 42.0) multiplied once more by |z_300(quoted_spread_ticks)|. "
        "Four-layer agreement formed under UNUSUAL spread states carries "
        "extra information: a widened quote marks stressed, "
        "adverse-selection-prone quoting where committed one-sided "
        "agreement is expensive to maintain, an unusually tight quote "
        "marks competitive urgency -- both are non-routine liquidity "
        "backdrops, while constant-spread windows map to neutral zero and "
        "the signal concentrates in rare-spread episodes. Spread-z was "
        "the only live interaction dimension through R3/R4; this tests it "
        "as a continuous conviction weight at quad level rather than as "
        "a gate. Predicted positive RankIC at 15-60s in the acceleration "
        "direction; sparsity under the new |mean IC| >= 0.03 floor is "
        "the main death channel."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, bid1_qty, "
        "ask1_qty, depth_bid5, depth_ask5, quoted_spread_ticks"
    ),
    inspiration=(
        "iter-003 R13A brief direction (b): conviction-weighting beyond "
        "w_oir_abs -- spread-z magnitude weight, one weight per base "
        "(here the admitted accel quad, R12 t 42.0)."
    ),
    compute=compute,
)
