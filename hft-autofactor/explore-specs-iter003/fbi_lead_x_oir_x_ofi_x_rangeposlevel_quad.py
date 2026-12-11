"""Explore-lane prototype spec (iter-003 R14, family R14A).

fbi_lead_x_oir_x_ofi_x_rangeposlevel_quad: alternative rangepos dimension --
the range-position LEVEL (z of the position itself, not its velocity) as the
fourth leg on the single-lag deep-lead base.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
VEL = 5      # 5 x 3s rows = 15s velocity lookback (base construction)
LEAD = 5     # 5 x 3s rows = 15s lead/lag
EPS = 1e-12  # below this day-range the position is undefined (flat day)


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


def _range_pos() -> pl.Expr:
    """Position of mid within the causal intraday high-low range, [0,1]."""
    mid = pl.col("mid_px")
    hi = mid.cum_max()
    lo = mid.cum_min()
    rng = hi - lo
    return (
        pl.when(rng.is_not_null() & (rng > EPS))
        .then((mid - lo) / rng)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """lead15 * |zo| * |zof| * |zrl| gated on lead and level sharing sign."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zrl = _z(_range_pos(), W)                     # position LEVEL, not motion
    vo = zo - zo.shift(VEL)
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)     # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == zrl.sign())
    ).cast(pl.Float64)
    return part.select(
        (lead15 * zo.abs() * zof.abs() * zrl.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_x_ofi_x_rangeposlevel_quad",
    mechanism=(
        "Position-state fourth leg on the single-lag base: the admitted "
        "15s deep-lead gap gated on oir and ofi_15s, with the confirming "
        "leg being z_300 of mid's LOCATION inside the intraday envelope "
        "rather than its velocity. Residency is the slow, state-like "
        "counterpart of travel: a reserve lead whose direction matches "
        "the envelope zone price is already holding is a breakout that "
        "has arrived and stayed, not mid-range churn passing through. "
        "The standalone level is historically contrarian, so this cell "
        "tests whether conditioning on the confirmed lead flips "
        "residency into continuation; coverage differs from the velocity "
        "quad by construction (level vs first difference of the same "
        "anchor series). Predicted positive RankIC at 15-300s in the "
        "lead direction; conflict rows exactly zero."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol, mid_px",
    inspiration=(
        "iter-003 R14A brief direction (d): alternative rangepos "
        "construction -- range-position LEVEL as the fourth leg on the "
        "single-lag fbi_lead base."
    ),
    compute=compute,
)
