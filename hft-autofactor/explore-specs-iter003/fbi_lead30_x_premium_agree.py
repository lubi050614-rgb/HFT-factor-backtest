"""Explore-lane prototype spec (iter-003 R10, family R10D).

fbi_lead30_x_premium_agree: 30s-lag deep-lead gap sharing the premium drift
sign, weighted by |z_300(iopv_premium)| -- reserve commitment half a minute
out lined up behind the displacement; zero on divergence.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
VEL = 5     # 5 x 3s rows = 15s velocity lookback
LEAD30 = 10  # 10 x 3s rows = 30s lead/lag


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
    """lead30 * |z(iopv_premium)| * 1[signs agree]; conflict rows 0.0."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(VEL)                       # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD30)   # deep z-velocity 30s ago
    lead30 = _z(vf_lag - vo, W)
    zv = _z(pl.col("iopv_velocity"), W)
    zp = _z(pl.col("iopv_premium"), W)
    agree = (lead30.sign() == zv.sign()).cast(pl.Float64)
    return part.select((lead30 * zp.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead30_x_premium_agree",
    mechanism=(
        "Deep reserves committed half a minute early BEHIND the premium "
        "drift: the 30s-lag deep-lead factor (full-book z-velocity from 30s "
        "AGO minus touch z-velocity NOW) weighted by |z_300(iopv_premium)|, "
        "emitted ONLY when the lead shares the premium velocity's sign. This "
        "is the agree twin of the 30s-lag divergence cell: a premium that "
        "keeps drifting in the same direction the full book was already "
        "rebuilding toward 30 seconds earlier is a displacement with "
        "pre-queued reserve fuel, and the |premium z| weight keeps the cell "
        "focused on stretches large enough that continuation requires -- and "
        "receives -- real creation/redemption-side accommodation rather than "
        "instant closure. Longer-lag lead agreement marks a slower, more "
        "deliberate program than the 15s form, expected to burn over 15-300s. "
        "Value carries the lead sign; predicted POSITIVE RankIC "
        "(continuation). Divergence rows exactly zero."
    ),
    info_set="oir, total_bid_vol, total_ask_vol, iopv_velocity, iopv_premium",
    inspiration=(
        "iter-003 R10D family brief direction 3: agree twin of the 30s-lag "
        "deep-lead x premium divergence cell."
    ),
    compute=compute,
)
