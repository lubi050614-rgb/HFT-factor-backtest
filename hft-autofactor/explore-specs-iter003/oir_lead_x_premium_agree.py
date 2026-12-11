"""Explore-lane prototype spec (iter-003 R10, family R10D).

oir_lead_x_premium_agree: REVERSED lead (touch z-velocity 15s ago minus deep
z-velocity now) gated by the premium velocity sharing its sign -- the most
orthogonal base in the library joined to the premium-flow vein.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
VEL = 5    # 5 x 3s rows = 15s velocity lookback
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


def compute(part: pl.DataFrame) -> pl.Series:
    """oirlead15 * |z(iopv_velocity)| * 1[signs agree]; else 0.0."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo_lag = (zo - zo.shift(VEL)).shift(LEAD)  # touch z-velocity 15s ago
    vf = zf - zf.shift(VEL)                    # deep z-velocity now
    oirlead = _z(vo_lag - vf, W)
    zv = _z(pl.col("iopv_velocity"), W)
    agree = (oirlead.sign() == zv.sign()).cast(pl.Float64)
    return part.select((oirlead * zv.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_lead_x_premium_agree",
    mechanism=(
        "Touch-led urgency backing the premium drift: the reversed-base lead "
        "factor (touch imbalance z-velocity from 15s AGO minus full-book "
        "z-velocity NOW, regime-normalized -- the admitted "
        "oir_lead_fbi_zvel_diff_15s, the most orthogonal factor in the "
        "library with max|rho| 0.029) weighted by |z_300(iopv_velocity)| and "
        "emitted ONLY when it shares the premium velocity's sign. A positive "
        "reversed lead means the executable tip started rebuilding one-sided "
        "before the broad book -- consumption-led urgency at the tradeable "
        "price pulling depth behind it. When the premium drifts the same way, "
        "the displacement is being executed at the touch right now, the "
        "costliest and most informative layer, so the drift has active "
        "front-of-queue fuel and continues. This joins the orthogonal "
        "touch-lead base to the premium-flow vein for the first time; the "
        "information source (touch-started-first) is nearly uncorrelated with "
        "the deep-lead parents. Value carries the lead sign; predicted "
        "POSITIVE RankIC at 15-300s. Disagreement rows exactly zero."
    ),
    info_set="oir, total_bid_vol, total_ask_vol, iopv_velocity",
    inspiration=(
        "iter-003 R10D family brief direction 7: reversed-lead base (touch "
        "leading deep) gated by premium agreement."
    ),
    compute=compute,
)
