"""Explore-lane prototype spec (iter-003 R10, family R10D).

oir_lead_x_premium_div: REVERSED lead against the premium drift (fade cell) --
touch-led urgency points opposite the premium; weighted by |z_300(iopv_velocity)|.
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
    """oirlead15 * |z(iopv_velocity)| * 1[signs differ]; warm-up null."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    vo_lag = (zo - zo.shift(VEL)).shift(LEAD)  # touch z-velocity 15s ago
    vf = zf - zf.shift(VEL)                    # deep z-velocity now
    oirlead = _z(vo_lag - vf, W)
    zv = _z(pl.col("iopv_velocity"), W)
    div = (oirlead.sign() != zv.sign()).cast(pl.Float64)
    return part.select((oirlead * zv.abs() * div).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_lead_x_premium_div",
    mechanism=(
        "Fade the unsupported premium, touch-lead edition: the reversed-base "
        "lead factor (touch z-velocity 15s AGO minus deep z-velocity NOW, the "
        "admitted near-orthogonal oir_lead_fbi_zvel_diff_15s base) weighted "
        "by |z_300(iopv_velocity)| and emitted ONLY when its sign OPPOSES the "
        "premium velocity. When the executable tip was already committing "
        "one-sided 15s ago but the premium is drifting the OTHER way, the "
        "gap move contradicts the costliest, most informative layer: it is a "
        "stale-anchor or thin-quote artifact with executable interest "
        "actively queued against it. The touch-led side has first claim on "
        "resolution, so the premium drift snaps back toward the touch lead. "
        "This is the fade twin of the touch-lead agree cell and the reversed-"
        "base analogue of the admitted deep-lead divergence parent -- it "
        "inherits reversion from the premium-vs-flow divergence recipe while "
        "drawing on a base with max|rho| 0.029 to the library. Value carries "
        "the lead sign; predicted NEGATIVE RankIC at 15-300s."
    ),
    info_set="oir, total_bid_vol, total_ask_vol, iopv_velocity",
    inspiration=(
        "iter-003 R10D family brief direction 8: reversed-lead base against "
        "the premium drift (fade cell)."
    ),
    compute=compute,
)
