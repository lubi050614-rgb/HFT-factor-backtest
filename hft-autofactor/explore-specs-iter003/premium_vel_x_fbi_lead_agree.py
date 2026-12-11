"""Explore-lane prototype spec (iter-003 R9, family R9B).

premium_vel_x_fbi_lead_agree: premium velocity backed by deep-leading-touch --
the full-book z-velocity was already moving 15s AGO in the same direction the
premium is moving now (patient reserves behind the drift).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
LAG = 5  # 5 x 3s rows = 15s velocity AND lead/lag lookback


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
    """zv * |z(deep-vel lagged 15s minus touch-vel now)|, sign-gated."""
    zv = _z(pl.col("iopv_velocity"), W)
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    v_touch = zo - zo.shift(LAG)
    v_deep_lag = (zf - zf.shift(LAG)).shift(LAG)
    g = _z(v_deep_lag - v_touch, W)
    agree = (zv.sign() == g.sign()).cast(pl.Float64)
    return part.select((zv * g.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_vel_x_fbi_lead_agree",
    mechanism=(
        "Patient reserves behind the premium drift: z_300(iopv_velocity) "
        "scaled by the magnitude of the regime-normalized lead/lag gap -- "
        "full-book imbalance z-velocity from 15s AGO minus touch imbalance "
        "z-velocity NOW -- emitted ONLY when the gap shares the premium "
        "velocity's sign. A positive gap means the deep queue started "
        "rebuilding one-sided a quarter-minute before the executable tip; "
        "if the premium is drifting the same way, the displacement is "
        "backed by reserves that committed BEFORE the visible move -- "
        "placement programs that queue deep first and let the touch and the "
        "gap catch up -- so the drift has fuel queued behind it and "
        "continues at 15-300s. This is the cross-level lead structure (who "
        "STARTED first) rather than contemporaneous divergence: deep-led "
        "confirmation is slower-burning than touch-led urgency, the reserve "
        "counterpart to the sibling touch-lead spec. All windows strictly "
        "trailing; rows with opposite or neutral lead are exactly zero."
    ),
    info_set="iopv_velocity, oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R9B direction 4: using the admitted "
        "fbi_lead_oir_zvel_diff_15s explicit lead/lag factor as a "
        "directional gate on premium velocity (deep-led confirmation)."
    ),
    compute=compute,
)
