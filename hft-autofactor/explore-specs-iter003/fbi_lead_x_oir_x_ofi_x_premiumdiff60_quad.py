"""Explore-lane prototype spec (iter-003 R14, family R14B).

fbi_lead_x_oir_x_ofi_x_premiumdiff60_quad: alternative premium-velocity leg --
the 60s first-difference of iopv_premium (z-scored) replaces the engine
iopv_velocity column as the fourth sign-and-weight leg on the champion-
triple base. Tests constructed drift vs engine column.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
VEL = 5     # 5 x 3s rows = 15s velocity lookback
LEAD = 5    # 5 x 3s rows = 15s lead/lag
DIFF = 20   # 20 x 3s rows = 60s premium differencing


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
    """lead15 * |zo| * |zof| * |zdp| gated on shared sign; dp = 60s diff."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zdp = _z(pl.col("iopv_premium").diff(DIFF), W)  # constructed 60s drift
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == zdp.sign())
    ).cast(pl.Float64)
    return part.select(
        (lead15 * zo.abs() * zof.abs() * zdp.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_x_ofi_x_premiumdiff60_quad",
    mechanism=(
        "Constructed drift vs engine column on the premium axis: the "
        "champion-triple base (15s deep-lead gap gated on the oir "
        "regime and the z_300(ofi_15s) flow, weighted by both "
        "magnitudes) with a fourth leg = z_300 of the 60s first "
        "difference of iopv_premium, INSTEAD of the engine "
        "iopv_velocity column used by the admitted premiumvel quad. "
        "The engine velocity column may mix IOPV basket revaluations "
        "with trade-driven gap moves, while the premium's own "
        "regime-normalized one-minute change is a pure constructed "
        "drift of the gap itself; a slower (60s vs snapshot) drift "
        "reading also changes the leg's integration horizon. If this "
        "cell matches or beats the admitted engine-column leg, the "
        "premium leg's information is the gap's drift itself, not the "
        "column's particular construction. Predicted positive RankIC "
        "at 15-300s in the lead direction; conflict rows exactly zero; "
        "high rho against the admitted premiumvel parent is the main "
        "death channel."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_premium"
    ),
    inspiration=(
        "iter-003 R14B brief direction (f): alternative premium-velocity "
        "window -- 60s diff of iopv_premium as the leg instead of the "
        "iopv_velocity column, isolating constructed drift from the "
        "engine column."
    ),
    compute=compute,
)
