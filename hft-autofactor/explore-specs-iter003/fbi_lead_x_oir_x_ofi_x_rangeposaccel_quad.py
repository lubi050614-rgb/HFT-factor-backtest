"""Explore-lane prototype spec (iter-003 R15, family R15D).

fbi_lead_x_oir_x_ofi_x_rangeposaccel_quad: RANGE-POSITION ACCELERATION fourth
leg -- the velocity-of-velocity of the anchored envelope position (kinematic
ladder pos -> vel -> accel, the term_accel_hybrid trick applied to the range
anchor) gates the single-lag deep-lead base.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
VEL = 5      # 5 x 3s rows = 15s velocity lookback / range-pos diff step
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
    """lead15 * |zo| * |zof| * |z_accel| gated on shared sign."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    pos = _range_pos()
    zra = _z(pos.diff(VEL).diff(VEL), W)           # envelope-travel ACCELERATION
    vo = zo - zo.shift(VEL)
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)      # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == zra.sign())
    ).cast(pl.Float64)
    return part.select(
        (lead15 * zo.abs() * zof.abs() * zra.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_x_ofi_x_rangeposaccel_quad",
    mechanism=(
        "Second-derivative anchor leg: the single-lag deep-lead base "
        "(15s lead gap, R13 quad lineage) gated on oir, ofi_15s AND the "
        "z-scored ACCELERATION of the day-range position -- the "
        "velocity-of-velocity of the envelope travel (two successive "
        "15s differences), weighted by all three magnitudes. The "
        "kinematic ladder (pos -> vel -> accel) worked for the term "
        "anchor: the term_accel_hybrid base was round 14's family "
        "champion (t 30.9). This cell tests the ladder on the RANGE "
        "anchor: a reserve lead whose confirming print is not merely "
        "traversing the anchored day range but speeding up through it "
        "is propagation gaining momentum -- the stop-zone clearance "
        "regime where each cleared level recruits the next. Coverage "
        "differs from the admitted velocity-leg quads by the derivative "
        "order of the same anchor series. Predicted positive RankIC at "
        "15-300s in the lead direction; conflict rows exactly zero."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol, mid_px",
    inspiration=(
        "iter-003 R15D brief direction (d): range-position second "
        "derivative -- the acceleration leg as fourth quad leg on the "
        "range anchor (kinematic ladder port of term_accel_hybrid)."
    ),
    compute=compute,
)
