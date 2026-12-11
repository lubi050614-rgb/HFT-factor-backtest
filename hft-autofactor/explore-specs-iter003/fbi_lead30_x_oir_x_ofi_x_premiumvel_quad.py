"""Explore-lane prototype spec (iter-003 R13, family R13A).

fbi_lead30_x_oir_x_ofi_x_premiumvel_quad: NEW fourth leg on the 30s-lag
quad base -- the half-minute deep-lead gap gated on oir regime, ofi_15s flow
AND z_300(iopv_velocity) all sharing the lead sign, weighted by all three
magnitudes. Slow lead paired with the slow arbitrage-side axis.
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


def compute(part: pl.DataFrame) -> pl.Series:
    """lead30 * |zo| * |zof| * |zpv| gated on all three sharing lead sign."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zpv = _z(pl.col("iopv_velocity"), W)
    vo = zo - zo.shift(VEL)                     # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)   # deep z-velocity 30s ago
    lead30 = _z(vf_lag - vo, W)
    agree = (
        (lead30.sign() == zo.sign())
        & (lead30.sign() == zof.sign())
        & (lead30.sign() == zpv.sign())
    ).cast(pl.Float64)
    return part.select(
        (lead30 * zo.abs() * zof.abs() * zpv.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead30_x_oir_x_ofi_x_premiumvel_quad",
    mechanism=(
        "Slow program meets slow arbitrage axis: the 30s-lag deep-lead gap "
        "(full-book z-velocity from half a minute ago minus touch "
        "z-velocity now) gated on the oir regime, the z_300(ofi_15s) flow "
        "AND the premium velocity z_300(iopv_velocity) all sharing the "
        "lead sign, weighted by all three magnitudes. The admitted "
        "fbi_lead30 quad lineage showed the slow lag pairs best with "
        "slow-integrating confirmation axes (the w_oir_abs regime weight "
        "upgraded it at t 32.1); premium drift is the other "
        "minutes-scale axis, since AP creation/redemption baskets take "
        "time to execute. A 30s-old reserve program whose direction is "
        "simultaneously being expressed in the ETF-vs-NAV gap is "
        "fundamental placement, not touch churn, and should keep "
        "propagating. Predicted positive RankIC at 15-900s in the lead "
        "direction; conflict rows exactly zero."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_velocity"
    ),
    inspiration=(
        "iter-003 R13A brief direction (a): premium-family fourth leg on "
        "the fbi_lead30 x oir x ofi base; slow-lag x slow-axis pairing "
        "lesson from the admitted fbi_lead30_x_oir_x_ofi_x_touchconc_quad"
        "_w_oir_abs (R12, t 32.1)."
    ),
    compute=compute,
)
