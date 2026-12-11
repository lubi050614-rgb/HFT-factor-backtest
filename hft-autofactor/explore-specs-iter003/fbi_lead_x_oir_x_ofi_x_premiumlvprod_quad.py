"""Explore-lane prototype spec (iter-003 R14, family R14B).

fbi_lead_x_oir_x_ofi_x_premiumlvprod_quad: hybrid premium leg, product form --
the fourth leg is the sign-agreed PRODUCT z(iopv_premium) x z(iopv_velocity)
on the champion-triple base: both premium axes must point the lead way.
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
    """lead15 * |zo| * |zof| * |zp*zpv| gated on shared sign of the product."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zp = _z(pl.col("iopv_premium"), W)
    zpv = _z(pl.col("iopv_velocity"), W)
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    pp = zp * zpv                              # sign-agreed product leg
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == pp.sign())
    ).cast(pl.Float64)
    return part.select(
        (lead15 * zo.abs() * zof.abs() * pp.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_x_ofi_x_premiumlvprod_quad",
    mechanism=(
        "Double-confirmed displacement, product form: the champion-triple "
        "base (15s deep-lead gap gated on the oir regime and the "
        "z_300(ofi_15s) flow, weighted by both magnitudes) with a "
        "sign-agreed PRODUCT fourth leg = z_300(iopv_premium) x "
        "z_300(iopv_velocity). The product is positive and large ONLY "
        "when the stretched-gap level and the active drift both point "
        "the same way, and its magnitude is the geometric conviction of "
        "the pair -- one axis weak kills the weight, axes opposed flip "
        "the product sign and fail the gate. This is the strict "
        "double-confirmation cell of the premium axis: a gap that is "
        "simultaneously stretched and still drifting with the reserve "
        "lead is demand-driven displacement that AP creation absorbs "
        "only slowly. Complement of the sum-form hybrid (which can pass "
        "on one strong axis alone). Predicted positive RankIC at 15-300s "
        "in the lead direction; conflict rows exactly zero; low coverage "
        "plus dedup vs the admitted premiumvel quad is the main death "
        "channel."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_premium, "
        "iopv_velocity"
    ),
    inspiration=(
        "iter-003 R14B brief direction (c): LEVEL+VELOCITY hybrid premium "
        "leg on the champion-triple base -- the sign-agreed product "
        "variant of the premium level+drift double confirmation."
    ),
    compute=compute,
)
