"""Explore-lane prototype spec (iter-003 R14, family R14B).

fbi_lead_x_oir_x_ofi_x_premiumhybrid_quad: hybrid premium leg on the
champion-triple base -- the fourth leg is z(iopv_premium) + z(iopv_velocity),
the term_accel_hybrid trick applied to the premium axis (a stretched gap that
is ALSO still drifting = double-confirmed displacement).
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
    """lead15 * |zo| * |zof| * |ph| gated on shared sign; ph = zp + zpv."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zp = _z(pl.col("iopv_premium"), W)
    zpv = _z(pl.col("iopv_velocity"), W)
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    ph = zp + zpv                              # hybrid premium leg: level + drift
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == ph.sign())
    ).cast(pl.Float64)
    return part.select(
        (lead15 * zo.abs() * zof.abs() * ph.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_x_ofi_x_premiumhybrid_quad",
    mechanism=(
        "Double-confirmed displacement on the premium axis: the "
        "champion-triple base (15s deep-lead gap gated on the oir regime "
        "and the z_300(ofi_15s) flow, weighted by both magnitudes) with "
        "a HYBRID fourth leg = z_300(iopv_premium) + z_300(iopv_velocity). "
        "The admitted term_accel_hybrid showed summing two derivatives of "
        "the same axis double-counts rows where both point the same way "
        "and cancels mixed readings; here the trick is applied to the "
        "premium axis. A gap that is BOTH stretched (level) AND still "
        "drifting further (velocity) in the lead direction is a "
        "double-confirmed displacement with maximal queued AP interest "
        "behind it, so creation/redemption absorbs it only slowly and "
        "continuation follows; a stretched-but-fading or drifting-but-"
        "un-stretched gap cancels toward neutral and fails the gate. "
        "Predicted positive RankIC at 15-300s in the lead direction; "
        "conflict rows exactly zero."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_premium, "
        "iopv_velocity"
    ),
    inspiration=(
        "iter-003 R14B brief direction (c): LEVEL+VELOCITY hybrid premium "
        "leg on the champion-triple base -- the term_accel_hybrid summing "
        "trick applied to the premium axis."
    ),
    compute=compute,
)
