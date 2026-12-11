"""Explore-lane prototype spec (iter-003 R12, family R12C).

fbi_lead_accel_x_oir_x_ofi_x_touchconc_quad: quad-confirmation upgrade of
the admitted fbi_lead_accel_x_oir_x_ofi_triple (+0.1122 at 30s) -- the
building-lead acceleration additionally requires the touch-concentration
display to share its sign. FALSIFIER: the accel x oir x touchconc triple
already died at rho 0.971 vs its parent, so this tests whether all-four
agreement recovers anything the triple touchconc leg lost.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
VEL = 5    # 5 x 3s rows = 15s velocity lookback / accel differencing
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


def _touch_conc_asym() -> pl.Expr:
    """bid1/depth5_bid - ask1/depth5_ask; null when a top-5 side is empty."""
    bq = pl.col("bid1_qty").cast(pl.Float64)
    aq = pl.col("ask1_qty").cast(pl.Float64)
    db = pl.col("depth_bid5").cast(pl.Float64)
    da = pl.col("depth_ask5").cast(pl.Float64)
    tb_share = pl.when(db > 0.0).then(bq / db).otherwise(pl.lit(None, dtype=pl.Float64))
    ta_share = pl.when(da > 0.0).then(aq / da).otherwise(pl.lit(None, dtype=pl.Float64))
    return tb_share - ta_share


def compute(part: pl.DataFrame) -> pl.Series:
    """accel * |zo| * |zof| * |zc| gated on all three sharing accel sign."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    acc = _z(lead15.diff(VEL), W)              # 15s acceleration of the lead
    agree = (
        (acc.sign() == zo.sign())
        & (acc.sign() == zof.sign())
        & (acc.sign() == zc.sign())
    ).cast(pl.Float64)
    return part.select(
        (acc * zo.abs() * zof.abs() * zc.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_accel_x_oir_x_ofi_x_touchconc_quad",
    mechanism=(
        "All-four agreement on the building lead: the admitted "
        "acceleration triple (15s acceleration of the deep-lead gap, "
        "weighted by |z_300(oir)| x |z_300(ofi_15s)|, gated on both "
        "sharing the acceleration sign) extended with the "
        "touch-concentration display as a fourth sign-and-weight leg. An "
        "accelerating lead means the deep book's edge over the touch is "
        "widening right now; adding best-price thickness piling in on the "
        "same side asks whether the acceleration has already reached the "
        "executable layer. This is a deliberate FALSIFIER: the accel x "
        "oir x touchconc triple died at rho 0.971 vs the parent, so the "
        "touchconc leg adds little independent information on this base; "
        "predicted weak positive RankIC at 30-60s if anything survives, "
        "most likely dedup-dead against the admitted triple."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, bid1_qty, "
        "ask1_qty, depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R12C brief direction 2: quad on the admitted "
        "fbi_lead_accel_x_oir_x_ofi_triple (+0.1122 at 30s) whose "
        "touchconc triple sibling died at rho 0.971 -- does all-four "
        "agreement recover anything? Predicted weak/dead; included as a "
        "falsifier of same-lineage stacking on the acceleration base."
    ),
    compute=compute,
)
