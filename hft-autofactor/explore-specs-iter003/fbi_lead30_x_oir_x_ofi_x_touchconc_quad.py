"""Explore-lane prototype spec (iter-003 R12, family R12C).

fbi_lead30_x_oir_x_ofi_x_touchconc_quad: quad-confirmation upgrade of the
admitted fbi_lead30_x_touchconc_x_ofi_triple (+0.0852) -- the touch-ratified
30s-lag lead gains the oir regime as the new fourth sign-and-weight leg.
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
    """lead30 * |zo| * |zc| * |zof| gated on all three sharing gap sign."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zc = _z(_touch_conc_asym(), W)
    zof = _z(pl.col("ofi_15s"), W)
    vo = zo - zo.shift(VEL)                      # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)    # deep z-velocity 30s ago
    lead30 = _z(vf_lag - vo, W)
    agree = (
        (lead30.sign() == zo.sign())
        & (lead30.sign() == zc.sign())
        & (lead30.sign() == zof.sign())
    ).cast(pl.Float64)
    return part.select(
        (lead30 * zo.abs() * zc.abs() * zof.abs() * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead30_x_oir_x_ofi_x_touchconc_quad",
    mechanism=(
        "Regime-confirmed slow propagation: the admitted 30s-lag triple "
        "(30s deep-lead gap weighted by |z_300(touch-conc)| x "
        "|z_300(ofi_15s)|, gated on display and flow sharing the gap "
        "sign) gains the quoting regime itself as the new fourth leg -- "
        "z_300(oir) must also share the lead sign and its magnitude "
        "enters the weight. A 30s-old reserve program that is still "
        "ratified by displayed thickness, by executed aggressor arrival "
        "AND by a tilted quoting regime is the most structural form of "
        "the propagation chain: every layer from deep reserves to the "
        "touch points the same way half a minute after inception. The "
        "oir leg is the one missing from the admitted triple; predicted "
        "positive RankIC at 15-300s preserving the parent's direction, "
        "with the regime gate buying durability at the cost of coverage."
    ),
    info_set=(
        "oir, total_bid_vol, total_ask_vol, bid1_qty, ask1_qty, "
        "depth_bid5, depth_ask5, ofi_15s"
    ),
    inspiration=(
        "iter-003 R12C brief direction 3: oir fourth leg on the admitted "
        "fbi_lead30_x_touchconc_x_ofi_triple (+0.0852); round-12 policy "
        "of varied lead measurements -- the 30s-lag lead here."
    ),
    compute=compute,
)
