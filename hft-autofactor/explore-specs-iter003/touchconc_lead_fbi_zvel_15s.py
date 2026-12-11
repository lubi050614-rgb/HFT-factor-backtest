"""Explore-lane prototype spec (iter-003 R9, family R9C).

touchconc_lead_fbi_zvel_15s: reverse-layer lead -- the touch-CONCENTRATION
asymmetry z-velocity from 15s AGO minus the full-book imbalance z-velocity
NOW. Head-piling at the executable level leads the deep rebuild.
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
    """z_300( zvel15(touch-conc, 15s ago) - zvel15(fbi, now) ); null warm-up."""
    zt = _z(_touch_conc_asym(), W)
    zf = _z(_fullbook_imb(), W)
    vt_lag = (zt - zt.shift(VEL)).shift(LEAD)  # touch-conc vel 15s ago
    vf = zf - zf.shift(VEL)                    # deep z-velocity now
    gap = vt_lag - vf
    return part.select(_z(gap, W).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_lead_fbi_zvel_15s",
    mechanism=(
        "Head-piling leads the reserves: the touch-concentration "
        "asymmetry z-velocity measured 15s AGO minus the full-book "
        "imbalance z-velocity NOW, regime-normalized. This is the "
        "reverse-layer twin of the admitted deep-lead factor -- instead "
        "of reserves moving before the touch, the EXECUTABLE head "
        "concentrates one-sided before the broad book rebuilds. Queue-"
        "position logic: size stacking at the touch is the costliest, "
        "most urgent placement, so when the head piles bid-heavy 15s "
        "before the full book follows, competitive demand is front-"
        "running an expected broad-book move and the price tends to "
        "continue in the head's direction as the depth catches up. "
        "Conversely, a head that piles while the deep book has already "
        "been moving (gap NEGATIVE) is late to a move already in train. "
        "Cross-layer temporal order on the touch/top-5 boundary, "
        "strictly trailing."
    ),
    info_set=(
        "bid1_qty, ask1_qty, depth_bid5, depth_ask5, total_bid_vol, "
        "total_ask_vol"
    ),
    inspiration=(
        "iter-003 R9-C family brief direction 5 (lag structure on the "
        "touch-concentration series itself); reverse-layer lead/lag."
    ),
    compute=compute,
)
