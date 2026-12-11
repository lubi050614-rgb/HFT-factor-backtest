"""Explore-lane prototype spec (iter-003 round 14, family R14D).

touchconc_zext_fade_30s: FADE chain at a faster window -- the drop of the
current |z_300(touch-conc asymmetry)| below its trailing-30s peak, signed
OPPOSITE the current z-direction. Fast commitment withdrawal; the admitted
parent uses the 60s peak window.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 100 x 3s rows = 300s trailing z window
W2 = 10   # 10 x 3s rows = 30s trailing peak window


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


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
    """(peak30 |z| - |z|) * (-sign(z)); fresh peaks emit exactly 0.0."""
    zc = _z(_touch_conc_asym(), W)
    mag = zc.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fade = peak - mag
    return part.select((fade * (-zc.sign())).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_fade_30s",
    mechanism=(
        "Fast decay of extremity is commitment leaving NOW: the drop of "
        "the current |z_300(touch-concentration asymmetry)| below its "
        "trailing-30s peak, signed OPPOSITE the current z-direction; "
        "rows sitting at a fresh 30s peak emit exactly zero. The "
        "admitted parent (touchconc_zext_fade_60s, realized negative "
        "-0.1277) integrates unwinding over one minute; the 30s peak "
        "window isolates the FRESHEST withdrawal -- a touch that "
        "stretched beyond its last ten quote refreshes and has relaxed "
        "within the last ten is interest being pulled in real time, the "
        "fastest contrarian read of the chain. When the one-sided "
        "executable wall thins at this timescale, the price support "
        "leaves with it immediately, so price drifts AGAINST the pile's "
        "sign. Predicted NEGATIVE RankIC at 15-60s under the "
        "opposite-sign convention, matching the parent's realized sign."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R14D brief direction (d): zext fade chain -- the "
        "admitted touchconc_zext_fade_60s at an alternative (faster) "
        "fade window."
    ),
    compute=compute,
)
