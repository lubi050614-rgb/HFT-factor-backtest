"""Explore-lane prototype spec (iter-003 R13, family R13B).

touchconc_zext_persist_dur_600s: trailing 600s SHARE of rows where
|z_300(touch-conc asymmetry)| >= 1.5, signed by the current z-sign --
regime-maturity read: ten minutes of accumulated one-sided residency at the
executable price (long-horizon counterpart of the admitted 300s duration).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
W2 = 200    # 200 x 3s rows = 600s trailing persistence share window
GATE = 1.5  # |z_300(touch-conc asymmetry)| extremity threshold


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
    """sign(touch z) x trailing-600s share of rows with |z| >= 1.5."""
    zc = _z(_touch_conc_asym(), W)
    ext = (zc.abs() >= GATE).cast(pl.Float64)
    share = ext.rolling_mean(window_size=W2, min_samples=W2)
    return part.select((share * zc.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_persist_dur_600s",
    mechanism=(
        "Regime maturity of one-sided executable interest: the trailing-"
        "600s share of rows where |z_300(touch-concentration asymmetry)| "
        ">= 1.5, signed by the current z-direction; warm-up null, never "
        "zero-filled. The admitted 300s persistence duration owns the "
        "five-minute structural read; this doubles the integration "
        "window to isolate MATURE positioning regimes -- a touch that "
        "has spent a large share of the last TEN minutes stretched "
        "beyond 1.5sigma has survived repeated refresh and inventory "
        "cycles, which is the definition of a deliberate, defended "
        "positioning programme rather than transient display. Such "
        "entrenched one-sidedness decays slowly, so the signed "
        "direction continues, and the longer memory is aimed at the "
        "slow 300-900s horizons where accumulation states live. "
        "Predicted positive RankIC at 300-900s."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R13B direction (b): zext persistence measured over "
        "other windows -- the 600s regime-maturity counterpart of the "
        "admitted 300s persistence duration."
    ),
    compute=compute,
)
