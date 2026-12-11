"""Explore-lane prototype spec (iter-003 R13, family R13D).

touchconc_zext_persist_dur_w_ext_depth: conviction-scaled form of the
admitted touchconc_zext_persist_dur -- the extremity-persistence duration
weighted row-wise by the extremity DEPTH beyond the 1.5sigma gate.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing window for z AND persistence share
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
    """sign(touch z) x persist share x depth-beyond-gate."""
    zc = _z(_touch_conc_asym(), W)
    ext = (zc.abs() >= GATE).cast(pl.Float64)
    share = ext.rolling_mean(window_size=W, min_samples=W)
    depth = (zc.abs() - GATE).clip(lower_bound=0.0)
    return part.select((share * zc.sign() * depth).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_persist_dur_w_ext_depth",
    mechanism=(
        "Conviction-scaled structural extremity: the admitted "
        "touchconc_zext_persist_dur (15s +0.1851, 2 horizons) -- "
        "trailing-300s share of rows with |z_300(touch-concentration)| "
        ">= 1.5, signed by the current z-direction -- multiplied by the "
        "extremity DEPTH beyond the gate, (|z| - 1.5)+. The parent "
        "established that a touch surviving minutes beyond 1.5sigma is "
        "re-posted interest, not spoofing; the weighting separates "
        "regimes parked just inside the threshold from regimes stretched "
        "far past it. Depth beyond the structural line is the costly "
        "part: the further out the executable pile persists, the more "
        "inventory risk the quoters are holding, so conviction -- and "
        "expected continuation -- scales with the depth. Rows below the "
        "gate carry zero weight by construction (row scaling, champion "
        "recipe). Predicted positive RankIC like the parent at 15-900s; "
        "warm-up null."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R13D brief direction (a): zext_persist duration "
        "weighted by extremity depth -- the conviction beyond the "
        "structural threshold, not just the fact of extremity."
    ),
    compute=compute,
)
