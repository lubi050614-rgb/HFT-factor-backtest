"""Explore-lane prototype spec (iter-003 R12, family R12B).

touchconc_zext_persist_dur: trailing 300s SHARE of rows where
|z_300(touch-conc asymmetry)| >= 1.5, signed by the current z-sign --
extremity PERSISTENCE duration (structural one-sidedness, not a single
revert-prone extreme).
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
    """sign(touch z) x trailing share of rows with |z| >= 1.5."""
    zc = _z(_touch_conc_asym(), W)
    ext = (zc.abs() >= GATE).cast(pl.Float64)
    share = ext.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * zc.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_persist_dur",
    mechanism=(
        "Extremity that persists is structure, not display: the "
        "trailing-300s share of rows where |z_300(touch-concentration "
        "asymmetry)| >= 1.5, signed by the current z-direction; warm-up "
        "null, never zero-filled. The admitted "
        "touch_conc_asym_1p5sig_revert_15s bets that an isolated, "
        "unconfirmed extreme is transient display that decays -- and it "
        "is right about ISOLATED extremes. But a touch that has stayed "
        "stretched beyond 1.5sigma for a large share of the last five "
        "minutes has survived hundreds of quote refreshes: real interest "
        "is being re-posted, not spoofed. Sustained one-sidedness at the "
        "executable price is a positioning regime, so the signed "
        "direction continues rather than reverts. Predicted positive "
        "RankIC at 15-900s."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R12B direction 4: zext persistence duration -- the "
        "share-of-time counterpart of the single-row 1.5sigma extremity "
        "axis."
    ),
    compute=compute,
)
