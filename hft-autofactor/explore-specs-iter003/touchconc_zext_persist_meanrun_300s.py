"""Explore-lane prototype spec (iter-003 round 14, family R14D).

touchconc_zext_persist_meanrun_300s: meanrun regime PORT -- the MEAN length
of extremity episodes (|z_300(touch-conc asymmetry)| >= 1.5) inside the
trailing 300s, signed by the current z-direction. Episode quality of the
zext-persist gate.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing window for z AND mean run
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
    """sign(touch z) x mean extremity-episode length (rows) in window."""
    zc = _z(_touch_conc_asym(), W)
    g = (zc.abs() >= GATE).fill_null(False).cast(pl.Float64)
    starts = ((g == 1.0) & (g.shift(1, fill_value=0.0) == 0.0)).cast(pl.Float64)
    num = g.rolling_sum(window_size=W, min_samples=W)
    den = starts.rolling_sum(window_size=W, min_samples=W)
    mean_run = (
        pl.when(den > 0.0)
        .then(num / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )
    return part.select((mean_run * zc.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_persist_meanrun_300s",
    mechanism=(
        "Episode quality of structural extremity: the MEAN length of "
        "episodes inside the trailing 300s where "
        "|z_300(touch-concentration asymmetry)| >= 1.5, as extreme-row "
        "count divided by episode-start count, signed by the current "
        "z-direction. The admitted touchconc_zext_persist_dur measures "
        "the trailing SHARE of extreme rows; the same share made of "
        "many one-row touches is scattered probing, while a share made "
        "of long unbroken residency spells is one-sided interest that "
        "survived dozens of consecutive quote refreshes at a stretched "
        "level -- commitment being actively re-posted. Mean run length "
        "is the live run-length substrate (admitted on oir/fbi "
        "coherence, maxrun dead at rho 0.86); this port tests whether "
        "episode quality upgrades the zext-persist gate the same way. "
        "Predicted positive RankIC at 15-300s in the extremity's sign "
        "direction; warm-up null, never zero-filled."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R14D brief direction (a): meanrun regime port -- "
        "replicate the admitted oir_fbi_zvel_agree_meanrun_300s "
        "episode-quality construction on the zext-persist state "
        "(|z_300(touch-conc)| >= 1.5 episodes)."
    ),
    compute=compute,
)
