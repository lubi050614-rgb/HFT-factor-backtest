"""Explore-lane prototype spec (iter-003 R13, family R13D).

touchconc_zext_spell_dur: first-passage duration substrate -- the length
of the CURRENT unbroken extremity spell (rows since the touch-conc
|z_300| last dropped below 1.5sigma), signed by the z-direction. Live
spell age, not a trailing share.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100            # 100 x 3s rows = 300s trailing z window
GATE = 1.5         # |z_300(touch-conc asymmetry)| extremity threshold
MS_PER_ROW = 3000.0  # snapshots are 3s apart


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
    """sign(touch z) x current unbroken extremity spell length (rows)."""
    zc = _z(_touch_conc_asym(), W)
    ext = zc.abs() >= GATE
    ts = pl.col("ts_ms").cast(pl.Float64)
    # off rows (incl. warm-up nulls) mark the sentinel; ts > 0 always
    last_off_ts = pl.when(ext).then(0.0).otherwise(ts).cum_max()
    spell = pl.when(ext).then((ts - last_off_ts) / MS_PER_ROW).otherwise(0.0)
    return part.select((spell * zc.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_spell_dur",
    mechanism=(
        "Live spell age of structural extremity: the number of "
        "consecutive 3s rows the touch-concentration |z_300| has stayed "
        "at or above 1.5sigma WITHOUT INTERRUPTION, signed by the "
        "z-direction; zero outside an active spell; warm-up null. The "
        "admitted touchconc_zext_persist_dur measures the trailing "
        "SHARE of extreme rows, mixing fresh spells with stale ones and "
        "scattered spells with continuous ones; the current spell "
        "length is the first-passage duration SINCE the extremity state "
        "began. A spell actively lengthening is interest being re-posted "
        "right now -- each additional unbroken row is another quote "
        "refresh at which the quoter chose to stay stretched -- and the "
        "signed direction keeps gaining commitment; newly broken spells "
        "reset to zero exactly when the structure breaks. Predicted "
        "positive RankIC at 15-900s like the parent."
    ),
    info_set="ts_ms, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R13D brief direction (b): new duration substrate -- "
        "first-passage duration since the gate state began, on the "
        "admitted zext persistence gate."
    ),
    compute=compute,
)
