"""Explore-lane prototype spec (iter-003 round 18, family R18A).

wdi_fbi_zvel_agree_spell_w_volregime_abs: volregime weighting of the SPELL-AGE
form of the wdi_fbi carrier -- the live length of the current unbroken wdi-vs-
full-book z-velocity agreement episode, signed by the wdi velocity and
weighted by |z_300(rv_300s)|; duration-form x magnitude-lens interaction
never tested (the spell form so far carries only spread-z / wdi weights).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100            # 100 x 3s rows = 300s trailing z window
LAG = 5            # 5 x 3s rows = 15s velocity lookback
MS_PER_ROW = 3000.0  # snapshots are 3s apart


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
    """sign(wdi vel) x |rv z| x current wdi/fbi agree spell length."""
    zw = _z(pl.col("wdi"), W)
    zb = _z(_fullbook_imb(), W)
    vw = zw - zw.shift(LAG)   # 5-level depth-weighted z-velocity
    vb = zb - zb.shift(LAG)   # full-book z-velocity
    g = (vw.sign() == vb.sign()).fill_null(False)
    ts = pl.col("ts_ms").cast(pl.Float64)
    # off rows (incl. warm-up nulls) mark the sentinel; ts > 0 always
    last_off_ts = pl.when(g).then(0.0).otherwise(ts).cum_max()
    spell = pl.when(g).then((ts - last_off_ts) / MS_PER_ROW).otherwise(0.0)
    zv = _z(pl.col("rv_300s"), W)
    return part.select((spell * vw.sign() * zv.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="wdi_fbi_zvel_agree_spell_w_volregime_abs",
    mechanism=(
        "Volregime on the spell-age form of the wdi_fbi carrier: the "
        "number of consecutive 3s rows the 5-level depth-weighted z-"
        "velocity and the full-book z-velocity have pointed the same "
        "way WITHOUT INTERRUPTION right now, signed by the wdi "
        "velocity and weighted by |z_300(rv_300s)|. The carrier's "
        "meanrun form already carries the volregime cross (single "
        "condition 4 horizons, +0.1344); the spell-age form so far "
        "carries only spread-z and wdi-abs weights, so this is the "
        "duration-form x magnitude-lens interaction never tested -- "
        "spell age rewards the episode that is LONG NOW (unbroken "
        "live commitment), and the volregime weight asks whether the "
        "episode is also growing under a non-routine volatility "
        "state. A coherence actively lengthening through stretched "
        "volatility is regime-building under turbulence, the costliest "
        "commitment to extend row by row; one lengthening through "
        "compressed vol is quiet accumulation in progress. Gate "
        "(runner-baked): split = \"train 55d / OOS 10d + 1d embargo, "
        "purged day-blocked walk-forward\"; criteria = \"RankIC-"
        "primary: per horizon IS+OOS Newey-West |t|>=2.0, "
        "retention>=0.5 same sign, |IS mean IC|>=0.03 and |OOS mean "
        "IC|>=0.03; panel |Spearman|<=0.85; pooled dedup "
        "|Spearman|<=0.85.\" Predicted POSITIVE RankIC at 15-60s "
        "like the spell lineage; zero outside an active spell, warm-"
        "up null. Dedup rho against the spread-z spell sibling, the "
        "meanrun volregime parent and the meanrun base is the primary "
        "death channel."
    ),
    info_set="ts_ms, wdi, total_bid_vol, total_ask_vol, rv_300s",
    inspiration=(
        "iter-003 R18A brief direction 13: volregime on the SPELL "
        "form of the wdi_fbi carrier -- duration-form x magnitude-"
        "lens interaction never tested."
    ),
    compute=compute,
)
