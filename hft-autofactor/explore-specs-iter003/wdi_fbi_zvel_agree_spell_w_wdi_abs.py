"""Explore-lane prototype spec (iter-003 round 16, family R16A).

wdi_fbi_zvel_agree_spell_w_wdi_abs: SPELL AGE form port -- the live length
of the CURRENT unbroken wdi-vs-full-book z-velocity agreement episode,
signed by the wdi velocity and weighted by |z_300(wdi)|; zero outside an
active episode. Spell-age port of the all-5-horizon wdi_fbi meanrun base.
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
    """sign(wdi vel) x |z_300(wdi)| x current wdi/fbi agree spell length."""
    zw = _z(pl.col("wdi"), W)
    zb = _z(_fullbook_imb(), W)
    vw = zw - zw.shift(LAG)   # 5-level depth-weighted z-velocity
    vb = zb - zb.shift(LAG)   # full-book z-velocity
    g = (vw.sign() == vb.sign()).fill_null(False)
    ts = pl.col("ts_ms").cast(pl.Float64)
    # off rows (incl. warm-up nulls) mark the sentinel; ts > 0 always
    last_off_ts = pl.when(g).then(0.0).otherwise(ts).cum_max()
    spell = pl.when(g).then((ts - last_off_ts) / MS_PER_ROW).otherwise(0.0)
    return part.select((spell * vw.sign() * zw.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="wdi_fbi_zvel_agree_spell_w_wdi_abs",
    mechanism=(
        "Spell-age form port to the all-5-horizon wdi_fbi carrier: the "
        "number of consecutive 3s rows the 5-level depth-weighted "
        "imbalance z-velocity and the full-book z-velocity have pointed "
        "the same way WITHOUT INTERRUPTION right now, signed by the wdi "
        "velocity and weighted by |z_300(wdi)|; zero outside an active "
        "agreement episode; warm-up null. The admitted meanrun parent "
        "averages episode lengths over the trailing 300s, mixing fresh "
        "spells with stale ones; the live spell age is the first-"
        "passage duration SINCE the visible-depth-vs-reserve coherence "
        "began. R15 lesson: the increment of spell-vs-trailing is "
        "CARRIER-DEPENDENT and largest on bases with strong memory and "
        "intermittent gates -- the wdi_fbi pair passed all five "
        "horizons on the trailing form, so its episodes are persistent "
        "enough for the live-age distinction to matter. Predicted "
        "POSITIVE RankIC at 15-60s like the lineage; rho against the "
        "meanrun parent and the oir_fbi spell champion is the primary "
        "death channel."
    ),
    info_set="ts_ms, wdi, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R16A brief direction 2: spell-age form of the "
        "wdi_fbi_zvel_agree_meanrun base (the gate that produced the "
        "all-5-horizon port in R15), with the lineage's wdi-abs belief "
        "weight."
    ),
    compute=compute,
)
