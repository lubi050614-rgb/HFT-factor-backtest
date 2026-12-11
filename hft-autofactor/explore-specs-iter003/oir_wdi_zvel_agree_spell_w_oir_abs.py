"""Explore-lane prototype spec (iter-003 round 16, family R16C).

oir_wdi_zvel_agree_spell_w_oir_abs: SPELL AGE port of the champion form to
the oir x wdi visible-book pair -- live spell age of the CURRENT unbroken
oir-vs-wdi z-velocity agreement episode, signed by the oir velocity and
weighted by |z_300(oir)|. Fourth-generation lineage form on the second base
port; cum_max(ts_ms) recipe.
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


def compute(part: pl.DataFrame) -> pl.Series:
    """sign(oir vel) x |z_300(oir)| x current oir/wdi agree spell (rows)."""
    zo = _z(pl.col("oir"), W)
    zw = _z(pl.col("wdi"), W)
    vo = zo - zo.shift(LAG)   # touch (oir) z-velocity
    vw = zw - zw.shift(LAG)   # 5-level depth-weighted z-velocity
    g = (vo.sign() == vw.sign()).fill_null(False)
    ts = pl.col("ts_ms").cast(pl.Float64)
    # off rows (incl. warm-up nulls) mark the sentinel; ts > 0 always
    last_off_ts = pl.when(g).then(0.0).otherwise(ts).cum_max()
    spell = pl.when(g).then((ts - last_off_ts) / MS_PER_ROW).otherwise(0.0)
    return part.select((spell * vo.sign() * zo.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_wdi_zvel_agree_spell_w_oir_abs",
    mechanism=(
        "Spell-age port of the R15 champion form to the visible-book "
        "internal pair: the number of consecutive 3s rows the touch (oir) "
        "and 5-level depth-weighted (wdi) z-velocities have pointed the "
        "same way WITHOUT INTERRUPTION right now, signed by the touch "
        "velocity and weighted by |z_300(oir)|; zero outside an active "
        "agreement episode; warm-up null. The meanrun parent "
        "(oir_wdi_zvel_agree_meanrun_w_oir_abs) killed the R14 champion "
        "at rho 0.9672 with t 32.53 -- the wdi~=oir proxy port carries "
        "genuine increment; the spell form then beat ITS trailing meanrun "
        "parent on the oir_fbi base (t 33.75 champion), because base "
        "memory makes live episode age diverge from the trailing episode "
        "average. Both layers here live inside the visible book, so an "
        "unbroken spell is touch and displayed depth stack jointly "
        "committing to one direction, refresh after refresh, under a "
        "tilted regime -- the freshest display-side conviction clock. "
        "Predicted positive RankIC at 15-900s; rho against the oir_wdi "
        "meanrun parent and the oir_fbi spell champion is the primary "
        "death channel."
    ),
    info_set="ts_ms, oir, wdi",
    inspiration=(
        "iter-003 R16C brief direction 1: oir_wdi port in SPELL AGE form "
        "(the champion form, cum_max recipe) -- highest priority "
        "extension of the R15 base port that replaced the R14 champion."
    ),
    compute=compute,
)
