"""Explore-lane prototype spec (iter-003 round 16, family R16C).

oir_wdi_zvel_agree_spell_w_spreadz_abs: SPELL AGE x liquidity-state on the
oir x wdi visible-book pair -- live spell age of the CURRENT unbroken
oir-vs-wdi z-velocity agreement episode, signed by the oir velocity and
weighted by |z_300(quoted_spread_ticks)|.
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
    """sign(oir vel) x |z_300(spread)| x current oir/wdi agree spell."""
    zo = _z(pl.col("oir"), W)
    zw = _z(pl.col("wdi"), W)
    vo = zo - zo.shift(LAG)   # touch (oir) z-velocity
    vw = zw - zw.shift(LAG)   # 5-level depth-weighted z-velocity
    g = (vo.sign() == vw.sign()).fill_null(False)
    ts = pl.col("ts_ms").cast(pl.Float64)
    # off rows (incl. warm-up nulls) mark the sentinel; ts > 0 always
    last_off_ts = pl.when(g).then(0.0).otherwise(ts).cum_max()
    spell = pl.when(g).then((ts - last_off_ts) / MS_PER_ROW).otherwise(0.0)
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select((spell * vo.sign() * zsp.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_wdi_zvel_agree_spell_w_spreadz_abs",
    mechanism=(
        "Spell-age x liquidity-state on the visible-book internal pair: "
        "the number of consecutive 3s rows the touch (oir) and 5-level "
        "depth-weighted (wdi) z-velocities have pointed the same way "
        "WITHOUT INTERRUPTION right now, signed by the touch velocity "
        "and weighted by |z_300(quoted_spread_ticks)|; zero outside an "
        "active agreement episode; warm-up null. Composes the two live "
        "R16C directions -- the oir_wdi port whose meanrun form replaced "
        "the R14 champion, and spread-z, the only weighting axis with "
        "repeated retention > 1 OOS enhancement. A display-side "
        "coherence actively lengthening under an UNUSUAL spread state is "
        "non-routine: a wide quote marks a quoter holding the tilted "
        "visible book while paying adverse selection, a tight quote "
        "marks urgency, and each additional unbroken row under either "
        "state carries amplified commitment; constant-spread windows map "
        "to neutral zero. Predicted positive RankIC at 15-300s; sparsity "
        "under the |mean IC| >= 0.03 floor and rho against the w_oir_abs "
        "spell sibling (same carrier, different weight) are the main "
        "death channels."
    ),
    info_set="ts_ms, oir, wdi, quoted_spread_ticks",
    inspiration=(
        "iter-003 R16C brief directions 1+3: oir_wdi port spell form "
        "composed with spread-z conditioning, mirroring R16A's wdi_fbi "
        "spell x spreadz on the visible-book internal base."
    ),
    compute=compute,
)
