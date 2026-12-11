"""Explore-lane prototype spec (iter-003 round 16, family R16A).

wdi_fbi_zvel_agree_spell_w_spreadz_abs: SPELL AGE form x liquidity-state --
the live length of the current unbroken wdi-vs-full-book z-velocity
agreement episode, signed by the wdi velocity and weighted by
|z_300(quoted_spread_ticks)|.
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
    """sign(wdi vel) x |spread z| x current wdi/fbi agree spell length."""
    zw = _z(pl.col("wdi"), W)
    zb = _z(_fullbook_imb(), W)
    vw = zw - zw.shift(LAG)   # 5-level depth-weighted z-velocity
    vb = zb - zb.shift(LAG)   # full-book z-velocity
    g = (vw.sign() == vb.sign()).fill_null(False)
    ts = pl.col("ts_ms").cast(pl.Float64)
    # off rows (incl. warm-up nulls) mark the sentinel; ts > 0 always
    last_off_ts = pl.when(g).then(0.0).otherwise(ts).cum_max()
    spell = pl.when(g).then((ts - last_off_ts) / MS_PER_ROW).otherwise(0.0)
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select((spell * vw.sign() * zsp.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="wdi_fbi_zvel_agree_spell_w_spreadz_abs",
    mechanism=(
        "Spell-age x liquidity-state on the all-5-horizon wdi_fbi "
        "carrier: the number of consecutive 3s rows the 5-level depth-"
        "weighted z-velocity and the full-book z-velocity have pointed "
        "the same way WITHOUT INTERRUPTION right now, signed by the wdi "
        "velocity and weighted by |z_300(quoted_spread_ticks)|. "
        "Composes the live spell-age substrate with the only weighting "
        "axis that keeps strengthening OOS. A visible-depth-vs-reserve "
        "coherence actively lengthening under an UNUSUAL spread state "
        "is non-routine: wide quotes mark a quoter willing to hold the "
        "tilted book while paying adverse selection, tight quotes mark "
        "urgency, and in either case the extra commitment carried by "
        "each additional unbroken row is amplified. Predicted POSITIVE "
        "RankIC at 15-60s like the lineage; zero outside an active "
        "spell, warm-up null. Dedup rho against the wdi-abs spell "
        "sibling and the meanrun parent is the primary death channel."
    ),
    info_set="ts_ms, wdi, total_bid_vol, total_ask_vol, quoted_spread_ticks",
    inspiration=(
        "iter-003 R16A brief direction 2: spell-age form of the "
        "wdi_fbi_zvel_agree_meanrun base composed with the live "
        "spread-z axis."
    ),
    compute=compute,
)
