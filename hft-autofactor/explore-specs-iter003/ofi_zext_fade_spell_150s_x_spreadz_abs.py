"""Explore-lane prototype spec (iter-003 round 17, family R17C).

ofi_zext_fade_spell_150s_x_spreadz_abs: LIQUIDITY-STATE conditioning of the
fade spell on a CHANGED base -- the live length of the current unbroken ofi
fade episode, signed opposite the z-direction and weighted by
|z_300(quoted_spread_ticks)|. The touchconc fade_spell x spreadz was swallowed
by the touchconc fade_150s x spreadz library factor in R16A; the ofi base is
the change that separates this from that death.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100            # 100 x 3s rows = 300s trailing z window
W2 = 50            # 50 x 3s rows = 150s trailing peak window
GATE = 1.5         # |z_300| extremity the recent peak must have reached
DROP = 1.0         # |z_300| decay below that peak marking the fade state
MS_PER_ROW = 3000.0  # snapshots are 3s apart


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """(-sign(z)) x |spread z| x current ofi fade spell length (rows)."""
    zf = _z(pl.col("ofi_15s"), W)
    mag = zf.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    g = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    ts = pl.col("ts_ms").cast(pl.Float64)
    # off rows (incl. warm-up nulls) mark the sentinel; ts > 0 always
    last_off_ts = pl.when(g).then(0.0).otherwise(ts).cum_max()
    spell = pl.when(g).then((ts - last_off_ts) / MS_PER_ROW).otherwise(0.0)
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select((spell * (-zf.sign()) * zsp.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="ofi_zext_fade_spell_150s_x_spreadz_abs",
    mechanism=(
        "Liquidity-state conditioning of the fade spell on a CHANGED "
        "base: the number of consecutive 3s rows the ofi fade state "
        "(trailing-150s peak of |z_300(ofi_15s)| >= 1.5sigma now decayed "
        "by >= 1.0sigma) has held WITHOUT INTERRUPTION right now, signed "
        "OPPOSITE the current z-direction and weighted by "
        "|z_300(quoted_spread_ticks)|; zero outside an active fade "
        "spell; warm-up null. In R16A the touchconc fade_spell x spreadz "
        "was swallowed by the admitted touchconc fade_150s x spreadz "
        "library factor (same base, same conditioning axis), so the "
        "spell-vs-window increment on touchconc carries no independent "
        "spread-z content. Changing the base to the weak-memory "
        "executed flow (ofi_15s) is the escape: the ofi fade spell's "
        "live age diverges from any trailing window statistic, and "
        "under a non-routine spread backdrop a lengthening taker-"
        "withdrawal spell is withdrawal against an unusual quoting "
        "regime -- wide quotes mark withdrawal while protected by width, "
        "tight quotes mark urgent de-risking through a thin book. "
        "Predicted NEGATIVE RankIC at 15-300s under the opposite-sign "
        "convention; dedup rho against the ofi_zext_fade_spell_150s "
        "base and the touchconc fade_150s x spreadz factor is the "
        "primary death channel."
    ),
    info_set="ts_ms, ofi_15s, quoted_spread_ticks",
    inspiration=(
        "iter-003 R17C brief direction 3c: zext_fade_spell spreadz "
        "conditioning with a CHANGED base -- touchconc died to the "
        "fade_150s x spreadz library factor, so the ofi base replaces "
        "it rather than abandoning the idea."
    ),
    compute=compute,
)
