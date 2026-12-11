"""Explore-lane prototype spec (iter-003 R17, family R17D).

wdi_zext_fade_dur_60s_x_spreadz_abs: the admitted wdi fade-duration carrier
weighted by |z_300(quoted_spread_ticks)| -- watchlist-targeted
differentiation via the only weighting axis with a proven OOS-enhancement
track record (retention 1.16-1.84 across the R14/R15 composites).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
W2 = 20     # 20 x 3s rows = 60s trailing peak AND share window (wdi sweet spot)
GATE = 1.5  # |z_300| extremity the recent peak must have reached
DROP = 1.0  # |z_300| decay below that peak marking the fade state


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """(-sign(z)) x fade-state share x |z_300(spread)|."""
    zw = _z(pl.col("wdi"), W)
    mag = zw.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    zsp = _z(pl.col("quoted_spread_ticks").cast(pl.Float64), W)
    return part.select((share * (-zw.sign()) * zsp.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="wdi_zext_fade_dur_60s_x_spreadz_abs",
    mechanism=(
        "Liquidity-state weighting of the depth fade-duration carrier -- "
        "watchlist-targeted differentiation: the admitted wdi_zext_fade_"
        "dur_60s (trailing-60s SHARE of rows in the fade state -- the "
        "recent 60s peak of |z_300(wdi)| reached >= 1.5 sigma AND the "
        "current magnitude sits >= 1.0 sigma below that peak -- signed "
        "OPPOSITE the current z-direction) multiplied by |z_300(quoted_"
        "spread_ticks)|. The watchlist flags this carrier at rho 0.849 "
        "against its magnitude parent -- inside replacement range: the "
        "new variant must either stand independent (pooled |Spearman| "
        "<= 0.85) or be stronger. Spread-z is the one weighting axis "
        "that keeps strengthening OOS (retention 1.16-1.84 across the "
        "R14/R15 composite families, 1.84 on the premiumlevel dur "
        "lineage): depth-weighted unwinding under an UNUSUAL quoting "
        "state is reserve withdrawal while market-making itself is "
        "stressed -- the fearful-backdrop fade where informed pull is "
        "most credible; routine-spread fades weight toward zero. The "
        "unsigned spread weight keeps the contrarian sign convention "
        "intact. Predicted NEGATIVE RankIC at 15-60s under the "
        "opposite-sign convention; the |mean IC| >= 0.03 floor on the "
        "binary-share carrier times the spread weight and dedup vs both "
        "fade parents are the main death channels. Warm-up null."
    ),
    info_set="wdi, quoted_spread_ticks",
    inspiration=(
        "iter-003 R17D brief direction 3: watchlist-targeted "
        "differentiation of wdi_zext_fade_dur_60s (top watchlist pair "
        "rho 0.849 vs wdi_zext_fade_60s) via weighting -- the spread-z "
        "axis with the project-wide retention track record, untried on "
        "the wdi fade carrier."
    ),
    compute=compute,
)
