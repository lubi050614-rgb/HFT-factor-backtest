"""Explore-lane prototype spec (iter-003 R17, family R17D).

wdi_zext_fade_dur_60s_w_ltshare_abs: the admitted wdi fade-duration carrier
weighted by |z_300(large_trade_share_60s)| -- watchlist-targeted
differentiation of the R14 parent (rho 0.849 vs the magnitude fade) via an
orthogonal trade-participation weighting axis.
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
    """(-sign(z)) x fade-state share x |z_300(participation)|."""
    zw = _z(pl.col("wdi"), W)
    mag = zw.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    zl = _z(pl.col("large_trade_share_60s"), W)
    return part.select((share * (-zw.sign()) * zl.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="wdi_zext_fade_dur_60s_w_ltshare_abs",
    mechanism=(
        "Trade-participation weighting of the depth fade-duration "
        "carrier -- watchlist-targeted differentiation: the admitted "
        "wdi_zext_fade_dur_60s (trailing-60s SHARE of rows in the fade "
        "state -- the recent 60s peak of |z_300(wdi)| reached >= 1.5 "
        "sigma AND the current magnitude sits >= 1.0 sigma below that "
        "peak -- signed OPPOSITE the current z-direction) multiplied by "
        "|z_300(large_trade_share_60s)|. The watchlist flags this "
        "carrier at rho 0.849 against its magnitude parent "
        "wdi_zext_fade_60s -- inside replacement range: a new variant "
        "must either stand independent (pooled |Spearman| <= 0.85) or "
        "be stronger. The participation lens supplies the orthogonal "
        "axis: depth-weighted unwinding while large-print participation "
        "is ITSELF stretched is the reserve being pulled while "
        "institutional prints are actively consuming the book -- the "
        "costliest, most information-laden fade regime; the same "
        "unwinding on a participation-neutral tape may be routine "
        "queue rotation. The unsigned lens keeps the contrarian sign "
        "convention intact. Predicted NEGATIVE RankIC at 15-60s under "
        "the opposite-sign convention; the |mean IC| >= 0.03 floor on "
        "the binary-share carrier times the lens weight and dedup vs "
        "both fade parents (the 0.849 magnitude parent and the dur "
        "form itself) are the main death channels. Warm-up null, never "
        "zero-filled outside fade-free windows."
    ),
    info_set="wdi, large_trade_share_60s",
    inspiration=(
        "iter-003 R17D brief direction 3: watchlist-targeted "
        "differentiation of wdi_zext_fade_dur_60s (top watchlist pair "
        "rho 0.849 vs wdi_zext_fade_60s) via lens weighting -- the "
        "fade carrier keeps its 60s sweet window."
    ),
    compute=compute,
)
