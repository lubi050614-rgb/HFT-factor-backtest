"""Explore-lane prototype spec (iter-003 round 18, family R18B).

wdi_zext_fade_dur_60s_w_ltshare_abs_ntrades_gate: the watchlist-targeted
ltshare-weighted wdi fade-duration carrier further gated by the CURRENT
trade-count tempo regime -- emitted only while z_300(n_trades_60s) >= 1.0;
rows outside the print-flurry regime are exactly zero (structural
decorrelation from both members of the watchlist pair at rho 0.828).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
W2 = 20     # 20 x 3s rows = 60s trailing peak AND share window (wdi sweet spot)
GATE = 1.5  # |z_300| extremity the recent peak must have reached
DROP = 1.0  # |z_300| decay below that peak marking the fade state
TGATE = 1.0  # one-sided z_300(n_trades_60s) tempo regime threshold


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """(-sign(z)) x fade share x |z_300(participation)| x 1[tempo z >= 1]."""
    zw = _z(pl.col("wdi"), W)
    mag = zw.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    zl = _z(pl.col("large_trade_share_60s"), W)
    zn = _z(pl.col("n_trades_60s"), W)
    busy_now = (zn >= TGATE).cast(pl.Float64)
    return part.select(
        (share * (-zw.sign()) * zl.abs() * busy_now).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="wdi_zext_fade_dur_60s_w_ltshare_abs_ntrades_gate",
    mechanism=(
        "Tempo-gated watchlist strike on the depth fade-duration lineage: "
        "the admitted wdi_zext_fade_dur_60s_w_ltshare_abs carrier "
        "(trailing-60s share of fade-state rows of |z_300(wdi)|, signed "
        "OPPOSITE the current z-direction, weighted by |z_300("
        "large_trade_share_60s)| -- the R17 watchlist patricide at rho "
        "0.9468) emitted ONLY while z_300(n_trades_60s) >= 1.0 right "
        "now; rows outside the print-flurry regime are exactly zero. "
        "Watchlist pair 2: the ltshare-weighted carrier is ITSELF flagged "
        "at rho 0.828 against its magnitude grandparent "
        "wdi_zext_fade_60s -- again in replacement range -- and the "
        "lens-as-GATE form supplies STRUCTURAL decorrelation: exact-zero "
        "filling outside the regime reshapes the rank distribution in a "
        "way no multiplicative weight can, which is exactly what let the "
        "R17 gate family live (ltns_gate t 25.89, tradegap gate, tempo "
        "gate all admitted). A participation-weighted depth unwinding "
        "that resolves DURING a trade flurry is exhaustion being "
        "EXECUTED -- prints consuming the stretched reserve wall in real "
        "time, the reversal information expressed in the tape rather "
        "than latent in the book; the same fade on a dead tape is "
        "unwinding nobody has paid to confirm. Split: train 55d / OOS "
        "10d + 1d embargo, purged day-blocked walk-forward. Criteria: "
        "RankIC-primary: per horizon IS+OOS Newey-West |t|>=2.0, "
        "retention>=0.5 same sign, |IS mean IC|>=0.03 and |OOS mean "
        "IC|>=0.03; panel |Spearman|<=0.85; pooled dedup |Spearman|<="
        "0.85. Predicted NEGATIVE RankIC at 15-300s under the fade-"
        "dominance-reversal convention; gate sparsity under the |mean "
        "IC| floor and dedup vs the admitted fade parents are the death "
        "channels. Warm-up null, exact zero outside flurry-regime rows."
    ),
    info_set="wdi, large_trade_share_60s, n_trades_60s",
    inspiration=(
        "iter-003 R18B brief watchlist pair 2: wdi_zext_fade_dur_60s_w_"
        "ltshare_abs x wdi_zext_fade_60s at rho 0.828 -- differentiate "
        "the ltshare-weighted carrier via the R17-proven lens-as-gate "
        "form (tempo gate, structural exact-zero decorrelation)."
    ),
    compute=compute,
)
