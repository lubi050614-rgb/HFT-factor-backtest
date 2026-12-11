"""Explore-lane prototype spec (iter-003 R18, family R18D).

wdi_zext_fade_dur_60s_w_ltshare_abs_x_volregime_abs: the KING axis
(|z_300(rv_300s)|) crossed onto the participation-weighted depth fade
carrier -- the brief's second differentiation axis against the watchlist
0.828 wall.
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
    """(-sign(z)) x fade-state share x |ltshare z| x |rv z|."""
    zw = _z(pl.col("wdi"), W)
    mag = zw.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    zl = _z(pl.col("large_trade_share_60s"), W)
    zv = _z(pl.col("rv_300s"), W)
    return part.select(
        (share * (-zw.sign()) * zl.abs() * zv.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="wdi_zext_fade_dur_60s_w_ltshare_abs_x_volregime_abs",
    mechanism=(
        "King axis on the participation-weighted fade carrier: the "
        "admitted wdi_zext_fade_dur_60s_w_ltshare_abs (trailing-60s "
        "fade-state share, signed OPPOSITE the current z-direction, "
        "weighted by |z_300(large_trade_share_60s)| -- the R17 "
        "watchlist-targeted admission patriciding its parent at rho "
        "0.9468) multiplied by |z_300(rv_300s)|, the R17 king axis "
        "(project-wide weighting hierarchy volregime > ltns > "
        "agree_max > consensus_mean). rv_300s is a pure magnitude "
        "axis near-orthogonal to the book construction of the fade, "
        "so it is the second requested differentiation axis against "
        "the watchlist 0.828 wall (grandparent magnitude fade pair) "
        "that is least likely to be implicit in the existing lens. "
        "Depth-weighted unwinding on a stretched participation tape "
        "WHILE realized variance itself sits far from its norm is the "
        "fade regime under an active risk backdrop -- exhaustion "
        "expressed in turbulence, where the reversal information is "
        "most expensive and most credible; vol-neutral fades weight "
        "toward zero. The unsigned axis keeps the contrarian sign "
        "convention intact. Split: train 55d / OOS 10d + 1d embargo, "
        "purged day-blocked walk-forward. Criteria: RankIC-primary: "
        "per horizon IS+OOS Newey-West |t|>=2.0, retention>=0.5 same "
        "sign, |IS mean IC|>=0.03 and |OOS mean IC|>=0.03; panel "
        "|Spearman|<=0.85; pooled dedup |Spearman|<=0.85. Predicted "
        "NEGATIVE RankIC at 15-60s under the opposite-sign convention; "
        "the R17 note that SINGLE volregime weighting died on fade/"
        "sticky carriers makes the lens-stacked form the test; dedup "
        "vs the ltshare parent and the dead single-volregime sibling "
        "are the death channels. Warm-up null."
    ),
    info_set="wdi, large_trade_share_60s, rv_300s",
    inspiration=(
        "iter-003 R18D brief direction 10: second differentiation "
        "axis on wdi_zext_fade_dur_60s_w_ltshare_abs -- the volregime "
        "king axis against the 0.828 watchlist wall."
    ),
    compute=compute,
)
