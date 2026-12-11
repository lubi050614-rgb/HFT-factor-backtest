"""Explore-lane prototype spec (iter-003 R18, family R18D).

wdi_zext_fade_dur_60s_w_ltshare_abs_x_ltns_abs: the SIGNED block-flow lens
crossed onto the participation-weighted depth fade carrier -- the second
differentiation axis against the watchlist 0.828 wall, after the spreadz
cross was claimed by the R18B sibling family.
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
    """(-sign(z)) x fade-state share x |ltshare z| x |ltns z|."""
    zw = _z(pl.col("wdi"), W)
    mag = zw.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    zl = _z(pl.col("large_trade_share_60s"), W)
    zn = _z(pl.col("large_trade_net_share_60s"), W)
    return part.select(
        (share * (-zw.sign()) * zl.abs() * zn.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="wdi_zext_fade_dur_60s_w_ltshare_abs_x_ltns_abs",
    mechanism=(
        "Signed block-flow lens on the participation-weighted fade "
        "carrier: the admitted wdi_zext_fade_dur_60s_w_ltshare_abs "
        "(trailing-60s share of fade-state rows -- recent peak of "
        "|z_300(wdi)| >= 1.5 sigma now decayed by >= 1.0 sigma -- "
        "signed OPPOSITE the current z-direction, weighted by |z_300("
        "large_trade_share_60s)| -- the R17 watchlist-targeted "
        "admission at rho 0.9468 patricide) further multiplied by "
        "|z_300(large_trade_net_share_60s)|. The brief's first axis "
        "for this watchlist child (spreadz) was claimed by the R18B "
        "sibling family; the signed-net-flow MAGNITUDE is the other "
        "independent R16 trade-behavior coordinate (R16 law: ltns and "
        "ltshare same family, no mutual swallowing, each carries "
        "increment). The unsigned magnitude keeps the contrarian sign "
        "convention intact: depth-weighted unwinding while large-print "
        "participation is stretched AND institutional net flow itself "
        "leans hard is reserve withdrawal ABSORBED against an active "
        "block-flow backdrop -- the fade that predicts the snap, the "
        "watchlist differentiation against the 0.828 magnitude-"
        "grandparent wall carried one lens generation further. Split: "
        "train 55d / OOS 10d + 1d embargo, purged day-blocked walk-"
        "forward. Criteria: RankIC-primary: per horizon IS+OOS Newey-"
        "West |t|>=2.0, retention>=0.5 same sign, |IS mean IC|>=0.03 "
        "and |OOS mean IC|>=0.03; panel |Spearman|<=0.85; pooled "
        "dedup |Spearman|<=0.85. Predicted NEGATIVE RankIC at 15-60s "
        "under the opposite-sign convention; triple-product sparsity "
        "under the floor and dedup vs the ltshare parent and the "
        "spreadz sibling are the death channels. Warm-up null."
    ),
    info_set="wdi, large_trade_share_60s, large_trade_net_share_60s",
    inspiration=(
        "iter-003 R18D brief directions 9-10 (adapted): watchlist "
        "differentiation axes on wdi_zext_fade_dur_60s_w_ltshare_abs; "
        "the spreadz axis was taken by the concurrent R18B family, so "
        "the ltns lens supplies the signed-flow magnitude axis."
    ),
    compute=compute,
)
