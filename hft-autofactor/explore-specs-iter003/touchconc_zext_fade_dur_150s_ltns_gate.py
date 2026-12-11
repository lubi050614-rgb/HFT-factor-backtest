"""Explore-lane prototype spec (iter-003 R18, family R18C).

touchconc_zext_fade_dur_150s_ltns_gate: the negative-sign fade-window
carrier gated by the CURRENT block-flow footprint intensity -- emitted only
while |z_300(large_trade_net_share_60s)| >= 1.0. Fade unwinding gated on
block activity, the costliest fade regime per R17D.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
W2 = 50      # 50 x 3s rows = 150s trailing peak AND share window
GATE = 1.5   # |z_300| extremity the recent peak must have reached
DROP = 1.0   # |z_300| decay below that peak marking the fade state
LGATE = 1.0  # two-sided |z_300(large_trade_net_share_60s)| regime threshold


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _touch_conc_asym() -> pl.Expr:
    """bid1/depth5_bid - ask1/depth5_ask; null when a top-5 side is empty."""
    bq = pl.col("bid1_qty").cast(pl.Float64)
    aq = pl.col("ask1_qty").cast(pl.Float64)
    db = pl.col("depth_bid5").cast(pl.Float64)
    da = pl.col("depth_ask5").cast(pl.Float64)
    tb_share = pl.when(db > 0.0).then(bq / db).otherwise(pl.lit(None, dtype=pl.Float64))
    ta_share = pl.when(da > 0.0).then(aq / da).otherwise(pl.lit(None, dtype=pl.Float64))
    return tb_share - ta_share


def compute(part: pl.DataFrame) -> pl.Series:
    """(-sign(z)) x 150s fade share x 1[|ltns z| >= 1.0 right now]."""
    zc = _z(_touch_conc_asym(), W)
    mag = zc.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    zl = _z(pl.col("large_trade_net_share_60s"), W)
    blocks_now = (zl.abs() >= LGATE).cast(pl.Float64)
    return part.select((share * (-zc.sign()) * blocks_now).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_fade_dur_150s_ltns_gate",
    mechanism=(
        "Fade unwinding gated on the block-flow arena: the admitted "
        "touchconc_zext_fade_dur_150s (R15 -- trailing-150s share of rows "
        "in the fade state, a >=1.5sigma peak of |z_300(touch-"
        "concentration asymmetry)| decayed by >=1.0sigma, signed OPPOSITE "
        "the current z-direction) emitted ONLY while |z_300("
        "large_trade_net_share_60s)| >= 1.0 right now; rows outside the "
        "stretched-block-flow regime are exactly zero. Lens-as-GATE on "
        "the fade-window carrier, never gated (R17C only weighted it by "
        "volregime magnitude). R17D's mechanism text names stretched "
        "block activity as the COSTLIEST fade regime: a stretched "
        "executable wall being retired while big directional prints are "
        "active is unwinding that real flow is paying for -- the "
        "withdrawal is consumed, not cosmetic, so the contrarian "
        "reversion embedded in the fade state should concentrate there; "
        "fade time accumulated on a block-quiet tape may re-extend "
        "without anyone having tested it. The two-sided magnitude keeps "
        "the gate direction-free (direction belongs to the carrier's "
        "opposite-sign convention). Gate: train 55d / OOS 10d + 1d "
        "embargo, purged day-blocked walk-forward. RankIC-primary: per "
        "horizon IS+OOS Newey-West |t|>=2.0, retention>=0.5 same sign, "
        "|IS mean IC|>=0.03 and |OOS mean IC|>=0.03; panel |Spearman|<=0.85; "
        "pooled dedup |Spearman|<=0.85. Predicted NEGATIVE RankIC "
        "at 15-300s under the opposite-sign convention; gate sparsity "
        "under the floor and dedup vs the ungated parent and the "
        "fade-minus-persist ntrades-gate cousin are the death channels. "
        "Warm-up null, exact zero outside block-regime rows."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, large_trade_net_share_60s",
    inspiration=(
        "iter-003 R18C brief direction 8-9: lens-gate form expansion -- "
        "ltns regime gate on the touchconc fade-window carrier, the "
        "costliest fade regime per R17D."
    ),
    compute=compute,
)
