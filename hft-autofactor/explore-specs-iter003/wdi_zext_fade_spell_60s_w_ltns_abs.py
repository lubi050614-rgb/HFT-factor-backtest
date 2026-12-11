"""Explore-lane prototype spec (iter-003 round 17, family R17C).

wdi_zext_fade_spell_60s_w_ltns_abs: TRADE-BEHAVIOR lens weight on the
depth-weighted fade spell -- the live length of the current unbroken wdi fade
episode (60s sweet window), signed opposite the z-direction and weighted by
|z_300(large_trade_net_share_60s)|.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100            # 100 x 3s rows = 300s trailing z window
W2 = 20            # 20 x 3s rows = 60s trailing peak window (wdi sweet spot)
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
    """(-sign(z)) x |ltns z| x current wdi fade spell length (rows)."""
    zw = _z(pl.col("wdi"), W)
    mag = zw.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    g = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    ts = pl.col("ts_ms").cast(pl.Float64)
    # off rows (incl. warm-up nulls) mark the sentinel; ts > 0 always
    last_off_ts = pl.when(g).then(0.0).otherwise(ts).cum_max()
    spell = pl.when(g).then((ts - last_off_ts) / MS_PER_ROW).otherwise(0.0)
    zl = _z(pl.col("large_trade_net_share_60s"), W)
    return part.select((spell * (-zw.sign()) * zl.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="wdi_zext_fade_spell_60s_w_ltns_abs",
    mechanism=(
        "Trade-behavior lens weight on the depth-weighted fade spell: "
        "the number of consecutive 3s rows the wdi fade state (trailing-"
        "60s peak of |z_300(wdi)| >= 1.5sigma now decayed by >= 1.0sigma) "
        "has held WITHOUT INTERRUPTION right now, signed OPPOSITE the "
        "current z-direction and weighted by "
        "|z_300(large_trade_net_share_60s)|; zero outside an active "
        "fade spell; warm-up null. This is the spell-age x trade-"
        "behavior lens composition on a weak-memory base: large_trade_"
        "net_share is the R16 champion lens (the signed share of the "
        "largest ~10% of prints, t 34.55), and its MAGNITUDE marks how "
        "strongly block-size flow is currently leaning either way. A "
        "lengthening depth-reserve withdrawal while block flow is "
        "stretched far out on its own tail is big players actively "
        "re-positioning AGAINST the retiring reserve -- the fade "
        "(reversal) is most likely to resolve when institutional "
        "footprint intensity is high; a fade under block-flow-neutral "
        "conditions carries near-zero weight. The spell's intermittent "
        "gate and the block-flow lens are near-independent, maximizing "
        "construction distance from the unweighted wdi fade spell and "
        "the dur/magnitude parents. Predicted NEGATIVE RankIC at 15-60s "
        "under the opposite-sign convention; dedup rho against the wdi "
        "fade spell / dur / magnitude chain is the primary death "
        "channel."
    ),
    info_set="ts_ms, wdi, large_trade_net_share_60s",
    inspiration=(
        "iter-003 R17C brief direction 4: spell age x ltns/tradeimb "
        "lens weighting on a weak-memory base -- the wdi fade spell "
        "gets the R16 champion trade-behavior lens."
    ),
    compute=compute,
)
