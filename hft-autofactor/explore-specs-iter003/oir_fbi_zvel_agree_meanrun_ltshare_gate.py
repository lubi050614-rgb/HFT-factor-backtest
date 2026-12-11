"""Explore-lane prototype spec (iter-003 R18, family R18C).

oir_fbi_zvel_agree_meanrun_ltshare_gate: the oir spell-lineage meanrun
carrier (mean length of touch/deep velocity-agreement episodes, signed by
the touch velocity) gated by the CURRENT large-trade participation regime --
emitted only while |z_300(large_trade_share_60s)| >= 1.0.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing window for z AND mean run
LAG = 5      # 5 x 3s rows = 15s velocity lookback
LGATE = 1.0  # two-sided |z_300(large_trade_share_60s)| regime threshold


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
    """sign(touch vel) x mean episode len x 1[|ltshare z| >= 1.0 now]."""
    zo = _z(pl.col("oir"), W)
    zb = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(LAG)   # touch (oir) z-velocity
    vb = zb - zb.shift(LAG)   # full-book z-velocity
    g = (vo.sign() == vb.sign()).fill_null(False).cast(pl.Float64)
    starts = ((g == 1.0) & (g.shift(1, fill_value=0.0) == 0.0)).cast(pl.Float64)
    num = g.rolling_sum(window_size=W, min_samples=W)
    den = starts.rolling_sum(window_size=W, min_samples=W)
    mean_run = (
        pl.when(den > 0.0)
        .then(num / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )
    zl = _z(pl.col("large_trade_share_60s"), W)
    bigpart_now = (zl.abs() >= LGATE).cast(pl.Float64)
    return part.select((mean_run * vo.sign() * bigpart_now).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_fbi_zvel_agree_meanrun_ltshare_gate",
    mechanism=(
        "Touch-vs-reserve coherence runs gated on institutional PRESENCE: "
        "the admitted oir_fbi_zvel_agree_meanrun lineage carrier (mean "
        "length of trailing-300s episodes where the resting-touch oir "
        "z-velocity and the full-book z-velocity point the same way, "
        "signed by the touch velocity) emitted ONLY while |z_300("
        "large_trade_share_60s)| >= 1.0 right now -- the fraction of "
        "volume consumed by large prints stretched OR compressed at "
        "least 1sigma vs its own trailing norm; rows outside the "
        "participation regime are exactly zero. Lens-as-GATE extending "
        "the port across the three book-pair bases: R17 gated the wdi_fbi "
        "meanrun with ltns (t 25.89) and tradegap; the oir base couples "
        "the RESTING top-of-book layer to the deep reserve, and the "
        "unsigned participation lens is new to the whole meanrun family "
        "(R16's law: ltns and ltshare carry distinct information). Long "
        "coherence runs while large-print participation departs from "
        "routine are the two book halves moving together inside the "
        "big-order arena -- coherence with skin in the game; the same "
        "runs on routine participation are structure no large flow has "
        "tested. The two-sided magnitude keeps the gate direction-free "
        "(direction belongs to the carrier sign). Gate: train 55d / OOS "
        "10d + 1d embargo, purged day-blocked walk-forward. "
        "RankIC-primary: per horizon IS+OOS Newey-West |t|>=2.0, "
        "retention>=0.5 same sign, |IS mean IC|>=0.03 and |OOS mean "
        "IC|>=0.03; panel |Spearman|<=0.85; pooled dedup |Spearman|<=0.85. "
        "Predicted POSITIVE RankIC at 15-900s; gate sparsity under "
        "the floor and dedup vs the w_oir_abs/w_spreadz_abs weighted "
        "siblings are the death channels. Warm-up null, exact zero "
        "outside participation-regime rows."
    ),
    info_set="oir, total_bid_vol, total_ask_vol, large_trade_share_60s",
    inspiration=(
        "iter-003 R18C brief direction 10-11: lens-gate form expansion -- "
        "ltshare regime gate on the oir_fbi meanrun carrier, extending "
        "the R17 wdi_fbi gate port across the book-pair bases."
    ),
    compute=compute,
)
