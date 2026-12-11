"""Explore-lane prototype spec (iter-003 round 18, family R18A).

oir_fbi_zvel_agree_meanrun_x_volregime_abs: FIRST volregime lens on the
oir_fbi meanrun port -- mean length of trailing-300s touch-vs-full-book
z-velocity agreement episodes, signed by the touch (oir) velocity and
weighted by |z_300(rv_300s)|, the king axis the wdi twin already carries.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND mean run
LAG = 5  # 5 x 3s rows = 15s velocity lookback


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
    """sign(touch vel) x |rv z| x mean oir/fbi agreement episode length."""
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
    zv = _z(pl.col("rv_300s"), W)
    return part.select((mean_run * vo.sign() * zv.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_fbi_zvel_agree_meanrun_x_volregime_abs",
    mechanism=(
        "First volregime lens on the oir_fbi meanrun port: the "
        "admitted oir_fbi_zvel_agree_meanrun carrier (mean length of "
        "trailing-300s episodes where the touch-of-book z-velocity "
        "and the full-book z-velocity point the same way, signed by "
        "the touch velocity; its weighted family so far is book-"
        "internal w_oir/w_fbi and spread-z) weighted by "
        "|z_300(rv_300s)|. The wdi twin of this carrier already "
        "carries the volregime cross (single condition 4 horizons, "
        "+0.1344), but the oir port is a distinct touch-layer "
        "realization -- top-of-book pressure coherence rather than "
        "5-level depth-weighted pressure -- and the R17 carrier-"
        "selectivity law says the pure-magnitude volregime axis "
        "increments exactly on coherence carriers like this one. A "
        "touch-vs-reserve coherence run holding through stretched "
        "volatility is a quoting regime surviving turbulence "
        "(costliest to maintain), and one holding through compressed "
        "vol is quiet accumulation; either non-routine vol state "
        "should concentrate the continuation, while vol-neutral "
        "windows carry near-zero weight. Gate (runner-baked): split = "
        "\"train 55d / OOS 10d + 1d embargo, purged day-blocked walk-"
        "forward\"; criteria = \"RankIC-primary: per horizon IS+OOS "
        "Newey-West |t|>=2.0, retention>=0.5 same sign, |IS mean "
        "IC|>=0.03 and |OOS mean IC|>=0.03; panel |Spearman|<=0.85; "
        "pooled dedup |Spearman|<=0.85.\" Predicted POSITIVE RankIC "
        "at 15-900s; dedup rho against the wdi-twin volregime member "
        "and the oir-internal/spread-z weighted siblings is the "
        "primary death channel. Warm-up null, never zero-filled."
    ),
    info_set="oir, total_bid_vol, total_ask_vol, rv_300s",
    inspiration=(
        "iter-003 R18A brief direction 9: first-ever volregime on the "
        "oir_fbi meanrun port -- the king axis transplanted to the "
        "touch-layer twin of the wdi_fbi carrier."
    ),
    compute=compute,
)
