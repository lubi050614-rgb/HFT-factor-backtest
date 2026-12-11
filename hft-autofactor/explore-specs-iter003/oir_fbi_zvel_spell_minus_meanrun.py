"""Explore-lane prototype spec (iter-003 round 17, family R17B).

oir_fbi_zvel_spell_minus_meanrun: NEW opposing-structure difference of two
live duration statistics on the touch/deep velocity-agreement gate -- the
LIVE length of the current unbroken agreement episode (spell age) MINUS the
MEAN episode length inside the trailing 300s (meanrun), signed by the touch
velocity. Tail statistic vs live-age, both R15/R16 live forms, differenced.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100              # 100 x 3s rows = 300s trailing z AND meanrun window
LAG = 5              # 5 x 3s rows = 15s velocity lookback
MS_PER_ROW = 3000.0  # snapshots are 3s apart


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
    """sign(touch vel) x (current agree spell rows - trailing mean run rows)."""
    zo = _z(pl.col("oir"), W)
    zb = _z(_fullbook_imb(), W)
    vo = zo - zo.shift(LAG)   # touch (oir) z-velocity
    vb = zb - zb.shift(LAG)   # full-book z-velocity
    g = (vo.sign() == vb.sign()).fill_null(False)
    gf = g.cast(pl.Float64)
    # trailing mean episode length (rows): agree rows / episode starts
    starts = ((gf == 1.0) & (gf.shift(1, fill_value=0.0) == 0.0)).cast(pl.Float64)
    num = gf.rolling_sum(window_size=W, min_samples=W)
    den = starts.rolling_sum(window_size=W, min_samples=W)
    mean_run = (
        pl.when(den > 0.0)
        .then(num / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )
    # live episode age (rows), cum_max sentinel recipe (DSL-safe, no .over)
    ts = pl.col("ts_ms").cast(pl.Float64)
    last_off_ts = pl.when(g).then(0.0).otherwise(ts).cum_max()
    spell = pl.when(g).then((ts - last_off_ts) / MS_PER_ROW).otherwise(0.0)
    return part.select(((spell - mean_run) * vo.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="oir_fbi_zvel_spell_minus_meanrun",
    mechanism=(
        "Episode-vitality difference of two proven duration substrates on "
        "the touch/deep velocity-agreement gate: the LIVE length of the "
        "current unbroken oir-vs-full-book z-velocity agreement episode "
        "(spell age, the R15 champion FORM) MINUS the MEAN episode length "
        "inside the trailing 300s (meanrun, the R13 champion FORM), both "
        "in rows, signed by the touch velocity. This is the brief's "
        "tail-statistic-vs-live-age opposing pair: spell age is the "
        "first-passage duration SINCE coherence began (right-now state), "
        "meanrun is the trailing AVERAGE episode quality (window memory). "
        "Their difference isolates whether the coherence alive RIGHT NOW "
        "is LONGER or SHORTER than what the last five minutes have made "
        "typical -- a positive balance means the live episode is "
        "outlasting its own recent peers, i.e. commitment is ACCELERATING "
        "rather than churning, so the coherent migration continues; a "
        "negative balance (live episode dead or young while the window "
        "remembers long episodes) marks a coherence break mid-regime. "
        "Neither parent alone carries the residual. Predicted POSITIVE "
        "RankIC at 15-900s; the gate accepts either sign. Dedup walls: "
        "the admitted oir_fbi spell and meanrun parents. Gate: purged "
        "day-blocked walk-forward, 55d train / 10d OOS + 1d embargo; per "
        "horizon IS+OOS Newey-West |t| >= 2.0, retention >= 0.5 same "
        "sign, |IS mean IC| >= 0.03 and |OOS mean IC| >= 0.03; panel "
        "|Spearman| <= 0.85; pooled dedup |Spearman| <= 0.85. Warm-up "
        "null."
    ),
    info_set="ts_ms, oir, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R17B brief direction 4: new opposing-structure pair -- "
        "meanrun (tail statistic) vs spell age (live duration) on the "
        "oir_fbi agreement gate, both R15/R16 live forms, differenced."
    ),
    compute=compute,
)
