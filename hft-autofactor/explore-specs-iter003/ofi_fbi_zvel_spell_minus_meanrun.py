"""Explore-lane prototype spec (iter-003 round 17, family R17B).

ofi_fbi_zvel_spell_minus_meanrun: episode-vitality difference on the
AGGRESSOR-FLOW x deep-reserve pair -- live agreement spell age MINUS
trailing mean episode length, signed by the flow velocity. The weakest-
memory base in the lineage (spell replaced meanrun at the LOWEST rho 0.8501
in R16), where duration-form divergence is largest by the memory law.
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
    """sign(ofi vel) x (current agree spell rows - trailing mean run rows)."""
    zf = _z(pl.col("ofi_15s"), W)
    zb = _z(_fullbook_imb(), W)
    vf = zf - zf.shift(LAG)   # aggressor-flow z-velocity
    vb = zb - zb.shift(LAG)   # full-book z-velocity
    g = (vf.sign() == vb.sign()).fill_null(False)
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
    return part.select(((spell - mean_run) * vf.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="ofi_fbi_zvel_spell_minus_meanrun",
    mechanism=(
        "Episode-vitality difference on the taker-vs-reserve pair: the "
        "LIVE length of the current unbroken ofi_15s-vs-full-book z-"
        "velocity agreement episode (spell age) MINUS the MEAN episode "
        "length inside the trailing 300s (meanrun), in rows, signed by "
        "the flow velocity. Second base of the R17B tail-vs-live "
        "opposing pair; chosen because the ofi_fbi base is the WEAKEST-"
        "memory carrier in the spell lineage -- its R16 spell true-"
        "replaced the meanrun parent at rho 0.8501, the LOWEST "
        "replacement rho of any spell, confirming the law that the "
        "weaker the base memory the larger the duration-form "
        "divergence. Taker/reserve agreement is bursty by construction "
        "(marketable flow arrives in bursts, the deep reserve re-posts "
        "slowly), so the live-vs-typical episode gap swings widest "
        "here: a live taker/reserve coherence outlasting the recent "
        "average episode marks an institutional programme still "
        "executing, while a dead-or-young live episode against a window "
        "of long episodes marks the programme finished. Predicted "
        "POSITIVE RankIC at 15-300s like the parents; the gate accepts "
        "either sign. Dedup walls: the admitted ofi_fbi spell and "
        "meanrun parents and the oir_fbi difference sibling. Gate: "
        "purged day-blocked walk-forward, 55d train / 10d OOS + 1d "
        "embargo; per horizon IS+OOS Newey-West |t| >= 2.0, retention "
        ">= 0.5 same sign, |IS mean IC| >= 0.03 and |OOS mean IC| >= "
        "0.03; panel |Spearman| <= 0.85; pooled dedup |Spearman| <= "
        "0.85. Warm-up null."
    ),
    info_set="ts_ms, ofi_15s, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R17B brief direction 4: meanrun (tail statistic) vs "
        "spell age (live duration) opposing pair, second base -- ofi x "
        "fbi, the weakest-memory carrier by the R16 replacement-rho law."
    ),
    compute=compute,
)
