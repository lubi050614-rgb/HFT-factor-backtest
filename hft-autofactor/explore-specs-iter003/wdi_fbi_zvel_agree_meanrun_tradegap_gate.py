"""Explore-lane prototype spec (iter-003 R17, family R17A).

wdi_fbi_zvel_agree_meanrun_tradegap_gate: the all-5-horizon wdi x fbi
meanrun carrier gated by the CURRENT trade-silence regime -- emitted only
while z_300(trade_gap_ms) >= 1.0 (prints drying up vs own norm).
Lens-as-gate, NEW carrier x NEW lens-form pair.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing window for z AND mean run
LAG = 5      # 5 x 3s rows = 15s velocity lookback
GGATE = 1.0  # one-sided z_300(trade_gap_ms) regime threshold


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
    """sign(wdi vel) x mean episode len x 1[trade-gap z >= 1.0 now]."""
    zw = _z(pl.col("wdi"), W)
    zb = _z(_fullbook_imb(), W)
    vw = zw - zw.shift(LAG)   # 5-level depth-weighted z-velocity
    vb = zb - zb.shift(LAG)   # full-book z-velocity
    g = (vw.sign() == vb.sign()).fill_null(False).cast(pl.Float64)
    starts = ((g == 1.0) & (g.shift(1, fill_value=0.0) == 0.0)).cast(pl.Float64)
    num = g.rolling_sum(window_size=W, min_samples=W)
    den = starts.rolling_sum(window_size=W, min_samples=W)
    mean_run = (
        pl.when(den > 0.0)
        .then(num / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )
    zg = _z(pl.col("trade_gap_ms"), W)
    silent_now = (zg >= GGATE).cast(pl.Float64)
    return part.select((mean_run * vw.sign() * silent_now).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="wdi_fbi_zvel_agree_meanrun_tradegap_gate",
    mechanism=(
        "Depth-vs-reserve coherence read through a silent tape: the "
        "admitted wdi_fbi_zvel_agree_meanrun carrier (mean length of "
        "trailing-300s episodes where the 5-level depth-weighted "
        "z-velocity and the full-book z-velocity point the same way, "
        "signed by the wdi velocity) emitted ONLY while z_300(trade_gap_"
        "ms) >= 1.0 right now -- the time since the last print stretched "
        "at least 1sigma beyond its own trailing-300s norm; rows outside "
        "the trade-silence regime are exactly zero. Lens-as-GATE on a "
        "never-gated carrier with the trade-timing VOID lens: R16B "
        "proved the silence gate alive on the xwin-persist carrier "
        "(tradegap gate admitted) and the tradegap fifth-vote alive on "
        "five_one_odd (+0.1607). The microstructure story is the "
        "complement of the ltns gate: long depth-vs-reserve coherence "
        "while the tape goes QUIET is conviction building in resting "
        "quotes not yet consumed by prints -- the unexecuted-interest "
        "state where both book halves keep their full information edge; "
        "under free-flowing prints the same coherence is being executed "
        "away in real time. Gate criteria: train 55d / OOS 10d + 1d "
        "embargo, purged day-blocked walk-forward; per horizon IS+OOS NW "
        "|t| >= 2.0, retention >= 0.5 same sign, |mean IC| >= 0.03 IS "
        "and OOS; panel |Spearman| <= 0.85; pooled dedup |Spearman| <= "
        "0.85. Predicted POSITIVE RankIC at 15-900s; gate sparsity under "
        "the floor and dedup vs the parents and the ltns-gate sibling "
        "are the death channels. Warm-up null, exact zero outside "
        "silence-regime rows."
    ),
    info_set="wdi, total_bid_vol, total_ask_vol, trade_gap_ms",
    inspiration=(
        "iter-003 R17A brief direction 6: lens-as-gate extension -- "
        "trade-silence (trade_gap_ms) gate on the wdi_fbi meanrun "
        "carrier, a NEW carrier x NEW lens-form pair."
    ),
    compute=compute,
)
