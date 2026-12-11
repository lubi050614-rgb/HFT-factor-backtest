"""Explore-lane prototype spec (iter-003 round 17, family R17C).

ofi_fbi_zvel_ts_agree_spell_w_ofi_abs: TIMESCALE-CONFIRMATION gate on the
weak-memory executed-flow spell carrier -- the live length of the CURRENT
unbroken ofi-vs-full-book z-velocity agreement episode that holds at BOTH the
15s and 60s velocity scales, signed by the 15s ofi velocity and weighted by
|z_300(ofi_15s)|; zero outside an active multi-scale agreement episode.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100            # 100 x 3s rows = 300s trailing z window
LAG15 = 5          # 5 x 3s rows = 15s velocity lookback
LAG60 = 20         # 20 x 3s rows = 60s velocity lookback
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
    """sign(v15 ofi) x |z_300(ofi)| x current 15s&60s agree spell (rows)."""
    zf = _z(pl.col("ofi_15s"), W)
    zb = _z(_fullbook_imb(), W)
    vf15 = zf - zf.shift(LAG15)   # aggressor-flow z-velocity, 15s scale
    vb15 = zb - zb.shift(LAG15)   # full-book z-velocity, 15s scale
    vf60 = zf - zf.shift(LAG60)   # aggressor-flow z-velocity, 60s scale
    vb60 = zb - zb.shift(LAG60)   # full-book z-velocity, 60s scale
    g15 = vf15.sign() == vb15.sign()
    g60 = vf60.sign() == vb60.sign()
    g = (g15 & g60).fill_null(False)
    ts = pl.col("ts_ms").cast(pl.Float64)
    # off rows (incl. warm-up nulls) mark the sentinel; ts > 0 always
    last_off_ts = pl.when(g).then(0.0).otherwise(ts).cum_max()
    spell = pl.when(g).then((ts - last_off_ts) / MS_PER_ROW).otherwise(0.0)
    return part.select((spell * vf15.sign() * zf.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="ofi_fbi_zvel_ts_agree_spell_w_ofi_abs",
    mechanism=(
        "Timescale-confirmation gate on the weak-memory executed-flow "
        "spell: the number of consecutive 3s rows the aggressor-flow "
        "(ofi_15s) and full-book z-velocities point the same way at "
        "BOTH the 15s and the 60s velocity scales WITHOUT INTERRUPTION "
        "right now, signed by the 15s ofi velocity and weighted by "
        "|z_300(ofi_15s)|; zero outside an active multi-scale agreement "
        "episode; warm-up null. The admitted ofi_fbi spell siblings use "
        "the single-scale (15s) agreement gate with different belief "
        "weights; this is a GATE modification, not a re-weighting, so "
        "it is structurally distinct from w_ofi_abs / w_spreadz_abs. "
        "The ts_agree consensus law (rounds 6/7/12) is that a direction "
        "invariant across two time scales is durable commitment while a "
        "single-scale agreement is churn: an ofi/fbi coherence that "
        "holds at both the 15s and 60s velocity scales means BOTH "
        "scalper-flow and slower allocation-flow are moving with the "
        "deep reserve, so the live multi-scale spell age is the first-"
        "passage duration of cross-scale taker/reserve commitment. "
        "Predicted POSITIVE RankIC at 15-300s; dedup rho against the "
        "two admitted single-scale ofi_fbi spell siblings is the "
        "primary death channel."
    ),
    info_set="ts_ms, ofi_15s, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R17C brief direction 3b: continuation of the ofi_fbi "
        "spell lineage -- a third condition (the round-6/7 ts_agree "
        "timescale-confirmation gate) rather than another belief weight."
    ),
    compute=compute,
)
