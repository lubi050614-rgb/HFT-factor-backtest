"""Explore-lane prototype spec (iter-003 round 17, family R17C).

ofi_fbi_zvel_agree_spell_w_ltns_abs: TRADE-BEHAVIOR lens weight on the
weak-memory executed-flow spell carrier -- the live length of the CURRENT
unbroken ofi_15s-vs-full-book z-velocity agreement episode, signed by the ofi
velocity and weighted by |z_300(large_trade_net_share_60s)| (the R16 champion
trade-behavior lens applied to the most orthogonal spell lineage).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100            # 100 x 3s rows = 300s trailing z window
LAG = 5            # 5 x 3s rows = 15s velocity lookback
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
    """sign(ofi vel) x |ltns z| x current ofi/fbi agree spell (rows)."""
    zf = _z(pl.col("ofi_15s"), W)
    zb = _z(_fullbook_imb(), W)
    vf = zf - zf.shift(LAG)   # aggressor-flow z-velocity
    vb = zb - zb.shift(LAG)   # full-book z-velocity
    g = (vf.sign() == vb.sign()).fill_null(False)
    ts = pl.col("ts_ms").cast(pl.Float64)
    # off rows (incl. warm-up nulls) mark the sentinel; ts > 0 always
    last_off_ts = pl.when(g).then(0.0).otherwise(ts).cum_max()
    spell = pl.when(g).then((ts - last_off_ts) / MS_PER_ROW).otherwise(0.0)
    zl = _z(pl.col("large_trade_net_share_60s"), W)
    return part.select((spell * vf.sign() * zl.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="ofi_fbi_zvel_agree_spell_w_ltns_abs",
    mechanism=(
        "Trade-behavior lens weight on the weak-memory executed-flow "
        "spell: the number of consecutive 3s rows the aggressor-flow "
        "(ofi_15s) z-velocity and the full-book z-velocity have pointed "
        "the same way WITHOUT INTERRUPTION right now, signed by the "
        "flow velocity and weighted by "
        "|z_300(large_trade_net_share_60s)| instead of |z_300(ofi_15s)| "
        "or spread-z; zero outside an active agreement episode; warm-up "
        "null. The ofi_fbi spell lineage is the most ORTHOGONAL branch "
        "of the spell family (its meanrun parent posted panel rho "
        "0.073, and the spell replacement of that parent was the "
        "lowest-rho spell swap at 0.8501) because it couples the "
        "EXECUTED taker layer to the deep reserve. large_trade_net_share "
        "is the signed share of the largest ~10% of prints -- the R16 "
        "champion trade-behavior lens (t 34.55); its MAGNITUDE marks how "
        "strongly block-size flow is currently leaning either way. A "
        "taker/reserve coherence actively lengthening while block flow "
        "is stretched far out on its own tail is institutional-footprint "
        "conviction arriving WITH the coherence -- the spell's "
        "intermittent gate and the block-flow lens are near-independent, "
        "maximizing construction distance from the admitted w_ofi_abs / "
        "w_spreadz_abs siblings. Predicted POSITIVE RankIC at 15-300s; "
        "dedup rho against the two admitted ofi_fbi spell siblings is "
        "the primary death channel."
    ),
    info_set="ts_ms, ofi_15s, total_bid_vol, total_ask_vol, large_trade_net_share_60s",
    inspiration=(
        "iter-003 R17C brief directions 3/4: continuation of the ofi_fbi "
        "spell lineage with a new weight, and spell-age x trade-behavior "
        "lens weighting on a weak-memory base -- ltns is the R16 "
        "champion lens, not yet applied to this spell."
    ),
    compute=compute,
)
