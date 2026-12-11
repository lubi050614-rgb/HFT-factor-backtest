"""Explore-lane prototype spec (iter-003 round 16, family R16A).

ofi_fbi_zvel_agree_spell_w_ofi_abs: SPELL AGE form port -- the live length
of the CURRENT unbroken ofi_15s-vs-full-book z-velocity agreement episode
(aggressor flow x deep reserve), signed by the ofi velocity and weighted
by |z_300(ofi_15s)|; zero outside an active episode.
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
    """sign(ofi vel) x |z_300(ofi_15s)| x current ofi/fbi agree spell."""
    zf = _z(pl.col("ofi_15s"), W)
    zb = _z(_fullbook_imb(), W)
    vf = zf - zf.shift(LAG)   # aggressor-flow z-velocity
    vb = zb - zb.shift(LAG)   # full-book z-velocity
    g = (vf.sign() == vb.sign()).fill_null(False)
    ts = pl.col("ts_ms").cast(pl.Float64)
    # off rows (incl. warm-up nulls) mark the sentinel; ts > 0 always
    last_off_ts = pl.when(g).then(0.0).otherwise(ts).cum_max()
    spell = pl.when(g).then((ts - last_off_ts) / MS_PER_ROW).otherwise(0.0)
    return part.select((spell * vf.sign() * zf.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="ofi_fbi_zvel_agree_spell_w_ofi_abs",
    mechanism=(
        "Spell-age form port to the executed-flow pair: the number of "
        "consecutive 3s rows the aggressor-flow (ofi_15s) z-velocity "
        "and the full-book z-velocity have pointed the same way WITHOUT "
        "INTERRUPTION right now, signed by the flow velocity and "
        "weighted by |z_300(ofi_15s)|; zero outside an active agreement "
        "episode; warm-up null. The admitted meanrun parent on this "
        "base is the most ORTHOGONAL member of the lineage (panel rho "
        "0.073) because it couples the EXECUTED taker layer to the deep "
        "reserve rather than two resting-book layers; the live spell "
        "age is the first-passage duration SINCE taking and posting "
        "last moved jointly one way. Spell-vs-trailing increments are "
        "largest on intermittent-gate bases, and taker/reserve "
        "agreement is bursty by construction. Predicted POSITIVE "
        "RankIC at 15-300s like the parent (best at 30s); rho against "
        "the meanrun parent is the primary death channel."
    ),
    info_set="ts_ms, ofi_15s, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R16A brief: spell-age form port of the champion "
        "recipe -- ofi x fbi zvel agreement carrier (admitted R15 at t "
        "8.80, panel rho 0.073), with the lineage's ofi-abs belief "
        "weight."
    ),
    compute=compute,
)
