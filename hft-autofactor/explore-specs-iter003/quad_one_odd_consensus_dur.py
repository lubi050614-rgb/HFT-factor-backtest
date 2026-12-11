"""Explore-lane prototype spec (iter-003 R12, family R12A).

quad_one_odd_consensus_dur: four-layer sign configuration -- trailing share
of rows where EXACTLY ONE of {oir, ofi_15s, touchconc z-velocity,
iopv_velocity z} dissents from the other three, signed by the three-layer
CONSENSUS direction.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 100 x 3s rows = 300s trailing window for z AND one-odd share
LAG = 5   # 5 x 3s rows = 15s velocity lookback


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
    """sign(3-layer consensus) x share of exactly-one-dissent rows."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zp = _z(pl.col("iopv_velocity"), W)
    so, sf, st, sp = zo.sign(), zf.sign(), vc.sign(), zp.sign()
    # which single layer (if any) is the lone dissenter
    oir_odd = ((sf == st) & (sf == sp) & (so != sf))
    ofi_odd = ((so == st) & (so == sp) & (sf != so))
    tou_odd = ((so == sf) & (so == sp) & (st != so))
    iop_odd = ((so == sf) & (so == st) & (sp != so))
    one_odd = (oir_odd | ofi_odd | tou_odd | iop_odd).cast(pl.Float64)
    # consensus = the sign shared by the three agreeing layers
    consensus = (
        pl.when(oir_odd).then(sf)
        .when(ofi_odd).then(so)
        .when(tou_odd).then(so)
        .when(iop_odd).then(so)
        .otherwise(pl.lit(0.0))
    )
    share = one_odd.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * consensus).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="quad_one_odd_consensus_dur",
    mechanism=(
        "Four-layer single-dissent consensus: the trailing-300s share of "
        "rows where EXACTLY ONE of the four layer signs -- resting oir, "
        "live ofi_15s, executable touch-concentration z-velocity, and "
        "iopv_velocity z -- dissents from the other three, signed by the "
        "three-layer CONSENSUS direction. Unlike the per-odd-layer cells "
        "that ask which layer is odd, this aggregate asks how much of the "
        "window the market spent in a clean one-against-three state at all, "
        "and takes the side of the forming three-layer majority. A clean "
        "supermajority across resting, live, executable and arbitrage "
        "layers is the market's freshest committed view, and the lone "
        "dissenter is the queue that must eventually concede, so "
        "continuation in the consensus direction follows: predicted "
        "POSITIVE RankIC. Warm-up null, never zero-filled."
    ),
    info_set="oir, ofi_15s, iopv_velocity, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R12A direction 3: four-layer sign configuration -- "
        "count/share of exactly-one-dissent rows across oir, ofi_15s, "
        "touchconc zvel and iopv_velocity z, signed by the consensus."
    ),
    compute=compute,
)
