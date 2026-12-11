"""Explore-lane prototype spec (iter-003 R15, family R15B).

five_one_odd_consensus_dur_x_zext_dur: two admitted live duration substrates
interacted -- five-layer consensus duration times touch-conc z-extremity
persistence duration, signed by the consensus.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing window for z, shares
LAG = 5    # 5 x 3s rows = 15s velocity lookback
GATE = 1.5  # |z_300(touch-conc asymmetry)| extremity threshold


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
    """consensus x five-one share x touch-extremity persistence share."""
    ta = _touch_conc_asym()
    zc = _z(ta, W)
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    vc = zc - zc.shift(LAG)
    zp = _z(pl.col("iopv_velocity"), W)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sp, sw = zo.sign(), zf.sign(), vc.sign(), zp.sign(), zw.sign()
    oir_odd = ((sf == st) & (sf == sp) & (sf == sw) & (so != sf))
    ofi_odd = ((so == st) & (so == sp) & (so == sw) & (sf != so))
    tou_odd = ((so == sf) & (so == sp) & (so == sw) & (st != so))
    iop_odd = ((so == sf) & (so == st) & (so == sw) & (sp != so))
    wdi_odd = ((so == sf) & (so == st) & (so == sp) & (sw != so))
    one_odd = (oir_odd | ofi_odd | tou_odd | iop_odd | wdi_odd).cast(pl.Float64)
    consensus = (
        pl.when(oir_odd).then(sf)
        .when(ofi_odd).then(so)
        .when(tou_odd).then(so)
        .when(iop_odd).then(so)
        .when(wdi_odd).then(so)
        .otherwise(pl.lit(0.0))
    )
    share5 = one_odd.rolling_mean(window_size=W, min_samples=W)
    ext = (zc.abs() >= GATE).cast(pl.Float64)
    share_ext = ext.rolling_mean(window_size=W, min_samples=W)
    return part.select((share5 * share_ext * consensus).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="five_one_odd_consensus_dur_x_zext_dur",
    mechanism=(
        "Two admitted live substrates interacted: the five-layer "
        "supermajority consensus duration (trailing-300s share of exact "
        "one-of-five dissent rows, signed by the four-layer consensus) "
        "MULTIPLIED by the touch-conc z-extremity persistence duration "
        "(trailing-300s share of rows with |z_300(touch-conc "
        "asymmetry)| >= 1.5). Both carriers are admitted and "
        "floor-immune; their product marks the JOINT regime -- a "
        "committed 4-vs-1 five-view consensus coexisting with a touch "
        "queue that has stayed stretched beyond 1.5sigma for a large "
        "share of the last five minutes. Sustained executable-price "
        "one-sidedness is the physical footprint of the same committed "
        "interest the consensus votes describe, so the joint state is "
        "supermajority WITH skin in the game: continuation follows the "
        "consensus sign. Predicted POSITIVE RankIC at 15-900s; "
        "double-share sparsity and dedup vs both parents are the "
        "primary death channels. Warm-up null, exact zero outside "
        "one-odd rows."
    ),
    info_set="oir, ofi_15s, iopv_velocity, wdi, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R15B brief direction (e): FIVE_ONE x zext regime "
        "interaction -- five_one consensus dur composed with touchconc "
        "z-extreme persistence (two admitted live substrates "
        "interacted), signed by the consensus."
    ),
    compute=compute,
)
