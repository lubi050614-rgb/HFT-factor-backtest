"""Explore-lane prototype spec (iter-003 R12, family R12A).

odd_layer_migration_dur: trailing share of rows where an odd layer exists
now AND one existed at the previous snapshot but with a DIFFERENT identity
(resting->flow->touch handoffs), signed by the current odd layer direction.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 100 x 3s rows = 300s trailing window for z AND migration share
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
    """signed share of odd-identity handoff rows; warm-up null."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    so, sf, st = zo.sign(), zf.sign(), vc.sign()
    c_oir = ((sf == st) & (so != sf)).cast(pl.Float64)
    c_ofi = ((so == st) & (sf != so)).cast(pl.Float64)
    c_tou = ((so == sf) & (st != so)).cast(pl.Float64)
    any_odd = c_oir + c_ofi + c_tou            # 0/1: the cells are disjoint
    same_id = (
        c_oir * c_oir.shift(1)
        + c_ofi * c_ofi.shift(1)
        + c_tou * c_tou.shift(1)
    )
    changed = any_odd * any_odd.shift(1) * (1.0 - same_id)
    odd_dir = c_oir * so + c_ofi * sf + c_tou * st
    row = changed * odd_dir
    share = row.rolling_mean(window_size=W, min_samples=W)
    return part.select(share.alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="odd_layer_migration_dur",
    mechanism=(
        "Dissent migration: the trailing-300s share of rows where a single "
        "odd layer exists now AND one existed at the previous snapshot but "
        "its IDENTITY changed -- a resting->flow or flow->touch handoff -- "
        "with each handoff row signed by the direction of the NEW odd "
        "layer. The round-11 cells measure how long one layer stands alone; "
        "this measures how often the role of lone dissenter is passed "
        "between layers. Identity churn means the market keeps reassigning "
        "who disagrees without settling on a committed leader: each fresh "
        "odd posture is transient and gets abandoned in turn, so the layer "
        "currently holding the odd role is the next to dissolve. Price "
        "should therefore run AGAINST the current odd direction: predicted "
        "NEGATIVE RankIC. Warm-up null, never zero-filled."
    ),
    info_set="oir, ofi_15s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R12A direction 4: odd-of-odd sequences -- dissent "
        "migration between consecutive snapshots as a regime feature, "
        "extending the round-11 per-layer odd-man decomposition."
    ),
    compute=compute,
)
