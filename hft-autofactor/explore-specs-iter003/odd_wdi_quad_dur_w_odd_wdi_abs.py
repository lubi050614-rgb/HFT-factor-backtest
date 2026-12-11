"""Explore-lane prototype spec (iter-003 R14, family R14C).

odd_wdi_quad_dur_w_odd_wdi_abs: the admitted deep odd-man dissent duration
weighted by |z_300(wdi)| -- the conviction magnitude of the lone deep
dissenter, signed by the odd depth layer.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 100 x 3s rows = 300s trailing window for z AND odd-man share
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
    """sign(odd wdi) x |z_300(wdi)| x trailing odd-wdi share."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sw = zo.sign(), zf.sign(), vc.sign(), zw.sign()
    odd = ((so == sf) & (so == st) & (sw != so)).cast(pl.Float64)
    share = odd.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * sw * zw.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="odd_wdi_quad_dur_w_odd_wdi_abs",
    mechanism=(
        "Minority conviction on the deep odd-man base: the admitted "
        "odd_wdi_quad_dur (resting oir, live ofi_15s and executable "
        "touch-conc z-velocity all agree while the deep 5-level wdi z "
        "ALONE dissents, signed by the odd depth layer) weighted by "
        "|z_300(wdi)| -- the extremity of the dissenting deep imbalance "
        "itself. The revealed odd-cell regularity across rounds 11-13 is "
        "that COMMITTED lone dissent continues in its OWN direction; on "
        "this odd-signed base commitment is measured by how far out on "
        "its tail the deep queue sits against the entire visible "
        "consensus -- an extreme deep imbalance facing down three "
        "agreeing surface views is iceberg-scale informed placement, while "
        "a near-neutral odd wdi is indecision. Predicted POSITIVE RankIC "
        "signed by the odd wdi at 15-900s; warm-up null, exact zero "
        "outside odd rows."
    ),
    info_set="oir, ofi_15s, wdi, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R14C brief direction (d): wdi consensus weighting -- "
        "the odd_wdi base weighted by the dissenter's own magnitude "
        "(minority conviction dimension)."
    ),
    compute=compute,
)
