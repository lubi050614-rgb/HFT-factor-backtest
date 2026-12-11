"""Explore-lane prototype spec (iter-003 round 17, family R17C).

odd_wdi_quad_dur_x_volregime_abs: VOLATILITY-REGIME lens on the deep odd-man
duration carrier -- trailing-300s share of rows where wdi is the lone
dissenter against the agreeing visible trio, signed by the odd depth layer and
weighted by |z_300(rv_300s)|.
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
    """sign(odd wdi) x odd share x |rv z|."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sw = zo.sign(), zf.sign(), vc.sign(), zw.sign()
    odd = ((so == sf) & (so == st) & (sw != so)).cast(pl.Float64)
    share = odd.rolling_mean(window_size=W, min_samples=W)
    zv = _z(pl.col("rv_300s"), W)
    return part.select((share * sw * zv.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="odd_wdi_quad_dur_x_volregime_abs",
    mechanism=(
        "Volatility-regime lens on the deep odd-man carrier: the "
        "admitted odd_wdi_quad_dur (trailing-300s share of rows where "
        "resting oir, live ofi_15s and executable touch-conc z-velocity "
        "all AGREE while the 5-level depth-imbalance wdi ALONE points "
        "the other way, signed by the odd depth layer) weighted by "
        "|z_300(rv_300s)|. Realized variance is a pure magnitude / "
        "regime axis expected ORTHOGONAL to the book/flow construction "
        "of the odd-man share, so this lens maximizes construction "
        "distance from the agree_max and spread-z weights already live "
        "on this carrier. The odd-cell regularity is that committed "
        "lone dissent continues in ITS OWN direction; a lone depth "
        "dissent holding while volatility is stretched far from its "
        "norm is iceberg-scale absorption under turbulence (the "
        "costliest dissent to maintain), and one holding through "
        "compressed vol is quiet informed placement -- either "
        "non-routine vol state should concentrate the continuation, "
        "while vol-neutral windows carry near-zero weight. Predicted "
        "POSITIVE RankIC signed by the odd wdi at 15-900s; dedup rho "
        "against the agree_max / spread-z weighted siblings is the "
        "primary death channel. Warm-up null, exact zero outside odd "
        "rows."
    ),
    info_set="oir, ofi_15s, wdi, rv_300s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R17C brief direction 1: volregime lens transplant to "
        "other dur carriers -- the odd_wdi quad dissent duration gets "
        "the volatility-regime axis."
    ),
    compute=compute,
)
