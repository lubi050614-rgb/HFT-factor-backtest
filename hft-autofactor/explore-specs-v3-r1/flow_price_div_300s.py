"""v3-R1 Family C: Signed volume imbalance vs price move divergence (absorption)."""
import polars as pl
from hft_autofactor.explore import explore_prototype

W = 100

def _z(expr: pl.Expr, w: int) -> pl.Expr:
    m = expr.rolling_mean(window_size=w, min_samples=w)
    s = expr.rolling_std(window_size=w, min_samples=w)
    return pl.when(s.is_not_null() & (s > 0)).then((expr - m) / s).otherwise(pl.lit(None, dtype=pl.Float64))

def compute(part: pl.DataFrame) -> pl.Series:
    net_v = pl.col("buy_vol_60s") - pl.col("sell_vol_60s")
    ret60 = (pl.col("mid_px") / pl.col("mid_px").shift(20)).log()
    expr = _z(net_v, W) - _z(ret60, W)
    return part.select(expr.alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="flow_price_div_300s",
    mechanism="300s z-score of net signed trade volume minus 60s log-mid return; measures price impact inefficiency / hidden liquidity absorption.",
    info_set="buy_vol_60s, sell_vol_60s, mid_px",
    inspiration="v3-R1 Family C: order-flow vs price absorption",
    compute=compute,
)
