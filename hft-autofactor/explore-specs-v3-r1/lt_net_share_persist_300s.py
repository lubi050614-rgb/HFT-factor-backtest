"""v3-R1 Family C: 300s persistent institutional block net share."""
import polars as pl
from hft_autofactor.explore import explore_prototype

def compute(part: pl.DataFrame) -> pl.Series:
    expr = pl.col("large_trade_net_share_60s").rolling_mean(window_size=100, min_samples=100)
    return part.select(expr.alias("v"))["v"]

PROTOTYPE = explore_prototype(
    name="lt_net_share_persist_300s",
    mechanism="5-minute persistent signed net share of top-decile block trades; tracks sustained institutional execution programs orthogonal to top-of-book imbalance.",
    info_set="large_trade_net_share_60s",
    inspiration="v3-R1 Family C: sustained institutional block flow",
    compute=compute,
)
