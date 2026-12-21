from enum import Enum


class ColType(Enum):
    DIR = "directional"
    MAG = "magnitude"
    PX = "price"
    WIN = "window"


ALLOWED_WINDOWS: tuple[int, ...] = (1, 3, 5, 10, 20, 40, 60, 120)
MIN_STAT_WINDOW = 3
MIN_CORR_WINDOW = 5
BARRA_COLUMNS = (
    "barra_size", "barra_non_linear_size", "barra_momentum", "barra_liquidity",
    "barra_book_to_price", "barra_leverage", "barra_growth", "barra_earnings_yield",
    "barra_beta", "barra_residual_volatility",
)
DAILY_COLUMN_TYPES: dict[str, ColType] = {
    **dict.fromkeys("adj_open adj_high adj_low adj_close adj_vwap".split(), ColType.PX),
    **dict.fromkeys(("ret_1d overnight_ret intraday_ret close_pos vwap_dev shadow_imb "
                     "ret_5d ret_20d ep_ratio_ttm book_to_market_ratio_lf sp_ratio_ttm "
                     "cfp_ratio_ttm").split(), ColType.DIR),
    **dict.fromkeys(("adj_volume total_turnover num_trades log_turnover hl_range "
                     "abs_ret_1d amihud_1d avg_trade_amt turnover_20d_mean dividend_yield_ttm "
                     "log_circ_mkt_cap turnover_rate").split(), ColType.MAG),
}
DAILY_DOMAINS: tuple[str, ...] = ("price_trend", "intraday_structure", "volume_liquidity",
                                  "volatility_range", "micro_activity", "valuation_fundamental")
_DOMAINS = {
    col: domain
    for domain, cols in zip(DAILY_DOMAINS, (
        "adj_open adj_close ret_1d ret_5d ret_20d",
        "adj_vwap overnight_ret intraday_ret close_pos vwap_dev shadow_imb",
        "adj_volume total_turnover log_turnover amihud_1d turnover_20d_mean log_circ_mkt_cap turnover_rate",
        "adj_high adj_low hl_range abs_ret_1d",
        "num_trades avg_trade_amt",
        "ep_ratio_ttm book_to_market_ratio_lf sp_ratio_ttm cfp_ratio_ttm dividend_yield_ttm",
    ), strict=True)
    for col in cols.split()
}


def classify_daily_domain(col: str) -> str:
    return _DOMAINS[col]
