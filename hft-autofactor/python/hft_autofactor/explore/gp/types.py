"""Economic types of GP terminals on the 3-second snapshot grid."""
from enum import Enum

from ..complexity import NON_DIRECTIONAL_COLUMNS


class ColType(Enum):
    DIR = "directional"
    MAG = "magnitude"
    PX = "price"
    WIN = "window"


ALLOWED_WINDOWS: tuple[int, ...] = (5, 10, 20, 40, 100, 200, 400)

COLUMN_TYPES = {
    **dict.fromkeys("""ofi_15s ofi_30s ofi_60s trade_imbalance_15s trade_imbalance_30s
        trade_imbalance_60s order_arrival_60s signed_cancel_imb_60s signed_sweep_imb_60s
        large_trade_net_share_60s wdi oir microprice_dev book_slope iopv_premium
        iopv_velocity mkt_ret_60s mkt_ret_300s rel_ret_60s rel_ret_300s mkt_ofi_60s
        basket_ret_60s basket_ret_300s iopv_lead_60s iopv_lead_300s book_avg_px_imb
        vwap_dev_60s order_vol_imbalance_60s large_order_net_share_60s""".split(), ColType.DIR),
    **dict.fromkeys(NON_DIRECTIONAL_COLUMNS, ColType.MAG),
    **dict.fromkeys("""cancel_ratio_60s sweep_vol_ratio_60s avg_trade_size_60s cum_trade_vol
        buy_vol_60s sell_vol_60s bid1_qty ask1_qty depth_bid5 depth_ask5 total_bid_vol
        total_ask_vol bid_orders5 ask_orders5 session_progress""".split(), ColType.MAG),
    **dict.fromkeys("""mid_px last_px bid1_px ask1_px open_px high_px low_px pre_close_px
        syn_iopv_px""".split(), ColType.PX),
}
