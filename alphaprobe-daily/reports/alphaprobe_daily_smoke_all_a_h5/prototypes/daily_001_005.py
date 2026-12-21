"""Daily factor prototype. Requires alphaprobe_daily."""
import numpy as np
from alphaprobe_daily.ast_node import parse_expression
from alphaprobe_daily.panel import DailyPanel

PROTOTYPE = {'direction': -1.0, 'horizon_d': 5, 'name': 'daily_001_005', 'mechanism': 'price_trend + intraday_structure', 'inspiration': '', 'expression': 'cs_ind_neutral(ts_log_ret(adj_close, 120))', 'canonical_key': 'cs_ind_neutral(ts_log_ret(adj_close, 120))'}
_NODE = parse_expression(PROTOTYPE["expression"])


def compute(panel: DailyPanel) -> np.ndarray:
    return panel.evaluate(_NODE)
