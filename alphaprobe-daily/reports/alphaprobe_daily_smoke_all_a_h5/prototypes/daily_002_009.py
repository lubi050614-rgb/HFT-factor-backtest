"""Daily factor prototype. Requires alphaprobe_daily."""
import numpy as np
from alphaprobe_daily.ast_node import parse_expression
from alphaprobe_daily.panel import DailyPanel

PROTOTYPE = {'direction': -1.0, 'horizon_d': 5, 'name': 'daily_002_009', 'mechanism': 'volume_liquidity + volatility_range', 'inspiration': 'F00004 cs_demean(overnight_ret) (train=0.2499)\nF00002 ret_20d (train=0.2766)', 'expression': 'cs_ind_neutral(ts_std(gate_low(intraday_ret, amihud_1d, 5), 40))', 'canonical_key': 'cs_ind_neutral(ts_std(gate_low(intraday_ret, amihud_1d, 5), 40))'}
_NODE = parse_expression(PROTOTYPE["expression"])


def compute(panel: DailyPanel) -> np.ndarray:
    return panel.evaluate(_NODE)
