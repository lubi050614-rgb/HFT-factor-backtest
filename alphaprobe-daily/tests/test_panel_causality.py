import numpy as np
import pytest

from alphaprobe_daily.ast_node import parse_expression
from alphaprobe_daily.operators import OPERATORS
from alphaprobe_daily.panel import DailyPanel
from alphaprobe_daily.types import DAILY_COLUMN_TYPES, ColType


def make_panel():
    rng = np.random.default_rng(91)
    shape = 28, 12
    mask = rng.random(shape) > .15
    data = {}
    for col, kind in DAILY_COLUMN_TYPES.items():
        x = rng.normal(size=shape)
        if kind != ColType.DIR:
            x = np.abs(x) + 2
        x[6, 2] = np.nan
        data[col] = x
    return DailyPanel(tuple(f"2023-01-{d:02d}" for d in range(1,29)), tuple("ABCDEFGHIJKL"),
                      np.arange(12, dtype=np.int32) % 4, data, mask, np.zeros(shape, bool),
                      np.ones(28, bool), memo_budget_mb=.003,
                      barra_exposures=rng.normal(size=(*shape, 2)).astype(np.float32),
                      barra_names=("barra_size", "barra_liquidity"))


def expression(op):
    args = {"ts_log_ret": "adj_close, 5", "ts_range_pos": "adj_close, 5",
            "ts_corr": "ret_1d, ret_5d, 5", "ts_ema_diff": "ret_1d, 3, 10",
            "log_ratio": "adj_volume, num_trades", "px_log_ratio": "adj_close, adj_open"}
    if op in args:
        arg = args[op]
    elif op.startswith("ts_"):
        arg = "ret_1d, 5"
    elif op.startswith("gate_"):
        arg = "ret_1d, num_trades, 5"
    elif op in ("mul_mag", "div_mag"):
        arg = "ret_1d, num_trades"
    elif op in ("add_cs", "sub_cs", "agree_gate"):
        arg = "ret_1d, ret_5d"
    else:
        arg = "ret_1d"
    return parse_expression(f"{op}({arg})")


@pytest.mark.parametrize("op", list(OPERATORS))
def test_all_prefixes_and_mask(op):
    panel = make_panel()
    node = expression(op)
    full = panel.evaluate(node)
    assert full.dtype == np.float64 and np.isfinite(full).any()
    for i in (0, 3, 5, 6, 7, 14, 26):
        np.testing.assert_allclose(panel.prefix_slice(i).evaluate(node), full[:i+1], atol=1e-12, rtol=0)
    if OPERATORS[op].is_cs:
        assert np.isnan(full[~panel.tradable_mask]).all()
        altered = make_panel()
        altered.barra_exposures[~altered.tradable_mask] = -9e12
        for x in altered.data.values():
            x[~altered.tradable_mask] = 9e12
        np.testing.assert_allclose(altered.evaluate(node), full, atol=1e-12, rtol=0)


def test_missing_counts_lag_industry_and_cache():
    p = make_panel()
    p.data["ret_1d"][:, 0] = np.arange(28.)
    p.data["ret_1d"][3, 0] = np.nan
    def ev(expr):
        return p.evaluate(parse_expression(expr))
    assert np.isnan(ev("ts_mean(ret_1d, 5)")[3, 0])
    assert ev("ts_mean(ret_1d, 5)")[4, 0] == 1.75
    assert np.isnan(ev("ts_delta(ret_1d, 5)")[8, 0])
    assert ev("ts_decay_lin(ret_1d, 5)")[4, 0] == pytest.approx(28/11)
    p.tradable_mask[0] = False
    p.tradable_mask[0, [0, 4, 1]] = True
    p.data["ret_1d"][0, [0, 4, 1]] = [2, 4, 9]
    out = ev("cs_ind_neutral(ret_1d)")[0]
    np.testing.assert_allclose(out[[0,4,1]], [-1,1,4])
    assert sum(a.nbytes for a in p.memo.values()) <= .003 * 1024**2


def test_barra_exact_fwl_and_deterministic_orthogonal_signal():
    # Three orthogonal contrasts repeated in each industry, with industry offsets.
    groups = np.repeat(np.arange(4), 128)
    size = np.tile([-1., 1., -1., 1.], 128)
    liquidity = np.tile([-1., -1., 1., 1.], 128)
    signal = size * liquidity
    exposures = np.column_stack([size + groups, liquidity - groups])
    styles = 2 * size - liquidity
    x = np.stack([styles + 3*groups, styles + 3*groups + signal])
    mask = np.ones(x.shape, bool)
    panel = DailyPanel(("2023-01-02", "2023-01-03"), tuple(map(str, range(len(groups)))),
                       groups, {"ret_1d": x}, mask, mask, np.ones(2, bool),
                       barra_exposures=np.stack([exposures]*2).astype(np.float32),
                       barra_names=("barra_size", "barra_liquidity"))
    residual = panel.evaluate(expression("cs_barra_neutral"))
    # Even a perfect style fit retains the analytic ridge shrinkage term.
    remnant = styles * 1e-4 / (len(groups) + 1e-4)
    np.testing.assert_allclose(residual, [remnant, signal + remnant], atol=1e-12, rtol=0)
    for style in exposures.T:
        assert abs(np.corrcoef(x[1], style)[0, 1]) > .1
        assert abs(np.corrcoef(residual[1], style)[0, 1]) < 1e-6


def test_barra_fallback_masks_and_nonfinite():
    panel = make_panel()
    panel.tradable_mask[:2] = False
    panel.tradable_mask[0, :2] = True
    panel.tradable_mask[1, :4] = True
    panel.barra_exposures[2, :, :] = [np.inf, np.nan]
    result = panel.evaluate(expression("cs_barra_neutral"))
    ind = panel.evaluate(expression("cs_ind_neutral"))
    assert np.isnan(result[0]).all()
    np.testing.assert_allclose(result[1:3], ind[1:3])
    panel.memo.clear()
    panel.barra_exposures = None
    np.testing.assert_allclose(panel.evaluate(expression("cs_barra_neutral"))[1:], ind[1:])
