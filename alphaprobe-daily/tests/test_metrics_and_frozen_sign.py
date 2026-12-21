import numpy as np
import pytest

from alphaprobe_daily.metrics import _rankdata, evaluate_daily_factor, spearman, newey_west_n_eff
from alphaprobe_daily.panel import DailyPanel


def make_panel(x, y, daily=None):
    n = len(x)
    data = {"ret_1d": x, "fwd_open_ret_5d": y}
    if daily is not None:
        data["fwd_open_ret_1d"] = daily
    return DailyPanel(tuple(f"2023-02-{i+1:02d}" for i in range(n)), tuple(map(str,range(x.shape[1]))),
                      np.arange(x.shape[1]), data, np.ones_like(x,bool), np.ones_like(x,bool),
                      np.ones(n,bool))


def test_frozen_direction_quantiles_and_ranks():
    np.testing.assert_equal(_rankdata(np.array([3, 1, 3, 2])), [3.5, 1, 3.5, 2])
    assert spearman([1, 2, 3], [1, np.nan, 0]) == -1
    assert newey_west_n_eff(np.arange(20), 2) < 20
    x = np.tile(np.arange(20.), (6, 1))
    train = evaluate_daily_factor(x, make_panel(x, x/100))
    val = evaluate_daily_factor(x, make_panel(x, -x/100), direction=train["direction"])
    assert train["direction"] == train["signed_mean_ic"] == 1
    assert val["signed_mean_ic"] == -1 and not val["sign_consistent"]
    assert val["mono_5"] == val["mono_10"] == -1
    assert train["ls_spread_5"] == pytest.approx(.16)
    assert train["ls_spread_10"] == pytest.approx(.18)
    assert train["signal_rank_ac1"] == 1
    assert evaluate_daily_factor(x, make_panel(x, -x/100))["direction"] == -1


def test_daily_sleeves_costs_and_fallback():
    x = np.array([[2., 1.], [1., 2.], [1., 2.], [1., 2.]])
    r = np.tile([.04, .02], (4,1))
    panel = make_panel(x, r, r)
    panel.data["fwd_open_ret_2d"] = r
    m = evaluate_daily_factor(x, panel, horizon_d=2, top_k=1, min_cs_size=2,
                              cost_bps_oneway=15, direction=1)
    # W = (.5,0), (.5,.5), (0,1), (0,1)
    gross = np.array([-.01, 0, -.01, -.01])
    turnover = np.array([.25, .25, .5, 0])
    net = gross - .003 * turnover
    assert m["topk_daily_turnover"] == pytest.approx(.25)
    assert m["topk_gross_excess_ann"] == pytest.approx(gross.mean()*242)
    assert m["topk_net_excess_ann"] == pytest.approx(net.mean()*242)
    assert m["topk_max_drawdown"] == pytest.approx(np.prod(1+net)-1)
    assert m["topk_net_sharpe"] == pytest.approx(net.mean()/net.std(ddof=1)*np.sqrt(242))
    del panel.data["fwd_open_ret_1d"]
    fallback = evaluate_daily_factor(x, panel, horizon_d=2, top_k=1, min_cs_size=2, direction=1)
    assert fallback["topk_gross_excess_ann"] == pytest.approx(-.0025*242)


def test_warmup_and_entry_excluded():
    x = np.tile(np.arange(24.), (5, 1))
    panel = make_panel(x, x.copy())
    panel.eval_row_mask[0] = False
    panel.data["fwd_open_ret_5d"][0] *= -1
    panel.entry_mask[:, -2:] = False
    panel.data["fwd_open_ret_5d"][:, -2:] = -1000
    m = evaluate_daily_factor(x, panel)
    assert m["n_days"] == 4 and m["signed_mean_ic"] == 1
    assert m["active_frac"] == m["finite_frac"] == 1


def test_horizon_quantiles_do_not_require_daily_marks():
    x = np.tile(np.arange(20.), (4, 1))
    daily = x.copy()
    daily[:, -1] = np.nan
    result = evaluate_daily_factor(x, make_panel(x, x/100, daily), top_k=1)
    assert result["mono_10"] == 1
    assert result["quantile_5_means"][-1] == pytest.approx(.175)


def test_post_neutralization_style_correlations():
    from alphaprobe_daily.ast_node import parse_expression

    rng = np.random.default_rng(921)
    x = rng.normal(size=(8, 64))
    panel = make_panel(x, x/100)
    panel.industry_codes = np.arange(64) % 4
    panel.barra_names = ("barra_beta", "barra_liquidity", "barra_size")
    panel.barra_exposures = np.stack([x, rng.normal(size=x.shape), x + rng.normal(size=x.shape)],
                                     axis=-1).astype(np.float32)
    panel.barra_exposures[1, :10, 1] = np.nan
    panel.tradable_mask[:, 0] = False
    panel.entry_mask[:, 1:10] = False
    panel.eval_row_mask[0] = False
    raw = evaluate_daily_factor(x, panel)
    assert raw["max_abs_style_corr"] == 1 and 0 < raw["style_corr_size"] < 1
    for mode, op in [("ind", "cs_ind_neutral"), ("barra_ind", "cs_barra_neutral")]:
        result = evaluate_daily_factor(x, panel, neutralize_mode=mode, direction=-1)
        signal = panel.evaluate(parse_expression(f"{op}(ret_1d)"))
        manual = evaluate_daily_factor(signal, panel, direction=-1)
        assert result["signed_mean_ic"] == pytest.approx(manual["signed_mean_ic"])
        assert result["topk_net_excess_ann"] == pytest.approx(manual["topk_net_excess_ann"])
        expected = [np.mean([spearman(signal[t, 1:], panel.barra_exposures[t, 1:, j])
                             for t in range(1, 8)]) for j in range(3)]
        assert result["style_corr_size"] == pytest.approx(expected[2])
        assert result["style_corr_liquidity"] == pytest.approx(expected[1])
        assert result["max_abs_style_corr"] == pytest.approx(max(map(abs, expected)))
    with pytest.raises(ValueError):
        evaluate_daily_factor(x, panel, neutralize_mode="typo")
    assert np.isnan(evaluate_daily_factor(x, make_panel(x, x/100))["max_abs_style_corr"])
