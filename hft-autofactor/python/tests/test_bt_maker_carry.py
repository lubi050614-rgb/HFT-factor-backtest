import json
import math
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from hft_autofactor.backtest.cli import main
from hft_autofactor.backtest.engine import ANN_TRADING_DAYS, simulate_day
from hft_autofactor.backtest.execution import passive_maker_fill
from hft_autofactor.backtest.metrics import carry_beta_attribution, gate_on_costs, summarize_results
from hft_autofactor.config import load_config
from hft_autofactor.explore.layout import panel_path
from test_bt_cli import _day_panel, _write_env
from test_bt_engine import RULE, T0_META, ZERO_COSTS, _mk_result, make_day


@pytest.mark.parametrize("side,last,bid,ask,expected", [
    ("buy", 4., 4., 4.01, 4.001), ("buy", math.nan, 3.99, 4., 4.001),
    ("sell", 4.01, 4., 4.01, 4.009), ("sell", 0., 4.01, 4.02, 4.009),
])
def test_touch_and_adverse_rounding(side, last, bid, ask, expected):
    assert passive_maker_fill(side, 4., 4.01, next_bid=bid, next_ask=ask,
                              next_last=last, adverse_ticks=.1) == (True, expected)


def test_bad_book_and_missing_touch():
    nxt = dict(next_bid=math.nan, next_ask=0., next_last=math.inf)
    for bid, ask in [(0., 1.), (4., 3.), (math.nan, 2.), (4., 4.01)]:
        filled, px = passive_maker_fill("buy", bid, ask, **nxt)
        assert not filled and math.isnan(px)
    with pytest.raises(ValueError):
        passive_maker_fill("sell", 4., 4.01, adverse_ticks=-1, **nxt)


def test_retry_final_row_and_cost_accounting():
    day = make_day(5, z=[3., 3., 3., 0., 0.])
    day.mid_px[0] = day.last_px[0] = math.nan
    costs = replace(ZERO_COSTS, min_commission_cny=2., commission_rate=.0001)
    def simulate():
        return simulate_day(day, T0_META, costs, RULE, execution_mode="maker")

    missed = simulate()
    assert not missed.trades_units.any()
    assert missed.fees_cny == missed.slippage_cost_cny == 0
    day.last_px[3] = 4.
    filled = simulate()
    np.testing.assert_array_equal(filled.trades_units, [0, 0, 1000, 0, 0])
    assert filled.position[-1] == 1000  # final sell has no confirming row
    assert filled.fees_cny == 2
    assert filled.mark_start_cny == pytest.approx(4.0005)
    assert filled.slippage_cost_cny == pytest.approx(-.5)


def test_maker_impact_clamped_after_rounding():
    day = make_day(3, z=[3., 3., 3.], bid=4.4, ask=4.401, bid_qty=1.)
    day.last_px[-1] = 4.4
    kwargs = dict(execution_mode="maker", pre_close=4.)
    r = simulate_day(day, T0_META, ZERO_COSTS, RULE, **kwargs)
    assert r.cash_pnl.sum() == pytest.approx(1000 * (day.mid_px[-1] - 4.4))
    uncapped = simulate_day(day, T0_META, ZERO_COSTS, RULE, execution_mode="maker")
    assert uncapped.cash_pnl.sum() < r.cash_pnl.sum()


def test_carry_attribution_aggregates_dates_and_gates_each_scenario():
    result = _mk_result(29., 0., 2., 2)
    result.per_day = pl.DataFrame(dict(date=["A", "A", "B"], pnl_cny=[13., 3., 13.],
        avg_position_units=[10., 1., 5.], mark_start_cny=[1., 2., math.nan],
        mark_end_cny=[2., 3., 2.], gap_pnl_cny=[2., -1., 3.]))
    stats = carry_beta_attribution(result)
    assert stats == pytest.approx(dict(carry_pnl_cny=15., timing_alpha_pnl_cny=14.,
        timing_alpha_sharpe=7 / np.std([4., 10.], ddof=1) * math.sqrt(ANN_TRADING_DAYS)))
    pure = replace(result, total_pnl_cny=15., per_day=result.per_day.with_columns(
        pl.Series("pnl_cny", [12., 0., 3.])))
    results = {"good": result, "pure_carry": pure}
    assert gate_on_costs(results, min_days=2)[0]
    ok, details = gate_on_costs(results, min_days=2, require_positive_timing_alpha=True)
    assert not ok and details["scenarios"]["good"]["pass"]
    assert summarize_results(results)["timing_alpha_sharpe"][1] == 0.


def test_cli_explore_partition_join(tmp_path, monkeypatch):
    from hft_autofactor.backtest import cli

    cfg_file, params = _write_env(tmp_path)
    cfg = load_config(cfg_file)
    date = "20250701"
    base = _day_panel(date)
    path = cfg.parquet_path(date)
    path.parent.mkdir(parents=True)
    base.drop("proto_sig").write_parquet(path)
    proto = panel_path(cfg, "proto_sig", date)
    proto.parent.mkdir(parents=True)
    base.select("date", "instrument", "ts_ms", "proto_sig").reverse().write_parquet(proto)
    run = cli.run_backtest

    def verify_join(panel, *args, **kwargs):
        assert panel.sort("ts_ms")["proto_sig"].to_list() == base["proto_sig"].to_list()
        return run(panel, *args, **kwargs)

    monkeypatch.setattr(cli, "run_backtest", verify_join)
    out = tmp_path / "bt"
    assert main(["--config", str(cfg_file), "--params-yaml", str(params), "--factor", "proto_sig",
                 "--dates", date, "--horizon", "15", "--execution-mode", "maker",
                 "--require-timing-alpha", "--out", str(out)]) == 0
    report = json.loads((out / "report.json").read_text())
    assert report["execution_mode"] == "maker" and report["require_timing_alpha"]
    assert report["summary"][0]["timing_alpha_pnl_cny"] == 0.
