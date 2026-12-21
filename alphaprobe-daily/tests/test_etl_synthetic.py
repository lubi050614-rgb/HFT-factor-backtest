import json
import numpy as np
import polars as pl
import pytest

from alphaprobe_daily.etl import build_daily_panel_parquet
from alphaprobe_daily.panel import DailyPanel
from alphaprobe_daily.types import (BARRA_COLUMNS, DAILY_COLUMN_TYPES, DAILY_DOMAINS,
                                   classify_daily_domain)


def write(root, table, year, rows, source="whole_history"):
    path = root / source / table / f"{year}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows, infer_schema_length=None).write_csv(path)


def build_source(root):
    ids = [f"{i:06d}.XSHE" for i in range(1,10)] + ["000300.XSHG"]
    meta = [dict(order_book_id=code, type="INDX" if i == 10 else "CS",
                 listed_date="2023-12-28" if i == 5 else "2010-01-01",
                 industry_code="A" if i < 6 else "B") for i, code in enumerate(ids,1)]
    write(root, "instrument_stock", 2026, meta)
    write(root, "instrument_stock", 2026, [dict(meta[0], industry_code="C")], "daily")
    for year, dates in [(2023, ["2023-12-28","2023-12-29"]),
                        (2024, [f"2024-01-{d:02d}" for d in range(2,25)]),
                        (2025, ["2025-12-31"]), (2026, ["2026-01-05","2026-01-06"])]:
        bars, st, susp, weights = [], [], [], []
        for j, day in enumerate(dates):
            for k, code in enumerate(ids,1):
                if k == 6 and j == 1 and year == 2024:
                    continue
                px = 100. if year == 2023 else 90. + j
                if year == 2026 and k == 1 and j == 0:
                    px = 500.
                prev = 100. if year == 2023 else max(90., px-1)
                bars.append(dict(trade_date=day, order_book_id=code,
                                 open=px, close=px, high=px if k == 4 else px+1,
                                 low=px if k == 4 else px-1, volume=1000., total_turnover=1000*px,
                                 num_trades=100, prev_close=prev,
                                 limit_up=px if k == 4 or (k == 7 and j == 1) else px+10,
                                 limit_down=px if k == 8 and j == 2 else px-10))
                status = dict(market="XSHE", security_code=code[:6], trade_date=day)
                st.append(dict(status, st_flag=int(k == 2 or (year == 2026 and k == 1))))
                susp.append(dict(status, suspended=int(k == 3 or (k == 9 and j == 2))))
                if k in (1,8):
                    weights.append(dict(status, index_code="000905" if k == 1 else "000852",
                                        index_market="XSHG", weight=.01))
        for table, rows in [("stock_bar_1d", bars), ("st_status", st), ("trading_status", susp),
                            ("index_weight", weights)]:
            write(root, table, year, rows)
        if year == 2026:
            write(root, "stock_bar_1d", year, [dict(bars[0], open=90., close=90., prev_close=90.,
                                                     high=91., low=89., limit_up=99.)], "daily")
            write(root, "st_status", year, [dict(st[0], st_flag=0)], "daily")
            write(root, "trading_status", year, [dict(susp[1], suspended=1)], "daily")
            write(root, "index_weight", year, [weights[0]], "daily")


def test_ricequant_adjustment_exact_calendar_and_universes(tmp_path):
    build_source(tmp_path)
    out = tmp_path / "out"
    m = build_daily_panel_parquet(tmp_path, out, years=[2023,2024,2025,2026])
    assert m == json.loads((out / "manifest.json").read_text())
    assert m["years"]["2024"]["stocks"] == 9
    assert m["years"]["2026"]["rows"] == 18
    df = pl.read_parquet(out / "panel_2024.parquet")
    assert set(DAILY_COLUMN_TYPES) <= set(df.columns)
    assert not df["order_book_id"].str.contains("XSHG").any()
    first = df.filter(pl.col("trade_date") == "2024-01-02").sort("order_book_id")
    assert first["is_tradable"].to_list() == [True,False,False,False,False,True,True,True,True]
    assert first["industry_code"][0] == "C"
    assert first["adj_factor"][0] == pytest.approx(100/90)
    assert first["adj_close"][0] == pytest.approx(100)
    assert first["adj_volume"][0] == pytest.approx(900)
    assert first["ret_1d"][0] == pytest.approx(0)
    for h in (1,5,10,20):
        assert first[f"fwd_open_ret_{h}d"][0] == pytest.approx((91+h)/91-1)
    assert first["can_buy_t1_open"].to_list()[5:7] == [False,False]
    assert first["fwd_open_ret_1d"][5] is None
    assert first["fwd_open_ret_1d"][7] == pytest.approx(92/91-1)
    assert first["fwd_open_ret_1d"][8] is None
    prior = pl.read_parquet(out / "panel_2023.parquet")
    assert prior.filter(pl.col("order_book_id") == "000001.XSHE")["fwd_open_ret_1d"][-1] == pytest.approx(91/90-1)
    latest = pl.read_parquet(out / "panel_2026.parquet")
    assert latest["open"][0] == 90 and not latest["is_st"][0] and latest["is_suspended"][1]
    for universe, expected in [("all_a",5), ("csi500",1), ("csi1000",1)]:
        panel = DailyPanel.load_dir(out, universe=universe, split="val", warmup_days=1)
        assert panel.dates[0] == "2023-12-29" and panel.eval_row_mask.tolist() == [False] + [True]*23
        assert panel.tradable_mask[1].sum() == expected
        assert np.isnan(panel.data["adj_close"][1, 2])
        assert not panel.entry_mask[1, 5:7].any()
        if universe.startswith("csi"):
            assert panel.tradable_mask[1, 0 if universe == "csi500" else 7]
        assert np.isnan(panel.data["fwd_open_ret_5d"][-6:]).all()


def test_partial_build_and_malformed_listing(tmp_path):
    build_source(tmp_path)
    write(tmp_path, "instrument_stock", 2026,
          [dict(order_book_id="000001.XSHE", type="CS", listed_date="bad")], "daily")
    dest = tmp_path / "subset"
    result = build_daily_panel_parquet(tmp_path, dest, years=[2024], horizons=(1,))
    assert list(result["years"]) == ["2024"]
    df = pl.read_parquet(dest / "panel_2024.parquet")
    assert not df["is_tradable"][0] and "fwd_open_ret_5d" not in df.columns


def test_final_month_without_future_rows(tmp_path):
    build_source(tmp_path)
    dest = tmp_path / "one"
    build_daily_panel_parquet(tmp_path, dest, years=[2025])
    frame = pl.read_parquet(dest / "panel_2025.parquet")
    assert frame["fwd_open_ret_1d"].null_count() == frame.height
    assert not frame["can_buy_t1_open"].any()
    for name in (*BARRA_COLUMNS, "turnover_rate", "log_circ_mkt_cap", "market_cap"):
        assert frame[name].dtype == pl.Float64 and frame[name].null_count() == frame.height


def test_v1_styles_valuation_and_liquid_universe(tmp_path):
    build_source(tmp_path)
    bars = pl.read_csv(tmp_path / "whole_history/stock_bar_1d/2024.csv")
    bars = bars.with_columns(pl.when(pl.col("order_book_id") == "000009.XSHE")
                             .then(29_999_999.).otherwise(30_000_000.).alias("total_turnover"))
    write(tmp_path, "stock_bar_1d", 2024, bars.to_dicts(), "daily")
    key = dict(date="2024-01-24", order_book_id="000001.XSHE")
    styles = {c.removeprefix("barra_"): float(i+1) for i, c in enumerate(BARRA_COLUMNS)}
    risk = dict(key, **styles, model="v1")
    write(tmp_path, "risk_factor_exposure", 2024, [dict(risk, size=-1)])
    write(tmp_path, "risk_factor_exposure", 2024,
          [risk, dict(risk, model="v2", size=100.), dict(risk, model="v2trd", size=101.),
           dict(risk, order_book_id="000006.XSHE", model="v2")], "daily")
    eod = dict(key, ep_ratio_ttm=.07, book_to_market_ratio_lf=.4, sp_ratio_ttm=.2,
               cfp_ratio_ttm="bad", dividend_yield_ttm=.03, market_cap=4e9,
               a_share_market_val_in_circulation=3e9)
    write(tmp_path, "factor_eod_indicator", 2024, [dict(eod, ep_ratio_ttm=.1)])
    write(tmp_path, "factor_eod_indicator", 2024,
          [eod, dict(eod, order_book_id="000006.XSHE", a_share_market_val_in_circulation=3e9-1),
           dict(eod, order_book_id="000007.XSHE", a_share_market_val_in_circulation=0.)], "daily")
    dest = tmp_path / "panel"
    manifest = build_daily_panel_parquet(tmp_path, dest, years=[2023, 2024])
    assert manifest["years"]["2024"]["universe_daily_counts"][key["date"]]["all_a_liquid"] == 2
    df = pl.read_parquet(dest / "panel_2024.parquet").filter(pl.col("trade_date") == key["date"])
    assert df.height == 9
    assert df["market_cap"][0] == 4e9 and df["circ_mkt_cap"][0] == 3e9
    assert df["ep_ratio_ttm"][0] == .07 and df["book_to_market_ratio_lf"][0] == .4
    assert df["cfp_ratio_ttm"][0] is None and df["barra_size"][5] is None
    assert df["log_circ_mkt_cap"][0] == pytest.approx(np.log1p(3e9))
    assert df["turnover_rate"][0] == pytest.approx(.01)
    assert df["turnover_rate"][6] is None and df["log_circ_mkt_cap"][6] is None
    panel = DailyPanel.load_dir(dest, split="val", universe="all_a_liquid", allowed_columns=[])
    assert panel.barra_names == BARRA_COLUMNS and panel.barra_exposures.dtype == np.float32
    np.testing.assert_equal(panel.barra_exposures[-1, 0], np.arange(1, 11))
    assert np.isnan(panel.barra_exposures[0]).all()
    assert np.flatnonzero(panel.tradable_mask[-1]).tolist() == [0, 7]
    legacy = DailyPanel.from_dataframe(df.drop("circ_mkt_cap"), universe="all_a_liquid")
    assert np.flatnonzero(legacy.tradable_mask[0]).tolist() == [0, 5, 6, 7]
    assert len(DAILY_DOMAINS) == 6 and not set(BARRA_COLUMNS).intersection(DAILY_COLUMN_TYPES)
    assert classify_daily_domain("ep_ratio_ttm") == "valuation_fundamental"
    assert classify_daily_domain("turnover_rate") == "volume_liquidity"
