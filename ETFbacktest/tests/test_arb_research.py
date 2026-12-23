"""Deterministic research fixtures. No NAS, market data or external confirmations needed."""

from datetime import datetime, timedelta
from decimal import Decimal as D
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from hft_platform.arb import PCFSnapshot, PCFComponent, SubstituteFlag, run_arb
from hft_platform.arb.feed import load_basket_events
from hft_platform.arb.matcher import HybridMatcher
from hft_platform.arb.research import GRID, LIMITS, caps, trailing_dc

DAY = "2026-08-03"
ETF, STOCK = "159915.SZ", "300001.SZ"
BASE = datetime.fromisoformat(DAY + "T09:31:00+08:00")
T = int(BASE.timestamp()) * 10**9
CONFIG = Path(__file__).resolve().parents[1] / "configs/research_cells.yaml"


def quote(symbol, ms, bid, ask, qty=2000):
    return dict(ts=BASE + timedelta(milliseconds=ms), wind_code=symbol, pre_close=bid,
                bid_price_1=bid, ask_price_1=ask, bid_volume_1=qty, ask_volume_1=qty)


def fixture(root, discount=False):
    pcf = PCFSnapshot(ETF, "SZSE", DAY, 1000, D(0), None, D("0.5"), D(1000),
                      (PCFComponent(STOCK, "SZSE", 100, SubstituteFlag.FORBID, False),))
    history = [dict(trade_date=f"2026-07-{day:02}", published="2026-07-31", dc_bp="1")
               for day in (13, 14, 15, 16, 17, 20, 21, 22, 23, 24)]
    limits = {k + suffix: None for k in LIMITS for suffix in ("", "_per_account")}
    data = dict(trade_date=DAY, etf_symbol=ETF, lag_ns=0, fit_through="2026-07-31",
                pcf_limits=dict(limits, allow_creation=1, allow_redemption=1), history=history,
                bars=[dict(end_ns=T, visible_ns=T + GRID + 1, index_return=0, dividend_bp=0)])
    price = 9800 if discount else 10200
    rows = [quote(STOCK, -31, 99900, 100100), quote(ETF, -30, price, price + 10),
            quote(ETF, 3000, price, price + 10)]
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf8"))
    cfg["data"].update(etf_symbol=ETF, basket_dir_template=".", etf_mode="l2_book")
    cfg["execution"]["cash_terms"][0].update(etf_symbol=ETF, ratio_denominator="nav")
    cfg["output"]["dir"] = "out"
    (root / "pcf.json").write_text(json.dumps(pcf.to_dict()))
    return cfg, data, rows


def write(root, cfg, data, rows):
    (root / "research.json").write_text(json.dumps(data))
    pq.write_table(pa.Table.from_pylist(rows), root / "basket_quotes.parquet")
    path = root / "run.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def replay(root, *inputs):
    path = run_arb(write(root, *inputs))
    summary = json.loads((path / "summary.json").read_text(encoding="utf8"))
    assert summary["reconciliation_passed"]
    assert any(k.endswith("research.json") for k in summary["source_sha256"])
    return summary["daily"][0]["research"], pq.read_table(path / "trades.parquet").to_pylist(), summary


@pytest.mark.parametrize("discount", [False, True])
def test_both_legs_report_clock_and_first_grid(tmp_path, discount):
    diag, trades, report = replay(tmp_path, *fixture(tmp_path, discount))
    assert diag["counts"] == {"minutes": 1, "submitted": 1}
    assert diag["candidates"][0]["ts"] == T + 2 * GRID
    assert [x["exchange_ts"] for x in trades] == [T + 3 * GRID, T + 3 * GRID + 10**9]
    assert report["redeems" if discount else "creates"] == 1
    assert diag["end_state"] == "IDLE"


@pytest.mark.parametrize("case,reason", [("net", "net"), ("history", "history"), ("pcf", "pcf_limit"),
                                         ("bucket", "bucket"), ("veto", None), ("missing", None)])
def test_filters_do_not_reopen_a_continuous_window(tmp_path, case, reason):
    cfg, data, rows = fixture(tmp_path)
    if case == "net":
        cfg["execution"]["initial_cash"] = 4000
    if case == "history":
        data["history"].pop()
    if case == "pcf":
        data["pcf_limits"]["creation_limit_per_account"] = 999
    if case == "bucket":
        cfg["strategy"]["params"]["bucket"] = "1-2"
    if case == "veto":
        data["bars"][0]["index_return"] = 0.03
    if case == "missing":
        data["bars"] = []
    diag, trades, report = replay(tmp_path, cfg, data, rows)
    assert not trades
    assert [r["result"] for r in diag["candidates"]] == ([reason] if reason else [])
    if case == "missing":
        assert not report["research_checks_passed"]


def test_partial_exit_waits_until_second_attempt(tmp_path):
    cfg, data, rows = fixture(tmp_path)
    rows.extend([quote(ETF, 800, 10200, 10210, 400), quote(ETF, 1300, 10200, 10210)])
    diag, trades, _ = replay(tmp_path, cfg, data, rows)
    assert [(t["qty"], t["exchange_ts"] - T) for t in trades[1:]] == [
        (400, 1150000000), (600, 2150000000)]
    assert diag["end_state"] == "IDLE"


def test_no_efill_filter(tmp_path):
    cfg, data, rows = fixture(tmp_path)
    rows.append(quote(STOCK, 125, 99900, 106000))
    diag, trades, report = replay(tmp_path, cfg, data, rows)
    assert not trades and report["orders"] == 1 and report["cr_count"] == 0
    assert diag["candidates"][0]["result"] == "submitted"


def test_time_locks_before_reading_folders(tmp_path):
    cfg, data, rows = fixture(tmp_path)
    cfg["data"]["settlement_dates"] = ["2026-10-12"]
    cfg["data"]["basket_dir_template"] = "does_not_exist"
    with pytest.raises(ValueError, match="time split"):
        run_arb(write(tmp_path, cfg, data, rows))
    data["history"][0]["published"] = "2026-08-04"
    with pytest.raises(ValueError, match="Unpublished"):
        trailing_dc(data["history"], DAY)


def test_limits_and_capped_trail(tmp_path):
    _, data, _ = fixture(tmp_path)
    data["history"][0]["dc_bp"] = -300
    assert trailing_dc(data["history"], DAY) == D("3.9")
    info = data["pcf_limits"]
    info.update(redemption_limit=12000, redemption_limit_per_account=1599, net_creation_limit=0)
    assert caps(info, 1000) == [None, 1, 0, None]


def test_raw_sse_alias_passive_print_and_cancel(tmp_path):
    symbol = "512200.SH"
    pcf = PCFSnapshot(symbol, "SSE", DAY, 1000, D(0), None, D(1), D(1000), ())
    orders = [dict(ts=T, wind_code="512200.SZ", exchange_order_id=i, order_code=s,
                   order_type=k, price=p, volume=q) for i, s, k, p, q in [
                       (11, "S", "A", 10010, 1000), (12, "B", "A", 10000, 800),
                       (11, "S", "D", 10010, 200), (12, "B", "D", 10000, 100)]]
    trades = [dict(ts=T, wind_code=symbol, trade_id=1, bid_order_id=99, ask_order_id=11,
                   trade_code="0", bs_flag="B", price=10010, volume=500)]
    for name, rows in [("etf_order", orders), ("etf_trade", trades),
                       ("basket_quotes", [quote("512200.SZ", 0, 10000, 10010)])]:
        pq.write_table(pa.Table.from_pylist(rows), tmp_path / (name + ".parquet"))
    events = load_basket_events(tmp_path, pcf, etf_mode="l3_fifo")
    matcher = HybridMatcher(symbol, "l3_fifo")
    for event in events:
        matcher.on_market_exchange(event)
    assert matcher.books[symbol].asks == ((D("1.001"), 300),)
    assert matcher.books[symbol].bids == ((D("1"), 700),)
    assert matcher.history.depth["S", 10010] == 300
    assert matcher.books[symbol].pre_close == 1
    from hft_platform.arb.stream_l3 import StreamedBasket
    tape = StreamedBasket(tmp_path, pcf, 1000000, True, (15, 20))
    live = HybridMatcher(symbol, "l3_fifo")
    streamed = []
    for event in tape.events(live):
        live.on_market_exchange(event)
        streamed.append(event)
    assert streamed == events
    assert tape.coverage[symbol]["tape"]["trade_qty"] == 500


@pytest.mark.parametrize("vwap", ["10", "10.12345678912345678912345678"])
def test_scenario_local_buyback_reconciles_on_third_session(tmp_path, vwap):
    cfg, data, rows = fixture(tmp_path)
    pcf = json.loads((tmp_path / "pcf.json").read_text())
    pcf["components"][0].update(substitute_flag="ALLOW", premium_ratio="0.1")
    pcf["max_cash_ratio"] = "1"
    cfg["strategy"]["params"]["settlement_mode"] = "scenario"
    days = [DAY, "2026-08-04", "2026-08-05"]
    cfg["data"].update(basket_dir_template="{date}", settlement_dates=days[1:],
                       trading_calendar_path="calendar.parquet")
    pq.write_table(pa.table({"trade_date": days}), tmp_path / "calendar.parquet")
    for day in days:
        (tmp_path / day).mkdir()
    (tmp_path / DAY / "pcf.json").write_text(json.dumps(pcf))
    # Order arrived after depth disappeared. The shortfall becomes local cash substitution.
    rows.append(quote(STOCK, 125, 99900, 110000))
    path = write(tmp_path, cfg, data, rows)
    for name in ("research.json", "basket_quotes.parquet"):
        (tmp_path / name).rename(tmp_path / DAY / name)
    pcf.update(trade_date=days[1], pre_date=DAY, actual_cash_component="2")
    (tmp_path / days[1] / "pcf.json").write_text(json.dumps(pcf))
    bars = [dict(symbol=STOCK, trade_date=days[1], close=10, vwap=vwap, volume=5000,
                 suspended=False, dividend_per_share="0.10")]
    (tmp_path / days[2] / "buyback.json").write_text(json.dumps(bars))
    result = json.loads((run_arb(path) / "summary.json").read_text())
    assert result["reconciliation_passed"] and not result["pending_settlements"]
    assert result["settlement_source"] == "scenario"
    record, = result["modeled_confirmations"]
    assert record["buy_date"] == days[1] and record["visible_date"] == days[2]
    assert record["dividend_deduction"] == 10
    assert D(str(record["amount"])) == (D(vwap) * D("100.015") + 10).quantize(D(".00000001"))


def test_streamed_basket_matches_materialized_account(tmp_path):
    cfg, data, rows = fixture(tmp_path)
    for prefix, symbol, bid, ask in (("etf", ETF, 10200, 10210), ("stock", STOCK, 99900, 100100)):
        orders = [dict(ts=T, wind_code=symbol, exchange_order_id=i, order_type="0",
                       order_code=side, price=px, volume=2500)
                  for i, side, px in ((1, "B", bid), (2, "S", ask))]
        trades = [dict(ts=T + 3*10**9, wind_code=symbol, trade_id=3, trade_code="0", bs_flag="B",
                       bid_order_id=1, ask_order_id=2, price=ask, volume=100)]
        for tag, records in (("order", orders), ("trade", trades)):
            pq.write_table(pa.Table.from_pylist(records), tmp_path / f"{prefix}_{tag}.parquet")
    cfg["data"].update(etf_mode="l3_fifo", l3_symbols=[STOCK])
    cfg["output"]["check_iopv"] = False
    reference, fills, report = replay(tmp_path, cfg, data, rows)
    cfg["data"].update(stream_all_l3=True, l3_symbols=[])
    diag, streamed, result = replay(tmp_path, cfg, data, rows)
    assert len(fills) == 2 and streamed == fills
    assert reference == diag and report["net_pnl"] == result["net_pnl"]
    assert result["daily"][0]["coverage"][STOCK]["tape"]["trade_qty"] == 100


def test_scenario_cross_fifo_separates_directions_and_waits(tmp_path):
    from types import SimpleNamespace
    from hft_platform.arb import QuoteBook
    from hft_platform.arb.research_settlement import ManagerScenario

    manager = ManagerScenario()
    stock = "600001.SH"
    for i, direction in enumerate(("CREATE", "CREATE", "REDEEM"), 1):
        event = SimpleNamespace(cr_id=str(i), acceptance_no=i, ts=T, direction=direction,
                                cash_substitutions={stock: dict(flag="ALLOW", shares=100)})
        manager.accept(event, {stock: SimpleNamespace(is_cross_market=True)})
    for seconds in (59, 60, 61):
        ts = T + seconds * 10**9
        manager.observe(QuoteBook(stock, ts, ts, ((D(9), 100),), ((D(10), 150),), D(10), D(10)))
        if seconds == 59:
            assert not manager.executions
    assert len(manager.executions[stock, "CREATE"]) == 1
    assert manager.executions[stock, "CREATE"][0][1][0].qty == 150
    assert manager.executions[stock, "REDEEM"][0][1][0].qty == 100


def test_ratio_product_base():
    from hft_platform.arb import CreationRedemptionEngine

    pcf = PCFSnapshot(ETF, "SZSE", DAY, 1000, D(0), None, D("0.5"), D(1000), ())
    cr = CreationRedemptionEngine(ratio_scope="local", ratio_denominator="etf_pre_close")
    event = cr._event(pcf, 1, T, "CREATE")
    event.cash_substitutions = {STOCK: dict(flag="ALLOW", reference_amount=D(490))}
    assert cr._terms(event, pcf, D(1000), {}) == "missing_etf_pre_close"
    assert cr._terms(event, pcf, D(1000), {ETF: D(".95")}) == "max_cash_ratio_exceeded"
    assert cr._terms(event, pcf, D(1000), {ETF: D(".98")}) is None


def test_prepare_research_lag_and_run(tmp_path):
    from tools.prepare_research_day import fit_lag, prepare

    cfg, data, rows = fixture(tmp_path)
    path = write(tmp_path, cfg, data, rows)
    (tmp_path / "research.json").unlink()
    calibration = [dict(trade_date="2026-07-31", etf_symbol=ETF, index="I",
                        implied_bp_by_lag_ns={"0": [1] * 240, str(GRID): [0, 2] * 120})]
    admission = dict(day=DAY, pcf={ETF: dict(unit=1000, nav=1000, history=data.pop("history"))})
    for name, payload in (("audit", admission), ("market", dict(data, index="I")), ("lag", calibration)):
        (tmp_path / name).write_text(json.dumps(payload))
    prepare(tmp_path, tmp_path / "audit", tmp_path / "market", tmp_path / "lag", "train")
    assert json.loads((tmp_path / "research.json").read_text())["lag_ns"] == 0
    assert json.loads((run_arb(path) / "summary.json").read_text())["trades"] == 2
    with pytest.raises(ValueError, match="non-prior"):
        fit_lag(calibration, "I", "2026-07-31")


def test_no_cross_lunch_attempts():
    from types import SimpleNamespace
    from hft_platform.arb.research import ResearchArbStrategy

    strategy = ResearchArbStrategy()
    strategy.arb_id = "one"
    start = int(BASE.replace(hour=11, minute=29, second=58).timestamp()) * 10**9
    strategy.round_triggers["one"] = dict(start_ts=start)
    strategy._remaining = {ETF: 100}
    strategy._sell(SimpleNamespace(now=start + GRID), "ETF_SELL")
    assert list(strategy.retries) == [start + 10**9]


def test_prepare_wind_alias(tmp_path):
    from tools.prepare_arb_basket import _extract

    source, target = tmp_path / "raw.parquet", tmp_path / "basket.parquet"
    pq.write_table(pa.table({"wind_code": ["512200.SZ", "159915.SZ"]}), source)
    assert _extract(source, target, {"512200.SH"}) == (1, {"512200.SH"})
    pq.write_table(pa.table({"wind_code": ["512200.SZ", "512200.SH"]}), source)
    with pytest.raises(ValueError, match="Ambiguous"):
        _extract(source, target, {"512200.SH"})
