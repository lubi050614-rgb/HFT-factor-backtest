"""Validated, continuous multi-day arbitrage backtests."""

from bisect import bisect_left
from dataclasses import asdict, fields
from datetime import date, datetime
from decimal import Decimal
from hashlib import sha256
from hashlib import file_digest
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from uuid import uuid4
import json
import random

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from pydantic import Field, NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt, field_validator

from hft_platform.config import Settings

from .analytics import (RoundTripRecord, _analyze, _iopv_diffs, _iopv_stats, build_arb_report_md,
                        cash_attribution)
from .cr_engine import CREvent, CreationRedemptionEngine
from .engine import ArbSession
from .feed import load_basket_events
from .latency import ArbLatencyConfig, ArbLatencyModel
from .pcf import PCFSnapshot, to_wind_code
from .portfolio import ZERO, FeeSchedule, MultiAssetPortfolio
from .risk import ArbRiskConfig, ArbRiskGuard
from .strategy import load_arb_strategy
from .research import ResearchArbStrategy
from .stream_l3 import StreamedBasket


class ArbData(Settings):
    etf_symbol: str = Field(min_length=1)
    dates: list[date] = Field(min_length=1)
    basket_dir_template: str = Field(min_length=1)
    etf_mode: Literal["l2_book", "l3_fifo"] = "l2_book"
    feed_latency_ns: NonNegativeInt = 1_000_000
    l3_symbols: list[str] = Field(default_factory=list)
    stream_all_l3: bool = False
    exchange_feed_latency_ns: dict[str, NonNegativeInt] = Field(default_factory=dict)
    price_special_orders: bool = True
    trading_hours_only: bool = True
    trading_calendar_path: str | None = None
    settlement_dates: list[date] = Field(default_factory=list)
    min_l3_span_ns: NonNegativeInt = 0
    max_l3_gap_ns: PositiveInt | None = None

    @field_validator("dates", "settlement_dates")
    @classmethod
    def chronological(cls, dates):
        if dates != sorted(set(dates)):
            raise ValueError("Expected unique chronological dates")
        return dates


class ArbStrategyConfig(Settings):
    entry_point: str = Field(pattern=r"^[\w.]+:\w+$")
    params: dict = Field(default_factory=dict)


class CashTerms(Settings):
    etf_symbol: str
    channel: str = "exchange"
    effective: date
    ratio_scope: Literal["local", "all"] = "all"
    ratio_denominator: Literal["nav", "basket_reference", "etf_pre_close"] = "nav"
    redeem_discount: Decimal | None = Field(default=None, ge=0, le=1)
    enforce_redeem_ratio: bool = False


class ArbExecution(Settings):
    initial_cash: PositiveFloat = 10_000_000
    t_plus_etf: Literal[0, 1] = 1
    entry_latency_ns: NonNegativeInt = 2_000_000
    resp_latency_ns: NonNegativeInt = 2_000_000
    cr_latency_ns: NonNegativeInt = 5_000_000
    cr_report_latency_ns: NonNegativeInt = 0
    cash_terms: list[CashTerms] = Field(default_factory=list)
    latency_model: Literal["constant", "lognormal", "empirical"] = "constant"
    latency_path: str | None = None
    jitter_sigma: NonNegativeFloat = 0.0
    jitter_min_ratio: PositiveFloat = 0.5
    exchange_entry_latency_ns: dict[str, NonNegativeInt] = Field(default_factory=dict)
    exchange_resp_latency_ns: dict[str, NonNegativeInt] = Field(default_factory=dict)
    basket_order_spacing_ns: NonNegativeInt = 0
    l2_sweep_fill_ratio: Decimal = Field(default=Decimal("1"), gt=0, le=1)
    max_quote_age_ns: PositiveInt | None = None
    l2_queue_model: Literal["strict", "conservative", "power_prob_3", "optimistic"] = "conservative"
    impact_half_life_ns: NonNegativeInt = 0
    equity_grid_ns: PositiveInt = 1_000_000_000
    settle_at_eod: bool = True
    settle_slippage_bps: Literal[0] = 0
    cross_market_create_cash: bool = True
    cross_market_redeem_cash: bool = True
    allow_created_etf_redeem: bool = False
    single_market_settlement_days: NonNegativeInt = 1
    cross_market_settlement_days: NonNegativeInt = 2
    cash_component_settlement_days: NonNegativeInt = 2
    max_cash_ratio_enforce: bool = True
    fees: dict[str, Decimal] = Field(default_factory=dict)
    seed_positions: dict[str, NonNegativeInt] = Field(default_factory=dict)

    @field_validator("fees")
    @classmethod
    def valid_fees(cls, fees):
        if fees.keys() - {f.name for f in fields(FeeSchedule)} or any(v < 0 for v in fees.values()):
            raise ValueError("Unknown or negative fee")
        return fees


class ArbOutput(Settings):
    dir: str = Field(min_length=1)
    save_orders: bool = True
    save_trades: bool = True
    save_cr_events: bool = True
    save_round_trips: bool = True
    save_cash_attribution: bool = True
    save_cash_ledger: bool = True
    save_equity_curve: bool = True
    save_report: bool = True
    check_iopv: bool = True


class ArbRunConfig(Settings):
    run_name: str | None = None
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    data: ArbData
    strategy: ArbStrategyConfig
    execution: ArbExecution = Field(default_factory=ArbExecution)
    risk: ArbRiskConfig = Field(default_factory=ArbRiskConfig)
    output: ArbOutput

    @field_validator("risk")
    @classmethod
    def valid_risk(cls, risk):
        if (risk.max_unhedged_notional < 0 or not 0 <= risk.max_stale_weight_ratio <= 1
                or risk.max_gross_notional is not None and risk.max_gross_notional < 0
                or risk.stale_ns < 0 or risk.msg_fee < 0 or risk.min_orders_for_cancel_ratio <= 0
                or any(v is not None and v <= 0 for v in (risk.max_msgs_per_sec, risk.max_daily_msgs))
                or risk.max_cancel_ratio is not None and not 0 <= risk.max_cancel_ratio <= 1):
            raise ValueError("Invalid arbitrage risk limits")
        return risk


def _calendar(path, dates):
    table = pq.read_table(path)
    column = "trade_date" if "trade_date" in table.column_names else "date"
    days = sorted({date.fromisoformat(str(row[column])[:10]) for row in table.to_pylist()
                   if row.get("is_open", True) not in (False, "0", "false")})
    if not set(dates).issubset(days):
        raise ValueError("Trading calendar does not include all requested trading dates")

    def due(day, lag):
        index = bisect_left(days, day) + lag
        if index >= len(days):
            raise ValueError(f"Trading calendar does not cover {day} T+{lag}")
        return days[index]

    return due


def _folder(base, data, day):
    symbol = to_wind_code(data.etf_symbol)
    return base / data.basket_dir_template.format(symbol=symbol, ymd=day.strftime("%Y%m%d"),
                                                   date=day.isoformat())


def _read_pcf(root, data, day):
    symbol = to_wind_code(data.etf_symbol)
    pcf = PCFSnapshot.from_dict(json.loads((root / "pcf.json").read_text(encoding="utf-8-sig")))
    if (pcf.trade_date, pcf.etf_symbol) != (day.isoformat(), symbol):
        raise ValueError(f"PCF date or symbol mismatch in {root}")
    return pcf


def _confirmations(root, day, cr, portfolio):
    path = root / "substitution_confirmations.json"
    if not path.is_file():
        return
    apply_opening_confirmations(json.loads(path.read_text(encoding="utf-8-sig"), parse_float=Decimal),
                                day, cr, portfolio)


def apply_opening_confirmations(rows, day, cr, portfolio):
    """Apply a single account's pre-open broker rows for this visible date."""
    for row in rows:
        if row["visible_date"] != day.isoformat():
            raise ValueError("Confirmation file belongs to a different session")
        matches = [i for i in portfolio.pending_settlements if i.kind.endswith("_CASH_SUB")
                   and (i.acceptance_no, i.trade_date, i.symbol, i.etf_symbol, i.direction) ==
                   (row["acceptance_no"], row["trade_date"], row["symbol"], row["etf_symbol"], row["direction"])]
        if len(matches) != 1 or matches[0].shares != row["shares"]:
            raise ValueError("Unmatched substitution confirmation")
        cr.confirm_substitution(portfolio, matches[0].cr_id, row["symbol"], row["amount"],
                                row["visible_date"], row["payment_date"])


def _day(base, data, day, portfolio, cr, strategy, fees, risk, execution, check_iopv, latency):
    root = _folder(base, data, day)
    pcf = _read_pcf(root, data, day)
    terms = [t for t in execution.cash_terms if to_wind_code(t.etf_symbol) == pcf.etf_symbol
             and t.channel == pcf.channel and t.effective <= day]
    if len({t.effective for t in terms}) != len(terms):
        raise ValueError("Ambiguous cash terms")
    term = max(terms, key=lambda t:t.effective, default=None)
    cr.ratio_scope = term.ratio_scope if term else "all"
    cr.ratio_denominator = term.ratio_denominator if term else "nav"
    cr.redeem_discount = term.redeem_discount if term else None
    cr.enforce_redeem_ratio = term.enforce_redeem_ratio if term else False
    snapshots = [] if check_iopv else None
    l3_symbols = set(data.l3_symbols)
    if data.stream_all_l3:
        if (not isinstance(strategy, ResearchArbStrategy) or check_iopv or data.etf_mode != "l3_fifo"
                or data.l3_symbols or set(portfolio.last_marks) - set(pcf.all_symbols())):
            raise ValueError("Streaming requires one stable research basket, ETF FIFO and check_iopv=false")
        l3_symbols = set(pcf.all_symbols())
        events = StreamedBasket(root, pcf, data.feed_latency_ns, data.price_special_orders, strategy.l3_depth)
    else:
        events = load_basket_events(
            root, pcf, etf_mode=data.etf_mode, feed_latency_ns=data.feed_latency_ns,
            price_special_orders=data.price_special_orders, trading_hours_only=data.trading_hours_only,
            iopv_snapshots=snapshots, l3_symbols=l3_symbols, latency_model=latency,
            l3_depth=getattr(strategy, "l3_depth", (10, 10)),
            extra_symbols=set(portfolio.last_marks) - set(pcf.all_symbols()),
        )
    if not events:
        raise ValueError(f"No market events in {root}")
    diffs = []
    if check_iopv:
        stream = sorted((e for e in chain(events, snapshots) if e.kind != "l3_raw"),
                        key=lambda e: e.local_ts)
        diffs = _iopv_diffs(stream, pcf)
    session = ArbSession(
        events, pcf, portfolio, cr, strategy, fees, ArbRiskGuard(risk, execution.seed_positions),
        etf_mode=data.etf_mode, entry_latency_ns=execution.entry_latency_ns,
        resp_latency_ns=execution.resp_latency_ns, cr_latency_ns=execution.cr_latency_ns,
        equity_grid_ns=execution.equity_grid_ns, t_plus_etf=execution.t_plus_etf,
        settle_at_eod=execution.settle_at_eod,
        settle_slippage_bps=Decimal(str(execution.settle_slippage_bps)),
        latency_model=latency, l3_symbols=l3_symbols, l2_sweep_fill_ratio=execution.l2_sweep_fill_ratio,
        max_quote_age_ns=execution.max_quote_age_ns, l2_queue_model=execution.l2_queue_model,
        impact_half_life_ns=execution.impact_half_life_ns,
        cr_report_latency_ns=execution.cr_report_latency_ns,
    )
    if data.stream_all_l3:
        session.run()
        session.coverage = events.coverage
        session.terms = term.model_dump(mode="json") if term else None
        for symbol in l3_symbols:
            item = events.coverage[symbol]
            if (not item["updates"] or item["raw_last_ns"] - item["raw_first_ns"] < data.min_l3_span_ns
                    or data.max_l3_gap_ns and item["max_gap_ns"] > data.max_l3_gap_ns):
                raise ValueError(f"Insufficient L3 coverage for {symbol}")
        return session, diffs, {}
    coverage, raw = {}, {}
    for e in events:
        if e.kind == "l3_raw":
            data_point = raw.setdefault(e.symbol,dict(raw_first_ns=e.exch_ts,raw_last_ns=e.exch_ts,
                                                       max_gap_ns=0,bursts=0))
            last = data_point["raw_last_ns"]
            if (last//10**9+28800)//43200 == (e.exch_ts//10**9+28800)//43200:
                data_point["max_gap_ns"] = max(e.exch_ts-last,data_point["max_gap_ns"])
            data_point.update(raw_last_ns=e.exch_ts,bursts=data_point["bursts"]+1)
            continue
        record = coverage.setdefault(e.symbol, dict(first_ns=e.exch_ts, updates=0,
                                     actual="l3_fifo" if e.kind == "l3_book" else "l2_book"))
        record.update(last_ns=e.exch_ts, updates=record["updates"]+1)
    for s, mode in session.models.items():
        info = coverage.setdefault(s, dict(actual="missing", updates=0))
        info["requested"] = mode
        if mode=="l3_fifo":
            info.update(raw.get(s,{}))
            if (s not in raw or info["actual"] != mode or
                    info["raw_last_ns"]-info["raw_first_ns"] < data.min_l3_span_ns or
                    data.max_l3_gap_ns and info["max_gap_ns"] > data.max_l3_gap_ns):
                raise ValueError(f"Insufficient L3 coverage for {s}")
    session.coverage = coverage
    session.terms = term.model_dump(mode="json") if term else None
    opening = {}
    needed = {s for s, qty in execution.seed_positions.items() if qty}
    if needed:
        for e in events:
            if e.symbol in needed and e.kind != "l3_raw" and e.payload.mark_price > 0:
                opening[e.symbol] = e.payload.mark_price
                needed.remove(e.symbol)
                if not needed:
                    break
        if needed:
            raise ValueError(f"Missing seed marks: {sorted(needed)}")
    session.run()
    return session, diffs, opening


_ORDER_COLUMNS = "ts order_id symbol side price tif qty status tag arrival_ts exchange_ts reason liquidity value fee".split()
_COLUMNS = {
    "orders": _ORDER_COLUMNS,
    "trades": _ORDER_COLUMNS + ["fees"],
    "cr_events": [f.name for f in fields(CREvent) if f.name != "trade_date"] + ["settlements"],
    "round_trips": [f.name for f in fields(RoundTripRecord)],
    "cash_attribution": "asof_net_pnl announcement_pnl trade_date_adjustment unannounced restated_net_pnl".split(),
    "cash_ledger": "cr_id symbol kind due_date paid_on available_delta amount pnl".split(),
    "equity_curve": "ts equity cash available_cash buying_power unhedged_notional gross_notional pending_delta missing_risk_marks".split(),
}
_INTEGERS = set("ts start_ts end_ts order_id qty arrival_ts exchange_ts baskets etf_shares unannounced".split())
_STRINGS = set("trade_date symbol side tif status tag reason liquidity cr_id direction etf_symbol arb_id".split())
_JSON = {"physical_deliveries", "cash_substitutions", "fees", "settlements"}
_INTEGERS.update(("acceptance_no", "residual_qty", "missing_risk_marks"))
_STRINGS.update(("terms_status","paid_on","due_date","kind"))


def _write_table(path, name, rows):
    # Explicit columns preserve sparse report fields and schemas on zero-trade days.
    columns = {}
    for key in ["trade_date", *_COLUMNS[name]]:
        values = [row.get(key) for row in rows]
        if key in _JSON:
            columns[key] = pa.array([json.dumps(v, default=str, sort_keys=True) for v in values], pa.string())
        elif key in _STRINGS:
            columns[key] = pa.array(values, pa.string())
        elif key in _INTEGERS:
            columns[key] = pa.array(values, pa.int64())
        else:
            columns[key] = pa.array(values) if any(v is not None for v in values) else pa.array(values, pa.decimal128(38, 12))
    pq.write_table(pa.table(columns), path / f"{name}.parquet")


def _save(base, output, tables, summary):
    root = (base / output.dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    target = root / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + uuid4().hex[:8])
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "run"
        stage.mkdir()
        for name, rows in tables.items():
            if getattr(output, "save_" + name):
                _write_table(stage, name, rows)
        if output.save_report:
            report = build_arb_report_md(summary, tables["round_trips"])
            (stage / "report.md").write_text(report, encoding="utf-8")
        (stage / "summary.json").write_text(
            json.dumps(summary, default=float, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8",
        )
        stage.rename(target)
    return target


def run_arb(config_path: Path | str) -> Path:
    path = Path(config_path).resolve()
    base = path.parent
    cfg = ArbRunConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8-sig")))
    # Preserve deterministic legacy strategies without reseeding the caller's streams.
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        return _run(base, cfg)
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def _run(base, cfg):
    encoded = json.dumps(cfg.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    data, exe = cfg.data, cfg.execution
    strategy = load_arb_strategy(cfg.strategy.model_dump())
    research = isinstance(strategy, ResearchArbStrategy)
    if research:
        strategy.validate_run(data, exe)
    latency = ArbLatencyModel(ArbLatencyConfig(
        model=exe.latency_model, seed=cfg.seed,
        latency_path=str(base / exe.latency_path) if exe.latency_path else None,
        feed_latency_ns=data.feed_latency_ns, exchange_feed_latency_ns=data.exchange_feed_latency_ns,
        entry_latency_ns=exe.entry_latency_ns, exchange_entry_latency_ns=exe.exchange_entry_latency_ns,
        resp_latency_ns=exe.resp_latency_ns, exchange_resp_latency_ns=exe.exchange_resp_latency_ns,
        cr_latency_ns=exe.cr_latency_ns, basket_order_spacing_ns=exe.basket_order_spacing_ns,
        jitter_sigma=exe.jitter_sigma, jitter_min_ratio=exe.jitter_min_ratio,
    ))
    if set(data.dates).intersection(data.settlement_dates) or any(d <= data.dates[0] for d in data.settlement_dates):
        raise ValueError("Settlement-only dates must follow the first session and not overlap trading dates")
    timeline = sorted(data.dates + data.settlement_dates)
    calendar = _calendar(base / data.trading_calendar_path, timeline) if data.trading_calendar_path else None
    hashes = {}

    def fingerprint(path):
        if path.is_file():
            with path.open("rb") as stream:
                hashes[str(path)] = file_digest(stream, "sha256").hexdigest()

    for source in (data.trading_calendar_path, exe.latency_path):
        if source:
            fingerprint(base / source)
    for source in Path(__file__).parent.glob("*.py"):
        fingerprint(source)
    if research:
        for module in ("fifo.py", "exchanges.py"):
            fingerprint(Path(__file__).parent.parent / module)
    cross_cash = getattr(strategy, "cross_market_cash", True)
    cr = CreationRedemptionEngine(
        cross_market_create_cash=exe.cross_market_create_cash and cross_cash,
        cross_market_redeem_cash=exe.cross_market_redeem_cash and cross_cash,
        allow_created_etf_redeem=exe.allow_created_etf_redeem,
        single_market_settlement_days=exe.single_market_settlement_days,
        cross_market_settlement_days=exe.cross_market_settlement_days,
        cash_component_settlement_days=exe.cash_component_settlement_days,
        max_cash_ratio_enforce=exe.max_cash_ratio_enforce, settlement_date=calendar,
    )
    fees = FeeSchedule(**exe.fees)
    portfolio = MultiAssetPortfolio(exe.initial_cash)
    for symbol, qty in exe.seed_positions.items():
        portfolio.seed_position(symbol, qty)
    tables = {name: [] for name in _COLUMNS}
    logs, daily, diffs = [], [], []
    initial = previous = high = None
    drawdown, trough, trough_ns = ZERO, None, None
    peak_gross = peak_net = ZERO

    def observe(value, day, ts=None):
        nonlocal high, drawdown, trough, trough_ns
        high = max(high, value)
        if high-value > high*drawdown:
            drawdown, trough, trough_ns = (high-value)/high,day.isoformat(),ts

    for day in timeline:
        # Pay already-known obligations even when the caller skipped that day.
        # Never read announcements or marks outside the explicitly selected dates.
        if daily and exe.settle_at_eod:
            due = {dt for item in portfolio.pending_settlements if not item.settled
                   for dt in (item.settle_date, item.payment_due) if dt and
                   daily[-1]["trade_date"] < dt < day.isoformat()}
            for dt in sorted(due):
                payments = cr.settle_end_of_day(portfolio,None,{},dt)
                if payments:
                    portfolio.check_invariants()
                    equity = portfolio.total_equity(marks)
                    observe(equity,date.fromisoformat(dt))
                    daily.append(dict(trade_date=dt,settlement_only=True,pcf_loaded=False,
                        equity=equity,net_pnl=equity-previous,daily_return=None,orders=0,trades=0,
                        available_cash=portfolio.cash_available,funding_shortfall=portfolio.funding_shortfall,
                        cr_count=0,settlements=len(payments)))
                    previous = equity
        portfolio.rollover_day()
        root = _folder(base, data, day)
        for name in ("pcf.json", "substitution_confirmations.json"):
            fingerprint(root / name)
        if research and strategy.manager:
            if (root / "substitution_confirmations.json").exists():
                raise ValueError("Cannot mix modeled and broker confirmations")
            fingerprint(root / "buyback.json")
            strategy.manager.opening(day, portfolio, root / "buyback.json", calendar)
        else:
            _confirmations(root, day, cr, portfolio)
        if day in data.settlement_dates:
            # Explicit clearing-only day. No order callbacks or fabricated quotes.
            pcf = _read_pcf(root, data, day) if (root / "pcf.json").is_file() else None
            if pcf:
                cr.apply_pcf(portfolio, pcf)
            payments = (cr.settle_end_of_day(portfolio, pcf, {}, day.isoformat())
                        if exe.settle_at_eod else [])
            portfolio.check_invariants()
            equity = portfolio.total_equity(marks)
            observe(equity,day)
            daily.append(dict(trade_date=day.isoformat(), settlement_only=True, pcf_loaded=bool(pcf),
                              equity=equity, net_pnl=equity-previous, daily_return=None,
                              available_cash=portfolio.cash_available, funding_shortfall=portfolio.funding_shortfall,
                              orders=0, trades=0, cr_count=0, settlements=len(payments)))
            previous = equity
            continue
        if research:
            fingerprint(root / "research.json")
            strategy.load_day(root / "research.json")
        for name in ("basket_quotes","etf_order","etf_trade","stock_order","stock_trade"):
            fingerprint(root / (name+".parquet"))
        session, samples, opening = _day(base, data, day, portfolio, cr, strategy, fees, cfg.risk,
                                         exe, cfg.output.check_iopv, latency)
        if initial is None:
            initial = previous = high = portfolio.initial_cash + sum(exe.seed_positions[s] * p for s, p in opening.items())
        for point in session.equity_curve:
            observe(point["equity"],day,point["ts"])
            peak_gross = max(peak_gross,point["gross_notional"])
            peak_net = max(peak_net,point["unhedged_notional"])
        marks = portfolio.last_marks.copy()
        required = {s for s,b in portfolio.positions.items() if b.total()}
        required.update(i.symbol for i in portfolio.pending_settlements
                        if not i.settled and i.kind.endswith("_CASH_SUB") and i.announced_amount is None)
        stale_marks = sorted(required - session.market.marks().keys())
        equity = portfolio.total_equity(marks)
        daily.append(dict(trade_date=day.isoformat(), equity=equity, net_pnl=equity - previous,
                          settlement_only=False, stale_marks=stale_marks, coverage=session.coverage,
                          cash_terms=session.terms, funding_shortfall=portfolio.funding_shortfall,
                          available_cash=portfolio.cash_available, cash_frozen_component=portfolio.cash_frozen_component,
                          daily_return=equity / previous - 1 if previous else None,
                          closing_inventory={s:b.total() for s,b in portfolio.positions.items() if b.total()},
                          overnight_gross=session.equity_curve[-1]["gross_notional"],
                          pending_delta=session.equity_curve[-1]["pending_delta"],
                          trades=len(session.trades_log), orders=session.risk_guard.orders,
                          settlements=len(session.settlements_log),
                          cr_count=sum(e.status == "ACCEPTED" for e in session.cr_events_log),
                          compliance=session.risk_guard.compliance_metrics()))
        if research:
            daily[-1]["research"] = strategy.diagnostics()
        previous = equity
        diffs.extend(samples)
        for name, rows in (("orders", session.orders_log), ("trades", session.trades_log),
                           ("equity_curve", session.equity_curve)):
            if getattr(cfg.output, "save_" + name):
                tables[name].extend(dict(row, trade_date=day.isoformat()) for row in rows)
        logs.append((day.isoformat(), session.orders_log, session.trades_log, session.cr_events_log,
                     dict(getattr(strategy, "round_triggers", {}))))
        del session

    # Revalue every original round with the final account's settled obligations and marks.
    symbol = to_wind_code(data.etf_symbol)
    pending = {}
    for item in portfolio.pending_settlements:
        pending.setdefault(item.cr_id, []).append(dict(asdict(item), status=item.status))
    tables["cash_attribution"] = cash_attribution(daily, portfolio.pending_settlements)
    tables["cash_ledger"] = portfolio.cash_ledger
    for day, orders, trades, events, triggers in logs:
        rows = _analyze(orders, trades, events, symbol, portfolio, marks, cfg.risk.msg_fee, triggers)
        tables["round_trips"].extend(dict(row, trade_date=day) for row in rows)
        tables["cr_events"].extend(dict(asdict(e), settlements=pending.get(e.cr_id, [])) for e in events)
    accepted = [e for e in tables["cr_events"] if e["status"] == "ACCEPTED"]
    residual = {s: b.total() - exe.seed_positions.get(s, 0) for s, b in portfolio.positions.items()}
    seed_pnl = sum((qty * marks[s] for s, qty in exe.seed_positions.items() if qty), ZERO) - (initial - portfolio.initial_cash)
    net = equity - initial
    round_pnl = sum((row["net_pnl"] for row in tables["round_trips"]), ZERO)
    diff = net - round_pnl - seed_pnl
    fee_keys = ("commission", "transfer_fee", "stamp_duty", "create_fee", "redeem_fee", "message")
    outstanding = [i for i in portfolio.pending_settlements if not i.settled]
    continuous = bool(calendar) and all(calendar(d,1) == e for d,e in zip(data.dates, data.dates[1:]))
    tagged = [r for r in tables["round_trips"] if r["arb_id"]!="__UNATTRIBUTED__"]
    untagged = [r for r in tables["round_trips"] if r["arb_id"]=="__UNATTRIBUTED__"]
    checks = not (diff or untagged or outstanding or portfolio.peak_shortfall or
        any(d.get("stale_marks") for d in daily) or any(e["terms_status"] in ("MISMATCH","UNVERIFIED")
                                                     for e in tables["cr_events"]))
    if research:
        checks = checks and not any(residual.values()) and all(
            d["research"]["counts"].get("minutes") and d["research"]["end_state"] == "IDLE"
            for d in daily if not d.get("settlement_only")
        )
    annualize = (checks and continuous and not data.settlement_dates and len(data.dates) >= 252
                 and all(d["equity"]>0 for d in daily))
    summary = dict(
        run_name=cfg.run_name, config_hash=sha256(encoded.encode()).hexdigest(), etf_symbol=symbol,
        trading_days=len(data.dates), daily=daily, initial_equity=initial, final_equity=equity, net_pnl=net,
        source_sha256=hashes, settlement_days=len(daily)-len(data.dates),
        research_checks_passed=checks, execution_assumptions=exe.model_dump(mode="json"),
        calendar_basis="exchange" if calendar else "weekday_fallback",
        peak_gross_notional=peak_gross,peak_net_notional=peak_net,
        max_drawdown=drawdown,drawdown_day=trough,drawdown_ts=trough_ns,
        unattributed_pnl=sum((r["net_pnl"] for r in untagged),ZERO),
        total_return=net / initial, annualized_return=float(equity / initial) ** (252 / len(data.dates)) - 1
        if annualize else None, orders=sum(d["orders"] for d in daily), trades=portfolio.trade_count,
        day_win_rate=sum(d["net_pnl"] > 0 for d in daily if not d["settlement_only"])/len(data.dates),
        round_win_rate=sum(r["net_pnl"] > 0 for r in tagged)/len(tagged) if tagged else None,
        worst_day=min(d["net_pnl"] for d in daily), peak_cash_used=portfolio.peak_cash_used,
        funding_shortfall=portfolio.funding_shortfall, peak_shortfall=portfolio.peak_shortfall,
        pending_substitutions=sum(i.kind.endswith("_CASH_SUB") for i in outstanding),
        unconfirmed_substitutions=sum(i.kind.endswith("_CASH_SUB") and i.announced_amount is None for i in outstanding),
        pending_receivables=sum(max(ZERO,i.signed_value(marks)-(i.advance if i.advanced_on else ZERO)) for i in outstanding),
        pending_payables=sum(max(ZERO,(i.advance if i.advanced_on else ZERO)-i.signed_value(marks)) for i in outstanding),
        frozen_sub_deposit=portfolio.cash_frozen_sub_deposit, frozen_fixed=portfolio.cash_frozen_fixed,
        fees={key: portfolio.fees[key] for key in fee_keys}, fees_and_tax=sum(portfolio.fees.values(), ZERO),
        cr_count=len(accepted), creates=sum(e["direction"] == "CREATE" for e in accepted),
        redeems=sum(e["direction"] == "REDEEM" for e in accepted),
        cr_rejected=len(tables["cr_events"]) - len(accepted),
        settlements=sum(i.settled for i in portfolio.pending_settlements),
        payment_events=len(portfolio.cash_ledger), settlement_pnl=portfolio.realized_settlement_pnl,
        pending_settlements=sum(not item.settled for item in portfolio.pending_settlements),
        cash_component_basis="estimate_until_publication",
        unannounced_components=sum(r["unannounced"] for r in tables["cash_attribution"]),
        cash_frozen_component=portfolio.cash_frozen_component, available_cash=portfolio.cash_available,
        pending_net_value=portfolio.pending_net_value(marks),
        known_topups=portfolio.known_topups,buying_power=portfolio.buying_power,
        credit_used=ZERO,withdrawable_cash=None,
        residual_positions={s: qty for s, qty in residual.items() if qty},
        iopv_stats=_iopv_stats(diffs) if cfg.output.check_iopv else None,
        rounds=len(tagged), round_pnl=round_pnl, seed_position_pnl=seed_pnl,
        reconciliation_diff=diff, reconciliation_passed=diff == 0,
    )
    if research:
        summary["research_variant"] = cfg.strategy.model_dump(mode="json")
        summary["settlement_source"] = "scenario" if strategy.manager else "broker_or_pending"
        if strategy.manager:
            summary["modeled_confirmations"] = strategy.manager.records
    if diff:
        raise ArithmeticError(f"Unreconciled strategy PnL: {diff}")
    return _save(base, cfg.output, tables, summary)
