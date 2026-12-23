"""One trading day with separate exchange, local market and report clocks."""

from copy import deepcopy
from dataclasses import dataclass, replace
from decimal import Decimal
from heapq import heappop, heappush
from itertools import count
from types import MappingProxyType

from hft_platform.ledger import dec

from .cr_engine import CREvent, CreationRedemptionEngine, SettlementResult
from .feed import MarketEvent, MarketView, exchange_open
from .latency import ArbLatencyConfig, ArbLatencyModel
from .matcher import HybridMatcher, LiveOrder
from .pcf import PCFSnapshot
from .portfolio import ZERO, FeeSchedule, MultiAssetPortfolio
from .risk import ArbRiskGuard
from .stream_l3 import StreamedBasket


@dataclass(frozen=True)
class AssetOrderIntent:
    symbol: str
    side: str
    price: Decimal | float
    qty: int
    tif: str = "IOC"
    tag: str = ""


@dataclass(frozen=True)
class BasketOrderIntent:
    orders: tuple[AssetOrderIntent, ...]
    basket_id: str = ""
    tag: str = ""


@dataclass(frozen=True)
class CreateIntent:
    etf_symbol: str
    baskets: int
    allow_cash_sub: bool = True
    tag: str = ""


@dataclass(frozen=True)
class RedeemIntent:
    etf_symbol: str
    baskets: int
    tag: str = ""


@dataclass(frozen=True)
class CancelOrder:
    order_id: int


@dataclass(frozen=True)
class ArbContext:
    now: int
    trade_date: str
    pcf: PCFSnapshot
    market: MarketView
    portfolio: MultiAssetPortfolio
    working_orders: dict[int, LiveOrder]
    unhedged_notional: Decimal
    fee_schedule: FeeSchedule = FeeSchedule()
    cross_market_create_cash: bool = True
    cross_market_redeem_cash: bool = True
    max_cash_ratio_enforce: bool = True
    t_plus_etf: int = 1
    ratio_scope: str = "all"
    enforce_redeem_ratio: bool = False
    ratio_denominator: str = "nav"


@dataclass(frozen=True)
class _CashView:
    buying_power: Decimal
    calc_trade_fee = staticmethod(MultiAssetPortfolio.calc_trade_fee)


@dataclass(frozen=True)
class _QuoteContext:
    """Opt-in restricted callbacks. No mutable positions or settlement rows."""
    now: int
    pcf: PCFSnapshot
    market: MarketView
    portfolio: _CashView
    fee_schedule: FeeSchedule
    cross_market_create_cash: bool
    cross_market_redeem_cash: bool
    max_cash_ratio_enforce: bool
    ratio_scope: str
    enforce_redeem_ratio: bool
    ratio_denominator: str


class BaseArbStrategy:
    """Callbacks return one intent, an iterable of intents, or None."""

    def on_init(self, ctx):
        pass

    def on_market(self, ctx, event):
        pass

    def on_timer(self, ctx, ts):
        pass

    def on_order_event(self, ctx, event):
        pass

    def on_cr_event(self, ctx, event):
        pass


class _OrderEvent(dict):
    """Mapping like the single-asset order log, also supporting event.status."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


_EXCHANGE, _ARRIVAL, _CANCEL, _CR_ARRIVAL, _CONFIRM, _REPORT, _LOCAL, _TIMER, _DECISION, _FINISH = range(10)


class ArbSession:
    def __init__(
        self, events: list[MarketEvent], pcf: PCFSnapshot, portfolio: MultiAssetPortfolio,
        cr_engine: CreationRedemptionEngine, strategy: BaseArbStrategy,
        fee_schedule: FeeSchedule, risk_guard: ArbRiskGuard, etf_mode: str = "l2_book",
        entry_latency_ns: int = 2_000_000, resp_latency_ns: int = 2_000_000,
        cr_latency_ns: int = 5_000_000, equity_grid_ns: int = 1_000_000_000,
        t_plus_etf: int = 1, settle_at_eod: bool = True, settle_slippage_bps: Decimal = ZERO,
        latency_model: ArbLatencyModel | None = None,
        l3_symbols: set[str] | tuple[str, ...] | None = None,
        l2_sweep_fill_ratio: Decimal = Decimal("1"), max_quote_age_ns: int | None = None,
        l2_queue_model: str = "conservative", impact_half_life_ns: int = 0,
        cr_report_latency_ns: int = 0,
    ):
        if min(entry_latency_ns, resp_latency_ns, cr_latency_ns) < 0 or equity_grid_ns <= 0:
            raise ValueError("Invalid latency or equity grid")
        if isinstance(events, StreamedBasket):
            self.events = events
            self.now, self.end = events.first, events.end
        else:
            if any(e.local_ts < e.exch_ts for e in events):
                raise ValueError("Market data arrived before exchange timestamp")
            self.events = sorted(events, key=lambda e: (e.exch_ts, e.symbol))
            self.now = self.events[0].exch_ts if events else 0
            self.end = max((e.local_ts for e in events), default=self.now)
        self.pcf, self.portfolio, self.cr_engine = pcf, portfolio, cr_engine
        # Legacy snapshots lack a verified economic date for the published actual.
        self._decision_pcf = pcf if pcf.pre_date else replace(pcf, actual_cash_component=None)
        self.strategy, self.fee_schedule, self.risk_guard = strategy, fee_schedule, risk_guard
        self.entry_latency_ns, self.resp_latency_ns = entry_latency_ns, resp_latency_ns
        self.cr_latency_ns, self.equity_grid_ns = cr_latency_ns, equity_grid_ns
        if cr_report_latency_ns < 0:
            raise ValueError("Negative confirmation latency")
        self.cr_report_latency_ns = cr_report_latency_ns
        self.latency_model = latency_model or ArbLatencyModel(ArbLatencyConfig(
            entry_latency_ns=entry_latency_ns, resp_latency_ns=resp_latency_ns,
            cr_latency_ns=cr_latency_ns,
        ))
        self._last_report_ts: dict[int, int] = {}
        self.t_plus_etf = t_plus_etf
        self.settle_at_eod, self.settle_slippage_bps = settle_at_eod, settle_slippage_bps
        self.market = MarketView()
        self.matcher = HybridMatcher(
            pcf.etf_symbol, etf_mode, l3_symbols=l3_symbols,
            l2_sweep_fill_ratio=l2_sweep_fill_ratio, max_quote_age_ns=max_quote_age_ns,
            l2_queue_model=l2_queue_model, impact_half_life_ns=impact_half_life_ns,
        )
        self.symbols = set(pcf.all_symbols())
        self.symbols.update(s for s, b in portfolio.positions.items() if b.total())
        self.models = {s: "l3_fifo" if s in self.matcher.l3_symbols else "l2_book" for s in self.symbols}
        self.working_orders: dict[int, LiveOrder] = {}
        self.orders_log: list[dict] = []
        self.trades_log: list[dict] = []
        self.cr_events_log: list[CREvent] = []
        self.settlements_log: list[SettlementResult] = []
        self.equity_curve: list[dict] = []
        self._queue = []
        self._seq = count()
        self._ids = count(1)
        self._ended = False

    def _push(self, ts, priority, data=None):
        heappush(self._queue, (ts, priority, next(self._seq), data))

    def _exposure(self):
        return self.risk_guard.signed_notional(self.portfolio, self.pcf, self.market)

    def _account_view(self):
        return deepcopy(self.portfolio)

    def _callback(self, method, *args):
        if getattr(method, "__func__", None) is getattr(BaseArbStrategy, method.__name__, False):
            return
        # Never expose the exchange's LiveOrder or mutable account to a callback.
        market = MarketView()
        market.books = MappingProxyType(self.market.books.copy())
        cr = self.cr_engine
        if (getattr(self.strategy, "quote_context", False)
                and method.__name__ in ("on_market", "on_decision")):
            ctx = _QuoteContext(self.now, self._decision_pcf, market, _CashView(self.portfolio.buying_power),
                                self.fee_schedule, cr.cross_market_create_cash, cr.cross_market_redeem_cash,
                                cr.max_cash_ratio_enforce, cr.ratio_scope, cr.enforce_redeem_ratio,
                                cr.ratio_denominator)
        else:
            ctx = ArbContext(self.now, self.pcf.trade_date, self._decision_pcf, market, self._account_view(),
                             MappingProxyType({i: replace(o) for i, o in self.working_orders.items()}),
                             abs(self._exposure()), self.fee_schedule,
                             cr.cross_market_create_cash, cr.cross_market_redeem_cash,
                             cr.max_cash_ratio_enforce, self.t_plus_etf,
                             cr.ratio_scope, cr.enforce_redeem_ratio, cr.ratio_denominator)
        intents = method(ctx, *args)
        if intents is None or self._ended:
            return
        if isinstance(intents, (AssetOrderIntent, BasketOrderIntent, CancelOrder,
                                CreateIntent, RedeemIntent)):
            intents = (intents,)
        for intent in intents:
            if isinstance(intent, BasketOrderIntent):
                reason = self._preflight(intent.orders)
                for index, leg in enumerate(intent.orders):
                    self._submit(replace(leg, tag=leg.tag or intent.tag or intent.basket_id),
                                 burst_index=index, checked=True, reason=reason)
            elif isinstance(intent, AssetOrderIntent):
                self._submit(intent)
            elif isinstance(intent, CancelOrder):
                order = self.working_orders.get(intent.order_id)
                if order and not order.pulling:
                    reason = self.risk_guard.check_messages(self.now, cancel=True)
                    if reason:
                        self._log(order, "CANCEL_REJECTED", order.remaining, reason=reason)
                        continue
                    order.pulling = True
                    self.risk_guard.record_message(self.now, cancel=True)
                    self._log(order, "PENDING_CANCEL", order.remaining)
                    delay = self.latency_model.entry_delay(order.symbol, self.now)
                    self._push(max(order.arrival_ts, self.now + delay), _CANCEL, order.order_id)
            elif isinstance(intent, (CreateIntent, RedeemIntent)):
                delay = self.latency_model.cr_delay(intent.etf_symbol, self.now)
                self._push(self.now + delay, _CR_ARRIVAL, intent)
            else:
                raise TypeError(f"Unsupported arbitrage intent {intent!r}")

    def _log(self, order, status, qty, **extra):
        row = _OrderEvent(ts=self.now, order_id=order.order_id, symbol=order.symbol,
                          side=order.side, price=order.price, tif=order.tif, qty=qty,
                          status=status, tag=order.tag, arrival_ts=order.arrival_ts, **extra)
        self.orders_log.append(row)
        return row

    def _reducing(self, order):
        net = self._exposure()
        if not net or (order.side == "BUY") == (net > 0):
            return False
        # Discount outstanding hedges so several orders cannot all claim the same offset.
        def value(o):
            book = self.market.get(o.symbol)
            return o.remaining * ((book.mark_price if book else ZERO) or o.price)

        pending = sum((value(o) for o in self.working_orders.values() if o.side == order.side), ZERO)
        return value(order) < 2 * (abs(net) - pending)

    def _preflight(self, legs):
        if not legs:
            return
        guard = self.risk_guard
        if reason := guard.check_messages(self.now, len(legs)):
            return reason
        p = self.portfolio
        remaining = {}
        required = self._message_fee() + guard.config.msg_fee * len(legs)
        for leg in legs:
            symbol = leg.symbol
            if symbol not in self.symbols:
                return "unknown_symbol"
            etf = symbol == self.pcf.etf_symbol
            if symbol not in remaining:
                remaining[symbol] = p._free_sellable(symbol, etf, self.t_plus_etf if etf else 1)
            reason = self.matcher.validate_against_book(self.market.get(symbol), etf, leg.side,
                leg.price, leg.qty, leg.tif, remaining[symbol])
            if reason:
                return reason
            value = dec(leg.price) * leg.qty
            fee = p.calc_trade_fee(symbol, etf, leg.side, value, self.fee_schedule)["total"]
            if leg.side == "SELL":
                remaining[symbol] -= leg.qty
            required += value + fee if leg.side == "BUY" else max(ZERO, fee - value)
        if required > p.buying_power:
            return "insufficient_cash_or_position"
        if reason := guard.check_budget(p, self.market, [*self.working_orders.values(), *legs]):
            return reason
        c = guard.config
        if self.market.stale_weight_ratio(self.pcf, self.now, c.stale_ns) > c.max_stale_weight_ratio:
            if not all(self._reducing(LiveOrder(0, l.symbol, l.symbol == self.pcf.etf_symbol,
                                                l.side, l.price, l.qty)) for l in legs):
                return "stale_weight_ratio"

    def _submit(self, intent, burst_index=0, checked=False, reason=None):
        symbol = intent.symbol
        etf = symbol == self.pcf.etf_symbol
        delay = self.latency_model.entry_delay(symbol, self.now, burst_index=burst_index)
        order = LiveOrder(next(self._ids), symbol, etf, intent.side, dec(intent.price),
                          intent.qty, tif=intent.tif, tag=intent.tag,
                          arrival_ts=self.now + delay)
        t_plus = self.t_plus_etf if etf else 1
        if not checked:
            reason = self._preflight((intent,))
        if not reason and not self.portfolio.reserve_order(
            order.order_id, symbol, etf, order.side, order.price, order.qty, self.fee_schedule, t_plus
        ):
            reason = "insufficient_cash_or_position"
        if reason:
            order.arrival_ts = 0
            row = self._log(order, "REJECTED", order.qty, reason=reason)
            self._push(self.now, _REPORT, row)
            return
        self.risk_guard.record_message(self.now)
        self.working_orders[order.order_id] = order
        self._log(order, "PENDING_NEW", order.qty)
        self._push(order.arrival_ts, _ARRIVAL, replace(order))

    def _send_report(self, oid, status, qty, fill=None, reason=""):
        delay = self.latency_model.resp_delay(self.working_orders[oid].symbol, self.now)
        report_ts = max(self._last_report_ts.get(oid, 0), self.now + delay)
        self._last_report_ts[oid] = report_ts
        # Equal timestamps retain exchange order through the heap sequence number.
        self._push(report_ts, _REPORT, (oid, status, qty, self.now, fill, reason))

    def _arrival(self, order):
        status, fills = self.matcher.on_order_arrival(order, self.now)
        if status != "REJECTED":
            self._send_report(order.order_id, "ACCEPTED", order.qty)
        for fill in fills:
            self._send_report(fill.order_id, fill.status, fill.qty, fill)
        if status in ("CANCELLED", "REJECTED"):
            reason = order.reject_reason
            if status == "REJECTED" and not reason:
                book = self.matcher.books.get(order.symbol)
                reason = ("no_book" if not book else "suspended" if book.is_suspended
                          else "post_only_cross" if order.tif == "GTX" else "exchange_reject")
            self._send_report(order.order_id, status, order.remaining, reason=reason)

    def _report(self, data):
        if isinstance(data, CREvent):
            self._callback(self.strategy.on_cr_event, deepcopy(data))
            return
        if isinstance(data, _OrderEvent):
            self._callback(self.strategy.on_order_event, _OrderEvent(data))
            return
        oid, status, qty, exchange_ts, fill, reason = data
        order = self.working_orders[oid]
        order.status = status
        if status == "CANCEL_REJECTED":
            order.pulling = False
        if fill:
            value, fees = self.portfolio.apply_fill(
                order.symbol, order.is_etf, order.side, fill.price, qty,
                self.fee_schedule, order_id=oid,
            )
            order.remaining -= qty
            self.risk_guard.fills += 1
        if status in ("FILLED", "CANCELLED", "REJECTED"):
            self.portfolio.release_order(oid)
            del self.working_orders[oid]
        else:
            order.working = order.tif != "IOC"
        row = self._log(order, status, qty, exchange_ts=exchange_ts, reason=reason)
        if fill:
            row.update(price=fill.price, liquidity=fill.liquidity, value=value, fee=fees["total"])
            self.trades_log.append(dict(row, fees=fees))
        self._callback(self.strategy.on_order_event, _OrderEvent(row))

    def _cr_arrival(self, intent):
        # Check exchange phase on arrival. Securities become usable at confirmation.
        if self.cr_report_latency_ns:
            self._push(self.now + self.cr_report_latency_ns, _CONFIRM, (intent, self.now))
        else:
            self._confirm(intent, self.now)

    def _confirm(self, intent, arrival):
        creating = isinstance(intent, CreateIntent)
        if intent.etf_symbol != self.pcf.etf_symbol or not exchange_open(arrival):
            event = self.cr_engine._event(self.pcf, intent.baskets, self.now,
                                          "CREATE" if creating else "REDEEM")
            event.etf_symbol = intent.etf_symbol
            event.reject("wrong_etf" if intent.etf_symbol != self.pcf.etf_symbol else "outside_continuous")
        else:
            planned = deepcopy(self.portfolio)
            args = (planned, self.pcf, intent.baskets, self.market.references(),
                    self.now, self.fee_schedule)
            event = (self.cr_engine.create(*args, allow_cash_sub=intent.allow_cash_sub)
                     if creating else self.cr_engine.redeem(*args))
            if event.status == "ACCEPTED":
                reason = self.risk_guard.check_budget(planned, self.market, self.working_orders.values(),
                    before=self.risk_guard.exposures(self.portfolio, self.market))
                if reason or planned.buying_power < self._message_fee():
                    event.status, event.acceptance_no = "REJECTED", 0
                    event.reject(reason or "insufficient_cash")
                else:
                    self.portfolio.__dict__.update(vars(planned))
        event.tag = intent.tag
        event.arrival_ts = arrival
        self.cr_events_log.append(event)
        self._push(self.now, _REPORT, event)

    def _message_fee(self):
        guard = self.risk_guard
        return (guard.orders + guard.cancels) * guard.config.msg_fee

    def _sample(self, final=False):
        marks = {**self.portfolio.last_marks, **self.market.marks()}
        # An initial inventory can arrive before its first local quote.
        if any(b.total() and s not in marks for s, b in self.portfolio.positions.items()):
            if final:
                raise ValueError("Missing final mark for open position")
            return
        fee = ZERO if final else self._message_fee()
        net, gross, pending, missing = self.risk_guard.exposures(self.portfolio, self.market)
        row = dict(ts=self.now, equity=self.portfolio.total_equity(marks) - fee,
                   gross_notional=gross, pending_delta=pending, missing_risk_marks=len(missing),
                   cash=self.portfolio.total_cash() - fee,
                   available_cash=self.portfolio.cash_available - fee,
                   buying_power=max(ZERO,self.portfolio.buying_power - fee),
                   unhedged_notional=abs(net))
        if self.equity_curve and self.equity_curve[-1]["ts"] == self.now:
            self.equity_curve[-1] = row
        else:
            self.equity_curve.append(row)

    def _finish(self):
        self._ended = True
        for oid, order in list(self.matcher.working.items()):
            self.matcher.on_cancel_arrival(oid, self.now, expire=True)
            self._send_report(oid, "CANCELLED", order.remaining, reason="end_of_day")
        if self._queue:
            return
        fee = self._message_fee()
        if fee:
            self.portfolio.cash_available -= fee
            self.portfolio.track_cash()
            self.portfolio.fees["message"] += fee
        if self.settle_at_eod:
            self.settlements_log = self.cr_engine.settle_end_of_day(
                self.portfolio, self.pcf, self.market.marks(), self.pcf.trade_date,
                self.settle_slippage_bps,
            )
        self._sample(final=True)
        self.portfolio.last_marks.update(self.market.marks())
        self.portfolio.check_invariants()

    def run(self):
        if self._ended:
            raise RuntimeError("Session already finished")
        # Daily PCFs are modeled as visible before the first strategy callback.
        self.cr_engine.apply_pcf(self.portfolio, self.pcf)
        self._callback(self.strategy.on_init)
        # Only the next exchange event and outstanding deliveries need heap space.
        stream = (self.events.events(self.matcher) if isinstance(self.events, StreamedBasket)
                  else iter(self.events))
        if first := next(stream, None):
            self._push(first.exch_ts, _EXCHANGE, first)
            self._push(self.now, _TIMER)
            grid = getattr(self.strategy, "decision_grid_ns", None)
            if grid is not None:
                if type(grid) is not int or grid <= 0:
                    raise ValueError("Invalid decision grid")
                first_tick = -(-self.now // grid) * grid
                if first_tick <= self.end:
                    self._push(first_tick, _DECISION)
        self._push(self.end, _FINISH)
        while self._queue:
            self.now, kind, _, data = heappop(self._queue)
            if kind == _EXCHANGE:
                for fill in self.matcher.on_market_exchange(data):
                    self._send_report(fill.order_id, fill.status, fill.qty, fill)
                if data.kind != "l3_raw":
                    self._push(data.local_ts, _LOCAL, data)
                if following := next(stream, None):
                    self._push(following.exch_ts, _EXCHANGE, following)
            elif kind == _ARRIVAL:
                self._arrival(data)
            elif kind == _CANCEL:
                resting = self.matcher.working.get(data)
                if resting and not exchange_open(self.now):
                    self._send_report(data, "CANCEL_REJECTED", resting.remaining, reason="outside_continuous")
                elif self.matcher.on_cancel_arrival(data, self.now):
                    # A fill may already have reduced the exchange balance in flight.
                    self._send_report(data, "CANCELLED", resting.remaining)
            elif kind == _CR_ARRIVAL:
                self._cr_arrival(data)
            elif kind == _CONFIRM:
                self._confirm(*data)
            elif kind == _REPORT:
                self._report(data)
            elif kind == _LOCAL:
                self.market.update(data.payload)
                self._callback(self.strategy.on_market, data)
            elif kind == _TIMER:
                self._sample()
                self._callback(self.strategy.on_timer, self.now)
                if self.now + self.equity_grid_ns <= self.end:
                    self._push(self.now + self.equity_grid_ns, _TIMER)
            elif kind == _DECISION:
                self._callback(self.strategy.on_decision, self.now)
                if self.now + grid <= self.end:
                    self._push(self.now + grid, _DECISION)
            elif kind == _FINISH:
                # Last-tick submissions (including a chain of CR callbacks) must drain.
                if self._queue:
                    self._push(max(item[0] for item in self._queue), _FINISH)
                else:
                    self._finish()
                    if self._queue:
                        self._push(self._queue[0][0], _FINISH)
        return self

    def summary_dict(self):
        return dict(trade_date=self.pcf.trade_date, etf_symbol=self.pcf.etf_symbol,
                    orders=self.risk_guard.orders, trades=len(self.trades_log),
                    cr_count=sum(e.status == "ACCEPTED" for e in self.cr_events_log),
                    settlements=len(self.settlements_log), fees=dict(self.portfolio.fees),
                    final_equity=self.equity_curve[-1]["equity"] if self.equity_curve else None,
                    unhedged_notional=abs(self._exposure()),
                    compliance=self.risk_guard.compliance_metrics())
