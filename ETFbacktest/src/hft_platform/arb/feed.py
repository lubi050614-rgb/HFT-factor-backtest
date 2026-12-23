"""Causal basket quotes and executable, fee-inclusive basket values."""

from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from functools import lru_cache
from itertools import groupby
from operator import itemgetter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from hft_platform.data import DEPTH, ORDER, TRADE
from hft_platform.fifo import HistoricalBook
from hft_platform.exchanges import normalize_sse, sse_sort_class, trading_session

from .cr_engine import _reference
from .latency import ArbLatencyConfig, ArbLatencyModel
from .pcf import PCFSnapshot, SubstituteFlag, calc_price_limits, to_wind_code
from .portfolio import ZERO, FeeSchedule, MultiAssetPortfolio

Levels = tuple[tuple[Decimal, int], ...]


@dataclass(frozen=True, slots=True)
class QuoteBook:
    symbol: str
    exch_ts: int
    local_ts: int
    bids: Levels
    asks: Levels
    last_price: Decimal
    pre_close: Decimal
    iopv: Decimal | None = None
    limit_up: Decimal = ZERO
    limit_down: Decimal = ZERO
    valid: bool = True
    acc_volume: int | None = None
    trade_count: int | None = None
    acc_amount: Decimal | None = None

    @property
    def best_bid(self):
        return next((p for p, q in self.bids if q > 0 and p > 0), ZERO)

    @property
    def best_ask(self):
        return next((p for p, q in self.asks if q > 0 and p > 0), ZERO)

    @property
    def mid_price(self):
        bid, ask = self.best_bid, self.best_ask
        return (bid + ask) / 2 if bid and ask else ZERO

    @property
    def mark_price(self):
        return self.mid_price or (self.last_price if self.last_price > 0 else self.pre_close)

    @property
    def is_suspended(self):
        return not self.valid or (not self.best_bid and not self.best_ask and self.last_price <= 0)

    @property
    def is_limit_up(self):
        return self.limit_up > 0 and not self.best_ask and self.best_bid >= self.limit_up

    @property
    def is_limit_down(self):
        return self.limit_down > 0 and not self.best_bid and 0 < self.best_ask <= self.limit_down


@dataclass(frozen=True, slots=True)
class MarketEvent:
    exch_ts: int
    local_ts: int
    symbol: str
    kind: str
    payload: object


@dataclass(frozen=True)
class BasketQuoteEstimate:
    side: str
    baskets: int
    executable: bool
    reason: str
    physical_cost: Decimal
    fees_and_tax: Decimal
    cash_sub_ref_value: Decimal
    cash_sub_deposit: Decimal
    cash_sub_ratio: Decimal
    est_cash_component: Decimal
    total_cash_flow: Decimal
    per_etf_unit_value: Decimal
    unfillable_stocks: dict[str, int]
    cash_sub_stocks: dict[str, int]
    stale_weight_ratio: Decimal


class MarketView:
    def __init__(self):
        self.books: dict[str, QuoteBook] = {}

    def update(self, book: QuoteBook):
        self.books[book.symbol] = book

    def get(self, symbol: str) -> QuoteBook | None:
        return self.books.get(symbol)

    def marks(self) -> dict[str, Decimal]:
        return {s: price for s, b in self.books.items() if (price := b.mark_price) > 0}

    def references(self):
        return {s: b.pre_close for s, b in self.books.items() if b.pre_close > 0}

    def calc_iopv(self, pcf: PCFSnapshot) -> Decimal | None:
        value = pcf.est_cash_component
        for c in pcf.components:
            if c.substitute_flag == SubstituteFlag.MUST:
                value += c.fixed_create_cash
            elif c.shares:
                book = self.get(c.symbol)
                if not book or book.mark_price <= 0:
                    return None
                value += book.mark_price * c.shares
        return (value / pcf.unit_shares).quantize(Decimal("0.000001"))

    def stale_weight_ratio(self, pcf, now_ts, stale_ns):
        total = stale = ZERO
        for c in pcf.components:
            if not c.shares or c.substitute_flag == SubstituteFlag.MUST:
                continue
            book = self.get(c.symbol)
            # Without a mark we cannot bound the missing weight safely.
            if not book or book.mark_price <= 0:
                return Decimal(1)
            value = book.mark_price * c.shares
            total += value
            if not book.valid or now_ts - book.exch_ts > stale_ns:
                stale += value
        return stale / total if total else ZERO

    def estimate_basket_execution(
        self, pcf: PCFSnapshot, side: str, baskets: int, fee_schedule: FeeSchedule, *,
        now_ts: int = 0, stale_ns: int = 10_000_000_000, cross_market_cash: bool = True,
        allow_cash_sub: bool = True, ratio_scope: str = "all", enforce_redeem_ratio: bool = False,
        ratio_denominator: str = "nav",
    ) -> BasketQuoteEstimate:
        if side not in ("BUY", "SELL") or type(baskets) is not int or baskets < 1:
            raise ValueError("Invalid side or basket count")
        buy = side == "BUY"
        if ratio_scope not in ("local","all"):
            raise ValueError("Invalid cash ratio scope")
        if ratio_denominator not in ("nav","basket_reference"):
            raise ValueError("Invalid cash ratio base")
        ratio_value = ZERO
        marks = self.references()
        cost = fees = mandatory = sub = deposit = physical_ref = sub_mark = ZERO
        missing, substitutes = {}, {}
        reason = ""
        for c in pcf.components:
            symbol, qty = c.symbol, c.shares * baskets
            if c.substitute_flag == SubstituteFlag.MUST:
                mandatory += (c.fixed_create_cash if buy else c.fixed_redeem_cash) * baskets
                substitutes[symbol] = qty
                continue
            if not qty:
                continue
            optional = c.substitute_flag == SubstituteFlag.ALLOW
            remote = c.is_cross_market and cross_market_cash and (not buy or optional)
            book = self.get(symbol)
            left, turnover = qty, ZERO
            if not remote and book and not book.is_suspended:
                for price, size in (book.asks if buy else book.bids)[:10]:
                    if price <= 0 or size <= 0:
                        continue
                    take = min(size, left)
                    turnover += price * take
                    left -= take
                    if not left:
                        break
            cost += turnover
            fees += MultiAssetPortfolio.calc_trade_fee(
                symbol, False, side, turnover, fee_schedule
            )["total"]
            physical = qty if not buy and not remote else qty-left
            reference = _reference(c,physical,marks,redeem=not buy)
            if ratio_denominator=="basket_reference" and physical and reference is None:
                reason = reason or "missing_ref_price"
            physical_ref += reference or ZERO
            if not left:
                continue
            if (buy and optional and allow_cash_sub) or (not buy and remote):
                value = _reference(c, left, marks, redeem=not buy)
                if value is not None:
                    substitutes[symbol] = left
                    sub += value
                    if ratio_scope=="all" or not c.is_cross_market:
                        ratio_value += value
                    sub_mark += left * book.mark_price if book and book.mark_price > 0 else value
                    if buy:
                        deposit += value * (1 + c.premium_ratio)
                    continue
                reason = reason or "missing_ref_price"
            missing[symbol] = left
            if buy:
                reason = reason or ("cash_sub_disabled" if optional else "insufficient_forbidden_stock")
            else:
                reason = reason or "insufficient_exit_depth"

        nav = pcf.nav_per_basket * baskets
        base = nav if ratio_denominator=="nav" and nav>0 else mandatory+physical_ref+sub
        ratio = ratio_value / base if ratio_value else ZERO
        if (buy or enforce_redeem_ratio) and ratio > pcf.max_cash_ratio:
            reason = reason or "max_cash_ratio_exceeded"
        cash = pcf.est_cash_component * baskets
        total = cost + (fees if buy else -fees) + mandatory + sub_mark + cash
        return BasketQuoteEstimate(
            side, baskets, not reason, reason, cost, fees, mandatory + sub, deposit, ratio,
            cash, total, total / (baskets * pcf.unit_shares), missing, substitutes,
            self.stale_weight_ratio(pcf, now_ts, stale_ns),
        )


_SHANGHAI = timezone(timedelta(hours=8))


@lru_cache(maxsize=16384)
def _ns(ts):
    if 10**16 <= ts < 10**17:
        dt = datetime.strptime(str(ts)[:14], "%Y%m%d%H%M%S").replace(tzinfo=_SHANGHAI)
        return int(dt.timestamp()) * 10**9 + ts % 1000 * 10**6
    return ts * 10**6 if ts < 10**14 else ts


def _continuous(ts):
    seconds = (ts // 10**9 + 8 * 3600) % 86400
    return 34200 <= seconds < 41400 or 46800 <= seconds < 53820


def exchange_open(ts):
    # A relative clock (< one day) is used for untimed synthetic books.
    return 0 <= ts < 86400 * 10**9 or _continuous(ts)


@lru_cache(maxsize=65536)
def _price(raw):
    # The Wind integer columns are in 1/10000 yuan.
    if not raw:
        return ZERO
    return Decimal(raw) / 10000 if isinstance(raw, int) else Decimal(str(raw))


def _rows(path, names):
    with pq.ParquetFile(path) as reader:
        cols = [n for n in ("ts", "wind_code", "symbol", *names) if n in reader.schema_arrow.names]
        for batch in reader.iter_batches(8192, columns=cols):
            times = batch.column("ts")
            if pa.types.is_timestamp(times.type):
                scale = {"s": 10**9, "ms": 10**6, "us": 1000, "ns": 1}[times.type.unit]
                ticks = (t * scale for t in times.cast("int64").to_pylist())
            else:
                ticks = map(_ns, times.to_pylist())
            values = [batch.column(name).to_pylist() for name in cols[1:]]
            for ts, row in zip(ticks, zip(*values)):
                yield ts, dict(zip(cols[1:], row))


@dataclass(frozen=True, slots=True)
class _L3Burst:
    """Exchange-only rows. Seed rows rebuild the auction state without triggering fills."""

    rows: tuple[tuple[str, dict], ...]
    price_special_orders: bool
    seed_count: int


def _basket_symbol(raw, wanted):
    symbol = to_wind_code(raw)
    # Wind occasionally labels an SSE ETF .SZ. Only resolve a known basket member.
    if symbol.endswith(".SZ") and symbol not in wanted and symbol[:-2] + "SH" in wanted:
        return symbol[:-2] + "SH"
    return symbol


def _sse_history(rows, symbol, day):
    def columns(kind, fields):
        result = {key: [] for key in ("ts", *fields)}
        for ts, _, k, row in rows:
            if kind == k:
                result["ts"].append(ts)
                for name in fields:
                    result[name].append(row[name])
        return result

    orders, trades, _ = normalize_sse(columns("order", ORDER), columns("trade", TRADE),
                                      trading_session("SSE", symbol, day))
    history = []
    for kind, data, fields in (("order", orders, ORDER), ("trade", trades, TRADE)):
        for ts, *values in zip(data["ts"].tolist(), *(data[k].tolist() for k in fields)):
            history.append((ts, values[0], kind, dict(zip(fields, values))))
    return history


def _l3_histories(root, etf_symbol, targets, trade_date, reader=_rows):
    """Read each tape once. Older baskets can contain stocks in the ETF files."""
    histories = {}
    for prefix in ("stock", "etf"):
        wanted = targets - histories.keys()
        if prefix == "stock":
            wanted.discard(etf_symbol)
        if not wanted or not all((root / f"{prefix}_{k}.parquet").is_file()
                                 for k in ("order", "trade")):
            continue
        default = etf_symbol if prefix == "etf" else next(iter(wanted)) if len(wanted) == 1 else ""
        for kind, fields in (("order", ORDER), ("trade", TRADE)):
            for ts, row in reader(root / f"{prefix}_{kind}.parquet", fields):
                symbol = _basket_symbol(row.pop("wind_code", None) or row.pop("symbol", None) or default, wanted)
                if symbol in wanted:
                    if any(name not in row or row[name] is None for name in fields):
                        raise ValueError(f"Incomplete L3 {kind} row for {symbol}")
                    histories.setdefault(symbol, []).append((ts, row[fields[0]], kind, row))
    for symbol in targets:
        rows = histories.get(symbol, ())
        if {r[2] for r in rows} != {"order", "trade"}:
            raise ValueError(f"Missing L3 order/trade data for {symbol} on {trade_date}")
        start = int(datetime.fromisoformat(trade_date).replace(tzinfo=_SHANGHAI).timestamp()) * 10**9
        if any(not start <= t < start + 86400 * 10**9 for t, *_ in rows):
            raise ValueError(f"Wrong L3 date for {symbol}")
        sse = symbol.endswith(".SH")
        if sse and any(k == "order" and r["order_type"] in ("A", "D", "S") for _, _, k, r in rows):
            rows = histories[symbol] = _sse_history(rows, symbol, trade_date)
        sequences = [(k, i) for _, i, k, r in rows
                     if not (sse and k == "trade" and r["trade_code"] == "C" and i == 0)]
        if len(set(sequences)) != len(sequences):
            raise ValueError(f"Duplicate L3 sequence for {symbol}")
        # Channel sequence numbers interleave other symbols. Check the linkage
        # actually required by this filtered tape instead of enforcing id+1.
        order_ids = {i for _,i,k,_ in rows if k=="order"}
        if any(oid and oid not in order_ids for _,_,k,r in rows if k=="trade"
               for oid in (r["bid_order_id"],r["ask_order_id"])):
            raise ValueError(f"Unresolved L3 order reference for {symbol}")
        if not any(_continuous(t) for t, *_ in rows):
            raise ValueError(f"No continuous L3 coverage for {symbol}")
    return histories


def _level(raw_price, qty):
    return _price(raw_price), qty


def _l3_events(history, symbol, feed_delay, special, hours, metadata, component, level=_level, depth=10):
    sse = symbol.endswith(".SH")
    if sse:
        history.sort(key=lambda r: (r[0], sse_sort_class(r[2], r[3].get("trade_code")), r[1]))
    else:
        history.sort(key=itemgetter(0, 1, 2))
    book = HistoricalBook(price_special_orders=special, exchange="SSE" if sse else "SZSE")
    last = close = up_limit = down_limit = ZERO
    previous = None
    seed = []
    index = 0
    metadata.sort(key=itemgetter(0))
    for ts, group in groupby(history, key=itemgetter(0)):
        while index < len(metadata) and metadata[index][0] <= ts:
            _, close, down_limit, up_limit = metadata[index]
            index += 1
        prefix = len(seed)
        for _, _, kind, row in group:
            book.apply(kind, row)
            seed.append((kind, row))
            if kind == "trade" and row["trade_code"] == "0":
                last = _price(row["price"])
        if hours and not _continuous(ts):
            continue
        local = ts + feed_delay(symbol, ts)
        yield MarketEvent(ts, local, symbol, "l3_raw", _L3Burst(tuple(seed), special, prefix))
        seed.clear()
        bids, asks = (tuple(level(p, q) for p, q in book.ladder(side, depth))
                      for side in ("B", "S"))
        valid = not book.unpriced and not (bids and asks and bids[0][0] >= asks[0][0])
        state = bids, asks, last, close, valid, down_limit, up_limit
        if state != previous:
            down, up = _limits(symbol, close, component)
            quote = QuoteBook(symbol, ts, local, bids, asks, last, close,
                              limit_up=up_limit or up, limit_down=down_limit or down, valid=valid)
            yield MarketEvent(ts, local, symbol, "l3_book", quote)
            previous = state


def _limits(symbol, close, component):
    if close <= 0:
        return ZERO, ZERO
    if component:
        return calc_price_limits(close, component.limit_ratio)
    ratio = {"159915.SZ": Decimal(".20"), "159919.SZ": Decimal(".10")}.get(symbol)
    return calc_price_limits(close, ratio, Decimal(".001")) if ratio else (ZERO, ZERO)


def _jitter_feed(events, latency):
    # Draw in exchange order. A raw burst and its published book share one delay.
    delivered = {}
    for i, event in enumerate(events):
        symbol, ts = event.symbol, event.exch_ts
        if event.kind != "l3_book":
            local = ts + latency.feed_delay(symbol, ts)
            delivered[symbol] = max(local, delivered.get(symbol, local))
        local = delivered[symbol]
        payload = (event.payload if event.kind == "l3_raw"
                   else replace(event.payload, local_ts=local))
        events[i] = replace(event, local_ts=local, payload=payload)


def load_basket_events(
    basket_dir: Path | str, pcf: PCFSnapshot, *, etf_mode: str = "l2_book",
    feed_latency_ns: int = 1_000_000, price_special_orders: bool = True,
    trading_hours_only: bool = True,
    iopv_snapshots: list[MarketEvent] | None = None,
    exchange_feed_latency_ns: dict[str, int] | None = None,
    l3_symbols: set[str] | tuple[str, ...] | None = None,
    latency_model: ArbLatencyModel | None = None,
    extra_symbols: set[str] | None = None,
    l3_depth: tuple[int, int] = (10, 10),
) -> list[MarketEvent]:
    if etf_mode not in ("l2_book", "l3_fifo") or feed_latency_ns < 0:
        raise ValueError("Invalid ETF mode or feed latency")
    root = Path(basket_dir)
    latency = latency_model or ArbLatencyModel(ArbLatencyConfig(
        feed_latency_ns=feed_latency_ns, exchange_feed_latency_ns=exchange_feed_latency_ns or {},
    ))
    jitter = latency.config.model == "lognormal" and latency.config.jitter_sigma > 0
    feed_delay = (lambda symbol, ts: 0) if jitter else latency.feed_delay
    # Auxiliary IOPV quotes must not consume the simulation's random draws.
    snapshot_delay = feed_delay
    if jitter and iopv_snapshots is not None:
        snapshot_delay = ArbLatencyModel(replace(latency.config, seed=latency.config.seed + 1)).feed_delay
    components = pcf.component_map()
    symbols = {s: s for s in pcf.all_symbols()}
    symbols.update({s:s for s in extra_symbols or ()})
    targets = {to_wind_code(s) for s in l3_symbols or ()}
    if etf_mode == "l3_fifo":
        targets.add(pcf.etf_symbol)
    if targets - symbols.keys():
        raise ValueError(f"Unknown L3 targets: {sorted(targets - symbols.keys())}")
    histories = _l3_histories(root, pcf.etf_symbol, targets, pcf.trade_date)
    metadata = {s: [] for s in histories}
    events, amounts = [], {}
    # Unchanged levels recur across millions of snapshots. Share only immutable
    # price/quantity pairs, with a bounded cache scoped to this tape.
    level = lru_cache(maxsize=65536, typed=True)(_level)

    fields = (*DEPTH, "price", "last_price", "pre_close", "iopv", "limit_up", "limit_down",
              "valid", "halted", "acc_volume", "trade_count", "acc_amount", "amount")
    pairs = [list(zip(DEPTH[i:i+10], DEPTH[i+10:i+20])) for i in (0, 20)]
    day_start = int(datetime.fromisoformat(pcf.trade_date).replace(tzinfo=_SHANGHAI).timestamp())*10**9
    for ts, row in _rows(root / "basket_quotes.parquet", fields):
        symbol = symbols.get(_basket_symbol(row.get("wind_code") or row["symbol"], symbols))
        if not symbol:
            continue
        if ts >= 86400*10**9 and not day_start <= ts < day_start + 86400*10**9:
            raise ValueError(f"Wrong quote date for {symbol}")
        close = _price(row.get("pre_close"))
        snapshot_only = symbol in histories
        if snapshot_only:
            metadata[symbol].append((ts, close, _price(row.get("limit_down")), _price(row.get("limit_up"))))
            if symbol != pcf.etf_symbol or iopv_snapshots is None or not row.get("iopv"):
                continue
        # Wind turnover is already in yuan. "amount" is the interval increment.
        amount = row.get("acc_amount")
        if amount is not None:
            amount = Decimal(str(amount))
        elif row.get("amount") is not None:
            amount = amounts.get(symbol, ZERO) + Decimal(str(row["amount"]))
        if amount is not None:
            amounts[symbol] = amount
        if trading_hours_only and not _continuous(ts):
            continue
        bids, asks = (tuple(level(row[p], row[q]) for p, q in levels
                            if (row.get(p) or 0) > 0 and (row.get(q) or 0) > 0)
                      for levels in pairs)
        down, up = _limits(symbol, close, components.get(symbol))
        down = _price(row.get("limit_down")) or down
        up = _price(row.get("limit_up")) or up
        local = ts + (snapshot_delay if snapshot_only else feed_delay)(symbol, ts)
        valid = bool(row.get("valid", True) and not row.get("halted")
                     and not (bids and asks and bids[0][0] >= asks[0][0]))
        quote = QuoteBook(symbol, ts, local, bids, asks, _price(row.get("last_price", row.get("price"))),
                          close, _price(row.get("iopv")) or None, up, down, valid,
                          row.get("acc_volume"), row.get("trade_count"), amount)
        target = iopv_snapshots if snapshot_only else events
        target.append(MarketEvent(ts, local, symbol, "quote", quote))
    for symbol in sorted(histories):
        events.extend(_l3_events(histories.pop(symbol), symbol, feed_delay, price_special_orders,
                                 trading_hours_only, metadata[symbol], components.get(symbol), level,
                                 l3_depth[int(symbol == pcf.etf_symbol)]))
    events.sort(key=lambda e: (e.exch_ts, e.symbol))
    if jitter:
        _jitter_feed(events, latency)
    return events
