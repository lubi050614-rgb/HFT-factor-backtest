"""Exchange-side order state, independent of the strategy's delayed market view."""

from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP

from hft_platform.fifo import HistoricalBook
from hft_platform.ledger import dec

from .feed import MarketEvent, QuoteBook, _L3Burst, _price, exchange_open
from .pcf import to_wind_code


@dataclass
class LiveOrder:
    order_id: int
    symbol: str
    is_etf: bool
    side: str
    price: Decimal
    qty: int
    remaining: int | None = None
    tif: str = "IOC"
    tag: str = ""
    arrival_ts: int = 0
    working: bool = False
    ahead: int | float = 0
    cutoff: int = 0
    pulling: bool = False
    status: str = "PENDING_NEW"
    reject_reason: str = ""

    def __post_init__(self):
        self.price = dec(self.price)
        if self.remaining is None:
            self.remaining = self.qty


@dataclass(frozen=True)
class FillReport:
    order_id: int
    symbol: str
    side: str
    qty: int
    price: Decimal
    ts: int
    status: str
    liquidity: str


class HybridMatcher:
    def __init__(
        self, etf_symbol: str = "", etf_mode: str = "l2_book",
        l3_symbols: set[str] | tuple[str, ...] | None = None,
        l2_sweep_fill_ratio: Decimal = Decimal("1"), max_quote_age_ns: int | None = None,
        l2_queue_model: str = "conservative", impact_half_life_ns: int = 0,
    ):
        if etf_mode not in ("l2_book", "l3_fifo"):
            raise ValueError("Unknown ETF mode")
        ratio = dec(l2_sweep_fill_ratio)
        if not ratio.is_finite() or not 0 < ratio <= 1:
            raise ValueError("Expected sweep fill ratio in (0, 1]")
        if l2_queue_model not in ("strict", "conservative", "power_prob_3", "optimistic"):
            raise ValueError("Unknown L2 queue model")
        if impact_half_life_ns < 0 or (max_quote_age_ns is not None and max_quote_age_ns <= 0):
            raise ValueError("Invalid impact half-life or quote age")
        self.l2_sweep_fill_ratio = ratio
        self.max_quote_age_ns = max_quote_age_ns
        self.l2_queue_model = l2_queue_model
        self.impact_half_life_ns = impact_half_life_ns
        self._impact: dict[tuple[str, str, Decimal], tuple[int, int]] = {}
        self.etf_symbol = etf_symbol
        self.etf_mode = etf_mode
        self.l3_symbols = {to_wind_code(s) for s in l3_symbols or ()}
        if etf_mode == "l3_fifo" and etf_symbol:
            self.l3_symbols.add(etf_symbol)
        self.books: dict[str, QuoteBook] = {}
        self.avail_bids: dict[str, dict[Decimal, int]] = {}
        self.avail_asks: dict[str, dict[Decimal, int]] = {}
        self.working: dict[int, LiveOrder] = {}
        self.histories: dict[str, HistoricalBook] = {}
        # Never edit source balances. Later tape executions still reference those ids.
        self.taken = Counter()

    @property
    def history(self) -> HistoricalBook | None:
        return self.histories.get(self.etf_symbol)

    def validate_order(self, symbol, is_etf, side, price, qty, tif, sellable_qty,
                       ts: int | None = None) -> str | None:
        if ts is not None and not exchange_open(ts):
            return "outside_continuous"
        if symbol in self.l3_symbols and self._fifo(symbol) is None:
            return "missing_l3"
        if ts is not None and symbol in self.books and ts >= 86400*10**9:
            previous = self.books[symbol].exch_ts
            if previous > ts or not exchange_open(previous) or (
                    (previous//10**9+28800)//43200 != (ts//10**9+28800)//43200):
                return "stale_session"
        if (ts is not None and self.max_quote_age_ns is not None and self._fifo(symbol) is None
                and symbol in self.books and ts - self.books[symbol].exch_ts > self.max_quote_age_ns):
            return "stale_quote"
        return self.validate_against_book(self.books.get(symbol), is_etf, side, price, qty,
                                          tif, sellable_qty)

    @staticmethod
    def validate_against_book(book, is_etf, side, price, qty, tif, sellable_qty):
        if book and book.is_suspended:
            return "suspended"
        if side not in ("BUY", "SELL") or tif not in ("GTX", "LIMIT", "IOC"):
            return "invalid_side_or_tif"
        price = dec(price)
        if not price.is_finite() or price <= 0:
            return "invalid_price"
        if price % Decimal("0.001" if is_etf else "0.01"):
            return "invalid_tick"
        if book and (0 < book.limit_up < price or price < book.limit_down):
            return "price_limit"
        if type(qty) is not int or qty <= 0:
            return "invalid_qty"
        growth = book and not is_etf and book.symbol.startswith(("300", "301"))
        if qty > ((150000 if tif == "IOC" else 300000) if growth else 1000000):
            return "order_size_limit"
        if book and not is_etf and book.symbol.endswith(".SZ") and tif != "IOC":
            buy = side == "BUY"
            base = ((book.best_ask or book.best_bid) if buy else (book.best_bid or book.best_ask))
            base = base or book.last_price or book.pre_close
            width = max(Decimal(".10"), base * Decimal(".02"))
            boundary = (base + width if buy else base - width).quantize(Decimal(".01"), ROUND_HALF_UP)
            if base > 0 and (price > boundary if buy else price < boundary):
                return "price_cage"
        if qty % 100 and (side == "BUY" or qty != sellable_qty):
            return "invalid_lot"
        if side == "SELL" and qty > sellable_qty:
            return "insufficient_sellable"
        return None

    def _resting(self, symbol, side):
        # dict insertion order breaks price ties by exchange arrival.
        orders = (o for o in self.working.values() if o.symbol == symbol and o.side == side)
        return sorted(orders, key=lambda o: o.price, reverse=side == "BUY")

    def _fill(self, order, qty, price, ts, liquidity):
        order.remaining -= qty
        order.status = "PARTIAL_FILL" if order.remaining else "FILLED"
        if not order.remaining:
            order.working = False
            self.working.pop(order.order_id, None)
        return FillReport(order.order_id, order.symbol, order.side, qty, price, ts,
                          order.status, liquidity)

    def _fifo(self, symbol):
        return self.histories.get(symbol) if symbol in self.l3_symbols else None

    def _opposite(self, order):
        buy = order.side == "BUY"
        book = self._fifo(order.symbol)
        if book is not None:
            side = "S" if buy else "B"
            prices = book.ask_prices if buy else reversed(book.bid_prices)
            for raw in prices:
                price = _price(raw)
                if (price > order.price if buy else price < order.price):
                    break
                for oid, qty in book.levels[side, raw].items():
                    available = qty - self.taken[order.symbol, oid]
                    if available > 0:
                        yield price, available, oid
        else:
            levels = (self.avail_asks if buy else self.avail_bids)[order.symbol]
            for price, qty in levels.items():
                if (price > order.price if buy else price < order.price):
                    break
                if qty:
                    yield price, qty, None

    def _decay(self, key, ts):
        qty, last_ts = self._impact.get(key, (0, ts))
        return int(qty * 0.5 ** (max(0, ts - last_ts) / self.impact_half_life_ns))

    def _apply_impact(self, symbol, ts):
        for key in list(self._impact):
            if key[0] != symbol:
                continue
            rem = self._decay(key, ts)
            if not rem:
                del self._impact[key]
                continue
            self._impact[key] = rem, ts
            _, side, price = key
            levels = (self.avail_asks if side == "BUY" else self.avail_bids)[symbol]
            if price in levels:
                levels[price] = max(0, levels[price] - rem)

    def _sweep(self, order, ts, maker=False):
        fills = []
        for price, size, oid in self._opposite(order):
            if maker and price == order.price:
                # At the limit itself require trade evidence, not just a touch.
                break
            qty = min(order.remaining, size)
            if oid is None:
                levels = self.avail_asks if order.side == "BUY" else self.avail_bids
                levels[order.symbol][price] -= qty
                if not maker and self.impact_half_life_ns:
                    key = order.symbol, order.side, price
                    self._impact[key] = self._decay(key, ts) + qty, ts
            else:
                self.taken[order.symbol, oid] += qty
            fills.append(self._fill(order, qty, order.price if maker else price, ts,
                                    "MAKER" if maker else "TAKER"))
            if not order.remaining:
                break
        return fills

    def _external_ahead(self, order):
        book = self._fifo(order.symbol)
        if book is None:
            snapshot = self.books[order.symbol]
            return dict(snapshot.bids if order.side == "BUY" else snapshot.asks).get(order.price, 0)
        key = ("B" if order.side == "BUY" else "S", int(order.price * 10000))
        return sum(q - self.taken[order.symbol, i] for i, q in book.levels.get(key, {}).items()
                   if book.rank[i] <= order.cutoff)

    def on_order_arrival(self, order: LiveOrder, ts: int) -> tuple[str, list[FillReport]]:
        order.arrival_ts = ts
        book = self._fifo(order.symbol)
        reason = self.validate_order(order.symbol, order.is_etf, order.side, order.price,
                                     order.qty, order.tif, order.qty, ts)
        if (order.symbol not in self.books or (book and book.unpriced) or reason
                or (order.tif == "GTX" and next(self._opposite(order), None))):
            order.status = "REJECTED"
            if reason:
                order.reject_reason = reason
            return order.status, []
        fills = self._sweep(order, ts)
        if order.remaining:
            if order.tif == "IOC":
                order.status = "CANCELLED"
            else:
                order.working = True
                order.cutoff = len(book.rank) if book else 0
                order.ahead = self._external_ahead(order) + sum(
                    o.remaining for o in self._resting(order.symbol, order.side)
                    if o.price == order.price
                )
                self.working[order.order_id] = order
                if not fills:
                    order.status = "ACCEPTED"
        return order.status, fills

    def on_cancel_arrival(self, order_id: int, ts: int, *, expire=False) -> bool:
        if not expire and not exchange_open(ts):
            return False
        order = self.working.pop(order_id, None)
        if not order:
            return False
        for other in self.working.values():
            if ((other.symbol, other.side, other.price) == (order.symbol, order.side, order.price)
                    and other.ahead > order.ahead):
                other.ahead = max(0, other.ahead - order.remaining)
        order.working = False
        order.status = "CANCELLED"
        return True

    def _fifo_print(self, symbol, row, ts):
        book = self.histories[symbol]
        buy = row["bs_flag"] == "S"
        side = "BUY" if buy else "SELL"
        passive = row["bid_order_id" if buy else "ask_order_id"]
        price = _price(row["price"])
        left = row["volume"] - self.taken[symbol, passive]
        fills = []
        for order in self._resting(symbol, side):
            if left <= 0 or (order.price < price if buy else order.price > price):
                break
            if self._external_ahead(order) or (
                order.price == price and book.rank[passive] <= order.cutoff
            ):
                continue
            qty = min(left, order.remaining)
            fills.append(self._fill(order, qty, order.price, ts, "MAKER"))
            left -= qty
        return fills

    def _raw(self, event):
        burst = event.payload
        if not isinstance(burst, _L3Burst):
            burst = _L3Burst((burst,), True, 0)
        symbol = event.symbol
        if symbol not in self.histories:
            self.histories[symbol] = HistoricalBook(
                price_special_orders=burst.price_special_orders,
                exchange="SSE" if symbol.endswith(".SH") else "SZSE",
            )
        history = self.histories[symbol]
        fills = []
        for index, (kind, row) in enumerate(burst.rows):
            if kind == "trade":
                if (self.working and exchange_open(event.exch_ts) and index >= burst.seed_count and row["trade_code"] == "0"
                        and not history.unpriced and self.books.get(symbol)
                        and self.books[symbol].valid):
                    fills.extend(self._fifo_print(symbol, row, event.exch_ts))
                for oid in (row["bid_order_id"], row["ask_order_id"]):
                    key = symbol, oid
                    if key in self.taken:
                        self.taken[key] = max(0, self.taken[key] - row["volume"])
            history.apply(kind, row)
        return fills

    def _print_volumes(self, old, new):
        if (not old or not old.valid or old.acc_volume is None or new.acc_volume is None
                or old.trade_count is None or new.trade_count is None
                or new.trade_count <= old.trade_count or new.acc_volume <= old.acc_volume):
            return {}
        volume = new.acc_volume - old.acc_volume
        bid, ask = old.best_bid, old.best_ask
        if new.trade_count == old.trade_count + 1:
            if new.last_price == bid and bid > 0:
                return {("BUY", bid): volume}
            if new.last_price == ask and ask > 0:
                return {("SELL", ask): volume}
            return {}
        if (self.l2_queue_model == "strict" or old.acc_amount is None
                or new.acc_amount is None or new.acc_amount <= old.acc_amount):
            return {}
        vwap = (new.acc_amount - old.acc_amount) / volume
        if 0 < bid < ask:
            buy_frac = min(Decimal(1), max(Decimal(0), (vwap - bid) / (ask - bid)))
            ask_vol = int((Decimal(volume) * buy_frac).to_integral_value())
            return {("BUY", bid): volume - ask_vol, ("SELL", ask): ask_vol}
        if 0 < bid and vwap <= bid:
            return {("BUY", bid): volume}
        if 0 < ask <= vwap:
            return {("SELL", ask): volume}
        return {}

    def _l2_print(self, old, new, consumed=None):
        volumes = self._print_volumes(old, new)
        if consumed is not None:
            consumed.update(volumes)
        fills = []
        for (side, price), volume in volumes.items():
            left = volume
            for o in self._resting(new.symbol, side):
                if o.price != price:
                    continue
                if o.arrival_ts > old.exch_ts and self.l2_queue_model != "optimistic":
                    continue
                # Ahead includes earlier own orders. Move every queue position by the
                # original print, but spend its fill budget only once.
                qty = min(left, o.remaining, max(0, int(volume - o.ahead)))
                o.ahead = max(0, o.ahead - volume)
                if qty:
                    fills.append(self._fill(o, qty, price, new.exch_ts, "MAKER"))
                    left -= qty
        return fills

    def on_market_exchange(self, event: MarketEvent) -> list[FillReport]:
        symbol, book = event.symbol, event.payload
        if event.kind == "l3_raw":
            if self.etf_mode == "l3_fifo" and not self.etf_symbol and not self.l3_symbols:
                self.etf_symbol = symbol
                self.l3_symbols.add(symbol)
            return self._raw(event) if symbol in self.l3_symbols else []
        old = self.books.get(symbol)
        self.books[symbol] = book
        fifo = self._fifo(symbol)
        if symbol in self.l3_symbols and fifo is None:
            return []
        if fifo is None:
            for target, levels in ((self.avail_bids, book.bids), (self.avail_asks, book.asks)):
                target[symbol] = {p: int(q * self.l2_sweep_fill_ratio) if self.l2_sweep_fill_ratio < 1 else q
                                  for p, q in levels[:10] if p > 0 and q > 0}
            if self._impact:
                self._apply_impact(symbol, book.exch_ts)
        if not self.working or book.is_suspended or not exchange_open(event.exch_ts):
            return []
        if old and event.exch_ts >= 86400*10**9 and (not exchange_open(old.exch_ts) or
                (old.exch_ts//10**9+28800)//43200 != (event.exch_ts//10**9+28800)//43200):
            old = None
        consumed = {}
        fills = [] if fifo else self._l2_print(old, book, consumed)
        power = not fifo and old is not None and self.l2_queue_model == "power_prob_3"
        for side in ("BUY", "SELL"):
            own = Counter()
            if power:
                previous = dict(old.bids if side == "BUY" else old.asks)
                current = dict(book.bids if side == "BUY" else book.asks)
            for o in self._resting(symbol, side):
                behind_own = own[o.price]
                if old and o.arrival_ts > old.exch_ts and self.l2_queue_model != "optimistic" and not fifo:
                    # No interval print or cancellations can be safely assigned to this order.
                    o.ahead = max(o.ahead, self._external_ahead(o) + behind_own)
                elif power:
                    before = max(0, previous.get(o.price, 0) - consumed.get((side, o.price), 0))
                    after = current.get(o.price, 0)
                    front = max(0, o.ahead - behind_own)
                    back = max(0, before - front)
                    if before > after:
                        front -= (before - after) * front**3 / max(1, front**3 + back**3)
                    o.ahead = behind_own + min(after, max(0, front))
                else:
                    ahead = self._external_ahead(o) + behind_own
                    o.ahead = ahead if fifo else min(ahead, o.ahead)
                fills.extend(self._sweep(o, event.exch_ts, maker=True))
                own[o.price] += o.remaining
        return fills
