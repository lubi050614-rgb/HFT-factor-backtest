"""Cash, reservations and delivery eligibility for an ETF arbitrage account."""

from collections import Counter
from copy import copy, deepcopy
from dataclasses import dataclass, fields
from decimal import Decimal

from hft_platform.ledger import dec

ZERO = Decimal(0)


@dataclass(frozen=True)
class FeeSchedule:
    etf_commission_rate: Decimal = Decimal("0.00006")
    etf_min_commission: Decimal = ZERO
    stock_commission_rate: Decimal = Decimal("0.0001")
    stock_min_commission: Decimal = ZERO
    stock_transfer_fee_rate: Decimal = Decimal("0.00001")
    stock_stamp_duty_rate: Decimal = Decimal("0.0005")
    create_fee_rate: Decimal = ZERO
    redeem_fee_rate: Decimal = ZERO
    cr_fixed_fee: Decimal = ZERO

    def __post_init__(self):
        for f in fields(self):
            amount = dec(getattr(self, f.name))
            if not amount.is_finite() or amount < 0:
                raise ValueError("Invalid fee")
            object.__setattr__(self, f.name, amount)


@dataclass
class PositionBuckets:
    yd: int = 0
    bought_today: int = 0
    created_today: int = 0
    redeemed_today: int = 0

    def total(self) -> int:
        return self.yd + self.bought_today + self.created_today + self.redeemed_today

    def sellable(self, is_etf: bool, t_plus: int = 1) -> int:
        if is_etf:
            return self.yd + self.created_today + (self.bought_today if t_plus == 0 else 0)
        return self.yd + self.redeemed_today

    def redeemable_etf(self, allow_created_redeem: bool = False) -> int:
        return self.yd + self.bought_today + (self.created_today if allow_created_redeem else 0)

    def creatable_stock(self) -> int:
        return self.yd + self.bought_today

    def rollover(self):
        self.yd = self.total()
        self.bought_today = self.created_today = self.redeemed_today = 0


@dataclass
class PendingSettlement:
    """Cash component estimates and announcements are signed, reserves are positive."""

    settlement_id: str
    kind: str
    cr_id: str
    etf_symbol: str
    symbol: str
    shares: int
    frozen_amount: Decimal
    reference_amount: Decimal
    trade_date: str
    settle_date: str
    settled: bool = False
    settled_amount: Decimal = ZERO
    settlement_pnl: Decimal = ZERO
    channel: str = "exchange"
    direction: str = ""
    baskets: int = 0
    visible_date: str | None = None
    clearing_date: str | None = None
    announced_amount: Decimal | None = None
    settled_on: str | None = None
    advance: Decimal = ZERO
    advanced_on: str | None = None
    payment_due: str | None = None
    acceptance_no: int = 0

    def signed_value(self, marks=None):
        if self.kind in ("CASH_COMPONENT_DIFF", "FIXED_SUB"):
            return self.component_value
        if self.announced_amount is not None:
            return self.announced_amount
        value = (self.shares * dec(marks[self.symbol])
                 if marks and self.symbol in marks else self.reference_amount)
        return -value if self.kind == "CREATE_CASH_SUB" else value

    @property
    def status(self):
        if self.settled:
            return "SETTLED"
        return "CLEARED" if self.announced_amount is not None else "ESTIMATED"

    @property
    def component_value(self):
        return self.reference_amount if self.announced_amount is None else self.announced_amount


@dataclass
class _Reservation:
    symbol: str
    is_etf: bool
    side: str
    t_plus: int
    remaining: int
    frozen: Decimal
    turnover: Decimal = ZERO


def _validate_trade(side, price, qty):
    if side not in ("BUY", "SELL") or not isinstance(qty, int) or qty <= 0:
        raise ValueError("Invalid trade side or quantity")
    if not price.is_finite() or price <= 0:
        raise ValueError("Invalid trade price")


class MultiAssetPortfolio:
    def __deepcopy__(self, memo):
        # Flat records contain immutable values. Avoid recursively traversing
        # every prior Decimal and string for each intraday strategy callback.
        clone = copy(self)
        memo[id(self)] = clone
        clone.pending_settlements = [copy(i) for i in self.pending_settlements]
        clone.positions = {s: copy(b) for s, b in self.positions.items()}
        clone._orders = {k: copy(o) for k, o in self._orders.items()}
        clone.fees = self.fees.copy()
        clone.last_marks = self.last_marks.copy()
        clone.cash_ledger = [row.copy() for row in self.cash_ledger]
        return clone

    def __init__(self, initial_cash):
        self.initial_cash = self.cash_available = dec(initial_cash)
        self.cash_frozen_orders = self.cash_frozen_sub_deposit = ZERO
        self.cash_frozen_component = ZERO
        self.cash_frozen_fixed = self.funding_shortfall = self.peak_shortfall = ZERO
        self.peak_cash_used = ZERO
        self.last_marks = {}
        self.cash_ledger = []
        self.positions: dict[str, PositionBuckets] = {}
        self.fees: Counter[str] = Counter()
        self.pending_settlements: list[PendingSettlement] = []
        self.realized_settlement_pnl = ZERO
        self.trade_count = self.cr_count = 0
        self._orders: dict[str, _Reservation] = {}

    def get_bucket(self, symbol) -> PositionBuckets:
        return self.positions.setdefault(symbol, PositionBuckets())

    def seed_position(self, symbol, qty):
        if not isinstance(qty, int) or qty < 0 or any(o.symbol == symbol for o in self._orders.values()):
            raise ValueError("Invalid seed quantity or open orders for symbol")
        self.get_bucket(symbol).yd = qty

    @staticmethod
    def calc_trade_fee(symbol, is_etf, side, turnover, fee_schedule) -> dict[str, Decimal]:
        turnover = dec(turnover)
        f = fee_schedule
        rate = f.etf_commission_rate if is_etf else f.stock_commission_rate
        minimum = f.etf_min_commission if is_etf else f.stock_min_commission
        commission = max(minimum, turnover * rate) if turnover else ZERO
        transfer = ZERO if is_etf else turnover * f.stock_transfer_fee_rate
        stamp = turnover * f.stock_stamp_duty_rate if not is_etf and side == "SELL" else ZERO
        return dict(commission=commission, transfer_fee=transfer, stamp_duty=stamp,
                    total=commission + transfer + stamp)

    def _free_sellable(self, symbol, is_etf, t_plus, exclude=None):
        bucket = self.positions.get(symbol, PositionBuckets())
        # T+0 ETF orders can also draw on today's buys. Preserve enough older
        # shares for any outstanding T+1 sell orders on the same instrument.
        older = bucket.sellable(is_etf)
        total = bucket.sellable(is_etf, 0)
        for order in self._orders.values():
            if order is not exclude and order.symbol == symbol and order.side == "SELL":
                total -= order.remaining
                if order.t_plus or not is_etf:
                    older -= order.remaining
        return total if t_plus == 0 else min(older, total)

    def delivery_plan(self, symbol, is_etf, qty, allow_created=False) -> dict[str, int]:
        """Return a non-mutating allocation up to qty for creation or redemption."""
        bucket = self.positions.get(symbol, PositionBuckets())
        older = self._free_sellable(symbol, is_etf, 1)
        if is_etf:
            qty = min(qty, self._free_sellable(symbol, True, 0))
        yd = min(bucket.yd, older, qty)
        bought = min(bucket.bought_today, qty - yd)
        created = min(bucket.created_today, qty - yd - bought) if is_etf and allow_created else 0
        return dict(yd=yd, bought_today=bought, created_today=created)

    def reserve_order(self, order_id, symbol, is_etf, side, price, qty, fee_schedule, t_plus=1) -> bool:
        price = dec(price)
        _validate_trade(side, price, qty)
        if order_id is None or order_id in self._orders:
            return False
        value = price * qty
        fee = self.calc_trade_fee(symbol, is_etf, side, value, fee_schedule)["total"]
        if side == "SELL" and qty > self._free_sellable(symbol, is_etf, t_plus):
            return False
        frozen = value + fee if side == "BUY" else max(ZERO, fee - value)
        if frozen > self.buying_power:
            return False
        self.cash_available -= frozen
        self.cash_frozen_orders += frozen
        self._orders[order_id] = _Reservation(symbol, is_etf, side, t_plus, qty, frozen)
        self.track_cash()
        return True

    def release_order(self, order_id):
        order = self._orders.pop(order_id, None)
        if order:
            self.cash_available += order.frozen
            self.cash_frozen_orders -= order.frozen

    def apply_fill(self, symbol, is_etf, side, price, qty, fee_schedule, t_plus=1,
                   order_id=None) -> tuple[Decimal, dict[str, Decimal]]:
        price = dec(price)
        _validate_trade(side, price, qty)
        order = self._orders.get(order_id)
        if order_id is not None and order is None:
            raise ValueError("Unknown or completed order")
        if order:
            if (symbol, is_etf, side) != (order.symbol, order.is_etf, order.side) or qty > order.remaining:
                raise ValueError("Fill does not match reservation")
            t_plus = order.t_plus
        value = price * qty
        previous = order.turnover if order else ZERO
        # Apply the commission minimum once per order, including partial fills.
        fees = self.calc_trade_fee(symbol, is_etf, side, previous + value, fee_schedule)
        if previous:
            paid = self.calc_trade_fee(symbol, is_etf, side, previous, fee_schedule)
            fees = {key: amount - paid[key] for key, amount in fees.items()}
        delta = (value if side == "SELL" else -value) - fees["total"]
        thaw = ZERO
        if order:
            thaw = order.frozen if qty == order.remaining else order.frozen * qty / order.remaining
            # A minimum commission may be due in full on the first execution.
            thaw = min(order.frozen, max(thaw, -delta - self.cash_available))
        if self.cash_available + thaw + delta < 0:
            raise ValueError("Insufficient cash")
        if side == "SELL" and qty > self._free_sellable(symbol, is_etf, t_plus, order):
            raise ValueError("Insufficient sellable position")

        bucket = self.get_bucket(symbol)
        if side == "BUY":
            bucket.bought_today += qty
        else:
            available_old = self._free_sellable(symbol, is_etf, 1, order)
            old_qty = min(qty, available_old)
            yd = min(old_qty, bucket.yd)
            bucket.yd -= yd
            if is_etf:
                bucket.created_today -= old_qty - yd
                bucket.bought_today -= qty - old_qty
            else:
                bucket.redeemed_today -= old_qty - yd
        if order:
            order.remaining -= qty
            order.turnover += value
            order.frozen -= thaw
            self.cash_frozen_orders -= thaw
            if not order.remaining:
                del self._orders[order_id]
        self.cash_available += thaw + delta
        self.track_cash()
        for key in ("commission", "transfer_fee", "stamp_duty"):
            self.fees[key] += fees[key]
        self.trade_count += 1
        return value, fees

    def track_cash(self):
        # Unfunded payables remain liabilities. No implicit buying power.
        balance = self.cash_available - self.funding_shortfall
        self.cash_available = max(ZERO, balance)
        self.funding_shortfall = max(ZERO, -balance)
        self.peak_shortfall = max(self.peak_shortfall, self.funding_shortfall)
        self.peak_cash_used = max(self.peak_cash_used, self.initial_cash - balance)

    @property
    def known_topups(self):
        """Cash still needed after collateral, with no offsets for future receipts."""
        return sum((max(ZERO,-i.announced_amount +
                        (i.advance if i.advanced_on else -i.frozen_amount))
                    for i in self.pending_settlements
                    if not i.settled and i.announced_amount is not None), ZERO)

    @property
    def buying_power(self):
        return max(ZERO,self.cash_available-self.known_topups)

    def total_cash(self) -> Decimal:
        return (self.cash_available + self.cash_frozen_orders + self.cash_frozen_sub_deposit
                + self.cash_frozen_component + self.cash_frozen_fixed - self.funding_shortfall)

    def pending_net_value(self, marks: dict[str, Decimal] | None = None) -> Decimal:
        net = ZERO
        for item in self.pending_settlements:
            if item.settled:
                continue
            net += item.signed_value(marks) - (item.advance if item.advanced_on else ZERO)
        return net

    def total_equity(self, marks: dict[str, Decimal]) -> Decimal:
        holdings = sum((b.total() * dec(marks[s]) for s, b in self.positions.items() if b.total()), ZERO)
        return self.total_cash() + holdings + self.pending_net_value(marks)

    def rollover_day(self):
        for bucket in self.positions.values():
            bucket.rollover()

    def check_invariants(self):
        for symbol, bucket in self.positions.items():
            assert min(vars(bucket).values()) >= 0, symbol
        assert self.cash_frozen_orders >= 0
        assert self.cash_frozen_sub_deposit >= 0
        assert min(self.cash_available, self.funding_shortfall) >= 0
        assert not (self.cash_available and self.funding_shortfall)
        for kind, total in (("FIXED_SUB", self.cash_frozen_fixed),
                            ("CREATE_CASH_SUB", self.cash_frozen_sub_deposit)):
            assert total == sum((i.frozen_amount for i in self.pending_settlements
                                 if i.kind == kind and not i.settled and not i.advanced_on), ZERO)
        assert self.cash_frozen_component == sum(
            (i.frozen_amount for i in self.pending_settlements
             if i.kind == "CASH_COMPONENT_DIFF" and not i.settled), ZERO)
        assert self.cash_frozen_orders == sum((o.frozen for o in self._orders.values()), ZERO)
