"""Net basket exposure and message limits on the strategy's local clock."""

from collections import deque
from dataclasses import dataclass
from decimal import Decimal

from hft_platform.ledger import dec
from hft_platform.risk import compliance_metrics

from .portfolio import ZERO


@dataclass(frozen=True)
class ArbRiskConfig:
    max_unhedged_notional: Decimal = Decimal("500000")
    max_stale_weight_ratio: Decimal = Decimal("0.05")
    stale_ns: int = 10_000_000_000
    max_msgs_per_sec: int | None = 300
    max_daily_msgs: int | None = 20000
    max_cancel_ratio: float | None = 0.8
    min_orders_for_cancel_ratio: int = 200
    msg_fee: Decimal = ZERO
    max_gross_notional: Decimal | None = None


class ArbRiskGuard:
    def __init__(self, config: ArbRiskConfig | None = None, base_positions=None):
        self.config = config or ArbRiskConfig()
        self.base_positions = dict(base_positions or {})
        self.orders = self.cancels = self.peak = self.rejects = self.fills = 0
        self._window = deque()
        self._pcf = None

    def exposures(self, portfolio, market_view, base_positions=None):
        base = self.base_positions if base_positions is None else base_positions
        values = {}
        missing = set()
        pending = gross = ZERO
        def add(symbol, qty, reference=ZERO):
            if not qty:
                return ZERO
            book = market_view.get(symbol)
            price = book.mark_price if book else ZERO
            if price <= 0:
                missing.add(symbol)
                price = portfolio.last_marks.get(symbol, ZERO)
            amount = price * qty if price else reference
            values[symbol] = values.get(symbol, ZERO) + amount
            return amount

        for s in portfolio.positions.keys() | base.keys():
            b = portfolio.positions.get(s)
            gross += abs(add(s, (b.total() if b else 0) - base.get(s, 0)))
        for i in portfolio.pending_settlements:
            if not i.settled and i.announced_amount is None and i.kind.endswith("_CASH_SUB"):
                sign = -1 if i.direction == "CREATE" else 1
                amount = add(i.symbol, sign * i.shares, sign * i.reference_amount)
                gross += abs(amount)
                pending += amount
        return sum(values.values(), ZERO), gross, pending, missing

    def signed_notional(self, portfolio, pcf, market_view, base_positions=None):
        return self.exposures(portfolio, market_view, base_positions)[0]

    def check_budget(self, portfolio, market, orders=(), *, before=None):
        """Each side may fill completely while the other side never fills."""
        net, gross, _, missing = self.exposures(portfolio, market)
        c = self.config
        buys = sells = ZERO
        changes = {}
        for order in orders:
            book = market.get(order.symbol)
            if not book or book.mark_price <= 0:
                return "missing_risk_price"
            value = max(book.mark_price, dec(order.price)) * getattr(order, "remaining", order.qty)
            if c.max_gross_notional is not None:
                sides = changes.setdefault(order.symbol,[ZERO, ZERO])
                sides[order.side == "SELL"] += value
            if order.side == "BUY":
                buys += value
            else:
                sells += value
        if missing:
            return "missing_risk_price"
        if portfolio.funding_shortfall and buys:
            return "funding_shortfall"
        old_net, old_gross = (before or (net, gross))[:2]
        ceiling = max(abs(old_net), c.max_unhedged_notional)
        if max(abs(net + buys), abs(net - sells)) > ceiling:
            return "max_unhedged_notional"
        if c.max_gross_notional is not None:
            # Positions and substitution claims are grossed separately. Opposite
            # outstanding orders on one symbol cannot both maximize its absolute size.
            for symbol,(up,down) in changes.items():
                bucket = portfolio.positions.get(symbol)
                qty = (bucket.total() if bucket else 0) - self.base_positions.get(symbol,0)
                held = market.get(symbol).mark_price * qty
                gross += max(abs(held+up),abs(held-down)) - abs(held)
            if gross > max(c.max_gross_notional, old_gross):
                return "max_gross_notional"
        return None

    def unhedged_notional(self, portfolio, pcf, market_view, base_positions=None):
        return abs(self.signed_notional(portfolio, pcf, market_view, base_positions))

    def _expire(self, now_ts):
        while self._window and now_ts - self._window[0] >= 1_000_000_000:
            self._window.popleft()

    def record_message(self, now_ts, *, cancel=False):
        self._expire(now_ts)
        self.cancels += int(cancel)
        self.orders += int(not cancel)
        self._window.append(now_ts)
        self.peak = max(self.peak, len(self._window))

    def check_new_order(self, intent, portfolio, pcf, market_view, now_ts, reducing: bool) -> str | None:
        c = self.config
        if reason := self.check_budget(portfolio, market_view, [intent]):
            return reason
        if not reducing and market_view.stale_weight_ratio(pcf, now_ts, c.stale_ns) > c.max_stale_weight_ratio:
            return "stale_weight_ratio"
        return self.check_messages(now_ts)

    def check_messages(self, now_ts, count=1, cancel=False):
        c = self.config
        self._expire(now_ts)
        if c.max_msgs_per_sec is not None and len(self._window) + count > c.max_msgs_per_sec:
            reason = "rate_limit_1s"
        elif c.max_daily_msgs is not None and self.orders + self.cancels + count > c.max_daily_msgs:
            reason = "rate_limit_daily"
        elif (not cancel and c.max_cancel_ratio is not None and self.orders >= c.min_orders_for_cancel_ratio
              and self.cancels >= c.max_cancel_ratio * self.orders):
            reason = "cancel_ratio_limit"
        else:
            return None
        self.rejects += 1
        return reason

    def compliance_metrics(self):
        result = compliance_metrics(self.orders, self.cancels, self.peak, self.rejects,
                                    self.fills, self.config.msg_fee)
        result.update(reached_300_per_second=self.peak>=300,
                      reached_20000_per_day=self.orders+self.cancels>=20000,
                      fill_ratio_basis="fill_reports_per_order")
        return result
