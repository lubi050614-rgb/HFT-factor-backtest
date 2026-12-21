"""Cash substitution rules. All dates are exchange dates, all costs are unsigned."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Literal, TypedDict

from .cr_engine import CreationRedemptionEngine
from .pcf import PCFSnapshot, symbol_exchange
from .portfolio import ZERO, MultiAssetPortfolio, PendingSettlement


@dataclass(frozen=True)
class DailyStockBar:
    trade_date: str
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    vwap: Decimal
    volume: int
    suspended: bool = False


@dataclass(frozen=True)
class SubConfirmation:
    cr_id: str
    symbol: str
    amount: Decimal
    visible_date: str
    payment_date: str
    reason: str
    buy_date: str
    dividend_deduction: Decimal = ZERO


@dataclass(frozen=True)
class FIFOExecution:
    qty: int
    total_cost: Decimal


@dataclass(frozen=True)
class FIFODemand:
    cr_id: str
    acceptance_no: int
    shares: int


Bars = Mapping[tuple[str, str], DailyStockBar]
Dividends = Mapping[tuple[str, str], Decimal]


def _iso(day: str | date) -> str:
    return (date.fromisoformat(day) if isinstance(day, str) else day).isoformat()


def _positive(value: Decimal) -> bool:
    return value.is_finite() and value > 0


@dataclass(frozen=True)
class SingleMarketSubSettler:
    """Plan at the open from completed sessions only. Dates in bar keys are ISO."""

    target_normal_day: int = 1
    price_basis: Literal["vwap", "close"] = "vwap"
    buy_fee_rate: Decimal = Decimal("0.00015")
    slippage_bps: Decimal = ZERO
    refund_lag_days: int = 0
    max_normal_days: int = 2
    max_exchange_days: int = 20

    def __post_init__(self) -> None:
        for n in (self.target_normal_day, self.max_normal_days, self.max_exchange_days,
                  self.refund_lag_days):
            if type(n) is not int or n < 0:
                raise ValueError("Expected nonnegative integer trading-day counts")
        if not 1 <= self.target_normal_day <= self.max_normal_days or not self.max_exchange_days:
            raise ValueError("Invalid buy-back window")
        if self.price_basis not in ("vwap", "close"):
            raise ValueError("Invalid buy-back price basis")
        if any(not x.is_finite() or x < 0 for x in (self.buy_fee_rate, self.slippage_bps)):
            raise ValueError("Invalid buy-back fee or slippage")

    def _buy(self, item: PendingSettlement, days: list[str], start: int, today: int,
             bars: Bars) -> tuple[int, Decimal, str] | None:
        normal = 0
        cap = start + self.max_exchange_days
        for idx in range(start + 1, min(today, cap + 1)):
            bar = bars.get((item.symbol, days[idx]))
            if bar and not bar.suspended:
                normal += 1
                if normal == self.max_normal_days:
                    if _positive(bar.close):
                        return idx, bar.close, "t2_forced_close"
                    return None
                if normal >= self.target_normal_day:
                    if self.price_basis == "close" and _positive(bar.close):
                        return idx, bar.close, "close"
                    if self.price_basis == "vwap" and bar.volume > 0 and _positive(bar.vwap):
                        price = bar.vwap * (1 + self.slippage_bps / 10000)
                        return idx, price * (1 + self.buy_fee_rate), "vwap"
            if idx == cap:
                # A carried close on a suspension day is usable, never a future mark.
                for prior in range(idx, -1, -1):
                    last = bars.get((item.symbol, days[prior]))
                    if last and _positive(last.close):
                        return idx, last.close, "suspension_20d_cap"
        return None

    def plan_confirmations(
        self, portfolio: MultiAssetPortfolio, current_date: str | date,
        calendar: Sequence[str | date], daily_bars: Bars, dividends: Dividends | None = None,
    ) -> list[SubConfirmation]:
        """Require a complete exchange calendar from trade through visibility/payment."""
        days = [_iso(day) for day in calendar]
        if days != sorted(set(days)):
            raise ValueError("Expected strictly increasing exchange dates")
        indices = {day: i for i, day in enumerate(days)}
        today = indices.get(_iso(current_date))
        if today is None or today + self.refund_lag_days >= len(days):
            return []
        confirmations = []
        for item in portfolio.pending_settlements:
            if item.kind != "CREATE_CASH_SUB" or item.settled or item.announced_amount is not None:
                continue
            local, stock = symbol_exchange(item.etf_symbol), symbol_exchange(item.symbol)
            if local and stock and local != stock:
                continue
            start = indices.get(item.trade_date)
            if start is None or start + 1 >= today:
                continue
            buy = self._buy(item, days, start, today, daily_bars)
            if buy is None or buy[0] + 1 != today:
                continue
            idx, price, reason = buy
            deduction = sum((item.shares * cash for (symbol, ex_date), cash in
                             (dividends or {}).items() if symbol == item.symbol
                             and item.trade_date < _iso(ex_date) <= days[idx]), ZERO)
            payment = max(days[today + self.refund_lag_days], item.settle_date)
            confirmations.append(SubConfirmation(
                item.cr_id, item.symbol, item.shares * price + deduction, days[today],
                payment, reason, days[idx], deduction,
            ))
        return confirmations

    @staticmethod
    def apply_confirmations(portfolio: MultiAssetPortfolio,
                            confirmations: Iterable[SubConfirmation]) -> None:
        for record in confirmations:
            CreationRedemptionEngine.confirm_substitution(
                portfolio, record.cr_id, record.symbol, record.amount,
                record.visible_date, record.payment_date,
            )


class FIFOAllocation(TypedDict):
    filled_shares: int
    unfilled_shares: int
    buy_cost: Decimal
    forced_cost: Decimal
    total_cost: Decimal


def allocate_fifo_buybacks(
    demands: list[FIFODemand], executions: list[FIFOExecution],
    forced_close_price: Decimal | None = None,
) -> dict[str, FIFOAllocation]:
    """Filled shares are executions only. Forced settlement leaves no open shares."""
    if forced_close_price is not None and not _positive(forced_close_price):
        raise ValueError("Expected a positive forced close")
    for execution in executions:
        if (type(execution.qty) is not int or execution.qty <= 0
                or not execution.total_cost.is_finite() or execution.total_cost < 0):
            raise ValueError("Invalid execution")
    result: dict[str, FIFOAllocation] = {}
    cursor = used = 0
    allocated = ZERO
    for demand in sorted(demands, key=lambda d: d.acceptance_no):
        if (demand.cr_id in result or type(demand.shares) is not int or demand.shares < 0
                or type(demand.acceptance_no) is not int):
            raise ValueError("Invalid or duplicate demand")
        left = demand.shares
        cost = ZERO
        while left and cursor < len(executions):
            execution = executions[cursor]
            take = min(left, execution.qty - used)
            used += take
            left -= take
            if used == execution.qty:
                # Assign the Decimal division remainder to the last slice.
                cost += execution.total_cost - allocated
                cursor += 1
                used, allocated = 0, ZERO
            else:
                part = execution.total_cost * take / execution.qty
                cost += part
                allocated += part
        forced = ZERO if forced_close_price is None else left * forced_close_price
        result[demand.cr_id] = FIFOAllocation(
            filled_shares=demand.shares - left,
            unfilled_shares=left if forced_close_price is None else 0,
            buy_cost=cost, forced_cost=forced, total_cost=cost + forced,
        )
    return result


class RoundingDrift(TypedDict):
    pcf_weights: dict[str, Decimal]
    weight_differences: dict[str, Decimal]
    pcf_weight_sum: Decimal
    index_weight_sum: Decimal
    net_drift: Decimal
    total_abs_drift: Decimal
    zero_share_count: int


def pcf_rounding_drift(pcf: PCFSnapshot, index_weights: dict[str, Decimal],
                       prices: dict[str, Decimal], nav_per_basket: Decimal) -> RoundingDrift:
    """Signed differences are PCF minus index, including names absent on either side."""
    if not _positive(nav_per_basket):
        raise ValueError("Expected a positive basket NAV")
    weights = dict.fromkeys(index_weights, ZERO)
    zeros = 0
    for component in pcf.components:
        symbol = component.symbol
        if not component.shares:
            zeros += 1
            weights[symbol] = ZERO
        else:
            if not _positive(prices[symbol]):
                raise ValueError(f"Invalid price for {symbol}")
            weights[symbol] = component.shares * prices[symbol] / nav_per_basket
    diffs = {s: weight - index_weights.get(s, ZERO) for s, weight in weights.items()}
    return RoundingDrift(
        pcf_weights=weights, weight_differences=diffs,
        pcf_weight_sum=sum(weights.values(), ZERO), index_weight_sum=sum(index_weights.values(), ZERO),
        net_drift=sum(diffs.values(), ZERO), total_abs_drift=sum(map(abs, diffs.values()), ZERO),
        zero_share_count=zeros,
    )
