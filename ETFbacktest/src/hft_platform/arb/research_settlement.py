"""Optional scenario estimates, kept separate from broker confirmations."""

from collections import defaultdict
from dataclasses import replace
from datetime import date
from decimal import Decimal as D, ROUND_HALF_UP
import json

from .feed import exchange_open
from .settlement_rules import (
    DailyStockBar, FIFODemand, FIFOExecution, SingleMarketSubSettler, SubConfirmation,
    allocate_fifo_buybacks,
)


class ManagerScenario:
    """Single account. No intraday buying power is granted by a modeled price."""

    def __init__(self):
        self.demands = defaultdict(list)
        self.executions = defaultdict(list)
        self.bars = {}
        self.dividends = {}
        self.days = []
        self.records = []
        self.settler = SingleMarketSubSettler()

    def accept(self, event, components):
        for symbol, sub in event.cash_substitutions.items():
            if sub["flag"] == "MUST" or not components[symbol].is_cross_market:
                continue
            key = (symbol, event.direction)
            demand = FIFODemand(event.cr_id, event.acceptance_no, sub["shares"])
            self.demands[key].append((event.ts + 60 * 10**9, demand))

    def observe(self, book):
        # Consume at most one snapshot per due batch. A later batch cannot
        # reclaim depth already assigned against this same price update.
        if not book.valid or not exchange_open(book.exch_ts):
            return
        for direction in ("CREATE", "REDEEM"):
            key = (book.symbol, direction)
            queue = self.demands.get(key)
            if not queue:
                continue
            due = sum(d.shares for ts, d in queue if ts <= book.exch_ts)
            if not due:
                continue
            fills = self.executions[key]
            # One pricing attempt per newly eligible batch. Do not accumulate
            # unchanged depth across quotes to complete a short fill.
            attempted = sum(size for size, _ in fills)
            if due <= attempted:
                continue
            left = due - attempted
            buy = direction == "CREATE"
            rate = D("1.0001141") if buy else D("0.9993859")
            batch = []
            for price, size in (book.asks if buy else book.bids)[:15]:
                take = min(left, size)
                if take > 0 and price > 0:
                    batch.append(FIFOExecution(take, price * take * rate))
                    left -= take
                if not left:
                    break
            fills.append((due - attempted, batch))

    def opening(self, day, portfolio, path, calendar):
        if not calendar or (self.days and calendar(date.fromisoformat(self.days[-1]), 1) != day):
            raise ValueError("Manager scenario requires consecutive exchange sessions")
        today = day.isoformat()
        if self.days and path.exists():
            for row in json.loads(path.read_text(encoding="utf-8-sig"), parse_float=D):
                key = row["symbol"], row["trade_date"]
                if key[1] != self.days[-1] or key in self.bars:
                    raise ValueError("Expected unique previous-session buyback bars")
                close = D(str(row["close"]))
                self.bars[key] = DailyStockBar(key[1], close, close, close, close,
                                               D(str(row["vwap"])), row["volume"], row["suspended"])
                self.dividends[key] = D(str(row["dividend_per_share"]))
        self.days.append(today)
        pending = {(i.cr_id, i.symbol): i for i in portfolio.pending_settlements
                   if not i.settled and i.kind.endswith("_CASH_SUB")}
        records = []
        for (symbol, direction), queue in self.demands.items():
            fills = [f for _, batch in self.executions[symbol, direction] for f in batch]
            allocations = allocate_fifo_buybacks([d for _, d in queue], fills)
            for cr_id, allocation in allocations.items():
                item = pending.get((cr_id, symbol))
                if not item or allocation["unfilled_shares"]:
                    continue
                records.append(SubConfirmation(cr_id, symbol, allocation["total_cost"], today,
                                               max(today, item.settle_date), "remote_fifo_60s",
                                               item.trade_date))
        self.demands.clear()
        self.executions.clear()
        for item in pending.values():
            if (item.kind == "CREATE_CASH_SUB" and item.symbol[-2:] == item.etf_symbol[-2:]
                    and item.trade_date < self.days[-1] and self.days[-2] > item.trade_date
                    and item.announced_amount is None and (item.symbol, self.days[-2]) not in self.bars):
                raise ValueError("Missing local buyback bar; report suspensions explicitly")
        records.extend(self.settler.plan_confirmations(portfolio, today, self.days,
                                                       self.bars, self.dividends))
        # Simulated VWAP and FIFO splits may be repeating decimals. Fix precision
        # once per modeled all-in amount before posting to either ledger. Broker
        # amounts and the exact attribution and account checks are unchanged.
        records = [replace(r, amount=r.amount.quantize(D("0.00000001"), rounding=ROUND_HALF_UP))
                   for r in records]
        self.settler.apply_confirmations(portfolio, records)
        self.records.extend(vars(record) for record in records)
