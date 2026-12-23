"""Causal cells + capital strategy for a single main-engine basket account."""

from collections import Counter, deque
from dataclasses import replace
from datetime import date, datetime, timezone, timedelta
from decimal import Decimal as D
import json

from .feed import exchange_open
from .pcf import SubstituteFlag
from .portfolio import ZERO
from .research_settlement import ManagerScenario
from .strategy import InstantArbStrategy, _limit, _sweep

NS = 10**9
GRID = 50_000_000
HOLDS = (1, 2, 3, 5, 10, 30, 60)
BUCKETS = {"all": (0, None), "<1": (0, 1), "1-2": (1, 2), "2-5": (2, 5),
           "5-10": (5, 10), ">=10": (10, None)}
LIMITS = ("creation_limit", "redemption_limit", "net_creation_limit", "net_redemption_limit")
CST = timezone(timedelta(hours=8))


def check_dates(days, stage):
    lo, hi = {"train": ("2026-07-01", "2026-08-31"),
              "benchmark": ("2026-09-01", "2026-09-30")}[stage]
    if any(not lo <= date.fromisoformat(str(day)).isoformat() <= hi for day in days):
        raise ValueError("Research replay outside selected time split")


def trailing_dc(history, day):
    """Each C is paired by economic date with that day's E and prior basket NAV."""
    values = {}
    for row in history:
        economic, published = row["trade_date"], row["published"]
        if not (date(2026, 7, 1) <= date.fromisoformat(economic)
                < date.fromisoformat(published) <= date.fromisoformat(day)) or economic in values:
            raise ValueError("Unpublished or duplicate historical dC")
        bp = D(str(row["dc_bp"]))
        if not bp.is_finite():
            raise ValueError("Nonfinite historical dC")
        values[economic] = min(abs(bp), D(30))
    sample = [values[k] for k in sorted(values)[-20:]]
    return sum(sample, ZERO) / len(sample) if len(sample) >= 10 else None


def caps(info, unit):
    """PCF limits are in shares. Explicit null denotes an unlimited field."""
    result = []
    for name in LIMITS:
        limits = [info[name], info[name + "_per_account"]]
        if any(x is not None and (type(x) is not int or x < 0) for x in limits):
            raise ValueError("Invalid PCF limit")
        result.append(min((x // unit for x in limits if x is not None), default=None))
    for i, name in enumerate(("allow_creation", "allow_redemption")):
        if info[name] not in (0, 1):
            raise ValueError("Missing PCF permission")
        if not info[name]:
            result[i] = 0
    return result


class ResearchArbStrategy(InstantArbStrategy):
    quote_context = True
    decision_grid_ns = GRID
    l3_depth = (15, 20)

    def __init__(self, threshold_bp=10, bucket="all", stage="train", sweep_slippage_ticks=10,
                 stale_ns=10 * NS, net_max="0.2", settlement_mode="broker"):
        if threshold_bp not in (5, 10) or bucket not in BUCKETS or stage not in ("train", "benchmark"):
            raise ValueError("Invalid research variant")
        self.net_max = D(str(net_max))
        if settlement_mode not in ("broker", "scenario"):
            raise ValueError("Unknown settlement mode")
        self.manager = ManagerScenario() if settlement_mode == "scenario" else None
        if not 0 < self.net_max <= 1:
            raise ValueError("Invalid net limit")
        self.threshold, self.bucket, self.stage = threshold_bp, bucket, stage
        super().__init__(cooldown_ns=0, max_daily_rounds=10**7, sweep_slippage_ticks=sweep_slippage_ticks,
                         stale_ns=stale_ns, close_cutoff_hhmmss=145700)

    def validate_run(self, data, exe):
        check_dates(data.dates + data.settlement_dates, self.stage)
        if (data.feed_latency_ns != GRID or exe.entry_latency_ns != GRID or exe.latency_model != "constant"
                or data.exchange_feed_latency_ns or exe.exchange_entry_latency_ns or exe.basket_order_spacing_ns
                or exe.seed_positions or exe.allow_created_etf_redeem or exe.t_plus_etf != 1
                or not exe.cross_market_create_cash or not exe.cross_market_redeem_cash
                or not exe.max_cash_ratio_enforce or not data.trading_hours_only):
            raise ValueError("Research requires 50 ms feed/entry, unseeded T+1 account and PCF enforcement")

    def load_day(self, path):
        self.inputs = json.loads(path.read_text(encoding="utf-8-sig"), parse_float=D)

    def on_init(self, ctx):
        super().on_init(ctx)
        check_dates([ctx.trade_date], self.stage)
        data = self.inputs
        if (data["trade_date"], data["etf_symbol"]) != (ctx.trade_date, self._etf):
            raise ValueError("Wrong research day or instrument")
        if ctx.ratio_scope != "local" or ctx.enforce_redeem_ratio:
            raise ValueError("Research requires local creation-only cash ratio terms")
        self.nav = ctx.pcf.nav_per_basket
        if not self.nav.is_finite() or self.nav <= 0:
            raise ValueError("Missing prior basket NAV")
        self.equity = ctx.portfolio.total_equity(ctx.portfolio.last_marks)
        self.trail = trailing_dc(data["history"], ctx.trade_date)
        self.limits = caps(data["pcf_limits"], self._shares)
        self.creates = self.redeems = 0
        self.windows = set()
        self.retries = deque()
        self.stats = Counter()
        self.candidates = []
        self.implied = None
        self.pending_bars = deque()
        self.samples = deque()
        self.lag = data["lag_ns"]
        cutoff = date.fromisoformat(data["fit_through"])
        if (type(self.lag) is not int or self.lag < 0 or self.lag % GRID or
                not date(2026, 7, 1) <= cutoff <= date(2026, 8, 31) or
                cutoff >= date.fromisoformat(ctx.trade_date)):
            raise ValueError("Invalid or forward-fitted index lag")
        start = int(datetime.fromisoformat(ctx.trade_date).replace(tzinfo=CST).timestamp()) * NS
        last_end = last_visible = start
        for bar in data["bars"]:
            end, visible = bar["end_ns"], bar["visible_ns"]
            if (type(end) is not int or type(visible) is not int or end % (60 * NS)
                    or not last_end < end <= visible < start + 86400 * NS
                    or visible <= last_visible or not exchange_open(end - 1)
                    or not exchange_open(end - self.lag - 1)):
                raise ValueError("Invalid minute clock")
            last_end, last_visible = end, visible
            self.samples.append((end - self.lag + GRID, bar))

    def _stock(self, ctx, c, book, buy):
        leg = super()._stock(ctx, c, book, buy)
        if not leg or not leg.substitute_reference:
            return leg
        # A decision estimate only. Never book this as the manager's actual fill.
        # Deduct physical shares before valuing a residual against the same ladder.
        levels = book.asks if buy else book.bids
        skip, left, value = leg.qty, c.shares - leg.qty, ZERO
        for price, size in levels[:self.l3_depth[0]]:
            used = min(skip, size)
            skip -= used
            take = min(size - used, left)
            value += take * price
            left -= take
            if not left:
                break
        boundary = book.limit_up if buy else book.limit_down
        value += left * (boundary or book.pre_close)
        rate = D("0.0001141") if buy else D("0.0006141")
        return replace(leg, cash=value * (1 + rate if buy else 1 - rate))

    def on_market(self, ctx, event):
        # Keep the basket up to date even while buying, in CR, or awaiting an exit.
        c = self._components.get(event.symbol)
        if c and c.shares and c.substitute_flag != SubstituteFlag.MUST:
            if self.manager and c.is_cross_market:
                self.manager.observe(event.payload)
            self._expiry[c.symbol] = event.exch_ts + self.stale_ns
            self._update(ctx, c, event.payload)

    def _minute(self, ctx, ts):
        while self.samples and self.samples[0][0] <= ts:
            sample, bar = self.samples.popleft()
            value = None
            if sample == ts and all(t >= ts for t in self._expiry.values()):
                value = ctx.pcf.est_cash_component
                for c in self._components.values():
                    if c.substitute_flag == SubstituteFlag.MUST:
                        value += c.fixed_create_cash
                    elif c.shares:
                        book = ctx.market.get(c.symbol)
                        if not book or not book.valid or book.mark_price <= 0:
                            value = None
                            break
                        value += book.mark_price * c.shares
            self.pending_bars.append((bar, value))
        while self.pending_bars and self.pending_bars[0][0]["visible_ns"] <= ts:
            bar, value = self.pending_bars.popleft()
            self.implied = None
            if value is not None:
                # IOPV includes the PCF's rounded quantities, fixed cash and E.
                r = D(str(bar["index_return"])) + D(str(bar["dividend_bp"])) / 10000
                if not r.is_finite():
                    raise ValueError("Nonfinite index return")
                self.implied = (self.nav * (1 + r) - value) * 10000 / self.nav
                self.end_ns = bar["end_ns"]
                self.stats["minutes"] += 1

    def _net(self, ctx, book, premium):
        if len(self._legs[premium]) != len(self._components):
            return
        limit = _limit(book, not premium, True, self.sweep_slippage_ticks)
        qty, value = _sweep(book, not premium, self._shares, limit, depth=self.l3_depth[1])
        if qty != self._shares:
            return
        fees = ctx.fee_schedule
        etf_fee = ctx.portfolio.calc_trade_fee(self._etf, True, "SELL" if premium else "BUY", value, fees)
        cr = fees.cr_fixed_fee + self.nav * (fees.create_fee_rate if premium else fees.redeem_fee_rate)
        edge = value - self._totals[premium] if premium else self._totals[premium] - value
        return (edge - etf_fee["total"] - cr) * 10000 / self.nav

    def _gate(self, premium, x):
        lo, hi = BUCKETS[self.bucket]
        if x < lo or (hi is not None and x >= hi):
            return "bucket"
        if self.trail is None or self.trail >= 5:
            return "history"
        if self.state != "IDLE":
            return "busy"
        creates, redeems = self.creates + premium, self.redeems + (not premium)
        net = creates - redeems
        if any(cap is not None and n > cap for n, cap in zip((creates, redeems, net, -net), self.limits)):
            return "pcf_limit"
        if self.nav > self.equity / 2:
            return "unit"
        if abs(net) * self.nav > self.net_max * self.equity:
            return "net"

    def _can_reserve(self, ctx, required):
        return max(required, self.nav) <= ctx.portfolio.buying_power - self.equity / 10

    def on_decision(self, ctx, ts):
        self._minute(ctx, ts)
        if not exchange_open(ts) or not exchange_open(ts + GRID):
            self.windows.clear()
            self.retries.clear()
            self.implied = None
            return
        sell = None
        while self.retries and self.retries[0] < ts:
            self.retries.popleft()
        if self.retries and ts == self.retries[0] and not self._pending and self._remaining:
            self.retries.popleft()
            sell = super()._sell(ctx, self.exit_tag)
            self.exit_tag = "CHASE"
        book = ctx.market.get(self._etf)
        if (self.implied is None or ts - self.end_ns >= 120 * NS or not book or not book.valid
                or ts - book.exch_ts > self.stale_ns or any(t < ts for t in self._expiry.values())):
            self.windows.clear()
            return sell
        fresh = []
        for premium in (True, False):
            x = self._net(ctx, book, premium)
            if x is None or x <= 0 or x + (-self.implied if premium else self.implied) <= self.threshold:
                self.windows.discard(premium)
            elif premium not in self.windows:
                self.windows.add(premium)
                fresh.append((x, premium))
        order = None
        for x, premium in sorted(fresh, reverse=True):
            reason = self._gate(premium, x)
            if not reason:
                order = self._open(ctx, book, premium, ZERO)
                reason = "submitted" if order else "reserve_or_terms"
            self.stats[reason] += 1
            self.candidates.append(dict(ts=ts, direction="CREATE" if premium else "REDEEM",
                                        xnet0=x, implied_bp=self.implied, result=reason,
                                        arb_id=self.arb_id if reason == "submitted" else None))
        return sell or order

    def _sell(self, ctx, action):
        if not self._remaining:
            return self._idle()
        # Report-driven balances only. An order sent at g+h arrives at g+50ms+h.
        start = self.round_triggers[self.arb_id]["start_ts"]
        self.exit_tag = action
        self.retries = deque(start + h * NS for h in HOLDS if start + h * NS >= ctx.now
                             and exchange_open(start + h * NS + GRID)
                             and (start // NS + 28800) // 43200 == ((start // NS + 28800 + h) // 43200))

    def _idle(self):
        self.retries.clear()
        super()._idle()

    def on_timer(self, ctx, ts):
        # Equity sampling must never submit orders.
        return None

    def on_cr_event(self, ctx, event):
        if event.status == "ACCEPTED" and event.tag == f"{self.arb_id}:{event.direction}":
            if self.manager:
                self.manager.accept(event, self._components)
            self.creates += event.direction == "CREATE"
            self.redeems += event.direction == "REDEEM"
        return super().on_cr_event(ctx, event)

    def diagnostics(self):
        return dict(threshold_bp=self.threshold, bucket=self.bucket, trail_bp=self.trail,
                    counts=dict(self.stats), candidates=self.candidates, end_state=self.state,
                    unsold=dict(self._remaining))
