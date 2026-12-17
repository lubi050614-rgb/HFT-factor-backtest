"""Research-only premium entry check. No change to trading, matching or risk defaults."""
from collections import Counter
from copy import copy
from decimal import Decimal as D
import json
from types import SimpleNamespace

from arbbench.panel import ETF, STORE
from arbbench.protocol import guard, sha
from arbbench.sell import Routed
from backtest_review import replay_stages, train_gate
from backtest_review.verify_cash import read_pcf
from hft_platform.arb import ArbRiskGuard, PCFSnapshot
from hft_platform.arb.pcf import SubstituteFlag


def projection(net, legs, components, etf_mark, shares):
    """Assume planned stocks all fill, unchanged marks, then sell all created units.

    Mandatory fixed cash has no share delta. A shortfall on an optional component
    consumes existing stock or creates an equal negative substitution exposure.
    """
    substitute = sum((leg.cash for symbol, leg in legs.items()
                      if components[symbol].substitute_flag == SubstituteFlag.ALLOW), D(0))
    exit_net = net-substitute
    return dict(net=net, new_substitution=-substitute, after_creation=exit_net+etf_mark*shares,
                after_exit=exit_net)


class EntryCheck(Routed):
    def __init__(self, policy, risk, enabled, **options):
        super().__init__(policy, **options)
        self.check = enabled
        self.budget = ArbRiskGuard(risk)
        self.openings = {}
        self.blocked = Counter()
        self.first_block = {}
        self.exits = {}
        self.sell_batches = {}
        self.clock_only = 0

    def _open(self, ctx, book, premium, threshold):
        obs = dict(ts=ctx.now, power=ctx.portfolio.buying_power)
        if premium:
            net, _, pending, missing = self.budget.exposures(ctx.portfolio, ctx.market)
            if abs(net) != ctx.unhedged_notional:
                raise ArithmeticError("Incomplete risk snapshot")
            obs.update(projection(net, self._legs[True], self._components, book.mark_price, self._shares))
            obs.update(pending=pending, missing=sorted(missing))
            reason = ("missing" if missing else "working" if ctx.working_orders else
                      "exit_limit" if abs(obs["after_exit"]) > self.budget.config.max_unhedged_notional
                      else None)
            obs["warning"] = reason
            if self.check and reason:
                self.blocked[reason] += 1
                self.first_block.setdefault(reason, obs)
                return None
        result = super()._open(ctx, book, premium, threshold)
        if result is not None:
            self.openings[self.arb_id] = obs
        return result


class BudgetSession(replay_stages.Replay):
    def _callback(self, method, *args):
        # For this fixed IOC strategy, an intermediate local rejection updates
        # next_retry and removes one pending symbol. No intent is possible until
        # the last leg. Still process every report in original heap order.
        st = self.strategy
        if (type(st) is EntryCheck and method == st.on_order_event and not st.active
                and st.state == "SELLING_BASKET" and len(st._pending) > 1):
            event, = args
            if (event.status == "REJECTED" and event.side == "SELL"
                    and event.reason == "max_unhedged_notional" and not event.arrival_ts
                    and event.symbol in st._pending and event.tag.startswith(f"{st.arb_id}:")):
                if method(SimpleNamespace(now=self.now), event) is not None:
                    raise ArithmeticError("Unexpected intermediate intent")
                st.clock_only += 1
                return
        return super()._callback(method, *args)

    def _account_view(self):
        p = super()._account_view()
        # The compact baseline view omits uncertain obligations. The check needs
        # those quantities, never a future published amount or settlement price.
        p.pending_settlements.extend(copy(item) for item in self.portfolio.pending_settlements
                                     if not item.settled and item.announced_amount is None
                                     and item.kind.endswith("_CASH_SUB"))
        return p

    def _preflight(self, legs):
        reason = super()._preflight(legs)
        if legs and all(o.side == "SELL" for o in legs) and reason == "max_unhedged_notional":
            key = legs[0].tag.split(":")[0]
            net, _, pending, missing = self.risk_guard.exposures(self.portfolio, self.market)
            value = sum(max(o.price,self.market.get(o.symbol).mark_price)*o.qty for o in legs)
            if missing or self.working_orders or abs(net-value) <= max(
                    abs(net), self.risk_guard.config.max_unhedged_notional):
                raise ArithmeticError("Unexpected risk rejection")
            batches = self.strategy.sell_batches
            if key not in batches:
                batches[key] = dict(first=self.now, net=net, pending=pending, value=value,
                                    projected=net-value, legs=len(legs), count=0, rejected_orders=0)
            group = batches[key]
            group["count"] += 1
            group["rejected_orders"] += len(legs)
            group["last"] = self.now
        if len(legs) == 1 and legs[0].symbol == ETF and legs[0].side == "SELL":
            order = legs[0]
            key = order.tag.split(":")[0]
            stats = self.strategy.exits.setdefault(key, dict(counts=Counter(), first={}))
            state = reason or "passed"
            stats["counts"][state] += 1
            if state not in stats["first"]:
                net, gross, pending, missing = self.risk_guard.exposures(self.portfolio,self.market)
                book = self.market.get(ETF)
                price = max(order.price, book.mark_price) if book else order.price
                stats["first"][state] = dict(ts=self.now, net=net, pending=pending, gross=gross,
                    missing=sorted(missing), price=price, qty=order.qty, projected=net-price*order.qty,
                    available=self.portfolio._free_sellable(ETF, True, self.t_plus_etf),
                    power=self.portfolio.buying_power, tag=order.tag, working=len(self.working_orders))
        return reason


class Experiment:
    modes = dict(residual="residual", budget="residual")
    session = BudgetSession

    def __init__(self, expected):
        self.expected = expected

    def prepare(self, day):
        guard("panel",[day])
        if day not in train_gate.DAYS or self.expected["day"] != day:
            raise ValueError("Wrong day")
        folder = STORE/ETF/day
        for name,digest in self.expected["sha256"].items():
            if sha(folder/name) != digest:
                raise ValueError("Source changed")
        pcf = PCFSnapshot.from_dict(json.loads((folder/"pcf.json").read_text()))
        if pcf != read_pcf(day):
            raise ValueError("PCF changed")
        return folder, pcf

    def strategy(self, key, risk, options):
        if risk.max_unhedged_notional != D(5_000_000):
            raise ValueError("Risk cap changed")
        return EntryCheck("original", risk, key == "budget", **options)

    def diagnostics(self, session):
        st = session.strategy
        if set(st.openings) != set(st.round_triggers):
            raise ArithmeticError("Opening count")
        return dict(openings=st.openings, exits=st.exits, blocked=st.blocked, first_block=st.first_block,
                    sell_batches=st.sell_batches, clock_only=st.clock_only,
                    samples=len(session.equity_curve),
                    above_limit=sum(s["unhedged_notional"] > st.budget.config.max_unhedged_notional
                                    for s in session.equity_curve))
