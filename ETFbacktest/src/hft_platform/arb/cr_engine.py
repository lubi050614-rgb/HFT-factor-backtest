"""Plan each basket in full before booking deliveries and settlement obligations."""

from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from typing import Callable
from uuid import uuid4

from hft_platform.ledger import dec

from .pcf import PCFSnapshot, SubstituteFlag
from .portfolio import ZERO, FeeSchedule, MultiAssetPortfolio, PendingSettlement


@dataclass
class CREvent:
    cr_id: str
    ts: int
    trade_date: str
    direction: str
    etf_symbol: str
    baskets: int
    etf_shares: int
    status: str = "REJECTED"
    reason: str = ""
    physical_deliveries: dict[str, int] = field(default_factory=dict)
    cash_substitutions: dict[str, dict] = field(default_factory=dict)
    cash_sub_ratio: Decimal = ZERO
    est_cash_component_total: Decimal = ZERO
    sub_deposit_frozen: Decimal = ZERO
    cr_fee: Decimal = ZERO
    tag: str = ""
    acceptance_no: int = 0
    cash_ratio_amount: Decimal = ZERO
    cash_ratio_base: Decimal = ZERO
    remote_preliminary: Decimal = ZERO
    terms_status: str = "LOCAL"
    arrival_ts: int = 0

    def reject(self, reason):
        self.reason = reason
        return self


@dataclass(frozen=True)
class SettlementResult:
    settlement_id: str
    kind: str
    symbol: str
    settle_date: str
    cash_delta: Decimal
    pnl: Decimal


def _reference(component, shares, prices, redeem=False):
    price = prices.get(component.symbol)
    if price is not None:
        price = dec(price)
        if price.is_finite() and price > 0:
            return shares * price
    fixed = component.fixed_redeem_cash if redeem else component.fixed_create_cash
    if fixed > 0 and component.shares:
        return fixed * shares / component.shares
    return None


@dataclass
class CreationRedemptionEngine:
    cross_market_create_cash: bool = True
    cross_market_redeem_cash: bool = True
    allow_created_etf_redeem: bool = False
    single_market_settlement_days: int = 1
    cross_market_settlement_days: int = 2
    max_cash_ratio_enforce: bool = True
    settlement_date: Callable[[date, int], date] | None = None
    cash_component_settlement_days: int = 2
    ratio_scope: str = "all"
    redeem_discount: Decimal | None = None
    enforce_redeem_ratio: bool = False
    ratio_denominator: str = "nav"

    def __post_init__(self):
        if self.ratio_denominator not in ("nav", "basket_reference", "etf_pre_close"):
            raise ValueError("Invalid cash ratio base")
        if self.ratio_scope not in ("all", "local"):
            raise ValueError("Invalid cash ratio scope")
        if self.redeem_discount is not None:
            self.redeem_discount = dec(self.redeem_discount)
            if not ZERO <= self.redeem_discount <= 1:
                raise ValueError("Invalid redemption discount")

    def _terms(self, event, pcf, nav, ref_prices):
        remote = {c.symbol for c in pcf.components if c.is_cross_market}
        creating = event.direction == "CREATE"
        amount = ZERO
        for symbol, row in event.cash_substitutions.items():
            if row["flag"] == "MUST":
                continue
            if self.ratio_scope == "all" or symbol not in remote:
                amount += row["reference_amount"]
            if symbol in remote:
                if creating:
                    event.remote_preliminary += row["frozen_amount"]
                elif self.redeem_discount is not None:
                    row["advance"] = row["reference_amount"] * (1 - self.redeem_discount)
                    event.remote_preliminary += row["advance"]
        event.cash_ratio_amount = amount
        if self.ratio_denominator == "etf_pre_close" and (creating or self.enforce_redeem_ratio):
            price = ref_prices.get(pcf.etf_symbol)
            if price is None or dec(price) <= 0:
                return "missing_etf_pre_close"
            nav = dec(price) * event.etf_shares
        if self.ratio_denominator == "basket_reference":
            nav = ZERO
            for component in pcf.components:
                if component.substitute_flag == SubstituteFlag.MUST:
                    cash = component.fixed_create_cash if creating else component.fixed_redeem_cash
                    nav += cash * event.baskets
                elif component.shares:
                    value = _reference(component,component.shares*event.baskets,ref_prices,redeem=not creating)
                    if value is None:
                        return "missing_ref_price"
                    nav += value
        event.cash_ratio_base = nav
        event.cash_sub_ratio = amount / nav if nav else ZERO
        forced = self.cross_market_create_cash if creating else self.cross_market_redeem_cash
        if remote and forced:
            event.terms_status = "UNVERIFIED"
            key = "fixed_cash_substitute" if creating else "redeem_cash_substitute"
            expected = (pcf.summary_cash_row or {}).get(key)
            if expected is not None and (creating or self.redeem_discount is not None):
                if expected * event.baskets != event.remote_preliminary:
                    event.terms_status = "MISMATCH"
                    return "remote_cash_mismatch"
                event.terms_status = "SUMMARY_MATCH"
        if self.max_cash_ratio_enforce and (creating or self.enforce_redeem_ratio):
            if amount > nav * pcf.max_cash_ratio:
                return "max_cash_ratio_exceeded"

    def _due(self, pcf, override, *, component=False):
        day = date.fromisoformat(pcf.trade_date)
        if override:
            due = date.fromisoformat(override)
            if due < day:
                raise ValueError("Settlement precedes trade")
            return due.isoformat()
        days = (self.cash_component_settlement_days if component else
                self.cross_market_settlement_days if pcf.is_cross_market_etf()
                else self.single_market_settlement_days)
        if not isinstance(days, int) or days < 0:
            raise ValueError("Settlement lag must be a nonnegative integer")
        if self.settlement_date:
            return self.settlement_date(day, days).isoformat()
        while days > 0:
            day += timedelta(days=1)
            if day.weekday() < 5:
                days -= 1
        return day.isoformat()

    @staticmethod
    def _event(pcf, baskets, ts, direction):
        valid = type(baskets) is int and baskets >= 1
        event = CREvent(uuid4().hex, ts, pcf.trade_date, direction, pcf.etf_symbol, baskets,
                        pcf.unit_shares * baskets if valid else 0)
        if not valid:
            return event.reject("invalid_baskets")
        event.est_cash_component_total = pcf.est_cash_component * baskets
        return event

    def create(self, portfolio: MultiAssetPortfolio, pcf: PCFSnapshot, baskets, ref_prices,
               ts, fee_schedule: FeeSchedule, allow_cash_sub=True, next_settle_date=None) -> CREvent:
        event = self._event(pcf, baskets, ts, "CREATE")
        if event.reason:
            return event
        plans = {}
        must = sub_value = physical_value = ZERO
        missing_physical_price = False
        nav = pcf.nav_per_basket * baskets
        for c in pcf.components:
            qty = c.shares * baskets
            if c.substitute_flag == SubstituteFlag.MUST:
                amount = c.fixed_create_cash * baskets
                must += amount
                event.cash_substitutions[c.symbol] = dict(flag="MUST", shares=qty, amount=amount)
                continue
            if not qty:
                continue
            forced_cash = (c.substitute_flag == SubstituteFlag.ALLOW and c.is_cross_market
                           and self.cross_market_create_cash)
            delivered = 0
            if not forced_cash:
                plan = portfolio.delivery_plan(c.symbol, False, qty)
                delivered = sum(plan.values())
                if delivered:
                    plans[c.symbol] = plan
                    event.physical_deliveries[c.symbol] = delivered
                    if nav <= 0:
                        value = _reference(c, delivered, ref_prices)
                        missing_physical_price |= value is None
                        physical_value += value or ZERO
            shortfall = qty - delivered
            if not shortfall:
                continue
            if c.substitute_flag == SubstituteFlag.FORBID:
                return event.reject("insufficient_forbidden_stock")
            if not allow_cash_sub:
                return event.reject("cash_sub_disabled")
            value = _reference(c, shortfall, ref_prices)
            if value is None:
                return event.reject("missing_ref_price")
            deposit = value * (1 + c.premium_ratio)
            sub_value += value
            event.sub_deposit_frozen += deposit
            event.cash_substitutions[c.symbol] = dict(
                flag="ALLOW", shares=shortfall, reference_amount=value, frozen_amount=deposit,
            )

        # Mandatory payments are final cash outlays, separate from the substitutable shortfall.
        if nav <= 0:
            if missing_physical_price and (sub_value or fee_schedule.create_fee_rate):
                return event.reject("missing_ref_price")
            nav = must + physical_value + sub_value
        if reason := self._terms(event, pcf, nav, ref_prices):
            return event.reject(reason)
        event.cr_fee = nav * fee_schedule.create_fee_rate + fee_schedule.cr_fixed_fee
        needed = max(ZERO, event.est_cash_component_total) + must + event.sub_deposit_frozen + event.cr_fee
        if portfolio.funding_shortfall or portfolio.buying_power < needed:
            return event.reject("insufficient_cash")
        return self._book(portfolio, pcf, event, plans, -needed, next_settle_date)

    def redeem(self, portfolio: MultiAssetPortfolio, pcf: PCFSnapshot, baskets, ref_prices,
               ts, fee_schedule: FeeSchedule, next_settle_date=None) -> CREvent:
        event = self._event(pcf, baskets, ts, "REDEEM")
        if event.reason:
            return event
        plan = portfolio.delivery_plan(pcf.etf_symbol, True, event.etf_shares,
                                       self.allow_created_etf_redeem)
        if sum(plan.values()) < event.etf_shares:
            return event.reject("insufficient_redeemable_etf")
        nav = pcf.nav_per_basket * baskets
        must = sub_value = physical_value = ZERO
        for c in pcf.components:
            qty = c.shares * baskets
            if c.substitute_flag == SubstituteFlag.MUST:
                amount = c.fixed_redeem_cash * baskets
                must += amount
                event.cash_substitutions[c.symbol] = dict(flag="MUST", shares=qty, amount=amount)
            elif qty and c.is_cross_market and self.cross_market_redeem_cash:
                value = _reference(c, qty, ref_prices, redeem=True)
                if value is None:
                    return event.reject("missing_ref_price")
                sub_value += value
                event.cash_substitutions[c.symbol] = dict(
                    flag=c.substitute_flag.value, shares=qty, reference_amount=value, frozen_amount=ZERO,
                )
            elif qty:
                event.physical_deliveries[c.symbol] = qty
                if nav <= 0:
                    value = _reference(c, qty, ref_prices, redeem=True)
                    if value is None and fee_schedule.redeem_fee_rate:
                        return event.reject("missing_ref_price")
                    physical_value += value or ZERO
        if nav <= 0:
            nav = must + physical_value + sub_value
        if reason := self._terms(event, pcf, nav, ref_prices):
            return event.reject(reason)
        event.cr_fee = nav * fee_schedule.redeem_fee_rate + fee_schedule.cr_fixed_fee
        delta = min(ZERO, event.est_cash_component_total) - event.cr_fee
        if portfolio.funding_shortfall or portfolio.buying_power + delta < 0:
            return event.reject("insufficient_cash")
        return self._book(portfolio, pcf, event, {pcf.etf_symbol: plan}, delta, next_settle_date)

    def _book(self, portfolio, pcf, event, plans, cash_delta, next_settle_date):
        creating = event.direction == "CREATE"
        pending = []
        event.acceptance_no = portfolio.cr_count + 1

        def add(kind, symbol, shares, frozen, reference, due):
            pending.append(PendingSettlement(
                f"{event.cr_id}-{len(pending)}", kind, event.cr_id, pcf.etf_symbol, symbol,
                shares, frozen, reference, pcf.trade_date, due,
                channel=pcf.channel, direction=event.direction, baskets=event.baskets,
                acceptance_no=event.acceptance_no,
            ))

        estimate = -event.est_cash_component_total if creating else event.est_cash_component_total
        reserve = max(ZERO, -estimate)
        add("CASH_COMPONENT_DIFF", pcf.etf_symbol, event.etf_shares, reserve, estimate,
            self._due(pcf, next_settle_date, component=True))
        sub_due = None
        fixed_reserve = ZERO
        for symbol, sub in event.cash_substitutions.items():
            sub_due = sub_due or self._due(pcf, next_settle_date)
            if sub["flag"] == "MUST":
                fixed = sub["amount"] * (-1 if creating else 1)
                if not fixed:
                    continue
                fixed_reserve += max(ZERO, -fixed)
                add("FIXED_SUB", symbol, sub["shares"], max(ZERO, -fixed), fixed, sub_due)
                pending[-1].announced_amount = fixed
                pending[-1].visible_date = pending[-1].clearing_date = pcf.trade_date
            else:
                add(event.direction + "_CASH_SUB", symbol, sub["shares"],
                    sub["frozen_amount"], sub["reference_amount"], sub_due)
                pending[-1].advance = -sub["frozen_amount"] if creating else sub.get("advance", ZERO)

        for symbol, plan in plans.items():
            bucket = portfolio.positions[symbol]
            bucket.yd -= plan["yd"]
            bucket.bought_today -= plan["bought_today"]
            bucket.created_today -= plan["created_today"]
        if creating:
            portfolio.get_bucket(pcf.etf_symbol).created_today += event.etf_shares
        else:
            for symbol, qty in event.physical_deliveries.items():
                portfolio.get_bucket(symbol).redeemed_today += qty
        portfolio.cash_available += cash_delta
        portfolio.cash_frozen_component += reserve
        portfolio.cash_frozen_fixed += fixed_reserve
        portfolio.track_cash()
        portfolio.cash_frozen_sub_deposit += event.sub_deposit_frozen
        portfolio.pending_settlements.extend(pending)
        portfolio.fees[event.direction.lower() + "_fee"] += event.cr_fee
        portfolio.cr_count += 1
        event.status = "ACCEPTED"
        return event

    def apply_pcf(self, portfolio: MultiAssetPortfolio, pcf: PCFSnapshot):
        """Opening publication event. Revalue prior obligations without moving cash."""
        if pcf.pre_date is None or pcf.actual_cash_component is None:
            return
        updates = []
        for item in portfolio.pending_settlements:
            if item.kind != "CASH_COMPONENT_DIFF" or (
                item.etf_symbol, item.channel, item.trade_date
            ) != (pcf.etf_symbol, pcf.channel, pcf.pre_date):
                continue
            if item.shares != item.baskets * pcf.unit_shares:
                raise ValueError("PCF unit change requires explicit reconciliation")
            sign = -1 if item.direction == "CREATE" else 1
            amount = sign * item.baskets * pcf.actual_cash_component
            if item.announced_amount is None:
                updates.append((item, amount))
            elif item.announced_amount != amount:
                raise ValueError("Conflicting cash component announcements")
        for item, amount in updates:
            item.announced_amount = amount
            item.visible_date = item.clearing_date = pcf.trade_date

    @staticmethod
    def confirm_substitution(portfolio, cr_id, symbol, amount, visible_date, payment_date):
        """Record a broker-confirmed all-in cost or net sale receipt, never a mark."""
        matches = [i for i in portfolio.pending_settlements
                   if i.cr_id == cr_id and i.symbol == symbol and i.kind.endswith("_CASH_SUB")]
        if len(matches) != 1:
            raise ValueError("Unknown or ambiguous substitution")
        item, = matches
        visible = date.fromisoformat(visible_date).isoformat()
        payment = date.fromisoformat(payment_date).isoformat()
        amount = dec(amount)
        if (not amount.is_finite() or amount < 0 or visible < item.trade_date
                or payment < max(visible, item.settle_date)):
            raise ValueError("Invalid substitution confirmation")
        signed = -amount if item.direction == "CREATE" else amount
        if item.announced_amount is not None:
            if (signed, visible, payment) != (item.announced_amount, item.visible_date, item.payment_due):
                raise ValueError("Conflicting substitution confirmation")
            return
        item.visible_date = item.clearing_date = visible
        item.announced_amount, item.payment_due = signed, payment

    def settle_end_of_day(self, portfolio: MultiAssetPortfolio, pcf: PCFSnapshot | None, settle_prices,
                          current_date, slippage_bps=ZERO) -> list[SettlementResult]:
        """Handoff of collateral and final refund are distinct ledger events."""
        if slippage_bps:
            raise ValueError("Settlement requires confirmed amounts, not simulated slippage")
        today = date.fromisoformat(current_date).isoformat()
        results = []

        def post(kind, due, delta, pnl=ZERO):
            portfolio.cash_available += delta
            portfolio.realized_settlement_pnl += pnl
            results.append(SettlementResult(item.settlement_id, kind, item.symbol, due, delta, pnl))
            portfolio.cash_ledger.append(dict(trade_date=item.trade_date, cr_id=item.cr_id,
                symbol=item.symbol, kind=kind, due_date=due, paid_on=today, available_delta=delta,
                pnl=pnl, amount=item.advance if kind == "SUB_ADVANCE" else item.settled_amount))

        for item in portfolio.pending_settlements:
            if item.settled or item.settle_date > today:
                continue
            if item.kind.endswith("_CASH_SUB") and not item.advanced_on:
                if item.advance:
                    portfolio.cash_frozen_sub_deposit -= item.frozen_amount
                    post("SUB_ADVANCE", item.settle_date, item.advance + item.frozen_amount)
                item.advanced_on = today
            due = item.payment_due or item.settle_date
            if item.clearing_date is None or item.clearing_date > today or due > today:
                continue
            amount = item.announced_amount
            if item.kind in ("CASH_COMPONENT_DIFF", "FIXED_SUB"):
                if item.kind == "FIXED_SUB":
                    portfolio.cash_frozen_fixed -= item.frozen_amount
                else:
                    portfolio.cash_frozen_component -= item.frozen_amount
                delta = item.frozen_amount + amount
                pnl = amount - item.reference_amount
            else:
                delta = amount - item.advance
                pnl = amount + (item.reference_amount if item.direction == "CREATE" else -item.reference_amount)
            item.settled, item.settled_on = True, today
            item.settled_amount, item.settlement_pnl = amount, pnl
            post(item.kind, due, delta, pnl)
        portfolio.track_cash()
        return results
