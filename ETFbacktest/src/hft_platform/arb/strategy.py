"""One report-driven IOC arbitrage round at a time."""

from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from importlib import import_module

from hft_platform.ledger import dec

from .engine import AssetOrderIntent, BaseArbStrategy, BasketOrderIntent, CreateIntent, RedeemIntent
from .pcf import SubstituteFlag
from .portfolio import ZERO, MultiAssetPortfolio


def _limit(book, buy, etf, ticks):
    tick = Decimal("0.001" if etf else "0.01")
    best = book.best_ask if buy else book.best_bid
    if not best or book.is_suspended:
        return ZERO
    price = max(best + tick * (ticks if buy else -ticks), book.limit_down, tick)
    return min(book.limit_up, price) if book.limit_up > 0 else price


def _sweep(book, buy, qty, limit, slices=None, depth=10):
    left, value = qty, ZERO
    for price, size in (book.asks if buy else book.bids)[:depth]:
        if not limit or (price > limit if buy else price < limit):
            break
        if price > 0 and size > 0:
            take = min(left, size)
            if slices is not None:
                slices.append((price, take))
            value += take * price
            left -= take
            if not left:
                break
    return qty - left, value


@dataclass(frozen=True)
class _Leg:
    qty: int
    value: Decimal
    fee: Decimal
    limit: Decimal
    cash: Decimal = ZERO
    deposit: Decimal = ZERO
    reference: Decimal = ZERO
    executable_qty: int = 0
    executable_value: Decimal = ZERO
    residual_qty: int = 0
    residual_value: Decimal = ZERO
    stress_loss: Decimal = ZERO
    substitute_reference: Decimal = ZERO


class InstantArbStrategy(BaseArbStrategy):
    """Keep executable basket estimates incrementally as individual quotes change."""

    l3_depth = (10, 10)

    def __init__(
        self, baskets: int = 1, min_premium_bps: float = 10.0, min_discount_bps: float = 10.0,
        cooldown_ns: int = 5_000_000_000, max_daily_rounds: int = 50,
        enable_premium: bool = True, enable_discount: bool = True, allow_cash_sub: bool = True,
        cross_market_cash: bool = True, sweep_slippage_ticks: int = 2,
        stale_ns: int = 10_000_000_000, close_cutoff_hhmmss: int = 145000,
        enable_residual_chase: bool = True,
        exit_mode: str = "strict", residual_haircut_bps: float = 10,
        reserve_shortfalls: bool = True, rejection_retry_ns: int = 1_000_000_000,
    ):
        if type(baskets) is not int or baskets < 1 or any(
            type(v) is not int or v < 0 for v in
            (cooldown_ns, max_daily_rounds, sweep_slippage_ticks, stale_ns, close_cutoff_hhmmss,
             rejection_retry_ns)
        ):
            raise ValueError("Invalid basket count, clock or order limit")
        hour, mmss = divmod(close_cutoff_hhmmss, 10000)
        minute, second = divmod(mmss, 100)
        if hour >= 24 or minute >= 60 or second >= 60:
            raise ValueError("Invalid HHMMSS cutoff")
        self.cutoff = hour * 3600 + minute * 60 + second
        self.baskets = baskets
        self.thresholds = {}
        if enable_premium:
            self.thresholds[True] = dec(min_premium_bps)
        if enable_discount:
            self.thresholds[False] = dec(min_discount_bps)
        self.cooldown_ns, self.max_daily_rounds = cooldown_ns, max_daily_rounds
        self.allow_cash_sub, self.cross_market_cash = allow_cash_sub, cross_market_cash
        self.sweep_slippage_ticks, self.stale_ns = sweep_slippage_ticks, stale_ns
        self.enable_residual_chase = enable_residual_chase
        if exit_mode not in ("strict", "residual", "legacy") or not 0 <= residual_haircut_bps <= 10000:
            raise ValueError("Invalid residual scenario")
        self.exit_mode = exit_mode
        self.haircut = dec(residual_haircut_bps) / 10000
        self.reserve_shortfalls = reserve_shortfalls
        self.rejection_retry_ns = rejection_retry_ns
        self.round_triggers = {}
        self.state = "IDLE"

    def on_init(self, ctx):
        self.state = "IDLE"
        self.arb_id = None
        self.daily_rounds = self.next_open = 0
        self.next_retry = 0
        self._pending = set()
        self._refresh = False
        self._remaining = Counter()
        self._components = ctx.pcf.component_map()
        self._legs = {buy: {} for buy in self.thresholds}
        self._totals = {buy: ctx.pcf.est_cash_component * self.baskets for buy in self.thresholds}
        self._expiry = {}
        self._etf = ctx.pcf.etf_symbol
        self._shares = ctx.pcf.unit_shares * self.baskets
        for c in self._components.values():
            if not c.shares or c.substitute_flag == SubstituteFlag.MUST:
                self._update(ctx, c, None)

    def _stock(self, ctx, c, book, buy):
        qty = c.shares * self.baskets
        if c.substitute_flag == SubstituteFlag.MUST or not qty:
            cash = (c.fixed_create_cash if buy else c.fixed_redeem_cash) * self.baskets
            return _Leg(0, ZERO, ZERO, ZERO, cash if c.substitute_flag == SubstituteFlag.MUST else ZERO)
        if not book.valid or book.mark_price <= 0:
            return None
        optional = c.substitute_flag == SubstituteFlag.ALLOW
        remote = c.is_cross_market and (not buy or optional)
        if remote:
            forced = ctx.cross_market_create_cash if buy else ctx.cross_market_redeem_cash
            if forced and not self.cross_market_cash:
                return None
            remote = forced
        limit = ZERO if remote else _limit(book, buy, False, self.sweep_slippage_ticks)
        filled, value = _sweep(book, buy, qty, limit, depth=self.l3_depth[0])
        cash = deposit = ZERO
        if buy and filled % 100:
            filled, value = _sweep(book, buy, filled // 100 * 100, limit, depth=self.l3_depth[0])
        executable, shown = filled, value
        residual = 0
        marked = loss = reference = ZERO
        if filled < qty:
            if buy and not (optional and self.allow_cash_sub):
                return None
            if buy or remote:
                if book.pre_close <= 0:
                    return None
                reference = (qty - filled) * book.pre_close
                cash = (qty - filled) * book.mark_price
                if buy:
                    deposit = reference * (1 + c.premium_ratio)
            else:
                # The unquoted part is exposed until a later IOC or the closing mark.
                if not self.enable_residual_chase or self.exit_mode == "strict":
                    return None
                residual = qty - filled
                marked = residual * (book.best_bid or book.mark_price)
                loss = marked * self.haircut if self.exit_mode == "residual" else ZERO
                value += marked - loss
                filled = qty
        fee = MultiAssetPortfolio.calc_trade_fee(
            c.symbol, False, "BUY" if buy else "SELL", value, ctx.fee_schedule
        )["total"]
        return _Leg(filled, value, fee, limit, cash, deposit, qty * book.pre_close,
                    executable, shown, residual, marked, loss, reference)

    def _update(self, ctx, c, book):
        for buy, legs in self._legs.items():
            old = legs.pop(c.symbol, None)
            if old:
                self._totals[buy] -= old.value + old.cash + (old.fee if buy else -old.fee)
            leg = self._stock(ctx, c, book, buy)
            if leg:
                legs[c.symbol] = leg
                self._totals[buy] += leg.value + leg.cash + (leg.fee if buy else -leg.fee)

    def on_market(self, ctx, event):
        if self.daily_rounds < self.max_daily_rounds and event.symbol in self._components:
            c = self._components[event.symbol]
            if c.shares and c.substitute_flag != SubstituteFlag.MUST:
                self._expiry[c.symbol] = event.exch_ts + self.stale_ns
                self._update(ctx, c, event.payload)
        if self.state != "IDLE":
            if event.symbol in self._remaining:
                if self._pending:
                    self._refresh = True
                    return
                return self._chase(ctx)
            return
        if (self.daily_rounds >= self.max_daily_rounds or ctx.now < self.next_open
                or (ctx.now // 10**9 + 8 * 3600) % 86400 >= self.cutoff):
            return
        book = ctx.market.get(self._etf)
        if not book or not book.valid or ctx.now - book.exch_ts > self.stale_ns:
            return
        for premium, threshold in self.thresholds.items():
            if len(self._legs[premium]) != len(self._components):
                continue
            intent = self._open(ctx, book, premium, threshold)
            if intent:
                return intent

    def _open(self, ctx, book, premium, threshold):
        limit = _limit(book, not premium, True, self.sweep_slippage_ticks)
        filled, etf = _sweep(book, not premium, self._shares, limit, depth=self.l3_depth[1])
        if filled != self._shares or (not premium and filled % 100):
            return
        total = self._totals[premium]
        edge = etf - total if premium else total - etf
        if total <= 0 or edge * 10000 < total * threshold:
            return
        if any(expiry < ctx.now for expiry in self._expiry.values()):
            return
        legs = self._legs[premium]
        fees = ctx.fee_schedule
        nav = ctx.pcf.nav_per_basket * self.baskets
        if nav <= 0:
            nav = sum((leg.reference or leg.cash for leg in legs.values()), ZERO)
        sub = sum((leg.substitute_reference for s, leg in legs.items()
                   if getattr(ctx,"ratio_scope","all") == "all" or not self._components[s].is_cross_market), ZERO)
        base = nav
        if getattr(ctx, "ratio_denominator", "nav") == "etf_pre_close" and (
                premium or getattr(ctx, "enforce_redeem_ratio", False)):
            if book.pre_close <= 0:
                return
            base = self._shares * book.pre_close
        if getattr(ctx,"ratio_denominator","nav") == "basket_reference":
            if any(leg.reference<=0 and leg.qty for leg in legs.values()):
                return
            base = sum((leg.reference or leg.cash for leg in legs.values()),ZERO)
        if ((premium or getattr(ctx, "enforce_redeem_ratio", False)) and ctx.max_cash_ratio_enforce
                and sub > ctx.pcf.max_cash_ratio * base):
            return
        cr_fee = fees.cr_fixed_fee + nav * (fees.create_fee_rate if premium else fees.redeem_fee_rate)
        etf_fee = ctx.portfolio.calc_trade_fee(
            self._etf, True, "SELL" if premium else "BUY", etf, fees
        )["total"]
        if (edge - etf_fee - cr_fee) * 10000 < total * threshold:
            return
        if premium:
            required = ZERO
            for symbol, leg in legs.items():
                frozen = leg.qty * leg.limit
                component = self._components[symbol]
                if self.reserve_shortfalls and self.allow_cash_sub and component.substitute_flag == SubstituteFlag.ALLOW:
                    if leg.qty and leg.reference <= 0:
                        return
                    frozen = max(frozen, (leg.reference - leg.substitute_reference) * (1 + component.premium_ratio))
                required += frozen + ctx.portfolio.calc_trade_fee(
                    symbol, False, "BUY", frozen, fees
                )["total"]
            create_cash = sum((leg.deposit or leg.cash for leg in legs.values()), ZERO)
            required += create_cash + max(ZERO, ctx.pcf.est_cash_component * self.baskets) + cr_fee
        else:
            frozen = limit * filled
            required = frozen + ctx.portfolio.calc_trade_fee(self._etf, True, "BUY", frozen, fees)["total"]
            required += max(ZERO, -ctx.pcf.est_cash_component * self.baskets) + cr_fee
        if not self._can_reserve(ctx, required):
            return

        self.daily_rounds += 1
        self.next_open = ctx.now + self.cooldown_ns
        self.arb_id = f"ARB-{len(self.round_triggers) + 1:04d}"
        physical = {s: leg for s, leg in legs.items() if leg.qty}
        stock_fee = sum((leg.fee for leg in legs.values()), ZERO)
        levels = {self._etf: []}
        _sweep(book, not premium, filled, limit, levels[self._etf], self.l3_depth[1])
        for symbol, leg in physical.items():
            stock = ctx.market.get(symbol)
            levels[symbol] = []
            quoted, _ = _sweep(stock, premium, leg.qty, leg.limit, levels[symbol], self.l3_depth[0])
            if quoted < leg.qty and self.exit_mode == "legacy":
                levels[symbol].append((stock.best_bid or stock.mark_price, leg.qty - quoted))
        residual_value = sum((leg.residual_value for leg in physical.values()), ZERO)
        stress_loss = sum((leg.stress_loss for leg in physical.values()), ZERO)
        self.round_triggers[self.arb_id] = dict(
            direction="PREMIUM" if premium else "DISCOUNT", start_ts=ctx.now,
            baskets=self.baskets, etf_shares=filled, etf_price=etf / filled, etf_value=etf,
            basket_values={s: leg.value for s, leg in physical.items()},
            basket_quantities={s: leg.qty for s, leg in physical.items()},
            basket_prices={s: leg.value / leg.qty for s, leg in physical.items()},
            benchmark_levels=levels, est_cash_component=ctx.pcf.est_cash_component * self.baskets,
            cash_sub_value=sum((leg.cash for leg in legs.values()), ZERO),
            theoretical_edge=edge + stock_fee, estimated_fees=stock_fee + etf_fee + cr_fee,
            residual_qty=sum(leg.residual_qty for leg in physical.values()),
            residual_value=residual_value, stress_loss=stress_loss,
            executable_value=sum((leg.executable_value for leg in physical.values()), ZERO),
            immediate_net_edge=edge-etf_fee-cr_fee-residual_value+stress_loss,
        )
        self._bought = Counter()
        if not premium:
            self.state = "BUYING_ETF"
            self._pending = {self._etf}
            return AssetOrderIntent(self._etf, "BUY", limit, filled, tag=f"{self.arb_id}:ETF_BUY")
        self.state = "BUYING_BASKET"
        self._pending = set(physical)
        if not physical:
            return self._create()
        tag = f"{self.arb_id}:BASKET_BUY"
        orders = tuple(AssetOrderIntent(s, "BUY", leg.limit, leg.qty, tag=tag) for s, leg in physical.items())
        return BasketOrderIntent(orders, self.arb_id, tag)

    def _can_reserve(self, ctx, required):
        return required <= ctx.portfolio.buying_power

    def _create(self):
        self.state = "CREATING"
        return CreateIntent(self._etf, self.baskets, self.allow_cash_sub, f"{self.arb_id}:CREATE")

    def _idle(self):
        self.state = "IDLE"
        self.arb_id = None
        self._remaining.clear()

    def on_order_event(self, ctx, event):
        symbol = event.symbol
        if symbol not in self._pending or not event.tag.startswith(f"{self.arb_id}:"):
            return
        if event.status in ("PARTIAL_FILL", "FILLED"):
            if event.side == "BUY":
                self._bought[symbol] += event.qty
            else:
                self._remaining[symbol] -= event.qty
                if not self._remaining[symbol]:
                    del self._remaining[symbol]
        if event.status not in ("FILLED", "CANCELLED", "REJECTED"):
            return
        if event.status == "REJECTED" and event.side == "SELL":
            self.next_retry = ctx.now + self.rejection_retry_ns
        self._pending.remove(symbol)
        if self._pending:
            return
        if self.state == "BUYING_ETF":
            if self._bought[self._etf] != self._shares:
                return self._unwind(ctx)
            self.state = "REDEEMING"
            return RedeemIntent(self._etf, self.baskets, f"{self.arb_id}:REDEEM")
        if self.state == "BUYING_BASKET":
            for s, qty in self.round_triggers[self.arb_id]["basket_quantities"].items():
                if self._bought[s] < qty and (not self.allow_cash_sub or
                                              self._components[s].substitute_flag == SubstituteFlag.FORBID):
                    return self._unwind(ctx)
            return self._create()
        if not self._remaining or not self.enable_residual_chase:
            self._idle()
        elif self._refresh:
            return self._chase(ctx)

    def _unwind(self, ctx):
        # A failed opening can only be reversed to the extent permitted by T+1.
        self._remaining = Counter({
            s: min(qty, ctx.portfolio.get_bucket(s).sellable(s == self._etf, ctx.t_plus_etf))
            for s, qty in self._bought.items()
        })
        self._remaining = +self._remaining
        if not self.enable_residual_chase or not self._remaining:
            return self._idle()
        self.state = "SELLING_ETF" if self._etf in self._remaining else "SELLING_BASKET"
        return self._sell(ctx, "CHASE")

    def on_cr_event(self, ctx, event):
        if self.state not in ("CREATING", "REDEEMING") or event.tag != f"{self.arb_id}:{event.direction}":
            return
        if event.status != "ACCEPTED":
            return self._unwind(ctx)
        if event.direction == "CREATE":
            self.state = "SELLING_ETF"
            self._remaining = Counter({self._etf: event.etf_shares})
            return self._sell(ctx, "ETF_SELL")
        self.state = "SELLING_BASKET"
        self._remaining = Counter(event.physical_deliveries)
        return self._sell(ctx, "BASKET_SELL")

    def _sell(self, ctx, action):
        self._refresh = False
        orders = []
        tag = f"{self.arb_id}:{action}"
        for s, qty in self._remaining.items():
            book = ctx.market.get(s)
            if not book or ctx.now - book.exch_ts > self.stale_ns:
                continue
            limit = _limit(book, False, s == self._etf, self.sweep_slippage_ticks)
            if limit:
                orders.append(AssetOrderIntent(s, "SELL", limit, qty, tag=tag))
        self._pending = {o.symbol for o in orders}
        if orders:
            return BasketOrderIntent(tuple(orders), self.arb_id, tag)
        if not self._remaining or not self.enable_residual_chase:
            self._idle()

    def _chase(self, ctx):
        if ctx.now >= self.next_retry and self.enable_residual_chase and self._remaining and not self._pending:
            return self._sell(ctx, "CHASE")

    def on_timer(self, ctx, ts):
        return self._chase(ctx)


def load_arb_strategy(cfg: dict) -> BaseArbStrategy:
    module, name = cfg["entry_point"].split(":")
    strategy = getattr(import_module(module), name)(**cfg.get("params", {}))
    if not isinstance(strategy, BaseArbStrategy):
        raise TypeError("Expected a BaseArbStrategy")
    return strategy
