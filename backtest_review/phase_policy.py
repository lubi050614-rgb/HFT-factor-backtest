"""Frozen training policies. Execute with local books and reports only."""
from collections import Counter
from copy import copy
from dataclasses import dataclass
from decimal import Decimal as D
from types import SimpleNamespace as NS

from arbbench.panel import ETF
from arbbench.sell import Routed
from backtest_review.discount_probe import AskDebit
from backtest_review.replay_stages import Replay
from backtest_review.pilot_input import require
from backtest_review.train_budget import CAPITAL
from hft_platform.arb.strategy import InstantArbStrategy, _limit, _sweep

ARMS = ("base","pause","debit","depth","reserve","dynamic")
PROTECTED = ("depth","reserve","dynamic")
CASH = ("reserve","dynamic")


@dataclass(frozen=True, slots=True)
class SubstitutionRisk:
    """Local marks only. Positive net means net pending purchases, not P&L."""
    asof: int
    net: D | None
    gross: D | None
    count: int
    missing: int

    def valid_at(self, now):
        return self.asof == now and not self.missing and self.net is not None and self.gross is not None


def substitution_risk(portfolio, market, now, stale_ns):
    net = gross = D(0)
    missing = count = 0
    for item in portfolio.pending_settlements:
        if item.settled or item.announced_amount is not None or not item.kind.endswith("_CASH_SUB"):
            continue
        require(item.kind in ("CREATE_CASH_SUB","REDEEM_CASH_SUB"), "unknown substitution type")
        count += 1
        book = market.get(item.symbol)
        if (not book or not book.valid or not book.exch_ts <= getattr(book,"local_ts",book.exch_ts) <= now
                or now-book.exch_ts > stale_ns):
            missing += 1
            continue
        price = book.mark_price
        if price is None or not price.is_finite() or price <= 0:
            missing += 1
            continue
        value = price * item.shares
        gross += value
        net += value if item.kind == "CREATE_CASH_SUB" else -value
    return SubstitutionRisk(now, None if missing else net, None if missing else gross, count, missing)


def threshold(power):
    used = min(D(1),max(D(0),1-D(power)/CAPITAL))
    return 1+2*used


class Strategy(Routed):
    def __init__(self, arm, paused, options):
        super().__init__("original",**options)
        self.arm,self.paused = arm,paused
        self.debit = AskDebit()
        self.openings = {}
        self.opening_risk = {}
        self.filtered = Counter()
        self.candidates = {}

    def on_order_event(self, ctx, event):
        if event.side=="BUY" and event.symbol==ETF and event.status in ("PARTIAL_FILL","FILLED"):
            self.debit.reported([event])
        return super().on_order_event(ctx,event)

    def admit(self, ctx, signal, premium, depth, bp, risk):
        require(risk.asof == ctx.now, "risk clock")
        # The account view is a private copy. Leave the actual ledger, fees,
        # purchase limits and all downstream order checks untouched.
        power = ctx.portfolio.buying_power
        if self.arm in CASH:
            ctx.portfolio.cash_available -= D(CAPITAL)/10
        self._legs[premium] = signal._legs[premium].copy()
        self._totals[premium] = signal._totals[premium]
        self._expiry = signal._expiry.copy()
        intent = InstantArbStrategy._open(self,ctx,ctx.market.get(ETF),premium,bp)
        if intent:
            self.opening_risk[self.arb_id] = risk
            self.openings[self.arb_id] = dict(power=power,bp=bp,depth=depth)
        return intent


class Session(Replay):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.rejections = Counter()
        self.batches = Counter()
        self.last_reject = {}
        self.partial_orders = Counter()
        self.etf_bought = Counter()
        self.etf_sold = Counter()

    def _log(self,order,status,qty,**extra):
        event = super()._log(order,status,qty,**extra)
        key,_,kind = order.tag.partition(":")
        if status=="REJECTED":
            self.rejections[event.reason] += 1
            # Preserve the first and last timestamp for _analyze. Rejected orders
            # carry no fees, fills or message cost. All still receive callbacks.
            if key in self.last_reject:
                j = self.last_reject[key]
                if j is not None:
                    self.orders_log[j] = self.orders_log.pop()
                else:
                    self.last_reject[key] = len(self.orders_log)-1
            else:
                self.last_reject[key] = None
        elif status=="CANCELLED" and 0 < qty < order.qty:
            self.partial_orders[kind] += 1
        if order.is_etf and status in ("PARTIAL_FILL","FILLED"):
            (self.etf_bought if order.side=="BUY" else self.etf_sold)[key] += qty
        return event

    def _preflight(self,legs):
        reason = super()._preflight(legs)
        if reason:
            self.batches[reason] += 1
        return reason

    def _callback(self,method,*args):
        st = self.strategy
        if method == st.on_order_event:
            ev, = args
            if len(st._pending)>1 or ev.status in ("ACCEPTED","PARTIAL_FILL"):
                require(method(NS(now=self.now),ev) is None,"Unexpected intermediate order")
                return
        return super()._callback(method,*args)


class Signals(InstantArbStrategy):
    """Compute the 1 bp residual candidate once per local event, before account checks."""
    def __init__(self,sessions,options):
        super().__init__(**options)
        self.sessions = sessions
        lead = sessions[0]
        self.ctx = NS(pcf=lead._decision_pcf,market=lead.market,fee_schedule=lead.fee_schedule,
                      cross_market_create_cash=True,cross_market_redeem_cash=True)
        self.on_init(self.ctx)

    def deliver(self,event):
        self.ctx.now = event.local_ts
        self.ctx.market = self.sessions[0].market
        self.ready = []
        for s in self.sessions:
            st = s.strategy
            if event.symbol==ETF:
                st.debit.observe(event.payload)
            if st.state!="IDLE":
                if event.symbol in st._remaining:
                    s._callback(st.on_market,event)
            elif not st.paused and st.daily_rounds < st.max_daily_rounds and s.now>=st.next_open:
                self.ready.append(s)
        self.on_market(self.ctx,event)

    def _open(self,ctx,book,premium,minimum):
        if not self.ready:
            return
        limit = _limit(book,not premium,True,self.sweep_slippage_ticks)
        filled,value = _sweep(book,not premium,self._shares,limit)
        total = self._totals[premium]
        if filled != self._shares or total<=0:
            return
        edge = value-total if premium else total-value
        if edge*10000<total or any(t<ctx.now for t in self._expiry.values()):
            return
        fees = ctx.fee_schedule
        fee = self.sessions[0].portfolio.calc_trade_fee(ETF,True,"SELL" if premium else "BUY",value,fees)["total"]
        cr = fees.cr_fixed_fee+ctx.pcf.nav_per_basket*(fees.create_fee_rate if premium else fees.redeem_fee_rate)
        net = (edge-fee-cr)*10000
        if net<total:
            return
        if premium:
            visible = sum(q for p,q in book.bids[:10] if p>=limit)
            cost = sum(l.qty*l.limit+(l.deposit or l.cash) for l in self._legs[True].values())
            cost += max(0,ctx.pcf.est_cash_component)
        else:
            cost = self._shares*limit
        stop = False
        for s in self.ready:
            st = s.strategy
            if st.arm=="pause" and stop:
                st.paused = True
                st.filtered["stop"] += 1
                continue
            power = s.portfolio.buying_power
            if power<cost:
                st.filtered["power"] += 1
                continue
            depth = visible if premium else st.debit.remaining(book,limit)
            if st.arm not in ("base","pause") and depth<self._shares:
                st.filtered["debit"] += 1
                continue
            if st.arm in PROTECTED and depth*10 < 11*self._shares:
                st.filtered["buffer"] += 1
                continue
            if st.arm in CASH and power-cost < CAPITAL//10:
                st.filtered["reserve"] += 1
                continue
            bp = threshold(power) if st.arm=="dynamic" else minimum
            if net < total*bp:
                st.filtered["threshold"] += 1
                continue
            old = st.daily_rounds
            # The fast callback's portfolio omits unannounced items. Pass only
            # immutable pre-order amounts from this account on the local clock.
            risk = substitution_risk(s.portfolio,ctx.market,ctx.now,st.stale_ns)
            s._callback(st.admit,self,premium,depth,bp,risk)
            if st.daily_rounds>old:
                if st.arm=="base" and not premium and depth<self._shares:
                    stop = True
            else:
                st.filtered["other"] += 1
        self.ready = [s for s in self.ready if not s.strategy.paused and s.strategy.state=="IDLE"
                      and s.now>=s.strategy.next_open]
