from collections import Counter, deque
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from math import isfinite
from statistics import mean, pstdev
from types import MappingProxyType

from .ledger import dec
from .fifo import HistoricalBook
from .risk import assess, compliance_metrics
from .strategy import Cancel, Context, OrderIntent, ReferencePrice


@dataclass
class Live:
    intent: OrderIntent
    remaining: int
    reported: int
    ahead: float = 0
    working: bool = False
    pulling: bool = False
    turnover: object = 0
    passive_filled: int = 0
    last_report: int = 0
    cutoff: int = 0
    arrival_ts: int = 0
    priority: int = 0


class Session:
    def __init__(self, events, portfolio, strategy, rule, execution, risk, *, history=None):
        self.p, self.strategy, self.rule = portfolio, strategy, rule
        self.cfg, self.risk = execution, risk
        self.model = execution["model"]
        self.queue, self.serial = [], count()
        self.orders, self.history, self.trades, self.curve = {}, [], [], []
        self.active = {}
        self.orders_sent = self.cancels_sent = self.peak_1s_msgs = self.rate_limit_rejects = 0
        self.msg_window = deque()
        self.msg_fee = dec(risk.get("msg_fee", 0.0))
        self.settled_msg_fee = dec(0)
        self.live_depth = self.depth = ((), ())
        self.available, self.consumed = {}, Counter()
        self.exchange_valid = self.valid = False
        self.last_quote = self.baseline = None
        self.mark = execution.get("initial_mark", 0)
        self.state, self.reason, self.cool = "HALT_AND_PULL", "startup", 0
        self.triggers = Counter()
        self._history = history or ()
        self._hist_idx = 0
        self._hist_len = len(self._history)
        self.invalid_ns = 0
        self.start = min(e.exch for e in events)
        self.end = max(e.local for e in events)
        self.now = self.start
        for e in events:
            self.push(e.exch,0,"exchange",e)
            self.push(e.local,3,"local",e)
        self.push(self.start,4,"timer",None)
        self.push(self.end,5,"finish",None)
        self.ended = False
        self.native = None
        self.book = (HistoricalBook(price_special_orders=bool(execution.get("price_special_orders", False)))
                     if self.model == "historical_fifo" else None)
        self.taken = Counter()
        self.priority = count()
        self.queue_trace = []
        self.ref_errors = deque(maxlen=risk.get("reference_window",32))
        self.price_changes = deque(maxlen=risk.get("volatility_window",32))
        self.reference_outlier = False

    def push(self,t,priority,kind,value):
        heappush(self.queue,(t,priority,next(self.serial),kind,value))

    def delay(self,kind):
        default = self.cfg[kind+"_latency_ns"]
        profile = self.cfg.get("latency_profile")
        return profile.delay(self.now,kind,default) if profile else default

    def ctx(self):
        reserved = [(o.intent,o.reported,o.turnover) for o in self.active.values()]
        return Context(self.now,float(self.p.cash),self.p.position,
                       tuple(self.active),float(self.p.available(self.rule,reserved,self.mark)))

    def record(self,oid,status,qty,**extra):
        i = self.orders[oid].intent
        self.history.append(dict(ts=self.now,order_id=oid,status=status,qty=qty,
                                 side=i.side,price=i.price,tif=i.tif,offset=i.offset,**extra))

    def compliance_metrics(self):
        return compliance_metrics(self.orders_sent, self.cancels_sent, self.peak_1s_msgs,
                                  self.rate_limit_rejects, len(self.trades), self.msg_fee)

    def expire_messages(self):
        while self.msg_window and self.now - self.msg_window[0] >= 1_000_000_000:
            self.msg_window.popleft()

    def record_message(self):
        self.expire_messages()
        self.msg_window.append(self.now)
        self.peak_1s_msgs = max(self.peak_1s_msgs, len(self.msg_window))

    def rate_rejection(self):
        self.expire_messages()
        per_second = self.risk.get("max_msgs_per_sec")
        daily = self.risk.get("max_daily_msgs")
        ratio = self.risk.get("max_cancel_ratio")
        if per_second is not None and len(self.msg_window) >= per_second:
            return "rate_limit_1s"
        if daily is not None and self.orders_sent + self.cancels_sent >= daily:
            return "rate_limit_daily"
        if (ratio is not None and self.orders_sent >= self.risk.get("min_orders_for_cancel_ratio", 200)
                and self.cancels_sent >= ratio * self.orders_sent):
            return "cancel_ratio_limit"

    def pull(self,oid):
        o = self.orders.get(oid)
        if o and o.reported and not o.pulling:
            o.pulling = True
            self.cancels_sent += 1
            self.record_message()
            self.record(oid,"PENDING_CANCEL",o.reported)
            self.push(self.now+self.delay("entry"),2,"cancel",oid)

    def submit(self,intents):
        for i in intents or ():
            if isinstance(i,ReferencePrice):
                if not isfinite(i.price) or i.price<=0:
                    raise ValueError("reference price must be finite and positive")
                error = i.price-self.mark
                self.reference_outlier = (len(self.ref_errors)>=2 and
                    abs(error-mean(self.ref_errors)) > self.risk.get("reference_z",5)*
                    max(self.rule["tick"],pstdev(self.ref_errors)))
                self.ref_errors.append(error)
                self.guard()
                continue
            if isinstance(i,Cancel):
                self.pull(i.order_id)
                continue
            oid = len(self.orders)+1
            if not isinstance(i,OrderIntent):
                raise TypeError("strategy must return OrderIntent or Cancel")
            o = self.orders[oid] = Live(i,0,0)
            legal = (i.side in ("BUY","SELL") and i.tif in ("LIMIT","IOC","GTX")
                     and isinstance(i.qty,int) and i.qty > 0 and i.qty % self.rule["lot"] == 0
                     and isfinite(i.price) and i.price > 0 and dec(i.price)%dec(self.rule["tick"]) == 0
                     and i.offset in ("OPEN","CLOSE_TODAY","CLOSE_YD"))
            sign = 1 if i.side == "BUY" else -1
            pending = self.active.values()
            projected = sign*self.p.position + i.qty + sum(v.reported for v in pending if v.intent.side == i.side)
            reducing = projected <= 0
            if (self.ended or not legal or self.state == "HALT_AND_PULL"
                or (self.state == "REDUCE_ONLY" and not reducing)
                or not self.p.eligible(i,self.rule,[(v.intent,v.reported,v.turnover) for v in pending],self.mark)):
                reason = self.reason if self.state != "NORMAL" else "validation"
            elif projected > self.risk["max_position"]:
                reason = "max_position"
            else:
                reason = None if reducing else self.rate_rejection()
                self.rate_limit_rejects += int(reason is not None)
            if reason is not None:
                self.record(oid,"REJECTED",i.qty,reason=reason)
                self.push(self.now,6,"notify",self.history[-1])
                continue
            o.remaining = o.reported = i.qty
            self.active[oid] = o
            self.orders_sent += 1
            self.record_message()
            self.record(oid,"PENDING_NEW",i.qty)
            self.push(self.now+self.delay("entry"),1,"arrival",oid)

    def report(self,oid,status,qty,price=0,source=None):
        o = self.orders[oid]
        o.last_report = max(o.last_report,self.now+self.delay("resp"))
        self.push(o.last_report,2,"report",(oid,status,qty,price,self.now,source or {}))

    def stop_order(self,oid,status):
        o = self.orders[oid]
        if not o.remaining:
            return
        if self.native:
            self.native.cancel(self.now,oid)
        for k,later in self.active.items():
            if k > oid and later.working and o.working and later.intent.side == o.intent.side and later.intent.price == o.intent.price:
                later.ahead = max(0,later.ahead-o.remaining)
        self.report(oid,status,o.remaining)
        o.remaining = 0
        o.working = False

    def fill(self,oid,q,px,source=None):
        o = self.orders[oid]
        o.remaining -= q
        o.working = bool(o.remaining)
        self.report(oid,"PARTIAL_FILL" if o.remaining else "FILLED",q,px,source)

    def arrival(self,oid):
        o = self.orders[oid]
        i = o.intent
        if not o.remaining:
            return
        if not self.exchange_valid or self.ended or (self.book and self.book.unpriced):
            self.stop_order(oid,"REJECTED")
            return
        buy = i.side == "BUY"
        o.arrival_ts = self.now
        o.priority = next(self.priority)
        levels = self.live_depth[int(buy)]
        opposing = "S" if buy else "B"
        if self.book:
            prices = self.book.ask_prices if buy else reversed(self.book.bid_prices)
            crossing = []
            for price in prices:
                px = price / 10000
                if (px > i.price if buy else px < i.price):
                    break
                crossing.append(px)
        else:
            crossing = [px for px, _ in levels if (px <= i.price if buy else px >= i.price)]
        if crossing and i.tif == "GTX":
            self.stop_order(oid,"REJECTED")
            return
        self.report(oid,"ACCEPTED",o.remaining)
        for px in crossing:
            if self.book:
                for hid,qty in self.book.levels.get((opposing, round(px*10000)), {}).items():
                    size = min(o.remaining,max(0,qty-self.taken[hid]))
                    if size:
                        self.taken[hid] += size
                        self.fill(oid,size,px,dict(source_order_id=hid,ahead_before=0))
                    if not o.remaining:
                        break
                continue
            key = (int(buy),px)
            size = min(self.available.get(key,0),o.remaining)
            if size:
                self.available[key] -= size
                self.fill(oid,size,px)
        if i.tif == "IOC":
            self.stop_order(oid,"CANCELLED")
        elif o.remaining:
            o.working = True
            if self.book:
                o.cutoff = len(self.book.rank)
                return
            if self.native:
                self.native.rest(self.now,oid,i,o.remaining)
            o.ahead = self.available.get((int(not buy),i.price),0) + sum(
                v.remaining for k,v in self.active.items() if k != oid and v.working
                and v.intent.side == i.side and v.intent.price == i.price)

    def exchange(self,e):
        if e.invalid:
            self.exchange_valid = False
            return
        if e.kind == "quote":
            self.exchange_valid = True
            if self.book:
                self.live_depth = e.value
                return
            old = {(n,p):q for n,levels in enumerate(self.live_depth) for p,q in levels}
            new = {(n,p):q for n,levels in enumerate(e.value) for p,q in levels}
            for oid,o in self.active.items():
                if not o.working:
                    continue
                key = (int(o.intent.side=="SELL"),o.intent.price)
                behind_own = sum(v.remaining for k,v in self.active.items() if k<oid and v.working
                                 and v.intent.side==o.intent.side and v.intent.price==o.intent.price)
                before = max(0,old.get(key,0)-self.consumed[key])
                after = new.get(key,0)
                front = max(0,o.ahead-behind_own)
                if before and self.model == "power_prob_3":
                    back = max(0,before-front)
                    front -= max(0,before-after)*front**3/max(1,front**3+back**3)
                o.ahead = behind_own + min(after,max(0,front))
            self.available = {k:min(q,max(0,self.available.get(k,0)+q-max(0,old.get(k,0)-self.consumed[k])))
                              for k,q in new.items()}
            self.consumed.clear()
            self.live_depth = e.value
        elif e.kind == "trade" and self.exchange_valid:
            if self.book:
                return
            side,px,q = e.value
            key = (int(side=="B"),px)
            self.consumed[key] += q
            self.available[key] = max(0,self.available.get(key,0)-q)
            left = q
            resting = [(oid,o) for oid,o in self.active.items() if o.working]
            resting.sort(key=lambda item: (-item[1].intent.price if side=="S" else item[1].intent.price,item[0]))
            for oid,o in resting:
                if (o.intent.side=="BUY") != (side=="S"):
                    continue
                if (o.intent.price < px if side=="S" else o.intent.price > px):
                    continue
                through = o.intent.price != px
                prior = o.ahead
                executable = q if through else max(0,int(q-o.ahead))
                o.ahead = 0 if through else max(0,o.ahead-left)
                take = min(left,o.remaining,executable)
                if self.native and take:
                    take = min(take,max(0,self.native.filled(self.now,oid)-o.passive_filled))
                if self.cfg.get("trace_fifo"):
                    self.queue_trace.append(dict(ts=self.now,trade_id=e.source_id,order_id=oid,
                        ahead_before=prior,print_qty=q,filled=take,arrival_ts=o.arrival_ts))
                if take:
                    o.passive_filled += take
                    self.fill(oid,take,o.intent.price,dict(source_trade_id=e.source_id,ahead_before=prior,source_qty=q))
                    left -= take

    def historical(self,kind,row):
        seconds = (self.now//10**9+8*3600)%86400
        continuous = 34200<=seconds<41400 or 46800<=seconds<53820
        if self.active and kind=="trade" and row["trade_code"]=="0" and continuous and self.exchange_valid and not self.book.unpriced:
            buy = row["bs_flag"]=="S"
            side = "B" if buy else "S"
            hid = row["bid_order_id" if buy else "ask_order_id"]
            px = row["price"]
            left = max(0,row["volume"]-self.taken[hid])
            candidates = [(oid,o) for oid,o in self.active.items() if o.working and (o.intent.side=="BUY")==buy]
            candidates.sort(key=lambda pair:((-1 if buy else 1)*pair[1].intent.price,pair[1].priority))
            for oid,o in candidates:
                limit = round(o.intent.price*10000)
                if (limit<px if buy else limit>px):
                    continue
                ahead = sum(max(0,q-self.taken[h]) for h,q in self.book.levels.get((side, limit), {}).items()
                            if self.book.rank[h]<=o.cutoff)
                blocked = ahead or (limit==px and self.book.rank[hid]<=o.cutoff)
                q = 0 if blocked else min(o.remaining,left)
                if self.cfg.get("trace_fifo"):
                    self.queue_trace.append(dict(ts=self.now,trade_id=row["trade_id"],order_id=oid,
                        ahead_before=ahead,print_qty=row["volume"],filled=q,arrival_ts=o.arrival_ts,
                        passive_order_id=hid,passive_rank=self.book.rank[hid],arrival_cutoff=o.cutoff))
                if q:
                    self.fill(oid,q,o.intent.price,dict(source_trade_id=row["trade_id"],source_order_id=hid,
                              ahead_before=ahead,source_qty=row["volume"]))
                    left -= q
        if kind=="trade":
            for hid in (row["bid_order_id"],row["ask_order_id"]):
                if hid in self.taken:
                    self.taken[hid] = max(0,self.taken[hid]-row["volume"])
        self.book.apply(kind,row)
        if self.book.unpriced:
            self.exchange_valid = False

    def guard(self):
        previous = self.reason
        self.state,self.reason,self.cool = assess(self.now,self.last_quote,self.depth,self.valid,
            self.baseline,self.rule["tick"],self.p.position,self.price_changes,
            self.reference_outlier,self.cool,self.risk)
        if self.state == "HALT_AND_PULL":
            if self.reason not in ("cooldown",previous):
                self.triggers[self.reason] += 1
            for oid in self.ctx().working:
                self.pull(oid)
        elif self.state == "REDUCE_ONLY":
            remaining = abs(self.p.position)
            for oid,o in self.active.items():
                if (o.intent.side=="BUY") != (self.p.position<0) or o.reported>remaining:
                    self.pull(oid)
                else:
                    remaining -= o.reported

    def run(self):
        self.submit(self.strategy.on_init(self.ctx()))
        queue, history = self.queue, self._history
        while queue or self._hist_idx < self._hist_len:
            if self._hist_idx < self._hist_len and (not queue or history[self._hist_idx][0] <= queue[0][0]):
                t, _, hkind, row = history[self._hist_idx]
                self._hist_idx += 1
                if not self.valid and self.now < self.end:
                    self.invalid_ns += min(self.end, t) - self.now
                self.now = t
                self.historical(hkind, row)
                continue
            t, _, _, kind, v = heappop(queue)
            if not self.valid and self.now < self.end:
                self.invalid_ns += min(self.end,t)-self.now
            self.now = t
            if kind == "history":
                self.historical(*v)
            elif kind == "exchange":
                self.exchange(v)
            elif kind == "local":
                if v.invalid:
                    self.valid = False
                elif v.kind == "quote":
                    self.valid = True
                    self.reference_outlier = False
                    self.depth,self.last_quote = v.value,t
                    b,a = self.depth
                    size = min(b[0][1],a[0][1])
                    self.baseline = self.baseline or size
                    mid = float((dec(b[0][0])+dec(a[0][0]))/2)
                    if self.mark:
                        self.price_changes.append((mid-self.mark)/self.rule["tick"])
                    if self.rule.get("mark","mid")=="mid" or not self.mark:
                        self.mark = mid
                    self.push(t+self.risk["stale_ns"],4,"stale",t)
                self.guard()
                if v.kind=="trade" and self.valid and self.rule.get("mark")=="last_trade":
                    self.mark = v.value[1]
                if self.state != "HALT_AND_PULL":
                    self.submit(self.strategy.on_market(self.ctx(),self.depth,(v.value,) if v.kind=="trade" else ()))
                if v.kind=="quote" and self.valid and self.state=="NORMAL":
                    alpha = self.risk.get("depth_baseline_alpha",0.02)
                    self.baseline = (1-alpha)*self.baseline+alpha*size
            elif kind == "stale":
                if v==self.last_quote and t<=self.end:
                    self.guard()
            elif kind == "arrival":
                self.arrival(v)
            elif kind == "cancel":
                self.stop_order(v,"CANCELLED")
            elif kind == "report":
                oid,status,q,px,ex,source = v
                o = self.orders[oid]
                if status != "ACCEPTED":
                    o.reported -= q
                    if not o.reported:
                        self.active.pop(oid,None)
                if status in ("PARTIAL_FILL","FILLED"):
                    value,fee = self.p.fill(o.intent,q,px,self.rule,o.turnover)
                    o.turnover += value
                    self.trades.append(dict(ts=t,exchange_ts=ex,order_id=oid,side=o.intent.side,
                                            offset=o.intent.offset,qty=q,price=px,value=float(value),fee=float(fee),
                                            value_exact=str(value),fee_exact=str(fee),wait_ns=ex-o.arrival_ts,**source))
                self.record(oid,status,q,exchange_ts=ex)
                event = MappingProxyType({k:v for k,v in self.history[-1].items() if k!="exchange_ts"})
                if not self.ended and self.state != "HALT_AND_PULL":
                    self.guard()
                self.submit(self.strategy.on_order_event(self.ctx(),event))
            elif kind=="notify":
                self.submit(self.strategy.on_order_event(self.ctx(),MappingProxyType(v.copy())))
            elif kind=="timer":
                self.sample()
                if self.valid and self.state!="HALT_AND_PULL":
                    self.submit(self.strategy.on_timer(self.ctx(),t))
                nxt = t+self.cfg["equity_grid_ns"]
                if nxt<=self.end:
                    self.push(nxt,4,"timer",None)
            elif kind=="finish":
                self.ended = True
                for oid in self.ctx().working:
                    self.stop_order(oid,"CANCELLED")
        self.now = max([self.end]+[r["ts"] for r in self.history])
        # Settle once the exchange has delivered the final reports. Intraday
        # buying power follows the same trade-only cash checks as the fast engines.
        fee = self.accrued_message_fee()
        if fee:
            self.p.cash -= fee
            self.p.fees["message"] += fee
            self.settled_msg_fee += fee
        self.sample()
        return self

    def accrued_message_fee(self):
        return (self.orders_sent + self.cancels_sent) * self.msg_fee - self.settled_msg_fee

    def sample(self):
        accrued = self.accrued_message_fee()
        row = dict(ts=self.now,equity=float(self.p.equity(self.mark,self.rule) - accrued),position=self.p.position,
                   cash=float(self.p.cash - accrued),available_cash=self.ctx().available_cash,mark=self.mark)
        if self.curve and self.curve[-1]["ts"]==self.now:
            self.curve[-1] = row
        else:
            self.curve.append(row)
