"""Stage 2: paired market tape, episode IDs and separate pre-trade account decisions."""
from collections import Counter, defaultdict
from decimal import Decimal as D
import hashlib
import pyarrow as pa
import pyarrow.parquet as pq
from arbbench.panel import ETF
from backtest_review.phase_policy import Signals, Session, threshold, substitution_risk
from backtest_review.pilot_input import require
from hft_platform.arb.strategy import _limit, _sweep, SubstituteFlag

SIDES = {True:"PREMIUM",False:"DISCOUNT"}
MARKET = "seq ts source etf_age basket_age"
LEG = "band episode limit depth etf_qty etf_value basket visible_stock short_qty sub_qty new_sub deposit edge immediate"
DECISIONS = "seq ts direction episode arm reason arb_id power old_sub old_unpriced effective_depth threshold_bp"
TEXT = {"source","band","arm","reason","direction","arb_id"}
REAL = {"limit","etf_value","basket","visible_stock","new_sub","deposit","edge","immediate","power","old_sub","threshold_bp"}


class Writer:
    def __init__(self,path,fields):
        def dtype(k):
            k = k.removeprefix("p_").removeprefix("d_")
            return pa.string() if k in TEXT else pa.float64() if k in REAL else pa.int64()
        self.schema = pa.schema([(k,dtype(k)) for k in fields])
        self.writer = pq.ParquetWriter(path,self.schema,compression="zstd")
        self.batch = []
        self.n = 0

    def add(self,row):
        self.batch.append(row)
        self.n += 1
        if len(self.batch)>=8192:
            self.flush()

    def flush(self):
        if self.batch:
            cols = []
            for v,f in zip(zip(*self.batch,strict=True),self.schema,strict=True):
                if pa.types.is_floating(f.type):
                    v = [float(x) if x is not None else None for x in v]
                cols.append(pa.array(v,type=f.type))
            self.writer.write_table(pa.Table.from_arrays(cols,schema=self.schema))
            self.batch.clear()

    def close(self):
        self.flush()
        self.writer.close()


class AuditSession(Session):
    """Fingerprint every message before repeated rejections are condensed by Session."""
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.messages = hashlib.sha256()
        self.events = 0
        self.by_id = defaultdict(Counter)

    def _log(self,order,status,qty,**extra):
        event = super()._log(order,status,qty,**extra)
        self.messages.update((repr(event)+"\n").encode())
        self.events += 1
        if status=="REJECTED":
            self.by_id[order.tag.partition(":")[0]][event.reason] += 1
        return event


class Episodes:
    def __init__(self):
        self.count = self.hits = 0
        self.last = None
        self.arms = set()
        self.first = defaultdict(Counter)
        self.taken = Counter()
        self.reasons = defaultdict(Counter)
        self.sizes = Counter()
        self.length = 0

    def step(self,now,active,stale_ns):
        if self.last is not None and (not active or now-self.last>stale_ns):
            self.sizes[self.length] += 1
            self.last = None
        if not active:
            return 0
        if self.last is None:
            self.count += 1
            self.arms.clear()
            self.length = 0
        self.last = now
        self.length += 1
        self.hits += 1
        return self.count

    def decision(self,arm,reason):
        self.reasons[arm][reason] += 1
        if self.length==1:
            self.first[arm][reason] += 1
        if reason=="opened" and arm not in self.arms:
            self.arms.add(arm)
            self.taken[arm] += 1

    def summary(self):
        self.step(0,False,0)
        require(sum(k*n for k,n in self.sizes.items())==self.hits,"episode total")
        return dict(updates=self.hits,episodes=self.count,single=self.sizes[1],longest=max(self.sizes,default=0),
                    taken=dict(self.taken),first=dict(self.first),reasons=dict(self.reasons))


def old_exposure(s,ctx):
    risk = substitution_risk(s.portfolio,ctx.market,ctx.now,s.strategy.stale_ns)
    return risk.net,risk.missing


class Watch(Signals):
    def __init__(self,sessions,options,market,decisions):
        self.market_out,self.account_out = market,decisions
        self.stats = {b:Episodes() for b in SIDES}
        self.bands = {b:Counter() for b in SIDES}
        self.opened = defaultdict(dict)
        self.seq = 0
        self.etf = {}
        self.oldest = None
        self.sums = {b:[D(0),0,0,D(0),D(0),D(0),D(0),D(0)] for b in SIDES}
        super().__init__(sessions,options)
        require(self.baskets==1 and self.exit_mode=="residual" and self.thresholds=={True:1,False:1},"policy")

    def _update(self,ctx,c,book):
        old = [self._legs[b].get(c.symbol) for b in SIDES]
        super()._update(ctx,c,book)
        for b,prior in zip(SIDES,old):
            leg = self._legs[b].get(c.symbol)
            if leg==prior:
                continue
            a = self.sums[b]
            for sign,l in ((-1,prior),(1,leg)):
                if not l:
                    continue
                a[0] += sign*l.executable_value
                a[1] += sign*l.residual_qty
                if l.substitute_reference:
                    a[2] += sign*(c.shares-l.executable_qty)
                    a[3] += sign*l.cash
                    a[4] += sign*l.deposit
                    a[5] += sign*l.substitute_reference
                a[6] += sign*(l.residual_value-l.stress_loss)
                a[7] += sign*l.fee

    def _price(self,ctx,book,b,age,basket_age):
        visible,gap,sub_q,sub,deposit,ref,marked,fees = self.sums[b]
        complete = len(self._legs[b])==len(self._components)
        limit,depth,qty,v,fee = self.etf.get(b,(0,0,0,0,0))
        total = self._totals[b] if complete else None
        net = immediate = None
        if not book or not book.valid:
            band = "no_etf"
        elif age>self.stale_ns:
            band = "stale_etf"
        elif not complete or total<=0:
            band = "incomplete"
        elif basket_age is not None and basket_age>self.stale_ns:
            band = "stale_basket"
        elif qty!=self._shares:
            band = "etf_short"
        else:
            net = (v-total if b else total-v)-fee
            immediate = net-marked
            band = "above" if net*10000>=total else "below"
        ep = self.stats[b].step(ctx.now,band=="above",self.stale_ns)
        self.bands[b][band]+=1
        return (band,ep,limit,depth,qty,v,total,visible,gap,sub_q,sub,deposit,net,immediate)

    def _decision(self,ctx,book,b,row,cutoff):
        ep,limit,depth = row[1:4]
        pending = []
        for s in self.sessions:
            st = s.strategy
            mode = st.arm
            reason = None
            if cutoff:
                reason = "cutoff"
            elif s not in self.ready:
                if self.before[mode]!="IDLE":
                    reason = "busy"
                elif st.daily_rounds>=st.max_daily_rounds:
                    reason = "round_cap"
                elif ctx.now<st.next_open:
                    reason = "cooldown"
                else:
                    reason = "other_direction"
            power = s.portfolio.buying_power
            risk = substitution_risk(s.portfolio,ctx.market,ctx.now,st.stale_ns)
            bp = threshold(power) if mode=="dynamic" else D(1)
            effective = depth if b else st.debit.remaining(book,limit)
            pending.append((st,reason,st.daily_rounds,st.filtered.copy(),power,risk,effective,bp))
        if not cutoff:
            super()._open(ctx,book,b,self.thresholds[b])
        for st,reason,n,prev,power,risk,effective,bp in pending:
            old,missing = risk.net,risk.missing
            mode = st.arm
            key = None
            if st.daily_rounds>n:
                require(not reason and st.daily_rounds==n+1,"unmatched admission")
                key,reason = st.arb_id,"opened"
                require(st.opening_risk[key] == risk,"strategy vs observer risk")
                meta = st.round_triggers[key]
                require(meta["start_ts"]==ctx.now and meta["direction"]==SIDES[b] and
                        meta["immediate_net_edge"]==row[-1],"opening mismatch")
                self.opened[mode][key] = dict(seq=self.seq,ts=ctx.now,direction=SIDES[b],episode=ep,
                    edge=row[-2],immediate=row[-1],basket=row[6],short_qty=row[8],sub_qty=row[9],
                    new_sub=row[10],deposit=row[11],depth=depth,effective_depth=effective,
                    power=power,old_sub=old,old_unpriced=missing,threshold_bp=bp)
            elif not reason:
                delta = st.filtered-prev
                require(sum(delta.values())==1,("lost decision",mode,self.seq))
                reason = next(iter(delta))
                if reason=="other":
                    ratio = self.sums[b][5]>ctx.pcf.max_cash_ratio*ctx.pcf.nav_per_basket
                    reason = "cash_ratio" if b and ratio else "full_reserve"
            self.stats[b].decision(mode,reason)
            self.account_out.add((self.seq,ctx.now,SIDES[b],ep,mode,reason,key,power,old,missing,effective,bp))

    def deliver(self,event):
        self.before = {s.strategy.arm:s.strategy.state for s in self.sessions}
        super().deliver(event)

    def on_market(self,ctx,event):
        self.seq+=1
        now = ctx.now
        require(event.exch_ts<=event.local_ts==now,"clock")
        if event.symbol in self._components:
            c = self._components[event.symbol]
            if c.shares and c.substitute_flag!=SubstituteFlag.MUST:
                expiry = event.exch_ts+self.stale_ns
                prev = self._expiry.get(c.symbol)
                self._expiry[c.symbol] = expiry
                if self.oldest is None or prev==self.oldest or expiry<self.oldest:
                    self.oldest = min(self._expiry.values())
                self._update(ctx,c,event.payload)
        book = ctx.market.get(self._etf)
        if event.symbol==self._etf:
            f = ctx.fee_schedule
            for b in SIDES:
                limit = _limit(book,not b,True,self.sweep_slippage_ticks)
                q,v = _sweep(book,not b,self._shares,limit)
                levels = book.bids if b else book.asks
                depth = sum(size for p,size in levels[:10] if p>0 and size>0 and limit and
                            (p>=limit if b else p<=limit))
                fee = self.sessions[0].portfolio.calc_trade_fee(ETF,True,"SELL" if b else "BUY",v,f)["total"]
                fee += f.cr_fixed_fee+ctx.pcf.nav_per_basket*(f.create_fee_rate if b else f.redeem_fee_rate)
                self.etf[b] = limit,depth,q,v,fee
        age = now-book.exch_ts if book else None
        oldest = now+self.stale_ns-self.oldest if self.oldest is not None else None
        p = self._price(ctx,book,True,age,oldest)
        d = self._price(ctx,book,False,age,oldest)
        self.market_out.add((self.seq,now,event.symbol,age,oldest)+p+d)
        if p[1] or d[1]:
            cutoff = (now//10**9+28800)%86400>=self.cutoff
            for b,row in ((True,p),(False,d)):
                if row[1]:
                    self._decision(ctx,book,b,row,cutoff)
