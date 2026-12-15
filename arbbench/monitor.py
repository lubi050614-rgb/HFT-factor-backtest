"""Non-trading observer for the reference strategy. Cache updates precede strategy filters."""
from collections import Counter
from decimal import Decimal
from pathlib import Path
from hft_platform.arb.strategy import InstantArbStrategy,_sweep,_limit
from hft_platform.arb.pcf import SubstituteFlag
from hft_platform.arb.portfolio import ZERO
import polars as pl
from .protocol import dump

class ObservedArb(InstantArbStrategy):
    def __init__(self,trace_dir,**kwargs):
        super().__init__(**kwargs)
        self.trace_dir=Path(trace_dir)
        self.rows=[]
        self.counts={True:Counter(),False:Counter()}
        self.triggers={}
        self.prior={}
        self.seq=0
        self.gaps={}
        self.missing=0
        self.sub=ZERO
        self.etf_quotes={}
        self.deadline=0
        self.episodes=Counter()
        self.last_band={}

    def _stock(self,ctx,c,book,buy):
        leg=super()._stock(ctx,c,book,buy)
        if buy:
            v=leg.cash if leg and leg.deposit else ZERO
            self.sub+=v-self.gaps.get((buy,c.symbol),ZERO)
        else:
            v=0
            if leg and leg.qty and leg.limit:
                # Reference strategy may price the uncovered exit at a mark.
                done,_=_sweep(book,False,leg.qty,leg.limit)
                v=leg.qty-done
            self.missing+=v-self.gaps.get((buy,c.symbol),0)
        self.gaps[buy,c.symbol]=v
        return leg

    def _refresh_etf(self,ctx,book):
        self.etf_quotes.clear()
        if not book or not book.valid: return
        for buy in self.thresholds:
            limit=_limit(book,not buy,True,self.sweep_slippage_ticks)
            done,v=_sweep(book,not buy,self._shares,limit)
            fee=ctx.portfolio.calc_trade_fee(self._etf,True,'SELL' if buy else 'BUY',v,ctx.fee_schedule)['total']
            self.etf_quotes[buy]=done,v,fee

    def _score(self,ctx,side):
        etf=ctx.market.get(self._etf)
        if not etf or not etf.valid: return 'no_etf',None
        if ctx.now-etf.exch_ts>self.stale_ns: return 'stale_etf',None
        if len(self._legs[side])!=len(self._components): return 'basket_incomplete',None
        if self.deadline<ctx.now:
            self.deadline=min(self._expiry.values(),default=ctx.now)
            if self.deadline<ctx.now: return 'stale_basket',None
        done,v,fee=self.etf_quotes[side]
        if done!=self._shares: return 'etf_shortfall',None
        if not side and done%100: return 'odd_lot',None
        nav=ctx.pcf.nav_per_basket*self.baskets
        if nav<=0: return 'no_nav',None
        if side and ctx.max_cash_ratio_enforce and self.sub>ctx.pcf.max_cash_ratio*nav:
            return 'cash_limit',None
        if not side and self.missing: return 'unquoted_exit',None
        f=ctx.fee_schedule
        total=self._totals[side]  # stock fees already included, sign depends on direction
        if total<=0: return 'no_value',None
        edge=(v-total if side else total-v)-fee-f.cr_fixed_fee-nav*(
            f.create_fee_rate if side else f.redeem_fee_rate)
        return 'priced',edge

    def on_market(self,ctx,event):
        if ctx.now<event.exch_ts or ctx.now<event.local_ts: raise ValueError('future quote')
        self.seq+=1
        state,rounds,next_open=self.state,self.daily_rounds,self.next_open
        if event.symbol==self._etf:
            self._refresh_etf(ctx,event.payload)
        if event.symbol in self._components:
            c=self._components[event.symbol]
            if c.shares and c.substitute_flag!=SubstituteFlag.MUST:
                if rounds>=self.max_daily_rounds:
                    # Keep the monitor live after the strategy itself stops trading.
                    self._expiry[c.symbol]=event.exch_ts+self.stale_ns
                    self._update(ctx,c,event.payload)
                if event.exch_ts+self.stale_ns<self.deadline: self.deadline=0
        intent=super().on_market(ctx,event)
        # Parent has performed the incremental quote update. No fills or order arrivals
        # can occur within this callback. Read pre-action state for all admission checks.
        opened=self.daily_rounds>rounds
        meta=self.round_triggers[self.arb_id] if opened else {}
        for buy,threshold in self.thresholds.items():
            direction='PREMIUM' if buy else 'DISCOUNT'
            sent=meta.get('direction')==direction
            status,edge=self._score(ctx,buy)
            total=self._totals[buy]
            band=(status if edge is None else 'negative' if edge<0 else
                  'below' if edge*10000<total*threshold else 'above')
            if sent: reason='sent'
            elif state!='IDLE': reason='busy'
            elif rounds>=self.max_daily_rounds: reason='round_cap'
            elif ctx.now<next_open: reason='cooldown'
            elif (ctx.now//10**9+28800)%86400>=self.cutoff: reason='cutoff'
            elif opened: reason='other_direction'
            elif band=='above': reason='funding_or_reference_filter'
            else: reason=band
            key=(band,reason)
            self.counts[buy]['|'.join(key)]+=1
            if self.last_band.get(buy)!=band and band in ('above','below') and (
                  self.last_band.get(buy) not in ('above','below')):
                self.episodes[buy]+=1
            self.last_band[buy]=band
            # Persist every band transition, every real trigger and periodic controls.
            stamp=ctx.now//30_000_000_000
            if not sent and self.prior.get(buy)==(key,stamp): continue
            self.prior[buy]=(key,stamp)
            eid=f'{ctx.trade_date}:{self._etf}:{direction}:{ctx.now}:{self.seq}'
            if sent:
                self.triggers[self.arb_id]=dict(event_id=eid,**meta)
            self.rows.append(dict(event_id=eid,episode=self.episodes[buy] if band in ('above','below') else None,
                direction=direction,ts=ctx.now,source=event.symbol,band=band,reason=reason,
                units=self.baskets,shares=self._shares,arb_id=self.arb_id if sent else None,
                short_exit_qty=0 if buy else self.missing,
                etf_depth_qty=self.etf_quotes.get(buy,(0,))[0],
                cash_sub_est=float(self.sub) if buy else None,
                edge_yuan=float(edge) if edge is not None else None,
                edge_nav_bp=float(edge*10000/(ctx.pcf.nav_per_basket*self.baskets)) if edge is not None else None,
                edge_trigger_bp=float(edge*10000/total) if edge is not None else None))
        return intent

    def export(self):
        import json
        pl.DataFrame(self.rows,infer_schema_length=None).write_parquet(self.trace_dir/'events.parquet')
        (self.trace_dir/'triggers.json').write_text(json.dumps(self.triggers,default=str),encoding='utf8')
        dump(self.trace_dir/'coverage.json',dict(callbacks=self.seq,rows=len(self.rows),
             counts={str(k):dict(v) for k,v in self.counts.items()},episodes=dict(self.episodes)))
