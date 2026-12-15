"""Single-round paired IOC adapter. Initial holdings must cover all opening sales."""
from collections import Counter
from hft_platform.arb.strategy import InstantArbStrategy,_limit,_sweep
from hft_platform.arb.engine import AssetOrderIntent,BasketOrderIntent,CreateIntent,RedeemIntent

class ParallelArbStrategy(InstantArbStrategy):
    """One task per session. Wait for terminal reports before CR or a single repair pass."""
    def __init__(self,**params):
        super().__init__(**params)
        if self.baskets!=1: raise ValueError('one unit only')
        self.max_daily_rounds=1

    def on_init(self,ctx):
        super().on_init(ctx)
        self.initial={s:b.total() for s,b in ctx.portfolio.positions.items()}
        self.skips=Counter()
        self.outcome='no_task'
        self.residual={}
        self.history=[]
        self._pending_tags={}
        self.cr_status=None

    def _open(self,ctx,book,premium,threshold):
        # Use reference entry screen and preserve its trigger metadata.
        legs=self._legs[premium]
        physical={s:leg for s,leg in legs.items() if leg.qty}
        if not physical:
            self.skips['cash_only']+=1
            return
        sell={self._etf:self._shares} if premium else {s:leg.qty for s,leg in physical.items()}
        prices={}
        for s,n in sell.items():
            etf=s==self._etf
            if ctx.portfolio._free_sellable(s,etf,ctx.t_plus_etf if etf else 1)<n:
                self.skips['seed_shortfall']+=1
                return
            b=ctx.market.get(s)
            limit=_limit(b,False,etf,self.sweep_slippage_ticks)
            if _sweep(b,False,n,limit)[0]!=n:
                self.skips['sell_depth']+=1
                return
            prices[s]=limit
        buy=super()._open(ctx,book,premium,threshold)
        if not buy: return
        self.premium=premium
        self.required=({s:leg.qty for s,leg in physical.items()} if premium else {self._etf:self._shares})
        self.state='PAIRED'
        self.outcome='in_flight'
        self._pending.clear()
        orders=list(buy.orders) if isinstance(buy,BasketOrderIntent) else [buy]
        for s,n in sell.items():
            action='ETF_SELL' if premium else 'BASKET_SELL'
            orders.append(AssetOrderIntent(s,'SELL',prices[s],n,tag=f'{self.arb_id}:{action}'))
        return self._submit(orders)

    def _submit(self,orders):
        self._pending_tags={(o.symbol,o.tag) for o in orders}
        if len(self._pending_tags)!=len(orders): raise ValueError('ambiguous order')
        return BasketOrderIntent(tuple(orders),self.arb_id)

    def _delta(self,ctx):
        symbols=set(self.initial)|set(ctx.portfolio.positions)
        return {s:diff for s in sorted(symbols)
                if (diff:=ctx.portfolio.get_bucket(s).total()-self.initial.get(s,0))}

    def on_order_event(self,ctx,event):
        key=(event.symbol,event.tag)
        if key not in self._pending_tags or event.status not in ('FILLED','CANCELLED','REJECTED'):
            return
        self._pending_tags.remove(key)
        self.history.append((ctx.now,event.symbol,event.status))
        if self._pending_tags: return
        if self.state=='REPAIR':
            self._finish(ctx)
            return
        if self.state!='PAIRED': return
        # Inspect actual inventory after all fills instead of summing callback quantities.
        delta=self._delta(ctx)
        if any(delta.get(s,0)!=n for s,n in self.required.items()):
            self.cr_status='opening_shortfall'
            return self._repair(ctx)
        self.state='AWAIT_CR'
        if self.premium:
            return CreateIntent(self._etf,self.baskets,self.allow_cash_sub,f'{self.arb_id}:CREATE')
        return RedeemIntent(self._etf,self.baskets,f'{self.arb_id}:REDEEM')

    def on_cr_event(self,ctx,event):
        kind='CREATE' if getattr(self,'premium',False) else 'REDEEM'
        if self.state!='AWAIT_CR' or event.tag!=f'{self.arb_id}:{kind}' or event.direction!=kind: return
        self.cr_status=event.status
        self.history.append((ctx.now,kind,event.status))
        return self._repair(ctx)

    def _repair(self,ctx):
        # One bounded IOC pass. Untradeable tails stay marked in the portfolio.
        orders=[]
        for s,delta in self._delta(ctx).items():
            etf=s==self._etf
            book=ctx.market.get(s)
            if not book or not book.valid or ctx.now-book.exch_ts>self.stale_ns: continue
            buy=delta<0
            qty=(-delta//100)*100 if buy else min(delta,ctx.portfolio._free_sellable(
                s,etf,ctx.t_plus_etf if etf else 1))
            limit=_limit(book,buy,etf,self.sweep_slippage_ticks)
            if qty and limit:
                orders.append(AssetOrderIntent(s,'BUY' if buy else 'SELL',limit,qty,
                                               tag=f'{self.arb_id}:CHASE'))
        if not orders or not self.enable_residual_chase:
            self._finish(ctx)
            return
        self.state='REPAIR'
        return self._submit(orders)

    def _finish(self,ctx):
        self.residual=self._delta(ctx)
        self.outcome=('restored' if not self.residual else 'residual') if (
            self.cr_status=='ACCEPTED') else ('failed_flat' if not self.residual else 'failed_residual')
        self.state='DONE'

    def on_timer(self,ctx,ts):
        return None
