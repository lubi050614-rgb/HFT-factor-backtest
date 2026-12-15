"""Report-driven ETF sale after creation, on the real multi-asset simulation clock."""
from dataclasses import dataclass
from decimal import Decimal as D
import json
from unittest.mock import patch
import numpy as np
from hft_platform.arb import runner, engine
from hft_platform.arb.strategy import _limit
from taskbench.split import plan, SIZE, MS
from . import grid
from .protocol import CONFIGS, REF, RESULT, WORK, record

OUT = RESULT.parent/'sell-results'
POLICIES = ('original','retry','half_wait','half_post','depth_wait','depth_post','gated_post')
PULSES = (4,1000,1004,5900,6000)


@dataclass(frozen=True)
class Pulse:
    key: str
    offset: int


class Routed(grid.Screened):
    """Only the ETF exit of an accepted creation is replaced."""
    def __init__(self,policy,**kw):
        super().__init__(**kw)
        if policy not in POLICIES:
            raise ValueError(policy)
        self.policy = policy
        self.active = None
        self.sales = {}

    def _child(self,ctx,stage,qty):
        t = self.active
        if self._pending or not 0<qty<=t['left'] or stage in t['children']:
            raise ValueError('live child or oversell')
        tag = t['key']+':ETF_SELL_'+stage
        price = t['ask'] if stage=='post' else t['limit']
        self._pending = {self._etf}
        t['live'] = tag
        t['children'][stage] = dict(send=ctx.now,qty=qty,price=price,filled=0,status='SENT')
        return engine.AssetOrderIntent(self._etf,'SELL',price,qty,'GTX' if stage=='post' else 'IOC',tag)

    def on_cr_event(self,ctx,event):
        if (self.policy=='original' or self.state!='CREATING' or event.status!='ACCEPTED'
                or event.direction!='CREATE' or event.tag!=f'{self.arb_id}:CREATE'):
            return super().on_cr_event(ctx,event)
        book = ctx.market.get(self._etf)
        if not book or ctx.now-book.exch_ts>self.stale_ns or not book.best_ask or not book.best_bid:
            raise ValueError('unavailable creation-time book')
        limit = _limit(book,False,True,self.sweep_slippage_ticks)
        if not limit or event.etf_shares!=SIZE or self.active:
            raise ValueError('unsupported creation')
        depth = np.array([[book.bids[0][1],book.asks[0][1]]])
        first,passive = plan(self.policy,depth)
        self.active = dict(key=self.arb_id,start=ctx.now,limit=limit,ask=book.best_ask,
            first=int(first[0]),post=bool(passive[0]),left=SIZE,children={},live='',deadline_left=None)
        self.sales[self.arb_id] = self.active
        self.state = 'SELLING_ETF'
        self._remaining[self._etf] = SIZE
        return self._child(ctx,'first',int(first[0]))

    def on_market(self,ctx,event):
        if not self.active:
            return super().on_market(ctx,event)

    def on_timer(self,ctx,ts):
        if not self.active:
            return super().on_timer(ctx,ts)

    def on_order_event(self,ctx,event):
        t = self.active
        if t is None:
            return super().on_order_event(ctx,event)
        if event.tag!=t['live'] or event.symbol!=self._etf or event.side!='SELL':
            raise ValueError('unexpected report')
        child = t['children'][event.tag.split('_')[-1]]
        if event.status in ('PARTIAL_FILL','FILLED'):
            child['filled'] += event.qty
            t['left'] -= event.qty
            self._remaining[self._etf] = t['left']
        if child['filled']>child['qty'] or t['left']<0:
            raise ArithmeticError('overfill')
        if event.status not in ('FILLED','CANCELLED','REJECTED'):
            return
        child.update(terminal=ctx.now,status=event.status)
        self._pending.clear()
        t['live']=''
        if not t['left']:
            t['end']=ctx.now
            if t['deadline_left'] is None:
                t['deadline_left']=0
            self.active=None
            return self._idle()
        return self.advance(ctx)

    def wake(self,ctx,pulse):
        t = self.active
        if t is None or pulse.key!=t['key']:
            return
        if pulse.offset==6000:
            # Uncompleted exposure still belongs to this round. Do not spend it in a new round.
            t['deadline_left']=t['left']
            return
        if pulse.offset==1000:
            if t['live'].endswith('_post'):
                ids = [oid for oid,o in ctx.working_orders.items() if o.tag==t['live']]
                if len(ids)!=1:
                    raise ValueError('unknown GTX')
                t['cancel_request']=ctx.now
                return engine.CancelOrder(ids[0])
            return
        return self.advance(ctx)

    def advance(self,ctx):
        t = self.active
        age = ctx.now-t['start']
        if self._pending or age>=6000*MS:
            return
        if age>=5900*MS:
            stage='last'
        elif age>=1004*MS:
            stage='mid'
        elif 4*MS<=age<1000*MS and t['post']:
            stage='post'
        else:
            return
        if stage not in t['children']:
            return self._child(ctx,stage,t['left'])


class SaleReplay(grid.Replay):
    def _callback(self,method,*args):
        if self.strategy.active and method.__name__ in ('on_timer','on_market'):
            return
        return super()._callback(method,*args)

    def _report(self,data):
        if isinstance(data,Pulse):
            if self.strategy.active and self.strategy.active['key']==data.key:
                self._callback(self.strategy.wake,data)
            return
        super()._report(data)
        t = self.strategy.active
        if isinstance(data,engine.CREvent) and t and data.tag==t['key']+':CREATE':
            for ms in PULSES:
                self._push(self.now+ms*MS,engine._REPORT,Pulse(t['key'],ms))


def run(case):
    if case not in ('base','depth'):
        raise ValueError('use matched fixed clocks')
    record('sale_integration','basket',[REF],case=case,policies=POLICIES)
    cfg = grid.config(case)
    cfg.strategy.params.update(min_premium_bps=1,min_discount_bps=1)
    folder = WORK/'sale'/case
    folder.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True)
    tape,signals = [],{}
    loader = runner.load_basket_events
    def load(root,pcf,**kw):
        if not tape:
            tape.extend(loader(root,pcf,**kw))
            data,n = grid.Scan(**cfg.strategy.params).scan(tape,pcf,cfg.execution)
            signals.update(data)
            print(case,n,len(data),'screened',flush=True)
        return tape
    for policy in POLICIES:
        st = Routed(policy,**cfg.strategy.params)
        st.candidates = signals
        def save(base,output,tables,summary):
            result = grid.capture(st,tables,summary)
            if policy=='original':
                before = json.loads((grid.OUT/f'{case}_p1_d1.json').read_text())
                if json.loads(json.dumps(result,default=str))!=before:
                    raise ArithmeticError('original grid regression')
            elif len(st.sales)!=summary['creates']:
                raise ArithmeticError('lost accepted creation')
            grid.write(folder/(policy+'.json'),{k:v for k,v in tables.items() if k!='equity_curve'})
            return dict(**result,sales=st.sales)
        with patch.object(runner,'load_basket_events',load),patch.object(runner,'ArbSession',SaleReplay), \
             patch.object(runner,'load_arb_strategy',return_value=st),patch.object(runner,'_save',save):
            data = runner._run(CONFIGS,cfg)
        grid.write(OUT/f'{case}_{policy}.json',data)
        print(case,policy,len(data['rounds']),data['summary']['net_pnl'],flush=True)


if __name__=='__main__':
    import sys
    for case in sys.argv[1:] or ['base','depth']:
        run(case)
