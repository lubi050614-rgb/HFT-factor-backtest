"""Deploy only the previously frozen flow rule, only after its training and gap days."""
import json
import numpy as np
import polars as pl
from taskbench.split import FEED,SIZE,ORDER,TRADE,fe,local_features,check_day
from taskbench.split_flow import features
from taskbench.recovery import predict,gate,TRAIN,TEST,OUT
from .protocol import guard,sha,record
from .panel import STORE,ETF
from .sell import Routed


def signal(day,ctx,model,key):
    # At a tied local timestamp the simulator delivers CR reports before local quotes.
    cutoff = ctx.now-FEED-1
    b = ctx.market.get(ETF)
    if b.local_ts>=ctx.now or b.exch_ts>cutoff:
        raise ValueError('future quote')
    top,_ = local_features(day,np.array([cutoff]))
    actual = [int(b.best_bid*10000),int(b.best_ask*10000),b.bids[0][1],b.asks[0][1]]
    np.testing.assert_array_equal(top[0,:4],actual)
    floor = sum(q for px,q in b.bids if px*10000>=actual[0]-20)
    p = pl.DataFrame(dict(task_id=[key],decision_ns=[ctx.now-1]))
    x = features(day,p).with_columns(floor_cover=pl.lit(floor/SIZE),
                                     spread=pl.lit((actual[1]-actual[0])/10))
    prob = predict(x,model['models']['flow'])
    return dict(key=key,decision=ctx.now,cutoff=cutoff,book_ts=b.exch_ts,depth=floor,
                switch=bool(gate(prob,model['levels'])[0]),**{k:float(v[0]) for k,v in prob.items()})


def frozen(d):
    if d not in TEST or d<=max(TRAIN): raise ValueError('not a forward comparison day')
    record('panel_flow','panel',[*TRAIN,d])
    path = OUT/'model.json'
    if sha(path)!=json.loads((OUT/'checks.json').read_text())['hashes']['model.json']:
        raise ValueError('forecast model drift')
    model = json.loads(path.read_text())
    if tuple(model['train'])!=TRAIN:
        raise ValueError('training scope')
    return model


class Flow(Routed):
    def __init__(self,d,**kw):
        super().__init__('retry',**kw)
        self.model = frozen(d)
        guard('panel',[d])
        tables = []
        for name,cols in [('order',ORDER),('trade',TRADE)]:
            frame = pl.read_parquet(STORE/ETF/d/f'etf_{name}.parquet').select(
                pl.col('ts').dt.timestamp('ns'),*cols)
            tables.append({k:frame[k].to_numpy() for k in frame.columns})
        self.day = fe._encode(*tables,np.empty((0,2),np.int64))
        check_day(self.day,d)
        self.decisions = []

    def on_cr_event(self,ctx,event):
        if (self.state=='CREATING' and event.status=='ACCEPTED' and event.direction=='CREATE'
                and event.tag==f'{self.arb_id}:CREATE'):
            row = signal(self.day,ctx,self.model,self.arb_id)
            self.decisions.append(row)
            self.policy = 'half_post' if row['switch'] else 'retry'
        return super().on_cr_event(ctx,event)
