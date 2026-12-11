"""Exchange-clock ROI book and native resting-order fill ceilings."""
import numpy as np
from hftbacktest import (BacktestAsset, ROIVectorMarketDepthBacktest, BUY_EVENT, SELL_EVENT,
                         LOCAL_EVENT, EXCH_EVENT, DEPTH_EVENT, TRADE_EVENT, GTX, LIMIT)
from hftbacktest.types import event_dtype


class NativeBook:
    def __init__(self, events, tick, model, tail,cache_path=None):
        rows = []
        old = {}
        valid = False
        flags = EXCH_EVENT | LOCAL_EVENT
        for e in events:
            if e.invalid:
                valid = False
                continue
            if e.kind == "quote":
                valid = True
                new = {(s,p):q for s,levels in zip((BUY_EVENT,SELL_EVENT),e.value) for p,q in levels}
                for s,p in sorted(new.keys() | old.keys()):
                    q = new.get((s,p),0)
                    if old.get((s,p),0) != q:
                        rows.append((flags|s|DEPTH_EVENT,e.exch,e.local,p,q,0,0,0))
                old = new
            elif e.kind == "trade" and valid:
                side,p,q = e.value
                rows.append((flags|(BUY_EVENT if side=="B" else SELL_EVENT)|TRADE_EVENT,e.exch,e.local,p,q,0,0,0))
        if not rows:
            raise ValueError("No valid native market events")
        if cache_path is not None and not cache_path.is_file():
            from tempfile import NamedTemporaryFile
            from pathlib import Path
            from hftbacktest.data.validation import correct_event_order
            raw = np.array(rows,dtype=event_dtype)
            raw["ev"] &= np.uint64(~flags & ((1<<64)-1))
            ordered = correct_event_order(raw,np.argsort(raw["exch_ts"],kind="stable"),
                                          np.argsort(raw["local_ts"],kind="stable"))
            cache_path.parent.mkdir(parents=True,exist_ok=True)
            with NamedTemporaryFile(dir=cache_path.parent,suffix=".npz",delete=False) as tmp:
                np.savez_compressed(tmp,data=ordered)
            Path(tmp.name).replace(cache_path)
        prices = [r[3] for r in rows]
        lo,hi = max(0,min(prices)-2*tick),max(prices)+2*tick
        if (hi-lo)/tick > 10_000_000:
            raise ValueError("Excessive ROI price range: verify price scale")
        # Sentinel keeps requests and reports alive beyond the final source row.
        rows.append((flags|BUY_EVENT|DEPTH_EVENT,tail,tail,lo,0,0,0,0))
        self.data = np.array(rows,dtype=event_dtype)
        self.data["local_ts"] = self.data["exch_ts"]
        asset = (BacktestAsset().data(self.data).linear_asset(1).tick_size(tick).lot_size(1)
                 .roi_lb(lo).roi_ub(hi).constant_order_latency(0,0).partial_fill_exchange()
                 .trading_value_fee_model(0,0))
        if model == "conservative":
            asset.risk_adverse_queue_model()
        else:
            asset.power_prob_queue_model(3)
        self.bot = ROIVectorMarketDepthBacktest([asset])
        self.bot.elapse(0)
        self.initial = {}

    def advance(self,t):
        if t >= self.bot.current_timestamp:
            self.bot.elapse(t-self.bot.current_timestamp)

    def rest(self,t,oid,i,q):
        self.advance(t)
        submit = self.bot.submit_buy_order if i.side=="BUY" else self.bot.submit_sell_order
        if submit(0,oid,i.price,q,GTX,LIMIT,False):
            raise RuntimeError("Native resting order submission failed")
        self.initial[oid] = q

    def filled(self,t,oid):
        self.advance(t)
        order = self.bot.orders(0).get(oid)
        return 0 if order is None else self.initial[oid]-int(order.leaves_qty)

    def cancel(self,t,oid):
        if oid in self.initial:
            self.advance(t)
            o = self.bot.orders(0).get(oid)
            if o is not None and o.cancellable:
                self.bot.cancel(0,oid,False)
