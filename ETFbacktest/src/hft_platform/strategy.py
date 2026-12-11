from dataclasses import dataclass
from importlib import import_module
from typing import NamedTuple


class Context(NamedTuple):
    now: int
    cash: float
    position: int
    working: tuple
    available_cash: float


@dataclass(frozen=True)
class OrderIntent:
    side: str
    price: float
    qty: int
    tif: str = "LIMIT"
    offset: str = "OPEN"


@dataclass(frozen=True)
class Cancel:
    order_id: int


@dataclass(frozen=True)
class ReferencePrice:
    price: float


class BaseStrategy:
    def on_init(self, ctx): return ()
    def on_timer(self, ctx, ts): return ()
    def on_order_event(self, ctx, event): return ()
    def on_market(self, ctx, depth, trades): return ()


class Smoke(BaseStrategy):
    def __init__(self, order_qty=100):
        self.qty = order_qty

    def on_market(self, ctx, depth, trades):
        if depth and not ctx.working and not ctx.position:
            return [OrderIntent("BUY", depth[1][0][0], self.qty, "IOC")]
        return ()


class JoinAndCancel(BaseStrategy):
    """Join best bid and cancel any remainder after a fixed lifetime."""
    def __init__(self,order_qty=100,lifetime_ns=6000000000):
        self.qty = order_qty
        self.lifetime = lifetime_ns
        self.sent = 0

    def on_market(self,ctx,depth,trades):
        if not ctx.working:
            self.sent = ctx.now
            bid,ask = depth[0][0][0],depth[1][0][0]
            return [OrderIntent("BUY",max(bid,round(ask-0.001,3)),self.qty,"GTX")]
        return self.on_timer(ctx,ctx.now)

    def on_timer(self,ctx,ts):
        if ts-self.sent>=self.lifetime:
            return [Cancel(oid) for oid in ctx.working]
        return ()


class Passive(Smoke):
    def on_market(self, ctx, depth, trades):
        if depth and not ctx.working and not ctx.position:
            return [OrderIntent("BUY", depth[0][0][0], self.qty, "GTX")]
        return ()


def load_strategy(cfg):
    if cfg.get("mode", "python") != "python":
        raise ValueError("unknown strategy mode")
    module, name = cfg["entry_point"].split(":")
    obj = getattr(import_module(module), name)
    return obj(**cfg.get("params", {}))
