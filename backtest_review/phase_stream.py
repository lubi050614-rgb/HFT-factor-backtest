"""Bounded input and synchronized IOC sessions for the 159915 constant-delay experiment."""
from collections import deque
from functools import lru_cache
from heapq import heappop, merge
from operator import itemgetter

import polars as pl
from hft_platform.arb import engine as eng, feed
from hft_platform.arb.runner import apply_opening_confirmations
from datetime import date
from hft_platform.data import DEPTH, ORDER, TRADE
from arbbench.panel import ETF
from backtest_review.pilot_input import require

MS = 1_000_000


def frame(path, names, keys):
    cols = pl.read_parquet_schema(path)
    df = pl.read_parquet(path, columns=[k for k in ("ts","wind_code",*names) if k in cols],
                         parallel="none", low_memory=True)
    df = df.with_columns(pl.col("ts").dt.epoch("ns"))
    return df.sort(keys,maintain_order=True)


def rows(root,kind,fields):
    df = frame(root/f"etf_{kind}.parquet",fields,["ts",fields[0]])
    for row in df.iter_rows(named=True):
        if row.pop("wind_code",ETF) == ETF:
            yield row.pop("ts"),row[fields[0]],kind,row


class OrderedHistory:
    """The two source streams are already ordered, then merged by the same L3 keys."""
    def __init__(self, root):
        self.root = root

    def sort(self, *, key):
        self.key = key

    def __iter__(self):
        return merge(rows(self.root,"order",ORDER),rows(self.root,"trade",TRADE),key=self.key)


def stream(root,pcf,extra):
    # Only hash-admitted inputs. Match feed.load_basket_events on all prices, depth,
    # limits and validity. No print-volume queue model is used for IOC stock orders.
    cols = (*DEPTH,"pre_close","last_price","price","limit_up","limit_down","valid","halted")
    df = frame(root/"basket_quotes.parquet",cols,["ts","wind_code"])
    components = pcf.component_map()
    allowed = set(pcf.all_symbols()) | extra
    price = feed._price
    level = lru_cache(maxsize=65536,typed=True)(feed._level)
    metadata = [(r["ts"],price(r.get("pre_close")),price(r.get("limit_down")),price(r.get("limit_up")))
                for r in df.filter(pl.col("wind_code")==ETF).iter_rows(named=True)]
    pairs = [tuple(zip(DEPTH[i:i+10], DEPTH[i+10:i+20])) for i in (0,20)]
    def stocks():
        for r in df.iter_rows(named=True):
            ts, symbol = r["ts"],r["wind_code"]
            if symbol == ETF or symbol not in allowed or not feed._continuous(ts):
                continue
            close = price(r.get("pre_close"))
            down,up = feed._limits(symbol,close,components.get(symbol))
            bids,asks = (tuple(level(r[p],r[q]) for p,q in side if (r[p] or 0)>0 and (r[q] or 0)>0)
                         for side in pairs)
            valid = bool(r.get("valid",True) and not r.get("halted")
                         and not (bids and asks and bids[0][0]>=asks[0][0]))
            book = feed.QuoteBook(symbol,ts,ts+MS,bids,asks,price(r.get("last_price",r.get("price"))),
                    close,limit_up=price(r.get("limit_up")) or up,limit_down=price(r.get("limit_down")) or down,
                    valid=valid)
            yield feed.MarketEvent(ts,ts+MS,symbol,"quote",book)
    l3 = feed._l3_events(OrderedHistory(root),ETF,lambda *_:MS,True,True,metadata,None,level)
    yield from merge(stocks(),l3,key=lambda e:(e.exch_ts,e.symbol))


def exchange(sessions, event):
    # Historical orders are immutable to all simulated fills. Only the per-account
    # taken counter changes on a sweep. An exchange execution reduces each counter.
    if event.kind == "l3_raw":
        leader = sessions[0].matcher
        require(not leader.on_market_exchange(event),"Unexpected resting order")
        for s in sessions[1:]:
            taken = s.matcher.taken
            if taken:
                for kind,row in event.payload.rows:
                    if kind == "trade":
                        for oid in (row["bid_order_id"],row["ask_order_id"]):
                            key = (ETF,oid)
                            if key in taken:
                                taken[key] = max(0,taken[key]-row["volume"])
    else:
        # No resting orders. Materialize a stock's fresh L2 ladder at its first
        # IOC arrival after this update. Repeated arrivals share depleted levels.
        sessions[0].matcher.books[event.symbol] = event.payload


def dispatch(s):
    s.now,kind,_,data = heappop(s._queue)
    if kind == eng._ARRIVAL:
        require(data.tif=="IOC","Only IOC")
        if not data.is_etf:
            b = s.matcher.books.get(data.symbol)
            if b is not None and s.loaded.get(data.symbol) is not b:
                e = feed.MarketEvent(b.exch_ts,b.local_ts,b.symbol,"quote",b)
                require(not s.matcher.on_market_exchange(e),"Unexpected stock fill")
                s.loaded[b.symbol] = b
        s._arrival(data)
        require(not s.matcher.working,"Unexpected resting order")
    elif kind == eng._CR_ARRIVAL:
        s._cr_arrival(data)
    elif kind == eng._CONFIRM:
        s._confirm(*data)
    elif kind == eng._REPORT:
        s._report(data)
    elif kind == eng._TIMER:
        s._sample()
        s._callback(s.strategy.on_timer,s.now)
        if s.now+s.equity_grid_ns <= s.end:
            s._push(s.now+s.equity_grid_ns,eng._TIMER)
    else:
        raise ValueError(("Unexpected clock event",kind))


def run(sessions, tape, on_local, *, opening_confirmations=None):
    """ArbSession priorities: exchange, arrival/CR/report, local, timer, finish."""
    # Only explicitly matched, pre-open records. Never copy one account's
    # confirmations into hypothetical branches with the same acceptance numbers.
    if opening_confirmations:
        require(set(opening_confirmations) <= set(sessions), "unknown confirmation account")
        for s, records in opening_confirmations.items():
            apply_opening_confirmations(records,date.fromisoformat(s.pcf.trade_date),s.cr_engine,s.portfolio)
    pending = deque()
    first = True
    end = 0
    leader = sessions[0]
    def local(e):
        ts = e.local_ts
        for s in sessions:
            while s._queue and s._queue[0][:2] < (ts,eng._LOCAL):
                dispatch(s)
            s.now = ts
        leader.market.update(e.payload)
        on_local(e)

    previous = -1
    for e in tape:
        ts = e.exch_ts
        require(ts>=previous and e.local_ts==ts+MS,"Wrong clock")
        if first:
            for s in sessions:
                s.market = leader.market
                s.matcher.books = leader.matcher.books
                s.matcher.histories = leader.matcher.histories
                s.loaded = {}
                s.now,s.end = ts,2**63-1
                s.cr_engine.apply_pcf(s.portfolio,s.pcf)
                s._callback(s.strategy.on_init)
                s._push(ts,eng._TIMER)
            first = False
        if ts != previous:
            while pending and pending[0].local_ts < ts:
                local(pending.popleft())
            for s in sessions:
                while s._queue and s._queue[0][0] < ts:
                    dispatch(s)
            previous = ts
        exchange(sessions,e)
        end = e.local_ts
        if e.kind != "l3_raw":
            pending.append(e)
    require(not first,"Empty tape")
    while pending:
        local(pending.popleft())
    for s in sessions:
        s.end = end
        while s._queue:
            ts,kind = s._queue[0][:2]
            if kind == eng._TIMER and ts>end:
                heappop(s._queue)
            else:
                dispatch(s)
        s.now = max(s.now,end)
        s._finish()
        require(not s._queue and not s.working_orders,"Unfinished orders")
