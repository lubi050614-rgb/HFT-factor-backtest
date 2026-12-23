"""Replay one SZSE instrument's order-level history in source price/volume units."""
from bisect import bisect_left, insort
import argparse
import json
from collections import Counter
from itertools import groupby
from operator import itemgetter
from pathlib import Path

import pyarrow.parquet as pq


class HistoricalBook:
    def __init__(self, *, price_special_orders=False, exchange="SZSE"):
        self.exchange = exchange
        self.price_special_orders = price_special_orders
        self.orders = {}
        self.levels = {}
        self.unpriced = set()
        self.stats = Counter()
        self.depth = Counter()
        self.bid_prices: list[int] = []
        self.ask_prices: list[int] = []
        self.rank = {}

    def add(self, row):
        oid, side, price, qty = (row[k] for k in ("exchange_order_id", "order_code", "price", "volume"))
        if oid in self.orders or side not in ("B", "S") or qty <= 0 or price < 0:
            raise ValueError(f"Invalid order {oid}")
        ot = row["order_type"]
        key = (side, price) if price and ot == "0" else None
        if self.price_special_orders and ot in ("U", "1"):
            use_bid = (side == "B") == (ot == "U")
            prices = self.bid_prices if use_bid else self.ask_prices
            if prices:
                price = prices[-1] if use_bid else prices[0]
                key = (side, price)
                self.stats["priced_special_orders"] += 1
        self.orders[oid] = (side, key, qty)
        self.rank[oid] = len(self.rank)+1
        if key is None:
            self.unpriced.add(oid)
            self.stats["unplaced_orders"] += 1
        else:
            if key not in self.levels:
                insort(self.bid_prices if side == "B" else self.ask_prices, price)
                self.levels[key] = {}
            self.levels[key][oid] = qty
            self.depth[key] += qty
        self.stats["orders"] += 1
        self.stats["submitted_qty"] += qty

    def execution(self, row):
        qty, code = row["volume"], row["trade_code"]
        refs = [(side, row[k]) for side,k in (("B","bid_order_id"),("S","ask_order_id")) if row[k]]
        passive_only = self.exchange == "SSE" and code == "0" and len(refs) == 1
        if qty <= 0 or (not passive_only and (code,len(refs)) not in (("0",2),("C",1))):
            raise ValueError(f"Invalid execution {row['trade_id']}")
        for side,oid in refs:
            order = self.orders.get(oid)
            if order is None or order[0] != side or order[2] < qty:
                raise ValueError(f"Invalid reference {oid} in execution {row['trade_id']}")
        for side,oid in refs:
            _,key,balance = self.orders[oid]
            left = balance - qty
            self.orders[oid] = side,key,left
            if key is not None:
                self.depth[key] -= qty
            if key is None:
                if not left:
                    self.unpriced.discard(oid)
            elif left:
                self.levels[key][oid] = left
            else:
                del self.levels[key][oid]
                if not self.levels[key]:
                    del self.levels[key]
                    del self.depth[key]
                    prices = self.bid_prices if side == "B" else self.ask_prices
                    prices.pop(bisect_left(prices, key[1]))
        name = "trade" if code=="0" else "cancel"
        self.stats[name+"_qty"] += qty
        self.stats[name+"_count"] += 1

    def queue(self, side, price):
        return list(self.levels.get((side,price), {}).items())

    def apply(self,kind,row):
        if kind=="order":
            self.add(row)
        else:
            self.execution(row)

    def ladder(self, side, limit=None):
        if side == "B":
            if limit == 0:
                return []
            prices = reversed(self.bid_prices if limit is None else self.bid_prices[-limit:])
        elif side == "S":
            prices = self.ask_prices if limit is None else self.ask_prices[:limit]
        else:
            return []
        return [(p,self.depth[side,p]) for p in prices]


def build_l3_market_events(history, *, exchange="SZSE", feed_latency_ns=1_000_000, depth_levels=10,
                           price_special_orders=False):
    """Publish post-burst depth and prints from chronological exchange history."""
    from .data import Market

    if feed_latency_ns < 0 or depth_levels < 1:
        raise ValueError("Expected nonnegative feed latency and positive depth")
    close_sec = 15 * 3600 if exchange == "CFFEX" else 14 * 3600 + 57 * 60
    book = HistoricalBook(price_special_orders=price_special_orders)
    events = []
    last_book = None
    was_valid = None
    previous = None
    for ts, burst in groupby(history, key=itemgetter(0)):
        if previous is not None and ts < previous:
            raise ValueError("L3 history must be chronological")
        previous = ts
        seconds = (ts // 10**9 + 8 * 3600) % 86400
        continuous = 34200 <= seconds < 41400 or 46800 <= seconds < close_sec
        local = ts + feed_latency_ns
        trades = []
        for _, _, kind, row in burst:
            book.apply(kind, row)
            if continuous and kind == "trade" and row["trade_code"] == "0":
                trades.append(Market(ts, local, "trade", (row["bs_flag"], row["price"] / 10000,
                                                          row["volume"]), False, row.get("trade_id")))
        state = None
        if continuous and not book.unpriced:
            bids, asks = (tuple((p / 10000, q) for p, q in book.ladder(side, depth_levels))
                          for side in ("B", "S"))
            if bids and asks and bids[0][0] < asks[0][0]:
                state = bids, asks
        if state is not None:
            if state != last_book:
                events.append(Market(ts, local, "quote", state))
            was_valid = True
        elif was_valid or (was_valid is None and (not continuous or book.unpriced)):
            events.append(Market(ts, local, "invalid", (), True))
            was_valid = False
        last_book = state
        events.extend(trades)
    return events


def resolve_table_path(root, date, table):
    root = Path(root)
    candidates = (root / f"{date}-{table}", root / date / f"{table}.parquet",
                  root / f"{table}.parquet")
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Missing {table} for {date}. Tried {', '.join(map(str, candidates))}")


def reconstruct(root, date, symbol, until=None):
    events = []
    for kind, columns in [
        ("order", ["exchange_order_id","order_code","order_type","price","volume"]),
        ("trade", ["trade_id","bid_order_id","ask_order_id","trade_code","volume"])
    ]:
        table = pq.read_table(resolve_table_path(root, date, kind), columns=["ts",*columns],
                              filters=[("wind_code","=",symbol)])
        if not table.num_rows:
            raise ValueError(f"No {kind} records for {symbol}")
        for row in table.to_pylist():
            ts = row.pop("ts")
            if until is None or ts <= until:
                events.append((ts,row[columns[0]],kind,row))
    book = HistoricalBook()
    for _,_,kind,row in sorted(events,key=lambda e:e[:3]):
        book.apply(kind,row)
    return book


def main():
    from datetime import datetime
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("--date",default="20250611")
    parser.add_argument("--symbol",default="159915.SZ")
    parser.add_argument("--until",type=datetime.fromisoformat,help="inclusive ISO timestamp with UTC offset")
    parser.add_argument("--side",choices=["B","S"],default="B")
    parser.add_argument("--price",type=int,help="integer source price, e.g. 20200")
    args = parser.parse_args()
    if args.until and args.until.utcoffset() is None:
        parser.error("--until requires a UTC offset")
    book = reconstruct(args.root,args.date,args.symbol,args.until)
    live = [q for _,_,q in book.orders.values() if q]
    result = dict(book.stats,live_orders=len(live),remaining_qty=sum(live),
                  unplaced_live=len(book.unpriced))
    if args.price is not None:
        result["queue"] = book.queue(args.side,args.price)
    print(json.dumps(result))


if __name__=="__main__":
    main()
