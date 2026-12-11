"""Replay one continuous morning session using ten-level snapshots and prints."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from hftbacktest import (
    BacktestAsset, HashMapMarketDepthBacktest, BUY_EVENT, SELL_EVENT,
    DEPTH_EVENT, TRADE_EVENT, LOCAL_EVENT, EXCH_EVENT,
)
from hftbacktest.types import event_dtype

from src.hft_platform.fifo import resolve_table_path


def morning(root, date, symbol, table):
    rows = pq.read_table(resolve_table_path(root, date, table), filters=[("wind_code", "=", symbol)])
    frame = rows.to_pandas().set_index("ts").sort_index(kind="stable")
    return frame.between_time("09:30", "11:30", inclusive="left")


def replay(root, date, symbol, tick):
    quotes = morning(root, date, symbol, "quote")
    trades = morning(root, date, symbol, "trade")
    if quotes.empty:
        raise ValueError("No morning snapshots")
    trades = trades[(trades.trade_code == "0") & (trades.index >= quotes.index[0])]
    events = []
    expected = {}
    books = {"bid": {}, "ask": {}}
    flags = LOCAL_EVENT | EXCH_EVENT
    for row in quotes.itertuples():
        ts = row.Index.value
        for side, direction in (("bid", BUY_EVENT), ("ask", SELL_EVENT)):
            book = {}
            for level in range(1, 11):
                price = getattr(row, f"{side}_price_{level}")
                qty = getattr(row, f"{side}_volume_{level}")
                if price > 0 and qty > 0:
                    book[price] = qty
            for price in sorted(book.keys() | books[side].keys()):
                qty = book.get(price, 0)
                if qty != books[side].get(price, 0):
                    events.append((flags | direction | DEPTH_EVENT, ts, ts + 1,
                                   price / 10000, qty, 0, 0, 0))
            books[side] = book
        if books["bid"] and books["ask"]:
            expected[ts + 1] = (max(books["bid"]), min(books["ask"]))
    for row in trades.itertuples():
        direction = {"B": BUY_EVENT, "S": SELL_EVENT}[row.bs_flag]
        ts = row.Index.value
        events.append((flags | direction | TRADE_EVENT, ts, ts + 1,
                       row.price / 10000, row.volume, 0, 0, 0))
    events.sort(key=lambda event: event[1])
    data = np.array(events, dtype=event_dtype)
    asset = (BacktestAsset().data(data).linear_asset(1).tick_size(tick).lot_size(1)
             .constant_latency(1, 1).risk_adverse_queue_model().partial_fill_exchange()
             .trading_value_fee_model(0, 0).last_trades_capacity(len(trades) + 1))
    hbt = HashMapMarketDepthBacktest([asset])
    try:
        matched = 0
        hbt.elapse(0)
        for ts, prices in expected.items():
            hbt.elapse(ts - hbt.current_timestamp)
            depth = hbt.depth(0)
            observed = (round(depth.best_bid * 10000), round(depth.best_ask * 10000))
            matched += observed == prices
        hbt.elapse(data["local_ts"][-1] - hbt.current_timestamp + 1)
        prints = hbt.last_trades(0)
        return dict(symbol=symbol, snapshots=len(quotes), events=len(data),
                    bbo_checked=len(expected), bbo_matched=matched,
                    trades=len(trades), engine_trades=len(prints),
                    source_volume=int(trades.volume.sum()), engine_volume=int(prints["qty"].sum()))
    finally:
        hbt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--date", default="20250611")
    parser.add_argument("--symbol", default="159915.SZ")
    parser.add_argument("--tick", type=float, default=0.001)
    args = parser.parse_args()
    result = replay(args.root, args.date, args.symbol, args.tick)
    print(json.dumps(result))
    if not (result["bbo_checked"] == result["bbo_matched"] > 0
            and result["engine_trades"] == result["trades"] > 0
            and result["source_volume"] == result["engine_volume"]):
        raise SystemExit(1)
