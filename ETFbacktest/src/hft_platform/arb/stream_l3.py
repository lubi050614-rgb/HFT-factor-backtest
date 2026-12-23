"""One-day, fixed-latency L3 replay. Keep the tape packed and only one live book per symbol."""

from collections import Counter
from datetime import datetime
from functools import lru_cache
from heapq import merge
from itertools import groupby
from operator import itemgetter
from struct import Struct

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from hft_platform.exchanges import sse_sort_class
from .feed import (MarketEvent, QuoteBook, _L3Burst, _SHANGHAI, _basket_symbol, _continuous,
                   _l3_histories, _level, _limits, _price, _rows)
from .portfolio import ZERO

# Timestamp, sequence, kind, type, side, raw price/size, bid/ask references.
_RECORD = Struct("<qqBccqqqq")


def _pack(history, symbol):
    if symbol.endswith(".SH"):
        history.sort(key=lambda r: (r[0], sse_sort_class(r[2], r[3].get("trade_code")), r[1]))
    else:
        history.sort(key=itemgetter(0, 1, 2))
    result = bytearray()
    for ts, seq, kind, row in history:
        order = kind == "order"
        code = row["order_type" if order else "trade_code"]
        side = row["order_code" if order else "bs_flag"]
        result.extend(_RECORD.pack(ts, seq, int(order), (code or " ").encode(), (side or " ").encode(),
                                   row["price"], row["volume"], row.get("bid_order_id", 0),
                                   row.get("ask_order_id", 0)))
    return result


def _decode(record):
    _, seq, order, code, side, price, volume, bid, ask = record
    if order:
        return "order", dict(exchange_order_id=seq, order_type=code.decode(), order_code=side.decode(),
                             price=price, volume=volume)
    return "trade", dict(trade_id=seq, trade_code=code.decode(), bs_flag=side.decode(),
                         price=price, volume=volume, bid_order_id=bid, ask_order_id=ask)


class StreamedBasket:
    """Merge normalized per-instrument bursts. Advance the generator after matching each raw event."""

    def __init__(self, root, pcf, latency, special, depths):
        self.pcf, self.delay, self.special, self.depths = pcf, latency, special, depths
        self.tapes, self.coverage = {}, {}
        self.meta = {s: [] for s in pcf.all_symbols()}
        start = int(datetime.fromisoformat(pcf.trade_date).replace(tzinfo=_SHANGHAI).timestamp()) * 10**9
        for ts, row in _rows(root / "basket_quotes.parquet", ("pre_close", "limit_down", "limit_up")):
            symbol = _basket_symbol(row.get("wind_code") or row["symbol"], self.meta)
            if symbol not in self.meta:
                continue
            if not start <= ts < start + 86400 * 10**9:
                raise ValueError("Wrong snapshot date")
            self.meta[symbol].append((ts, _price(row.get("pre_close")), _price(row.get("limit_down")),
                                      _price(row.get("limit_up"))))
        tables = {}

        def reader(path, fields):
            if path not in tables:
                tables[path] = pq.read_table(path, columns=["ts", "wind_code", *fields],
                                             use_threads=False, pre_buffer=False)
            table = tables[path]
            codes = [symbol]
            if symbol.endswith(".SH"):
                codes.append(symbol[:-2] + "SZ")
            part = table.filter(pc.is_in(table["wind_code"], value_set=pa.array(codes)))
            times = pc.cast(pc.cast(part["ts"], "timestamp[ns]"), "int64").to_pylist()
            for ts, row in zip(times, part.drop(["ts"]).to_pylist()):
                yield ts, row

        for symbol in sorted(self.meta):
            rows = _l3_histories(root, pcf.etf_symbol, {symbol}, pcf.trade_date, reader)[symbol]
            self.tapes[symbol] = _pack(rows, symbol)
            self.meta[symbol].sort()
            del rows
        self.first = min(next(t for t, *_ in _RECORD.iter_unpack(buf) if _continuous(t))
                         for buf in self.tapes.values())
        self.end = max(max(t for t, *_ in _RECORD.iter_unpack(buf) if _continuous(t))
                       for buf in self.tapes.values()) + latency

    def _bursts(self, symbol):
        rows = _RECORD.iter_unpack(self.tapes[symbol])
        seed = []
        for ts, group in groupby(rows, itemgetter(0)):
            prefix = len(seed)
            seed.extend(map(_decode, group))
            if _continuous(ts):
                yield ts, symbol, _L3Burst(tuple(seed), self.special, prefix)
                seed.clear()

    def events(self, matcher):
        level = lru_cache(maxsize=65536)(_level)
        components = self.pcf.component_map()
        previous, indices, lasts = {}, Counter(), Counter()
        for ts, symbol, burst in merge(*(self._bursts(s) for s in self.tapes), key=itemgetter(0, 1)):
            local = ts + self.delay
            record = self.coverage.setdefault(symbol, dict(
                requested="l3_fifo", actual="l3_fifo", first_ns=ts, raw_first_ns=ts, raw_last_ns=ts,
                updates=0, bursts=0, max_gap_ns=0))
            last = record["raw_last_ns"]
            if (last // 10**9 + 28800) // 43200 == (ts // 10**9 + 28800) // 43200:
                record["max_gap_ns"] = max(record["max_gap_ns"], ts - last)
            record["bursts"] += 1
            record["raw_last_ns"] = ts
            yield MarketEvent(ts, local, symbol, "l3_raw", burst)
            book = matcher.histories[symbol]
            for kind, row in burst.rows:
                if kind == "trade" and row["trade_code"] == "0":
                    lasts[symbol] = _price(row["price"])
            meta = self.meta[symbol]
            idx = indices[symbol]
            while idx < len(meta) and meta[idx][0] <= ts:
                idx += 1
            indices[symbol] = idx
            close, down, up = meta[idx-1][1:] if idx else (ZERO, ZERO, ZERO)
            depth = self.depths[int(symbol == self.pcf.etf_symbol)]
            bids, asks = (tuple(level(p, q) for p, q in book.ladder(side, depth)) for side in ("B", "S"))
            valid = not book.unpriced and not (bids and asks and bids[0][0] >= asks[0][0])
            state = bids, asks, lasts[symbol], close, valid, down, up
            if previous.get(symbol) == state:
                continue
            previous[symbol] = state
            low, high = _limits(symbol, close, components.get(symbol))
            quote = QuoteBook(symbol, ts, local, bids, asks, lasts[symbol] or ZERO, close,
                              limit_down=down or low, limit_up=up or high, valid=valid)
            record["updates"] += 1
            record["last_ns"] = ts
            yield MarketEvent(ts, local, symbol, "l3_book", quote)
        for symbol, hist in matcher.histories.items():
            self.coverage[symbol]["tape"] = dict(hist.stats)
