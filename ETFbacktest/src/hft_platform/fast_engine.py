"""Compiled SZSE historical FIFO engines for pluggable callbacks and ETF market makers."""

from collections import namedtuple
from decimal import Decimal
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from numba import njit
from numba.np.unsafe.ndarray import to_fixed_tuple

from .data import ORDER, TRADE
from .risk import compliance_metrics

_COLUMNS = [
    "ts",
    "kind",
    "oid_slot",
    "bid_slot",
    "ask_slot",
    "orig_id",
    "side",
    "order_type",
    "trade_code",
    "bs_flag",
    "price",
    "volume",
]
RawDay = namedtuple(
    "RawDay",
    _COLUMNS + ["px_idx", "unique_prices", "n_orders", "min_price", "max_price", "src_sig"],
)
FastDay = namedtuple(
    "FastDay", (*RawDay._fields, "feed_flags", "feed_fields", "feed_start", "feed_end", "first_mid")
)
_DTYPES = (
    np.int64,
    np.uint8,
    np.int32,
    np.int32,
    np.int32,
    np.int64,
    np.uint8,
    np.uint8,
    np.uint8,
    np.uint8,
    np.int32,
    np.int64,
)


def _encode(order, trade, sig):
    no, nt = len(order["ts"]), len(trade["ts"])
    n = no + nt

    def integers(a, b):
        # An empty Python column otherwise promotes the other side to float64.
        return np.concatenate((np.asarray(a, np.int64), np.asarray(b, np.int64)))

    ts = integers(order["ts"], trade["ts"])
    ids = integers(order[ORDER[0]], trade[TRADE[0]])
    kind = np.repeat(np.array([0, 1], np.uint8), [no, nt])
    idx = np.lexsort((kind, ids, ts))
    order_rows = idx[idx < no]
    order_ids = ids[order_rows]
    by_id = order_ids.argsort()
    sorted_ids = order_ids[by_id]
    if np.any(sorted_ids[1:] == sorted_ids[:-1]):
        raise ValueError("duplicate order ID")

    def references(name):
        refs = np.asarray(trade[name], np.int64)
        valid = refs != 0
        loc = sorted_ids.searchsorted(refs[valid])
        if np.any(loc >= no) or np.any(sorted_ids[loc] != refs[valid]):
            raise ValueError("unknown order reference")
        slots = np.full(n, -1, np.int32)
        slots[no:][valid] = by_id[loc]
        return slots

    slots = np.full(n, -1, np.int32)
    slots[order_rows] = np.arange(no)
    side = np.asarray(order["order_code"], dtype=str)
    ot = np.asarray(order["order_type"], dtype=str)
    tc = np.asarray(trade["trade_code"], dtype=str)
    bs = np.asarray(trade["bs_flag"], dtype=str)
    if not np.isin(side, ["B", "S"]).all() or not np.isin(tc, ["0", "C"]).all():
        raise ValueError("invalid side or execution code")

    def cat(a, b):
        return np.concatenate((a, b))

    raw = [
        ts,
        kind,
        slots,
        references("bid_order_id"),
        references("ask_order_id"),
        ids,
        cat(side == "S", np.zeros(nt)),
        cat(np.select([ot == "0", ot == "1", ot == "U"], [0, 1, 2], 3), np.zeros(nt)),
        cat(np.zeros(no), tc == "C"),
        cat(np.full(no, 2), np.select([bs == "B", bs == "S"], [0, 1], 2)),
        integers(order["price"], trade["price"]),
        integers(order["volume"], trade["volume"]),
    ]
    cols = [np.asarray(a, dtype=d)[idx] for a, d in zip(raw, _DTYPES)]
    prices, inv = np.unique(cols[-2], return_inverse=True)
    if not n:
        raise ValueError("empty history")
    raw = RawDay(*cols, inv.astype(np.int32), prices, no, int(prices[0]), int(prices[-1]), sig)
    return FastDay(*raw, *_feed(raw, True))


def build_fast_day_from_history(history):
    """Encode natural (exchange time, source ID, kind) history without using disk."""
    groups = [{k: [] for k in ("ts", *fields)} for fields in (ORDER, TRADE)]
    for ts, _, kind, row in history:
        group = groups[{"order": 0, "trade": 1}[kind]]
        for k in group:
            group[k].append(ts if k == "ts" else row[k])
    return _encode(*groups, np.empty((0, 2), np.int64))


def prepare_fast_day(split_root, symbol, ymd, cache_dir):
    """Return the fresh cache path for split_root/symbol/yyyymmdd.

    Cache hits stat all three sources and read only the small signature member.
    Writers publish a finished archive via an atomic rename.
    """
    ymd = ymd.replace("-", "")
    folder = Path(split_root) / symbol / ymd
    paths = [folder / (k + ".parquet") for k in ("order", "trade", "quote")]

    def signature():
        return np.array([(s.st_size, s.st_mtime_ns) for s in (p.stat() for p in paths)], np.int64)

    sig = signature()
    target = Path(cache_dir) / f"{symbol}_{ymd}_v1.npz"
    if target.exists():
        with np.load(target, allow_pickle=False) as z:
            if "canonical_depth" in z and np.array_equal(sig, z["src_sig"]):
                return target
    groups = []
    for path, fields in zip(paths, (ORDER, TRADE)):
        table = pq.read_table(path, columns=["ts", *fields], filters=[("wind_code", "=", symbol)])
        values = {k: table[k].to_numpy() for k in fields}
        col = table["ts"]
        values["ts"] = (
            col.cast("int64").to_numpy()
            * {"ns": 1, "us": 1000, "ms": 10**6, "s": 10**9}[col.type.unit]
        )
        groups.append(values)
    day = _encode(*groups, sig)
    if not np.array_equal(sig, signature()):
        raise RuntimeError("source files changed during preparation")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
            temporary = Path(tmp.name)
            np.savez(tmp, canonical_depth=True, **day._asdict())
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target


def load_fast_day(path):
    """Load the array bundle at the path returned by prepare_fast_day."""
    with np.load(path, allow_pickle=False) as z:
        return FastDay(
            *(
                int(z[k])
                if k in ("n_orders", "min_price", "max_price", "feed_start", "feed_end")
                else float(z[k])
                if k == "first_mid"
                else z[k]
                for k in FastDay._fields
            )
        )


Book = namedtuple("Book", "rem px side prev next head tail depth best unpriced taken")


@njit(cache=True)
def _book(m, p):
    return Book(
        np.zeros(m, np.int64),
        np.full(m, -1, np.int32),
        np.zeros(m, np.uint8),
        np.full(m, -1, np.int32),
        np.full(m, -1, np.int32),
        np.full((2, p), -1, np.int32),
        np.full((2, p), -1, np.int32),
        np.zeros((2, p), np.int64),
        np.full(2, -1, np.int32),
        np.zeros(1, np.int64),
        np.zeros(m, np.int64),
    )


# This scalar update only borrows arrays owned by the caller. Keeping it
# allocation-free avoids reference-counting every Book and RawDay member per row.
@njit(cache=True, _nrt=False)
def _apply(b, d, i, special):
    q = d.volume[i]
    if q <= 0:
        raise ValueError("non-positive quantity")
    if d.kind[i] == 0:
        h, s = d.oid_slot[i], int(d.side[i])
        ot = d.order_type[i]
        p = -1
        if d.price[i] < 0:
            raise ValueError("negative order price")
        if ot == 0 and d.price[i] > 0:
            p = d.px_idx[i]
        elif special and (ot == 1 or ot == 2):
            p = b.best[s if ot == 2 else 1 - s]
        b.px[h], b.side[h], b.rem[h] = p, s, q
        if p < 0:
            b.unpriced[0] += 1
            return
        tail = b.tail[s, p]
        if tail >= 0:
            b.next[tail] = h
        else:
            b.head[s, p] = h
        b.prev[h], b.tail[s, p] = tail, h
        b.depth[s, p] += q
        if b.best[s] < 0 or (p > b.best[s] if s == 0 else p < b.best[s]):
            b.best[s] = p
    else:
        refs = (d.bid_slot[i], d.ask_slot[i])
        if (int(refs[0] >= 0) + int(refs[1] >= 0)) != 2 - int(d.trade_code[i]):
            raise ValueError("invalid execution references")
        for s, h in enumerate(refs):
            if h < 0:
                continue
            if b.rem[h] < q or b.side[h] != s:
                raise ValueError("invalid execution balance or side")
            b.taken[h] = max(0, b.taken[h] - q)
            b.rem[h] -= q
            p = b.px[h]
            if p < 0:
                b.unpriced[0] -= int(b.rem[h] == 0)
                continue
            b.depth[s, p] -= q
            if b.rem[h]:
                continue
            prev, nxt = b.prev[h], b.next[h]
            if prev < 0:
                b.head[s, p] = nxt
            else:
                b.next[prev] = nxt
            if nxt < 0:
                b.tail[s, p] = prev
            else:
                b.prev[nxt] = prev
            if b.depth[s, p] == 0 and b.best[s] == p:
                while 0 <= p < b.depth.shape[1] and b.depth[s, p] == 0:
                    p += -1 if s == 0 else 1
                b.best[s] = p if 0 <= p < b.depth.shape[1] else -1


@njit(cache=True)
def _take_liquidity(remaining, taken, slot, requested):
    """Reserve each aggressive fill against its historical order across arrivals."""
    quantity = min(requested, max(0, remaining[slot] - taken[slot]))
    taken[slot] += quantity
    return quantity


@njit(cache=True, inline="always")
def _allocate_print(book, side, level, limit, cutoff, price, passive, left, remaining):
    """Allocate from the print balance in strategy price/time order.

    Slots are zero-based insertion ranks, so slot < cutoff is rank <= cutoff.
    Only a positive ahead blocks the order. An attributed fill always has zero ahead.
    """
    if (limit < price if side == 0 else limit > price) or (limit == price and passive < cutoff):
        return 0, left
    h = book.head[side, level] if level >= 0 else -1
    while 0 <= h < cutoff:
        if book.rem[h] > book.taken[h]:
            return 0, left
        h = book.next[h]
    q = min(left, remaining)
    return q, left - q


@njit(cache=True)
def _continuous(ts):
    sec = (ts // 10**9 + 28800) % 86400
    return 34200 <= sec < 41400 or 46800 <= sec < 53820


# Per burst, retain only the quote fields consumed by these two strategies.
# Compare all ten levels before deciding whether the reference emits a quote.
@njit(cache=True)
def _feed(d, special):
    n = len(d.ts)
    flags = np.zeros(n, np.int32)
    count = 0
    fields = np.empty((n, 6), np.int64)
    b = _book(d.n_orders, len(d.unique_prices))
    previous = np.full((2, 10, 2), -1, np.int64)
    # Exact depth equality matters when a trade resumes callbacks after a risk halt.
    # Intern the full ten-level ladders while storing only consumed fields on disk.
    flat_depth = previous.reshape(40)
    depth_ids = {to_fixed_tuple(flat_depth, 40): 0}
    was = -1
    start = end = -1
    first_mid = 0.0
    i = 0
    while i < n:
        begin = i
        ts = d.ts[i]
        cont = _continuous(ts)
        prints = False
        while i < n and d.ts[i] == ts:
            _apply(b, d, i, special)
            prints |= cont and d.kind[i] == 1 and d.trade_code[i] == 0
            i += 1
        bid, ask = b.best
        valid = cont and b.unpriced[0] == 0 and bid >= 0 and bid < ask
        if valid:
            changed = was != 1
            for s in range(2):
                p = b.best[s]
                weighted = 0
                for j in range(10):
                    while 0 <= p < b.depth.shape[1] and b.depth[s, p] == 0:
                        p += 2 * s - 1
                    present = 0 <= p < b.depth.shape[1]
                    size = b.depth[s, p] if present else 0
                    level = p if present else -1
                    changed |= previous[s, j, 0] != level or previous[s, j, 1] != size
                    previous[s, j, 0], previous[s, j, 1] = level, size
                    if j < 5:
                        weighted += size * (16 >> j)
                    if j == 0:
                        fields[count, s] = d.unique_prices[p]
                        fields[count, 2 + s] = size
                    p += 2 * s - 1
                fields[count, 4 + s] = weighted
            if changed:
                key = to_fixed_tuple(flat_depth, 40)
                canonical = depth_ids.get(key, 0)
                if canonical == 0:
                    count += 1
                    canonical = count
                    depth_ids[key] = canonical
                flags[begin] = canonical
                if first_mid == 0.0:
                    first_mid = (
                        fields[canonical - 1, 0] / 10000 + fields[canonical - 1, 1] / 10000
                    ) / 2
            was = 1
        elif was == 1 or (was == -1 and (not cont or b.unpriced[0])):
            flags[begin] = -1
            was = 0
        if flags[begin] or prints:
            if start == -1:
                start = ts
            end = ts
    return flags, fields[:count].copy(), start, end, first_mid


# Event queues carry (delivery, serial, side, order_id, status, qty, history_row).
# Constant latency makes insertion order also delivery order within each queue.
# Reclaim consumed prefixes after at least half a queue drains (amortized O(1)).
INF = np.iinfo(np.int64).max
ARRIVE, CANCEL, ACCEPT, STOP, FILL, REJECT = range(6)
Config = namedtuple(
    "Config",
    """feed entry resp grid aligned special sym qty base cap tick lot fee_num fee_den cash_floor cash_fraction initial_mark
    stale cooldown burst warn critical alpha max_pos vol_window vol_warn skew ofi_on imb_limit ofi_limit
    ema repost age l5_on l5_limit tfi_on tfi_limit half_life flow_floor sym_offset period windows limits""",
)


MessageLimits = namedtuple("MessageLimits", "per_second daily cancel_ratio min_orders")
ORDERS_SENT, CANCELS_SENT, PEAK_MSGS, RATE_REJECTS, WINDOW_HEAD = range(5)


def _message_limits(risk):
    return MessageLimits(risk.get("max_msgs_per_sec") or 0, risk.get("max_daily_msgs") or 0,
                         risk.get("max_cancel_ratio") or 0.0, risk.get("min_orders_for_cancel_ratio", 200))


@njit(cache=True)
def _expire_messages(now, window, audit):
    head = audit[WINDOW_HEAD]
    while head < len(window) and now - window[head] >= 1_000_000_000:
        head += 1
    if head >= 256 and 2 * head >= len(window):
        del window[:head]
        head = 0
    audit[WINDOW_HEAD] = head
    return len(window) - head


@njit(cache=True)
def _record_message(now, window, audit, kind):
    size = _expire_messages(now, window, audit)
    window.append(now)
    audit[kind] += 1
    audit[PEAK_MSGS] = max(audit[PEAK_MSGS], size + 1)


@njit(cache=True)
def _rate_rejected(now, window, audit, limits):
    size = _expire_messages(now, window, audit)
    orders, cancels = audit[ORDERS_SENT], audit[CANCELS_SENT]
    if ((limits.per_second and size >= limits.per_second)
            or (limits.daily and orders + cancels >= limits.daily)
            or (limits.cancel_ratio and orders >= limits.min_orders
                and cancels >= limits.cancel_ratio * orders)):
        audit[RATE_REJECTS] += 1
        return True
    return False


@njit(cache=True, inline="always")
def _dequeue(queue, head):
    event = queue[head]
    head += 1
    if head >= 256 and 2 * head >= len(queue):
        queue = queue[head:]
        head = 0
    return event, queue, head


@njit(cache=True)
def _run(d, c, flags, fields, start, last):
    end = last + c.feed
    b = _book(d.n_orders, len(d.unique_prices))
    # Both strategies maintain at most one exchange order on each side.
    # The book tracks taken separately from the historical remaining quantity.
    # Exchange state advances at hist. A separate cursor delivers the immutable
    # post-burst feed at exchange time + feed latency.
    next_rank = 0
    hist = local = local_phase = 0
    n = len(d.ts)
    exch_valid = valid = ended = False
    mark = c.initial_mark
    baseline = 0.0
    changes = np.zeros(c.vol_window)
    change_count = 0
    volatility = 0.0
    timer = ((start + c.grid - 1) // c.grid) * c.grid if c.aligned else start
    stale = INF
    timer_seq = stale_seq = 0
    serial = 1
    cool = 0
    risk = 2
    quote_row = strat_row = -1
    last_quote = 0
    obi = ofi = l5 = tfi = buy_flow = sell_flow = 0.0
    flow_time = -1
    refresh = -1
    waiting = np.zeros(2, np.int64)
    # phase 0 idle, 1 pending new, 2 accepted locally.
    phase = np.zeros(2, np.int64)
    order = np.zeros(2, np.int64)
    px = order.copy()
    level = order.copy()
    reported = order.copy()
    rem = order.copy()
    cutoff = order.copy()
    sent = order.copy()
    offset = order.copy()
    done = np.full(2, -c.repost, np.int64)
    working = np.zeros(2, np.bool_)
    pulling = working.copy()
    strategy_cancel = working.copy()
    counters = np.zeros(6, np.int64)
    seed = (0, 0, 0, 0, 0, 0, 0)
    arrivals = [seed]
    cancels = [seed]
    reports = [seed]
    notifications = [seed]
    ia = ic = ir = ino = 1
    fills = [(0, 0, 0, 0, 0, 0, 0, 0)]
    window = [np.int64(0) for _ in range(0)]
    audit = np.zeros(5, np.int64)
    position = c.base
    peak = signed_value = turnover = 0
    while True:
        # Skip history rows that produced no local market message.
        while local < n:
            if local_phase == 0 and flags[local]:
                break
            if d.kind[local] == 1 and d.trade_code[local] == 0 and _continuous(d.ts[local]):
                break
            local += 1
            local_phase = 0
        ht = d.ts[hist] if hist < n else INF
        lt = d.ts[local] + c.feed if local < n else INF
        at = arrivals[ia][0] if ia < len(arrivals) else INF
        ct = cancels[ic][0] if ic < len(cancels) else INF
        rt = reports[ir][0] if ir < len(reports) else INF
        nt = notifications[ino][0] if ino < len(notifications) else INF
        ft = end if not ended else INF
        now = min(ht, at, ct, rt, lt, stale, timer, ft, nt)
        if now == INF:
            break
        guard = market = quote = print_event = callback = sym_new = timer_event = False
        status = -1
        if ht == now:
            first = hist
            cont = _continuous(now)
            while hist < n and d.ts[hist] == now:
                i = hist
                hist += 1
                if d.kind[i] == 0:
                    next_rank += 1
                elif cont and exch_valid and not b.unpriced[0] and d.trade_code[i] == 0:
                    s = 0 if d.bs_flag[i] == 1 else 1
                    if working[s]:
                        h = d.bid_slot[i] if s == 0 else d.ask_slot[i]
                        left = max(0, d.volume[i] - b.taken[h])
                        q, _ = _allocate_print(
                            b, s, level[s], px[s], cutoff[s], d.price[i], h, left, rem[s]
                        )
                        if q:
                            rem[s] -= q
                            working[s] = rem[s] > 0
                            reports.append((now + c.resp, serial, s, order[s], FILL, q, i))
                            serial += 1
                _apply(b, d, i, c.special)
                if b.unpriced[0]:
                    exch_valid = False
            if flags[first]:
                exch_valid = flags[first] > 0
            continue
        if at == now:
            event, arrivals, ia = _dequeue(arrivals, ia)
            _, _, s, oid, _, _, _ = event
            if oid != order[s] or not rem[s]:
                continue
            p = b.best[1 - s]
            crosses = p >= 0 and (
                px[s] >= d.unique_prices[p] if s == 0 else px[s] <= d.unique_prices[p]
            )
            accepted = exch_valid and not b.unpriced[0] and not ended and not crosses
            reports.append(
                (now + c.resp, serial, s, oid, ACCEPT if accepted else REJECT, rem[s], -1)
            )
            serial += 1
            if accepted:
                working[s] = True
                cutoff[s] = next_rank
            else:
                rem[s] = 0
            continue
        if ct == now and (rt != now or cancels[ic][1] < reports[ir][1]):
            event, cancels, ic = _dequeue(cancels, ic)
            _, _, s, oid, _, _, _ = event
            if oid == order[s] and rem[s]:
                reports.append((now + c.resp, serial, s, oid, STOP, rem[s], -1))
                serial += 1
                working[s] = False
                rem[s] = 0
            continue
        if rt == now:
            event, reports, ir = _dequeue(reports, ir)
            _, _, s, oid, status, q, i = event
            if status == FILL:
                value = px[s] * q
                turnover += value
                sign = 1 - 2 * s
                signed_value -= sign * value
                position += sign * q
                peak = max(peak, abs(position - c.base))
                h = d.bid_slot[i] if s == 0 else d.ask_slot[i]
                fills.append((now, now - c.resp, oid, s, q, px[s], h, d.orig_id[i]))
            if status != ACCEPT:
                reported[s] -= q
            callback = True
            guard = not ended and risk != 2
            event_side = s
        elif lt == now:
            market = guard = True
            if local_phase == 0 and flags[local]:
                valid = flags[local] > 0
                if valid:
                    quote = True
                    quote_row = flags[local] - 1
                    size = min(fields[quote_row, 2], fields[quote_row, 3])
                    if not baseline:
                        baseline = size
                    mid = (fields[quote_row, 0] + fields[quote_row, 1]) / 20000
                    if mark and c.vol_warn < np.inf:
                        changes[change_count % c.vol_window] = (mid - mark) / c.tick
                        change_count += 1
                        volatility = np.std(changes[: min(change_count, c.vol_window)])
                    mark = mid
                    last_quote = now
                    stale = now + c.stale if now + c.stale <= end else INF
                    stale_seq = serial
                    serial += 1
                local_phase = 1
            else:
                print_event = True
                print_row = local
                local += 1
                local_phase = 0
        elif stale == now and (timer != now or stale_seq < timer_seq):
            guard = True
            stale = INF
        elif timer == now:
            timer_event = True
            timer = now + c.grid if now + c.grid <= end else INF
            timer_seq = serial
            serial += 1
        elif ft == now:
            ended = True
            for j in range(2):
                s = j if order[0] <= order[1] else 1 - j
                if rem[s]:
                    reports.append((now + c.resp, serial, s, order[s], STOP, rem[s], -1))
                    serial += 1
                    rem[s] = 0
                    working[s] = False
            continue
        else:
            event, notifications, ino = _dequeue(notifications, ino)
            _, _, event_side, oid, status, _, _ = event
            callback = True

        if guard:
            spread = 0
            halt = not valid or now - last_quote >= c.stale
            if not halt:
                bid, ask, qb, qa = fields[quote_row, :4]
                spread = round((ask / 10000 - bid / 10000) / c.tick)
                halt = spread >= c.burst or min(qb, qa) < baseline * c.critical
            if halt:
                cool = now + c.cooldown
            risk = (
                2
                if halt or now < cool
                else int(
                    spread >= c.warn
                    or abs(position) >= c.max_pos
                    or (change_count > 1 and volatility >= c.vol_warn)
                )
            )
            for j in range(2):
                s = j if order[0] <= order[1] else 1 - j
                reducing = (1 - 2 * s) * position <= -reported[s]
                if reported[s] and not pulling[s] and (risk == 2 or (risk == 1 and not reducing)):
                    pulling[s] = True
                    _record_message(now, window, audit, CANCELS_SENT)
                    cancels.append((now + c.entry, serial, s, order[s], CANCEL, 0, -1))
                    serial += 1
        if market and risk != 2:
            if c.tfi_on:
                if flow_time >= 0 and now > flow_time:
                    decay = 0.5 ** ((now - flow_time) / c.half_life)
                    buy_flow *= decay
                    sell_flow *= decay
                flow_time = now
                if print_event:
                    if d.bs_flag[print_row] == 0:
                        buy_flow += d.volume[print_row]
                    elif d.bs_flag[print_row] == 1:
                        sell_flow += d.volume[print_row]
                total = buy_flow + sell_flow
                tfi = (buy_flow - sell_flow) / total if total and total >= c.flow_floor else 0.0
            if quote or quote_row != strat_row:
                bpx, apx, qb, qa, wb, wa = fields[quote_row]
                obi = (qb - qa) / max(1, qb + qa)
                l5 = (wb - wa) / (wb + wa)
                if strat_row >= 0 and c.ofi_on:
                    pb, pa, vb, va = fields[strat_row, :4]
                    up = (bpx >= pb) * qb + (apx >= pa) * va
                    down = (bpx <= pb) * vb + (apx <= pa) * qa
                    ofi += c.ema * ((up - down) / max(1, up + down) - ofi)
                strat_row = quote_row
        if quote and risk == 0:
            baseline = (1 - c.alpha) * baseline + c.alpha * min(
                fields[quote_row, 2], fields[quote_row, 3]
            )
        if callback:
            s = event_side
            if status == ACCEPT:
                phase[s] = 2
            elif reported[s] == 0:
                phase[s] = 0
                done[s] = now
                strategy_cancel[s] = False
                pulling[s] = False
            if c.sym and refresh >= 0 and waiting[s] == oid and not reported[s] and status != ACCEPT:
                waiting[s] = 0
                if not waiting[0] and not waiting[1]:
                    sym_new = now < refresh + c.period and not (reported[0] or reported[1])
                    refresh = -1
        timer_event = timer_event and valid and risk != 2
        if not (callback or timer_event or (market and risk != 2)):
            continue
        tod = (now // 10**9 + 28800) % 86400
        active = False
        for lo, hi in c.windows:
            if c.sym and sym_new:
                # The timer reserved a valid slot. Its delayed replacement must
                # arrive in that same period, including the final slot of a session.
                active |= lo <= tod < hi
            elif c.sym:
                active |= (
                    lo * 10**9 <= (now + 28800 * 10**9) % (86400 * 10**9) <= hi * 10**9 - c.period
                )
            else:
                active |= lo <= tod < hi
        active &= strat_row >= 0
        sym_pull = False
        if c.sym:
            if timer_event:
                sym_pull = bool(reported[0] or reported[1])
                refresh = now if active and sym_pull else -1
                for s in range(2):
                    waiting[s] = order[s] if reported[s] else 0
                sym_new = active and not sym_pull
            if sym_new:
                refresh = -1
            if not (sym_new or sym_pull):
                continue
        net = position - c.base
        for j in range(2):
            s = 1 - j if sym_pull and order[0] > order[1] else j
            sign = 1 - 2 * s
            skew = round(max(0.0, sign * net / c.cap) * c.skew)
            delta = c.sym_offset if c.sym else skew
            price = fields[strat_row, s] - sign * round(delta * c.tick * 10000) if active else 0
            eligible = active and sign * net + c.qty <= c.cap and price > 0
            adverse_ofi = c.ofi_on and (sign * obi <= -c.imb_limit or sign * ofi <= -c.ofi_limit)
            adverse_tfi = c.tfi_on and sign * tfi <= -c.tfi_limit
            adverse_l5 = c.l5_on and sign * l5 <= -c.l5_limit
            adverse = adverse_ofi or adverse_tfi or adverse_l5
            if sym_pull:
                pull = reported[s] > 0
            elif not c.sym and phase[s] == 2 and not strategy_cancel[s]:
                pull = True
                if active and adverse:
                    counters[0 if adverse_ofi else 1 if adverse_tfi else 2] += 1
                elif active and (not eligible or (skew != offset[s] and px[s] != price)):
                    counters[3] += 1
                elif active and px[s] != price and now - sent[s] >= c.age:
                    counters[4] += 1
                elif active:
                    pull = False
                strategy_cancel[s] = pull
            else:
                pull = False
                post = (
                    sym_new if c.sym else not callback and not adverse and now - done[s] >= c.repost
                )
                if phase[s] == 0 and eligible and post:
                    counters[5] += 1
                    order[s] = counters[5]
                    phase[s] = 1
                    sent[s], offset[s], px[s] = now, skew, price
                    p = np.searchsorted(d.unique_prices, price)
                    level[s] = p if p < len(d.unique_prices) and d.unique_prices[p] == price else -1
                    # Reserve pending buys until their terminal report. Compare cash
                    # and commission as integer fractions of a source price unit.
                    buy_value = px[0] * (reported[0] + (c.qty if s == 0 else 0))
                    sell_value = px[1] * (reported[1] + (c.qty if s == 1 else 0))
                    fees = (
                        turnover * c.fee_num
                        + buy_value * max(0, c.fee_num)
                        + sell_value * max(0, c.fee_num - c.fee_den)
                    )
                    whole, fraction = divmod(fees, c.fee_den)
                    balance = c.cash_floor + signed_value - buy_value
                    affordable = balance > whole or (
                        balance == whole and c.cash_fraction >= fraction
                    )
                    affordable &= s == 0 or position >= c.qty
                    legal = price % round(c.tick * 10000) == 0 and c.qty % c.lot == 0
                    reducing = -sign * position >= c.qty + reported[s]
                    if (
                        ended
                        or not legal
                        or risk == 2
                        or sign * position + reported[s] + c.qty > c.max_pos
                        or (risk == 1 and not reducing)
                        or not affordable
                        or (not reducing and _rate_rejected(now, window, audit, c.limits))
                    ):
                        notifications.append((now, serial, s, order[s], REJECT, c.qty, -1))
                    else:
                        reported[s] = rem[s] = c.qty
                        _record_message(now, window, audit, ORDERS_SENT)
                        arrivals.append((now + c.entry, serial, s, order[s], ARRIVE, 0, -1))
                    serial += 1
            if pull and reported[s] and not pulling[s]:
                pulling[s] = True
                _record_message(now, window, audit, CANCELS_SENT)
                cancels.append((now + c.entry, serial, s, order[s], CANCEL, 0, -1))
                serial += 1
    return fills, position, peak, signed_value, turnover, mark, counters, audit


def run_fast_day(
    day,
    variant="v1_as_ofi",
    *,
    strategy=None,
    risk=None,
    execution=None,
    feed_latency_ns=1_000_000,
    price_special_orders=True,
    aligned_timer=False,
    initial_cash=5_000_000,
    commission=0.00006,
    lot=100,
    timings=None,
):
    """Replay a T+0, unit-multiplier ETF with proportional commission and GTX quotes.

    Supply an ASOFIMM or SymmetricMM instance to use its construction parameters.
    The variant presets use the tight ablation settings and CNY 20,000 sizing.
    aligned_timer selects the wall-clock timer used by run_mm_v2_eval. The default
    timer starts at the first published exchange event, as in Session. Pass an
    empty timings dict to measure the compiled simulation separately.
    """
    from .arr_mc import WINDOWS, SymmetricMM, order_qty
    from .mm_strategy import ASOFIMM

    execution = execution or {}
    if (
        execution.get("latency_profile")
        or execution.get("model", "historical_fifo") != "historical_fifo"
    ):
        raise ValueError("expected constant-latency historical_fifo execution")
    special = bool(execution.get("price_special_orders", price_special_orders))
    raw = RawDay(*(getattr(day, k) for k in RawDay._fields))
    flags, fields, start, end, mid = day[-5:] if special else _feed(raw, False)
    if start < 0:
        raise ValueError("history emits no L3 market events")
    if strategy is None:
        qty = order_qty(mid) if mid else 100
        cap = 5 * qty
        if variant == "baseline_sym":
            strategy = SymmetricMM(qty, cap, cap, 0, 0.001)
        elif variant in ("v1", "v1_as_ofi", "v2_l5", "v2_tfi", "v2_full", "as_only"):
            strategy = ASOFIMM(
                qty,
                cap,
                cap,
                imb_threshold=0.50,
                ofi_threshold=0.35,
                ofi_enabled=variant != "as_only",
                l5_enabled=variant in ("v2_l5", "v2_full"),
                tfi_enabled=variant in ("v2_tfi", "v2_full"),
            )
        else:
            raise ValueError(f"unknown variant {variant}")
    s = strategy
    sym = isinstance(s, SymmetricMM)
    if not sym and not isinstance(s, ASOFIMM):
        raise TypeError("expected ASOFIMM or SymmetricMM")
    tick = getattr(s, "tick", 0.001)
    r = {
        "stale_ns": 10**10,
        "cooldown_ns": 10**9,
        "spread_burst_ticks": 8,
        "spread_warn_ticks": 3,
        "depth_crit_ratio": 0.2,
        "depth_baseline_alpha": 0.02,
        "max_position": max(100000, s.base + s.cap + 1),
        "volatility_window": 32,
        "volatility_warn_ticks": np.inf,
    }
    r.update(risk or {})
    rate = Decimal(str(commission))
    fee_num, fee_den = rate.as_integer_ratio()
    cash_units = Decimal(str(initial_cash)) * 10000
    cash_floor = int(cash_units.to_integral_value(rounding="ROUND_FLOOR"))
    cash_fraction = int((cash_units - cash_floor) * fee_den)
    c = Config(
        feed_latency_ns,
        execution.get("entry_latency_ns", 2_000_000),
        execution.get("resp_latency_ns", 2_000_000),
        execution.get("equity_grid_ns", 15 * 10**9),
        aligned_timer,
        special,
        sym,
        s.qty,
        s.base,
        s.cap,
        tick,
        lot,
        fee_num,
        fee_den,
        cash_floor,
        cash_fraction,
        float(execution.get("initial_mark", 0)),
        r["stale_ns"],
        r["cooldown_ns"],
        r["spread_burst_ticks"],
        r["spread_warn_ticks"],
        r["depth_crit_ratio"],
        r["depth_baseline_alpha"],
        r["max_position"],
        r["volatility_window"],
        r["volatility_warn_ticks"],
        getattr(s, "skew_ticks", 0.0),
        getattr(s, "ofi_enabled", False),
        getattr(s, "imb_threshold", 1.0),
        getattr(s, "ofi_threshold", 1.0),
        getattr(s, "alpha", 0.0),
        getattr(s, "cooldown", 0),
        getattr(s, "max_age", 0),
        getattr(s, "l5_enabled", False),
        getattr(s, "l5_threshold", 1.0),
        getattr(s, "tfi_enabled", False),
        getattr(s, "tfi_threshold", 1.0),
        getattr(s, "tfi_half_life_ns", 1),
        getattr(s, "tfi_min_vol", 0),
        getattr(s, "delta", 0) / (tick * 10000),
        getattr(s, "period", 0),
        np.asarray(getattr(s, "windows", WINDOWS), np.int64),
        _message_limits(r),
    )
    if min(c.feed, c.entry, c.resp) < 0 or min(c.grid, c.vol_window, round(c.tick * 10000)) <= 0:
        raise ValueError("invalid latency, timer, tick or risk window")
    if timings is not None:
        started = perf_counter()
    rows, position, peak, value, turnover, mark, counts, audit = _run(raw, c, flags, fields, start, end)
    if timings is not None:
        timings["kernel_s"] = perf_counter() - started
    result = _summarize(day, rows, position, peak, value, turnover, mark, s.base, rate, audit, r.get("msg_fee", 0.0))
    counters = (
        "ofi_cancels",
        "tfi_cancels",
        "l5_cancels",
        "skew_cancels",
        "age_cancels",
        "quotes_sent",
    )
    result.update(zip(counters, map(int, counts)))
    return result


def _summarize(day, rows, position, peak, value, turnover, mark, base, rate, audit, msg_fee):
    orig = day.orig_id[day.kind == 0] if len(rows) > 1 else ()
    trades = [
        {
            "ts": t,
            "exchange_ts": ex,
            "order_id": oid,
            "side": ("BUY", "SELL")[side],
            "qty": q,
            "price": px / 10000,
            "fee": float(Decimal(px * q) * rate / 10000),
            "source_order_id": int(orig[h]),
            "source_trade_id": tid,
            "ahead_before": 0,
        }
        for t, ex, oid, side, q, px, h, tid in rows[1:]
    ]
    turnover = Decimal(turnover) / 10000
    gross = Decimal(value) / 10000 + (position - base) * Decimal(str(mark))
    orders, cancels, peak_msgs, rejects = map(int, audit[:4])
    msg_fee_dec = Decimal(orders + cancels) * Decimal(str(msg_fee))
    return dict(
        **compliance_metrics(orders, cancels, peak_msgs, rejects, len(trades), msg_fee),
        trades=trades,
        net_pnl=float(gross - turnover * rate - msg_fee_dec),
        gross_pnl=float(gross),
        discounted_pnl=float(gross - turnover * Decimal(".00002") - msg_fee_dec),
        turnover=float(turnover),
        fills=len(trades),
        ending_position=position,
        close_mark=mark,
        max_abs_net_inv=peak,
    )


EV_INIT, EV_MARKET, EV_TIMER, EV_ORDER = range(4)
CMD_NEW, CMD_CANCEL = 1, 2
SIDE_BUY, SIDE_SELL = 0, 1
TIF_GTX, TIF_LIMIT, TIF_IOC = range(3)
STATUS_ACCEPT, STATUS_FILL, STATUS_REJECT, STATUS_CANCELLED = range(4)

StrategyConfig = namedtuple(
    "StrategyConfig",
    "feed entry resp grid aligned special base tick lot fee_num fee_den cash_floor "
    "cash_fraction initial_mark stale cooldown burst warn critical alpha max_pos vol_window vol_warn limits",
)


@njit(cache=True)
def _strategy_loop(d, c, flags, fields, start, last, strategy_fn, state, params, capacity):
    end = last + c.feed
    m = len(d.unique_prices)
    b = _book(d.n_orders, m)
    next_rank = hist = local = local_phase = 0
    n = len(d.ts)
    exch_valid = valid = ended = False
    mark = c.initial_mark
    baseline = volatility = 0.0
    changes = np.zeros(c.vol_window)
    change_count = 0
    timer = ((start + c.grid - 1) // c.grid) * c.grid if c.aligned else start
    if timer > end:
        timer = INF
    stale = INF
    timer_seq = stale_seq = cool = last_quote = 0
    serial = 1
    risk = 2
    quote_row = -1

    # Keep reported orders in submission order. Slots become reusable only
    # after local terminal delivery. Queued cancels also carry the original ID.
    free = list(range(capacity - 1, -1, -1))
    active = [0]
    active.pop()
    oid, side, px, tif, level, reported, rem, cutoff = np.zeros((8, capacity), np.int64)
    working, pulling = np.zeros((2, capacity), np.bool_)
    priority = np.empty(capacity, np.int64)
    ids, sides, prices, balances = np.empty((4, capacity), np.int64)
    cmds = np.empty((max(4, capacity), 5), np.int64)
    # delivery, serial, slot, id, status, quantity, price, history slot, print ID
    seed = (0, 0, 0, 0, 0, 0, 0, 0, 0)
    arrivals, cancels, reports, notifications = [seed], [seed], [seed], [seed]
    ia = ic = ir = ino = 1
    fills = [(0, 0, 0, 0, 0, 0, 0, 0)]
    window = [np.int64(0) for _ in range(0)]
    audit = np.zeros(5, np.int64)
    position = c.base
    peak = signed_value = turnover = submissions = 0
    init = True
    while True:
        while local < n:
            if local_phase == 0 and flags[local]:
                break
            if d.kind[local] == 1 and d.trade_code[local] == 0 and _continuous(d.ts[local]):
                break
            local += 1
            local_phase = 0
        ht = d.ts[hist] if hist < n else INF
        lt = d.ts[local] + c.feed if local < n else INF
        at = arrivals[ia][0] if ia < len(arrivals) else INF
        ct = cancels[ic][0] if ic < len(cancels) else INF
        rt = reports[ir][0] if ir < len(reports) else INF
        nt = notifications[ino][0] if ino < len(notifications) else INF
        ft = end if not ended else INF
        now = min(ht, at, ct, rt, lt, stale, timer, ft, nt)
        if now == INF:
            break
        ev = -1
        guard = quote = False
        tr_side, tr_px, tr_qty = -1, 0, 0
        rep_oid = rep_side = rep_status = rep_qty = rep_px = 0
        if init:
            init = False
            now = start
            ev = EV_INIT
        elif ht == now:
            first = hist
            cont = _continuous(now)
            while hist < n and d.ts[hist] == now:
                i = hist
                hist += 1
                if d.kind[i] == 0:
                    next_rank += 1
                elif cont and exch_valid and not b.unpriced[0] and d.trade_code[i] == 0:
                    s = SIDE_BUY if d.bs_flag[i] == SIDE_SELL else SIDE_SELL
                    h = d.bid_slot[i] if s == SIDE_BUY else d.ask_slot[i]
                    left = max(0, d.volume[i] - b.taken[h])
                    count = 0
                    # Stable insertion by price preserves arrival order at ties.
                    for k in active:
                        if side[k] == s and working[k]:
                            j = count
                            while j and (px[k] - px[priority[j - 1]]) * (1 - 2 * s) > 0:
                                priority[j] = priority[j - 1]
                                j -= 1
                            priority[j] = k
                            count += 1
                    for j in range(count):
                        if not left:
                            break
                        k = priority[j]
                        q, left = _allocate_print(
                            b, s, level[k], px[k], cutoff[k], d.price[i], h, left, rem[k]
                        )
                        if q:
                            rem[k] -= q
                            working[k] = rem[k] > 0
                            reports.append(
                                (
                                    now + c.resp,
                                    serial,
                                    k,
                                    oid[k],
                                    STATUS_FILL,
                                    q,
                                    px[k],
                                    h,
                                    d.orig_id[i],
                                )
                            )
                            serial += 1
                _apply(b, d, i, c.special)
                if b.unpriced[0]:
                    exch_valid = False
            if flags[first]:
                exch_valid = flags[first] > 0
            continue
        elif at == now:
            event, arrivals, ia = _dequeue(arrivals, ia)
            k = event[2]
            if oid[k] != event[3] or not rem[k]:
                continue
            s = side[k]
            opp = 1 - s
            p = b.best[opp]
            crosses = p >= 0 and (d.unique_prices[p] - px[k]) * (1 - 2 * s) <= 0
            if ended or not exch_valid or b.unpriced[0] or (crosses and tif[k] == TIF_GTX):
                reports.append(
                    (now + c.resp, serial, k, oid[k], STATUS_REJECT, rem[k], px[k], -1, -1)
                )
                serial += 1
                rem[k] = 0
                continue
            reports.append((now + c.resp, serial, k, oid[k], STATUS_ACCEPT, rem[k], px[k], -1, -1))
            serial += 1
            while 0 <= p < m and rem[k] and (d.unique_prices[p] - px[k]) * (1 - 2 * s) <= 0:
                h = b.head[opp, p]
                while h >= 0 and rem[k]:
                    q = _take_liquidity(b.rem, b.taken, h, rem[k])
                    if q > 0:
                        rem[k] -= q
                        reports.append(
                            (
                                now + c.resp,
                                serial,
                                k,
                                oid[k],
                                STATUS_FILL,
                                q,
                                d.unique_prices[p],
                                h,
                                -1,
                            )
                        )
                        serial += 1
                    h = b.next[h]
                p += 2 * opp - 1
            if rem[k] and tif[k] == TIF_IOC:
                reports.append(
                    (now + c.resp, serial, k, oid[k], STATUS_CANCELLED, rem[k], px[k], -1, -1)
                )
                serial += 1
                rem[k] = 0
            elif rem[k]:
                working[k] = True
                cutoff[k] = next_rank
            continue
        elif ct == now and (rt != now or cancels[ic][1] < reports[ir][1]):
            event, cancels, ic = _dequeue(cancels, ic)
            k = event[2]
            if oid[k] == event[3] and rem[k]:
                reports.append(
                    (now + c.resp, serial, k, oid[k], STATUS_CANCELLED, rem[k], px[k], -1, -1)
                )
                serial += 1
                working[k] = False
                rem[k] = 0
            continue
        elif rt == now:
            event, reports, ir = _dequeue(reports, ir)
            _, _, k, rep_oid, rep_status, rep_qty, rep_px, h, tid = event
            rep_side = side[k]
            if rep_status == STATUS_FILL:
                value = rep_px * rep_qty
                sign = 1 - 2 * rep_side
                turnover += value
                signed_value -= sign * value
                position += sign * rep_qty
                peak = max(peak, abs(position - c.base))
                fills.append((now, now - c.resp, rep_oid, rep_side, rep_qty, rep_px, h, tid))
            if rep_status != STATUS_ACCEPT:
                reported[k] -= rep_qty
                if not reported[k]:
                    active.remove(k)
                    free.append(k)
            ev = EV_ORDER
            guard = not ended and risk != 2
        elif lt == now:
            ev = EV_MARKET
            guard = True
            if local_phase == 0 and flags[local]:
                valid = flags[local] > 0
                if valid:
                    quote = True
                    quote_row = flags[local] - 1
                    size = min(fields[quote_row, 2], fields[quote_row, 3])
                    if not baseline:
                        baseline = size
                    mid = (fields[quote_row, 0] + fields[quote_row, 1]) / 20000
                    if mark and c.vol_warn < np.inf:
                        changes[change_count % c.vol_window] = (mid - mark) / c.tick
                        change_count += 1
                        volatility = np.std(changes[: min(change_count, c.vol_window)])
                    mark = mid
                    last_quote = now
                    stale = now + c.stale if now + c.stale <= end else INF
                    stale_seq = serial
                    serial += 1
                local_phase = 1
            else:
                tr_side = np.int64(d.bs_flag[local]) if d.bs_flag[local] < 2 else -1
                tr_px, tr_qty = d.price[local], d.volume[local]
                local += 1
                local_phase = 0
        elif stale == now and (timer != now or stale_seq < timer_seq):
            guard = True
            stale = INF
        elif timer == now:
            ev = EV_TIMER
            timer = now + c.grid if now + c.grid <= end else INF
            timer_seq = serial
            serial += 1
        elif ft == now:
            ended = True
            for k in active:
                if rem[k]:
                    reports.append(
                        (now + c.resp, serial, k, oid[k], STATUS_CANCELLED, rem[k], px[k], -1, -1)
                    )
                    serial += 1
                    rem[k] = 0
                    working[k] = False
            continue
        else:
            event, notifications, ino = _dequeue(notifications, ino)
            _, _, rep_side, rep_oid, rep_status, rep_qty, rep_px, _, _ = event
            ev = EV_ORDER

        if guard:
            spread = 0
            halt = not valid or now - last_quote >= c.stale
            if not halt:
                bid, ask, qb, qa = fields[quote_row, :4]
                spread = round((ask / 10000 - bid / 10000) / c.tick)
                halt = spread >= c.burst or min(qb, qa) < baseline * c.critical
            if halt:
                cool = now + c.cooldown
            risk = (
                2
                if halt or now < cool
                else int(
                    spread >= c.warn
                    or abs(position) >= c.max_pos
                    or (change_count > 1 and volatility >= c.vol_warn)
                )
            )
            if risk:
                available = abs(position)
                for k in active:
                    reducing = (side[k] == SIDE_BUY) == (position < 0) and reported[k] <= available
                    if risk == 1 and reducing:
                        available -= reported[k]
                    elif not pulling[k]:
                        pulling[k] = True
                        _record_message(now, window, audit, CANCELS_SENT)
                        cancels.append((now + c.entry, serial, k, oid[k], 0, 0, 0, 0, 0))
                        serial += 1
        if quote and risk == 0:
            baseline = (1 - c.alpha) * baseline + c.alpha * min(
                fields[quote_row, 2], fields[quote_row, 3]
            )
        if ev < 0 or (ev in (EV_MARKET, EV_TIMER) and (not valid or risk == 2)):
            continue

        bid = ask = qb = qa = wb = wa = 0
        if valid:
            bid, ask, qb, qa, wb, wa = fields[quote_row]
        buy_value = sell_value = buy_qty = sell_qty = 0
        for j, k in enumerate(active):
            ids[j], sides[j], prices[j], balances[j] = oid[k], side[k], px[k], reported[k]
            if side[k] == SIDE_BUY:
                buy_value += px[k] * reported[k]
                buy_qty += reported[k]
            else:
                sell_value += px[k] * reported[k]
                sell_qty += reported[k]
        fees = (
            turnover * c.fee_num
            + buy_value * max(0, c.fee_num)
            + sell_value * max(0, c.fee_num - c.fee_den)
        )
        balance = c.cash_floor + signed_value - buy_value
        cash = (balance + (c.cash_fraction - fees) / c.fee_den) / 10000
        count = strategy_fn(
            np.int32(ev),
            now,
            position,
            cash,
            bid,
            ask,
            qb,
            qa,
            wb,
            wa,
            tr_side,
            tr_px,
            tr_qty,
            rep_oid,
            rep_side,
            rep_status,
            rep_qty,
            rep_px,
            ids,
            sides,
            prices,
            balances,
            len(active),
            state,
            params,
            cmds,
        )
        if count < 0 or count > len(cmds):
            raise ValueError("invalid strategy command count")
        for j in range(count):
            action, s, price, qty, kind = cmds[j]
            if action == CMD_CANCEL:
                for k in active:
                    if oid[k] == qty and not pulling[k]:
                        pulling[k] = True
                        _record_message(now, window, audit, CANCELS_SENT)
                        cancels.append((now + c.entry, serial, k, oid[k], 0, 0, 0, 0, 0))
                        serial += 1
                        break
                continue
            if action != CMD_NEW:
                raise ValueError("unknown strategy command")
            submissions += 1
            buy = s == SIDE_BUY
            legal = (
                s in (SIDE_BUY, SIDE_SELL)
                and TIF_GTX <= kind <= TIF_IOC
                and price > 0
                and price % round(c.tick * 10000) == 0
                and qty > 0
                and qty % c.lot == 0
            )
            value = price * qty
            new_balance = balance - (value if buy else 0)
            new_fees = fees + value * max(0, c.fee_num if buy else c.fee_num - c.fee_den)
            whole, fraction = divmod(new_fees, c.fee_den)
            affordable = new_balance > whole or (
                new_balance == whole and c.cash_fraction >= fraction
            )
            reducing = -(1 - 2 * s) * position >= qty + (buy_qty if buy else sell_qty)
            if (
                ended
                or not legal
                or not len(free)
                or not affordable
                or risk == 2
                or (1 - 2 * s) * position + qty + (buy_qty if buy else sell_qty) > c.max_pos
                or (not buy and position < sell_qty + qty)
                or (risk == 1 and not reducing)
                or (not reducing and _rate_rejected(now, window, audit, c.limits))
            ):
                notifications.append(
                    (now, serial, s, submissions, STATUS_REJECT, qty, price, -1, -1)
                )
            else:
                k = free.pop()
                active.append(k)
                oid[k], side[k], px[k], tif[k] = submissions, s, price, kind
                rem[k] = reported[k] = qty
                working[k] = pulling[k] = False
                p = np.searchsorted(d.unique_prices, price)
                level[k] = p if p < m and d.unique_prices[p] == price else -1
                balance, fees = new_balance, new_fees
                if buy:
                    buy_qty += qty
                else:
                    sell_qty += qty
                _record_message(now, window, audit, ORDERS_SENT)
                arrivals.append((now + c.entry, serial, k, submissions, 0, 0, 0, 0, 0))
            serial += 1
    return fills, position, peak, signed_value, turnover, mark, submissions, audit


def run_fast_strategy(
    day,
    strategy_fn,
    params=(),
    state=None,
    *,
    max_working=64,
    base_inventory=0,
    risk=None,
    execution=None,
    feed_latency_ns=1_000_000,
    price_special_orders=True,
    aligned_timer=False,
    initial_cash=5_000_000,
    commission=0.00006,
    tick=0.001,
    lot=100,
    timings=None,
):
    """Replay a compiled callback on a constant-latency, T+0 historical FIFO book.

    Prices in the callback are integer source units. L5 quantities are weighted
    with weights (16, 8, 4, 2, 1). Working arrays contain a submission-ordered
    prefix of n_working reported orders. Read these arrays during the callback
    and write commands into out_cmds. Capacity overflow generates a local reject.
    Report prices are execution prices for fills and limit prices otherwise.
    The returned float64 state persists across callbacks (one zero by default).
    """
    execution = execution or {}
    if (
        execution.get("latency_profile")
        or execution.get("model", "historical_fifo") != "historical_fifo"
    ):
        raise ValueError("expected constant-latency historical_fifo execution")
    special = bool(execution.get("price_special_orders", price_special_orders))
    raw = RawDay(*(getattr(day, k) for k in RawDay._fields))
    flags, fields, start, end, _ = day[-5:] if special else _feed(raw, False)
    if start < 0:
        raise ValueError("history emits no L3 market events")
    r = risk or {}
    rate = Decimal(str(commission))
    num, den = rate.as_integer_ratio()
    units = Decimal(str(initial_cash)) * 10000
    floor = int(units.to_integral_value(rounding="ROUND_FLOOR"))
    c = StrategyConfig(
        feed_latency_ns,
        execution.get("entry_latency_ns", 2_000_000),
        execution.get("resp_latency_ns", 2_000_000),
        execution.get("equity_grid_ns", 15 * 10**9),
        aligned_timer,
        special,
        base_inventory,
        tick,
        lot,
        num,
        den,
        floor,
        int((units - floor) * den),
        float(execution.get("initial_mark", 0)),
        r.get("stale_ns", 10**10),
        r.get("cooldown_ns", 10**9),
        r.get("spread_burst_ticks", 8),
        r.get("spread_warn_ticks", 3),
        r.get("depth_crit_ratio", 0.2),
        r.get("depth_baseline_alpha", 0.02),
        r.get("max_position", 100000),
        r.get("volatility_window", 32),
        r.get("volatility_warn_ticks", np.inf),
        _message_limits(r),
    )
    if (
        min(c.feed, c.entry, c.resp) < 0
        or min(c.grid, c.vol_window, round(tick * 10000), lot, max_working) <= 0
    ):
        raise ValueError("invalid latency, timer, tick, lot, capacity or risk window")
    state = np.zeros(1) if state is None else np.asarray(state, np.float64)
    params = np.asarray(params, np.float64).view()
    params.flags.writeable = False
    if state.ndim != 1 or params.ndim != 1 or not state.flags.writeable:
        raise ValueError("expected vector params and writable vector state")
    started = perf_counter()
    rows, position, peak, value, turnover, mark, sent, audit = _strategy_loop(
        raw, c, flags, fields, start, end, strategy_fn, state, params, max_working
    )
    if timings is not None:
        timings["kernel_s"] = perf_counter() - started
    result = _summarize(day, rows, position, peak, value, turnover, mark, base_inventory, rate, audit, r.get("msg_fee", 0.0))
    result.update(quotes_sent=sent, state=state)
    return result


@njit(cache=True, boundscheck=True)
def jit_smoke_taker(
    ev_type,
    now,
    position,
    cash_avail,
    bid_px,
    ask_px,
    bid_qty,
    ask_qty,
    l5_bid,
    l5_ask,
    tr_side,
    tr_px,
    tr_qty,
    rep_oid,
    rep_side,
    rep_status,
    rep_qty,
    rep_px,
    working_ids,
    working_sides,
    working_px,
    working_rem,
    n_working,
    state,
    params,
    out_cmds,
):
    """Buy params[0] shares at the visible ask on a market callback."""
    if ev_type == EV_MARKET and position == 0 and n_working == 0 and ask_px:
        out_cmds[0] = (CMD_NEW, SIDE_BUY, ask_px, int(params[0]), TIF_IOC)
        return 1
    return 0


@njit(cache=True, boundscheck=True)
def jit_join_and_cancel(
    ev_type,
    now,
    position,
    cash_avail,
    bid_px,
    ask_px,
    bid_qty,
    ask_qty,
    l5_bid,
    l5_ask,
    tr_side,
    tr_px,
    tr_qty,
    rep_oid,
    rep_side,
    rep_status,
    rep_qty,
    rep_px,
    working_ids,
    working_sides,
    working_px,
    working_rem,
    n_working,
    state,
    params,
    out_cmds,
):
    """Use params [quantity, lifetime_ns, optional tick_int (default 10)].

    The first state cell holds the int64 send timestamp as raw bits so that
    Unix nanoseconds survive a round trip through the float64 callback ABI.
    """
    sent_ts = state.view(np.int64)
    if ev_type == EV_MARKET and not n_working:
        tick_int = int(params[2]) if len(params) > 2 else 10
        out_cmds[0] = (CMD_NEW, SIDE_BUY, max(bid_px, ask_px - tick_int), int(params[0]), TIF_GTX)
        sent_ts[0] = now
        return 1
    if ev_type in (EV_MARKET, EV_TIMER) and n_working and now - sent_ts[0] >= params[1]:
        for j in range(n_working):
            out_cmds[j, 0], out_cmds[j, 3] = CMD_CANCEL, working_ids[j]
        return n_working
    return 0


@njit(cache=True, boundscheck=True)
def jit_multi_level_grid(
    ev_type,
    now,
    position,
    cash_avail,
    bid_px,
    ask_px,
    bid_qty,
    ask_qty,
    l5_bid,
    l5_ask,
    tr_side,
    tr_px,
    tr_qty,
    rep_oid,
    rep_side,
    rep_status,
    rep_qty,
    rep_px,
    working_ids,
    working_sides,
    working_px,
    working_rem,
    n_working,
    state,
    params,
    out_cmds,
):
    """Alternate posting and cancelling on timers. Params are quantity and optional tick_int."""
    if ev_type == EV_TIMER:
        if n_working:
            for j in range(n_working):
                out_cmds[j, 0], out_cmds[j, 3] = CMD_CANCEL, working_ids[j]
            return n_working
        tick_int = int(params[1]) if len(params) > 1 else 10
        qty = int(params[0])
        out_cmds[0] = (CMD_NEW, SIDE_BUY, bid_px, qty, TIF_GTX)
        out_cmds[1] = (CMD_NEW, SIDE_BUY, bid_px - tick_int, qty, TIF_GTX)
        out_cmds[2] = (CMD_NEW, SIDE_SELL, ask_px, qty, TIF_GTX)
        out_cmds[3] = (CMD_NEW, SIDE_SELL, ask_px + tick_int, qty, TIF_GTX)
        return 4
    return 0


@njit(cache=True, boundscheck=True)
def jit_limit_cross_and_rest(
    ev_type,
    now,
    position,
    cash_avail,
    bid_px,
    ask_px,
    bid_qty,
    ask_qty,
    l5_bid,
    l5_ask,
    tr_side,
    tr_px,
    tr_qty,
    rep_oid,
    rep_side,
    rep_status,
    rep_qty,
    rep_px,
    working_ids,
    working_sides,
    working_px,
    working_rem,
    n_working,
    state,
    params,
    out_cmds,
):
    """Submit one LIMIT buy of params[0] shares on the first valid market event."""
    if ev_type == EV_MARKET and not state[0]:
        state[0] = 1
        out_cmds[0] = (CMD_NEW, SIDE_BUY, ask_px, int(params[0]), TIF_LIMIT)
        return 1
    return 0
