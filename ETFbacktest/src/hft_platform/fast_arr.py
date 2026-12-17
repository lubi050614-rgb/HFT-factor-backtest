"""ARR shadow probes on the same encoded historical book used by Robust replay."""
import math
from collections import namedtuple
from numbers import Integral
from time import perf_counter

import numpy as np
from numba import njit

from .arr_mc import HORIZONS, INTRADAY_BUCKETS, NS, WINDOWS, _finish_day, order_qty, probe_offsets
from .fast_engine import RawDay, _apply, _book, _feed


# Group indices 0..2 are queue regimes and 3..6 are intraday buckets.
Group = namedtuple("Group", "probes volume edge cost marks")
_order_qty = njit(cache=True)(order_qty)
Cell = namedtuple("Cell", "touches alive edge cost marks post post_marks volume full positive touch_alive")


def _accumulators(n):
    def counts(*dims):
        return np.zeros((2, n, *dims), np.int64)

    def sums(*dims):
        return np.zeros((2, n, *dims), np.float64)

    nh = len(HORIZONS)
    ng = 3 + len(INTRADAY_BUCKETS)
    return (Cell(counts(), sums(), sums(), sums(nh), counts(nh), sums(nh), counts(nh),
                 counts(), counts(), counts(), sums()),
            Group(counts(ng), counts(ng), sums(ng), sums(ng, nh), counts(ng, nh)))


@njit(cache=True)
def _quote_series(ts, flags, fields):
    # A depth ID can reappear after an invalidation or a temporary book change.
    n = np.count_nonzero(flags > 0)
    times = np.empty(n, np.int64)
    mids = np.empty(n, np.float64)
    spreads = np.empty(n, np.float64)
    j = 0
    for i, flag in enumerate(flags):
        if flag > 0:
            bid = fields[flag - 1, 0] / 10000
            ask = fields[flag - 1, 1] / 10000
            times[j] = ts[i]
            mids[j] = (bid + ask) / 2
            spreads[j] = ask - bid
            j += 1
    return times, mids, spreads


@njit(cache=True)
def _trade_metrics(raw, midnight):
    pairs = np.zeros((2, 2), np.int64)
    previous_session = -1
    last_price = last_buy = direction = cont = alt = 0
    for i in range(len(raw.ts)):
        if raw.kind[i] != 1 or raw.trade_code[i] != 0:
            continue
        sec = (raw.ts[i] - midnight) // NS
        if not (34200 <= sec < 41400 or 46800 <= sec < 53820):
            continue
        session = int(sec >= 46800)
        price, buy = raw.price[i], int(raw.bs_flag[i] == 0)
        if session != previous_session:
            direction = 0
        else:
            pairs[last_buy, buy] += 1
            if last_price != price:
                move = 1 if price > last_price else -1
                if direction:
                    cont += move == direction
                    alt += move != direction
                direction = move
        last_price, last_buy, previous_session = price, buy, session
    # Pearson correlation of binary signs from their contingency table.
    a, b, c, d = pairs.astype(np.float64).ravel()
    denom = math.sqrt((a+b)*(c+d)*(a+c)*(b+d))
    return cont / (2 * max(1, alt)), (a*d-b*c)/denom if denom else 0.


@njit(cache=True)
def _minute_variances(times, mids, begin, end):
    values = []
    for t in range(begin, end - 60*NS + 1, 60*NS):
        first = np.searchsorted(times, t, "right") - 1
        if first >= 0:
            stop = np.searchsorted(times, t + 60*NS, "right")
            bar = mids[first:stop]
            variance = (.5 * math.log(bar.max()/bar.min())**2
                        - (2*math.log(2)-1) * math.log(bar[-1]/bar[0])**2)
            values.append(max(0., variance)*bar[0]**2/60)
    return values


@njit(cache=True)
def _probes(raw, book, idx, rank, special, offsets, visits, tick, qty, first, hi, interval,
            ttl, ttl_s, bucket_starts, times, mids, cell, group, probe_mid):
    prices = raw.unique_prices
    limits = np.empty((2, len(offsets)), offsets.dtype)
    levels = np.empty(limits.shape, np.int64)
    regimes = np.empty(2, np.int64)
    observations = []
    for t in range(first, hi-ttl+1, interval):
        while idx < len(raw.ts) and raw.ts[idx] <= t:
            _apply(book, raw, idx, special)
            rank += raw.kind[idx] == 0
            idx += 1
        bid, ask = book.best
        if book.unpriced[0] or bid < 0 or ask <= bid:
            continue
        mid0 = (int(prices[bid]) + int(prices[ask])) / 20000
        if not probe_mid:
            probe_mid = mid0
            if not qty:
                qty = _order_qty(mid0)
        bd, ad = book.depth[0, bid], book.depth[1, ask]
        imbalance = (bd-ad) / max(1, bd+ad)
        bucket = np.searchsorted(bucket_starts, t, "right") - 1
        for s in range(2):
            imb = imbalance if s == 0 else -imbalance
            regimes[s] = 0 if imb < -1/3 else 2 if imb > 1/3 else 1
            for k, offset in enumerate(offsets):
                limit = prices[bid]-offset*tick if s == 0 else prices[ask]+offset*tick
                p = np.searchsorted(prices, limit)
                limits[s,k] = limit
                levels[s,k] = p if p < len(prices) and prices[p] == limit else -1
                group.probes[s,k,regimes[s]] += 1
                group.probes[s,k,3+bucket] += 1
        cutoff = rank
        volume = np.zeros_like(levels)
        touched = np.zeros(limits.shape, np.bool_)
        while idx < len(raw.ts) and raw.ts[idx] <= t+ttl:
            ts = raw.ts[idx]
            if raw.kind[idx] == 1 and raw.trade_code[idx] == 0 and not book.unpriced[0]:
                s = 0 if raw.bs_flag[idx] == 1 else 1
                sign = 1-2*s
                passive = raw.bid_slot[idx] if s == 0 else raw.ask_slot[idx]
                for k in visits:
                    if volume[s,k] == qty:
                        continue
                    limit, level = limits[s,k], levels[s,k]
                    through = sign*(limit-raw.price[idx])
                    head = book.head[s,level] if level >= 0 else -1
                    ahead = 0 <= head < cutoff
                    if through < 0 or (through == 0 and (passive < cutoff or ahead)):
                        continue
                    size = 0 if ahead else min(qty-volume[s,k], raw.volume[idx])
                    if not touched[s,k]:
                        touched[s,k] = True
                        cell.touches[s,k] += 1
                        cell.touch_alive[s,k] += (ts-t)/NS
                    if not size:
                        continue
                    first_fill = volume[s,k] == 0
                    volume[s,k] += size
                    edge = sign*(mid0-limit/10000)
                    if first_fill:
                        cell.positive[s,k] += 1
                        cell.alive[s,k] += (ts-t)/NS
                        cell.edge[s,k] += edge
                    groups = regimes[s], 3+bucket
                    for g in groups:
                        group.volume[s,k,g] += size
                        group.edge[s,k,g] += size*edge
                    fill = np.searchsorted(times, ts, "right")-1
                    for h, seconds in enumerate(HORIZONS):
                        target = ts+seconds*NS
                        if target > hi:
                            continue
                        j = np.searchsorted(times, target, "right")-1
                        if j < 0:
                            continue
                        cost = sign*(mid0-mids[j])
                        if first_fill:
                            cell.cost[s,k,h] += cost
                            cell.marks[s,k,h] += 1
                        if fill >= 0:
                            cell.post[s,k,h] += size*sign*(mids[fill]-mids[j])
                            cell.post_marks[s,k,h] += size
                        for g in groups:
                            group.cost[s,k,g,h] += size*cost
                            group.marks[s,k,g,h] += size
            _apply(book, raw, idx, special)
            rank += raw.kind[idx] == 0
            idx += 1
        for s in range(2):
            for k in range(len(offsets)):
                cell.volume[s,k] += volume[s,k]
                cell.full[s,k] += volume[s,k] == qty
                if not touched[s,k]:
                    cell.touch_alive[s,k] += ttl_s
                if not volume[s,k]:
                    cell.alive[s,k] += ttl_s
        observations.append((bucket, t, volume > 0))
    return idx, rank, observations, qty, probe_mid


def _cells(cell, group, offsets, observations):
    def horizons(array):
        return dict(zip(HORIZONS, array.tolist()))

    cells, outcomes = {}, {}
    names = ("thin", "balanced", "thick", *(name for name, _, _ in INTRADAY_BUCKETS))
    for s, side in enumerate(("B", "S")):
        for k, offset in enumerate(offsets):
            groups = {name: dict(probes=int(group.probes[s,k,g]), volume=int(group.volume[s,k,g]),
                                 half_edge=group.edge[s,k,g], as_px=horizons(group.cost[s,k,g]),
                                 marks=horizons(group.marks[s,k,g])) for g, name in enumerate(names)}
            cells[side, offset] = dict(
                touch_count=int(cell.touches[s,k]), touch_alive_sec=cell.touch_alive[s,k],
                fill_count=int(cell.positive[s,k]), alive_sec=cell.alive[s,k],
                half_edge=cell.edge[s,k], as_px=horizons(cell.cost[s,k]),
                marks=horizons(cell.marks[s,k]), post_fill_as_px=horizons(cell.post[s,k]),
                post_marks=horizons(cell.post_marks[s,k]), probe_count=len(observations),
                full_fill_count=int(cell.full[s,k]), filled_qty_sum=int(cell.volume[s,k]),
                queue_regimes={n: groups[n] for n in names[:3]},
                intraday={n: groups[n] for n in names[3:]})
            outcomes[side, offset] = [(b, t, int(v[s,k])) for b, t, v in observations]
    return cells, outcomes


def estimate_day_arr_fast(day, offsets=(0, 1), tick=.001, ttl_s=15, probe_interval_s=15,
                          qty=None, price_special_orders=True, timings=None):
    """Calibrate one in-memory FastDay with zero feed latency."""
    if qty is not None and (isinstance(qty, bool) or not isinstance(qty, Integral) or qty <= 0):
        raise ValueError("qty must be a positive integer")
    ttl, interval = round(ttl_s * NS), round(probe_interval_s * NS)
    if not 0 < ttl <= interval:
        raise ValueError("require positive non-overlapping probe windows")
    started = perf_counter()
    raw = RawDay(*day[:len(RawDay._fields)])
    if price_special_orders:
        flags, fields = day.feed_flags, day.feed_fields
        start, end = day.feed_start, day.feed_end
    else:
        flags, fields, start, end, _ = _feed(raw, False)
    if start == -1:
        raise ValueError("min() arg is an empty sequence")
    midnight = start - (start + 28800*NS) % (86400*NS)
    stamps, all_mids, all_spreads = _quote_series(raw.ts, flags, fields)
    distinct = probe_offsets(offsets)
    visits = np.arange(len(distinct), dtype=np.int64)
    probe_qty, probe_mid = int(qty or 0), 0.
    distances = np.asarray(distinct)
    distances = distances.astype(np.result_type(distances.dtype, np.int64), copy=False)
    cell, group = _accumulators(len(distinct))
    book = _book(raw.n_orders, len(raw.unique_prices))
    idx = rank = 0
    mids, spreads, changes, observations = [], [], [], []
    seconds = 0.
    variances = {name: [] for name, _, _ in INTRADAY_BUCKETS}
    bucket_starts = np.array([midnight+left*NS for _, left, _ in INTRADAY_BUCKETS])
    tick_int = round(tick*10000)
    for begin, finish in WINDOWS:
        lo, hi = midnight + begin*NS, min(midnight + finish*NS, end)
        rows = slice(stamps.searchsorted(lo), stamps.searchsorted(hi, "right"))
        times, mid = stamps[rows], all_mids[rows]
        if not len(times):
            continue
        mids.append(mid)
        spreads.append(all_spreads[rows])
        grid = np.arange(times[0], hi+1, NS, dtype=np.int64)
        changes.append(np.diff(mid[times.searchsorted(grid, "right")-1]))
        for name, left, right in INTRADAY_BUCKETS:
            if begin <= left < finish:
                variances[name] = _minute_variances(times, mid, midnight+left*NS,
                                                    min(hi, midnight+right*NS))
        first = lo + max(0, (start-lo+interval-1)//interval)*interval
        idx, rank, obs, probe_qty, probe_mid = _probes(
            raw, book, idx, rank, price_special_orders, distances, visits,
            tick_int, probe_qty, first, hi, interval, ttl, ttl_s,
            bucket_starts, times, mid, cell, group, probe_mid)
        observations.extend(obs)
        for _ in obs:
            seconds += ttl_s
    if not mids:
        raise ValueError("no valid active quotes")
    if not probe_mid:
        raise ValueError("no valid active probes")
    metrics = _trade_metrics(raw, midnight)
    if timings is not None:
        timings["kernel_s"] = perf_counter()-started
    cells, outcomes = _cells(cell, group, distinct, observations)
    return _finish_day(cells, outcomes, distinct, probe_qty, probe_mid, ttl_s, probe_interval_s, interval,
                       np.concatenate(changes), variances, np.concatenate(mids),
                       np.concatenate(spreads), tick_int, seconds, *metrics)
