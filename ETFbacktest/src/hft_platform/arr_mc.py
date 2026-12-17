"""Daily ARR calibration and paired two-sided ETF screening models."""
from bisect import bisect_right
from decimal import Decimal
import math
from numbers import Integral
from time import perf_counter

import numpy as np

from .engine import Session
from .fifo import HistoricalBook
from .ledger import Portfolio
from .strategy import BaseStrategy, Cancel, OrderIntent

NS = 10**9
WINDOWS = ((34380, 41220), (46980, 53640))
INTRADAY_BUCKETS = (("open", 34380, 36000), ("am_mid", 36000, 41220),
                    ("pm_mid", 46980, 52200), ("close", 52200, 53640))
HORIZONS = (1, 5, 30)


def order_qty(mid):
    return max(100, int(20000 // (mid * 100)) * 100)


def probe_offsets(offsets):
    values = tuple(offsets)
    if not values or len(set(values)) != len(values):
        raise ValueError("expected nonempty, unique probe offsets")
    return values


def _window_stats():
    return dict(probes=0, volume=0, half_edge=0., as_px=dict.fromkeys(HORIZONS, 0.),
                marks=dict.fromkeys(HORIZONS, 0))


def _hazard(prob, ttl):
    return -math.log1p(-min(prob, 1 - 1e-9)) / ttl


def _finish_group(group, qty, ttl):
    volume = group.pop("volume")
    marks = group.pop("marks")
    p = volume / max(1, group["probes"] * qty)
    group.update(fill_prob=p, eff_lam=_hazard(p, ttl), half_edge=group["half_edge"]/max(1, volume))
    for h in HORIZONS:
        group["as_px"][h] /= max(1, marks[h])


def _corr(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if len(x) > 1 and np.ptp(x) and np.ptp(y) else 0.


def _trade_metrics(history, midnight):
    cont = alt = 0
    before, after = [], []
    last_session = None
    for ts, _, kind, row in history:
        if kind != "trade" or row["trade_code"] != "0":
            continue
        sec = (ts - midnight) // NS
        if not (34200 <= sec < 41400 or 46800 <= sec < 53820):
            continue
        session = sec >= 46800
        price = row["price"]
        sign = 1 if row["bs_flag"] == "B" else -1
        if session != last_session:
            direction = 0
        else:
            before.append(last_sign)
            after.append(sign)
            if price != last_price:
                move = 1 if price > last_price else -1
                if direction:
                    cont += move == direction
                    alt += move != direction
                direction = move
        last_session, last_price, last_sign = session, price, sign
    return cont / (2 * max(1, alt)), _corr(before, after)


def _minute_variances(times, mids, begin, end):
    # Complete non-overlapping clock minutes. Include every intraminute quote.
    values = []
    for t in range(begin, end - 60*NS + 1, 60*NS):
        first = bisect_right(times, t) - 1
        stop = bisect_right(times, t + 60*NS)
        if first < 0:
            continue
        bar = mids[first:stop]
        opening = bar[0]
        variance = .5*math.log(max(bar)/min(bar))**2 - (2*math.log(2)-1)*math.log(bar[-1]/opening)**2
        values.append(max(0., variance)*opening**2/60)
    return values


def estimate_day_arr(events, history, offsets=(0, 1), tick=.001, ttl_s=15, probe_interval_s=15,
                     qty=None, *, price_special_orders=False):
    """Track first-touch hazards and capped FIFO volume on the same shadow orders."""
    if qty is not None and (isinstance(qty, bool) or not isinstance(qty, Integral) or qty <= 0):
        raise ValueError("qty must be a positive integer")
    offsets = probe_offsets(offsets)
    probe_mid = None
    start = min(e.exch for e in events)
    midnight = start - (start + 28800 * NS) % (86400 * NS)
    end = max(e.exch for e in events)
    quotes = sorted((e.exch, e.value[0][0][0], e.value[1][0][0])
                    for e in events if e.kind == "quote" and not e.invalid
                    and e.value[0] and e.value[1] and 0 < e.value[0][0][0] < e.value[1][0][0])
    book = HistoricalBook(price_special_orders=price_special_orders)
    index = 0
    cells = {(s, d): dict(fill_count=0, alive_sec=0., half_edge=0.,
                          as_px={h: 0. for h in HORIZONS}, marks={h: 0 for h in HORIZONS})
             for s in ("B", "S") for d in offsets}
    states = ("thin", "balanced", "thick")
    variances = {name: [] for name, _, _ in INTRADAY_BUCKETS}
    outcomes = {key: [] for key in cells}
    for c in cells.values():
        c.update(probe_count=0, filled_qty_sum=0, full_fill_count=0, touch_count=0, touch_alive_sec=0.,
                 post_fill_as_px=dict.fromkeys(HORIZONS, 0.), post_marks=dict.fromkeys(HORIZONS, 0),
                 queue_regimes={state: _window_stats() for state in states},
                 intraday={name: _window_stats() for name in variances})
    mids, spreads, changes = [], [], []
    seconds = 0.
    tick_int = round(tick * 10000)
    ttl = round(ttl_s * NS)
    interval = round(probe_interval_s * NS)
    if not 0 < ttl <= interval:
        raise ValueError("require positive non-overlapping probe windows")
    for begin, finish in WINDOWS:
        lo, hi = midnight + begin * NS, min(midnight + finish * NS, end)
        rows = [(t, (b+a)/2, a-b) for t,b,a in quotes if lo <= t <= hi]
        if not rows:
            continue
        times, mid, spread = zip(*rows)
        for name, left, right in INTRADAY_BUCKETS:
            if begin <= left < finish:
                variances[name] = _minute_variances(times, mid, midnight + left*NS, min(hi, midnight + right*NS))
        mids.extend(mid)
        spreads.extend(spread)
        grid = np.arange(max(lo, times[0]), hi+1, NS, dtype=np.int64)
        changes.extend(np.diff(np.asarray(mid)[np.searchsorted(times, grid, side="right")-1]))
        first = lo + max(0, (start-lo+interval-1)//interval)*interval
        for t in range(first, hi-ttl+1, interval):
            while index < len(history) and history[index][0] <= t:
                _, _, kind, row = history[index]
                book.apply(kind, row)
                index += 1
            if book.unpriced or not book.bid_prices or not book.ask_prices:
                continue
            bid, ask = book.bid_prices[-1], book.ask_prices[0]
            if not 0 < bid < ask:
                continue
            seconds += ttl_s
            mid0 = (bid+ask)/20000
            if probe_mid is None:
                probe_mid = mid0
                probe_qty = int(qty) if qty is not None else order_qty(probe_mid)
            cutoff = len(book.rank)
            live = {(s,d): bid-d*tick_int if s=="B" else ask+d*tick_int for s,d in cells}
            bucket = next(name for name, left, right in INTRADAY_BUCKETS
                          if midnight + left*NS <= t < midnight + right*NS)
            bid_depth, ask_depth = book.depth["B", bid], book.depth["S", ask]
            imbalance = (bid_depth - ask_depth) / max(1, bid_depth + ask_depth)
            groups = {}
            touched = set()
            volumes = dict.fromkeys(live, 0)
            for key, c in cells.items():
                imb = imbalance if key[0] == "B" else -imbalance
                state = "thin" if imb < -1/3 else "thick" if imb > 1/3 else "balanced"
                groups[key] = (c["queue_regimes"][state], c["intraday"][bucket])
                c["probe_count"] += 1
                for group in groups[key]:
                    group["probes"] += 1
            while index < len(history) and history[index][0] <= t+ttl:
                ts, _, kind, row = history[index]
                if live and kind=="trade" and row["trade_code"]=="0" and not book.unpriced:
                    buy = row["bs_flag"]=="S"
                    side = "B" if buy else "S"
                    sign = 1 if buy else -1
                    hid = row["bid_order_id" if buy else "ask_order_id"]
                    for d in offsets:
                        key = side,d
                        if key not in live:
                            continue
                        limit = live[key]
                        through = sign*(limit-row["price"])
                        head = next(iter(book.levels.get((side,limit), ())), None)
                        if through < 0 or (through == 0 and (book.rank[hid]<=cutoff or
                                (head is not None and book.rank[head]<=cutoff))):
                            continue
                        c = cells[key]
                        if key not in touched:
                            touched.add(key)
                            c["touch_count"] += 1
                            c["touch_alive_sec"] += (ts-t)/NS
                        # Legacy first-touch accepts a through print. A FIFO allocation
                        # additionally requires all older orders at our limit to be gone.
                        ahead = head is not None and book.rank[head] <= cutoff
                        size = 0 if ahead else min(probe_qty - volumes[key], row["volume"])
                        if not size:
                            continue
                        first_fill = volumes[key] == 0
                        volumes[key] += size
                        edge = sign*(mid0-limit/10000)
                        if first_fill:
                            c["fill_count"] += 1
                            c["alive_sec"] += (ts-t)/NS
                            c["half_edge"] += edge
                        for group in groups[key]:
                            group["volume"] += size
                            group["half_edge"] += size*edge
                        fill_index = bisect_right(times, ts)-1
                        for h in HORIZONS:
                            target = ts+h*NS
                            j = bisect_right(times, target)-1
                            if j >= 0 and target <= hi:
                                cost = sign*(mid0-mid[j])
                                if first_fill:
                                    c["as_px"][h] += cost
                                    c["marks"][h] += 1
                                if fill_index >= 0:
                                    c["post_fill_as_px"][h] += size*sign*(mid[fill_index]-mid[j])
                                    c["post_marks"][h] += size
                                for group in groups[key]:
                                    group["as_px"][h] += size*cost
                                    group["marks"][h] += size
                        if volumes[key] == probe_qty:
                            del live[key]
                book.apply(kind,row)
                index += 1
            for key, size in volumes.items():
                c = cells[key]
                c["filled_qty_sum"] += size
                c["full_fill_count"] += size == probe_qty
                if key not in touched:
                    c["touch_alive_sec"] += ttl_s
                if not size:
                    c["alive_sec"] += ttl_s
                outcomes[key].append((bucket, t, int(size > 0)))
    if not mids:
        raise ValueError("no valid active quotes")
    if probe_mid is None:
        raise ValueError("no valid active probes")
    return _finish_day(cells, outcomes, offsets, probe_qty, probe_mid, ttl_s, probe_interval_s, interval,
                       changes, variances, mids, spreads, tick_int, seconds,
                       *_trade_metrics(history, midnight))


def _finish_day(cells, outcomes, offsets, probe_qty, probe_mid, ttl_s, probe_interval_s, interval,
                changes, variances, mids, spreads, tick_int, seconds, eta, sign_ac1):
    for key, c in cells.items():
        n = c["probe_count"]
        p = c["filled_qty_sum"] / max(1, n*probe_qty)
        c.update(fill_prob=p, quantity_fill_rate=p, eff_lam=_hazard(p, ttl_s),
                 positive_fill_rate=c["fill_count"]/max(1,n),
                 touch_rate=c["touch_count"]/max(1,n), full_fill_rate=c["full_fill_count"]/max(1,n))
        z = 1.959963984540054
        center = n*p + z*z/2
        margin = z*math.sqrt(n*p*(1-p) + z*z/4)
        c["fill_prob_ci95"] = (max(0., (center-margin)/(n+z*z)), min(1., (center+margin)/(n+z*z)))
        for group in (*c["queue_regimes"].values(), *c["intraday"].values()):
            _finish_group(group, probe_qty, ttl_s)
        for group in c["queue_regimes"].values():
            group["as_px_5s"] = group.pop("as_px")[5]
        obs = outcomes[key]
        transitions = [[0, 0], [0, 0]]
        for (prev_bucket, prev_t, prev), (bucket, t, curr) in zip(obs, obs[1:]):
            if bucket == prev_bucket and t-prev_t == interval:
                transitions[prev][curr] += 1
        enter, stay = [yes/(no+yes) if no+yes else p for no, yes in transitions]
        c.update(p_stay_fill=stay, p_enter_fill=enter, persistence=stay-enter)
        post_marks = c.pop("post_marks")
        for h in HORIZONS:
            c["post_fill_as_px"][h] /= max(1, post_marks[h])
        c["lam"] = c["fill_count"]/max(c["alive_sec"], 1e-9)
        c["half_edge"] /= max(1,c["fill_count"])
        for h in HORIZONS:
            c["as_px"][h] /= max(1,c["marks"][h])
    sigma = float(np.std(changes)) if len(changes) else 0.
    minutes = [v for bucket in variances.values() for v in bucket]
    gk = math.sqrt(np.mean(minutes)) if minutes else sigma
    cross = {d: _corr([v for _, _, v in outcomes["B", d]], [v for _, _, v in outcomes["S", d]]) for d in offsets}
    return dict(ttl_s=ttl_s, probe_interval_s=probe_interval_s, probe_qty=probe_qty,
                sigma_gk_px=gk, sig_noise_ratio=sigma/max(gk, 1e-12), eta=eta, sign_ac1=sign_ac1,
                intraday_sigma_px={k: math.sqrt(np.mean(v)) if v else gk for k, v in variances.items()},
                cross_fill_corr=cross, mean_mid=float(np.mean(mids)), mean_half_spread_px=float(np.mean(spreads)/2),
                ref_mid=probe_mid, trading_seconds=seconds, sigma_px=sigma,
                lock_1tick_ratio=float(np.mean(np.rint(np.array(spreads)*10000)==tick_int)),
                offsets={d:{s:cells[s,d] for s in ("B","S")} for d in offsets})


def _regimes(lam_buy, lam_sell, half_edge_buy, half_edge_sell, as_buy, as_sell,
             trading_seconds, sigma_px, dt, fill_prob_buy, fill_prob_sell, intraday_regimes):
    if dt <= 0:
        raise ValueError("ttl_s must be positive")
    if intraday_regimes is not None:
        return intraday_regimes
    return [dict(probes=trading_seconds/dt,
                 fill_prob_buy=-math.expm1(-lam_buy*dt) if fill_prob_buy is None else fill_prob_buy,
                 fill_prob_sell=-math.expm1(-lam_sell*dt) if fill_prob_sell is None else fill_prob_sell,
                 half_edge_buy=half_edge_buy, half_edge_sell=half_edge_sell, as_buy=as_buy,
                 as_sell=as_sell, sigma_px=sigma_px)]


def _conditional_probs(p, markov):
    # Keep the measured persistence subject to valid probabilities. These
    # transitions satisfy p * stay + (1-p) * enter == p exactly.
    if not 0 <= p <= 1:
        raise ValueError("expected fill probability between zero and one")
    if markov is None or p in (0, 1):
        return p, p
    stay, enter = markov
    rho = max(-min(p/(1-p), (1-p)/p), min(1., stay-enter))
    return p + (1-p)*rho, p*(1-rho)


def formula_daily_pnl(lam_buy, lam_sell, half_edge_buy, half_edge_sell, as_buy, as_sell,
                      mid_px, qty, trading_seconds, fee_rate=.00006, sigma_px=0., *, ttl_s=None,
                      fill_prob_buy=None, fill_prob_sell=None, intraday_regimes=None):
    fee = mid_px*fee_rate
    if any(v is not None for v in (ttl_s, fill_prob_buy, fill_prob_sell, intraday_regimes)):
        regimes = _regimes(lam_buy, lam_sell, half_edge_buy, half_edge_sell, as_buy, as_sell,
                           trading_seconds, sigma_px, 15. if ttl_s is None else ttl_s,
                           fill_prob_buy, fill_prob_sell, intraday_regimes)
        pnl = fills = 0.
        for r in regimes:
            for side in ("buy", "sell"):
                count = r["probes"] * r["fill_prob_"+side]
                fills += count
                pnl += qty*count*(r["half_edge_"+side] - r["as_"+side] - fee)
        return dict(daily_pnl=pnl, expected_fills=fills)
    return dict(daily_pnl=qty*trading_seconds*(lam_buy*(half_edge_buy-as_buy-fee)
                +lam_sell*(half_edge_sell-as_sell-fee)), expected_fills=(lam_buy+lam_sell)*trading_seconds)


def simulate_vectorized_mc(lam_buy, lam_sell, half_edge_buy, half_edge_sell, as_buy, as_sell,
                           mid_px, qty, trading_seconds, sigma_px, max_inventory_qty,
                           fee_rate=.00006, n_paths=500, seed=42, *, ttl_s=None,
                           fill_prob_buy=None, fill_prob_sell=None, markov_buy=None, markov_sell=None,
                           intraday_regimes=None, coupled_as=False):
    """Stream quote windows, preserving the legacy one-second independent model by default."""
    start = perf_counter()
    rng = np.random.default_rng(seed)
    mid = np.full(n_paths,mid_px,dtype=float)
    cash = np.zeros(n_paths)
    inv = np.zeros(n_paths,dtype=int)
    peak = inv.copy()
    fills = blocked = 0
    windowed = coupled_as or any(v is not None for v in
                                 (ttl_s, fill_prob_buy, fill_prob_sell, intraday_regimes, markov_buy, markov_sell))
    dt = ttl_s if ttl_s is not None else (15. if windowed else 1.)
    regimes = _regimes(lam_buy, lam_sell, half_edge_buy, half_edge_sell, as_buy, as_sell,
                       trading_seconds, sigma_px, dt, fill_prob_buy, fill_prob_sell, intraday_regimes)
    steps = 0
    cumulative = 0.
    for r in regimes:
        cumulative += r["probes"]
        end = round(cumulative)
        if windowed and intraday_regimes is None:
            end = max(1, end)
        pb, ps = r["fill_prob_buy"], r["fill_prob_sell"]
        stay_b, enter_b = _conditional_probs(pb, r.get("markov_buy", markov_buy))
        stay_s, enter_s = _conditional_probs(ps, r.get("markov_sell", markov_sell))
        step_sigma = r.get("sigma_px", sigma_px)*math.sqrt(dt)
        edge_b, edge_s = r["half_edge_buy"], r["half_edge_sell"]
        cost_b, cost_s = r["as_buy"], r["as_sell"]
        for _ in range(steps, end):
            mid += rng.normal(0,step_sigma,n_paths)
            b = rng.random(n_paths)<pb
            s = rng.random(n_paths)<ps
            # The underlying flow persists even when inventory blocks a quote.
            if stay_b != enter_b:
                pb = np.where(b, stay_b, enter_b)
            if stay_s != enter_s:
                ps = np.where(s, stay_s, enter_s)
            if max_inventory_qty is not None:
                cb = inv+qty<=max_inventory_qty
                cs = inv-qty>=-max_inventory_qty
                blocked += np.count_nonzero(~cb)+np.count_nonzero(~cs)
                b &= cb
                s &= cs
            if coupled_as:
                both = b & s
                cash -= b*(mid*(1+fee_rate)-edge_b+both*cost_b)*qty
                cash += s*(mid*(1-fee_rate)+edge_s-both*cost_s)*qty
                inv += qty*b-qty*s
                mid += (s & ~both)*cost_s-(b & ~both)*cost_b
            else:
                cash -= b*(mid*(1+fee_rate)-edge_b+cost_b)*qty
                cash += s*(mid*(1-fee_rate)+edge_s-cost_s)*qty
                inv += qty*b-qty*s
            peak = np.maximum(peak,abs(inv))
            fills += b.sum()+s.sum()
        steps = end
    pnl = cash+inv*mid
    mean, std = pnl.mean(), pnl.std()
    p5,p50,p95 = np.percentile(pnl,[5,50,95])
    return dict(mean_pnl=mean,std_pnl=std,sharpe=mean/std*np.sqrt(252) if std else 0.,
                p5_pnl=p5,p50_pnl=p50,p95_pnl=p95,mean_fills=fills/n_paths,
                max_abs_inv=int(peak.max()),mean_max_abs_inv=peak.mean(),
                blocked_ratio=blocked/max(1,2*n_paths*steps),elapsed_s=perf_counter()-start)


class SymmetricMM(BaseStrategy):
    """Refresh once after the prior generation's terminal reports."""
    def __init__(self, qty, cap, base_inventory, offset, tick, ttl_s=15):
        self.qty, self.cap, self.base = qty, cap, base_inventory
        self.delta = round(offset*tick*10000)
        self.period = round(ttl_s*NS)
        self.depth = None
        self.refresh = None
        self.waiting = set()

    def on_market(self, ctx, depth, trades):
        self.depth = depth
        return ()

    def quotes(self, ctx):
        self.refresh = None
        b,a = self.depth or ((),())
        if not b or not a or not 0 < b[0][0] < a[0][0]:
            return ()
        net = ctx.position-self.base
        orders = []
        if net+self.qty <= self.cap:
            orders.append(OrderIntent("BUY",(round(b[0][0]*10000)-self.delta)/10000,self.qty,"GTX"))
        if net-self.qty >= -self.cap:
            orders.append(OrderIntent("SELL",(round(a[0][0]*10000)+self.delta)/10000,self.qty,"GTX"))
        return orders

    def on_timer(self, ctx, ts):
        tod = (ts+28800*NS)%(86400*NS)
        active = any(lo*NS <= tod <= hi*NS-self.period for lo,hi in WINDOWS)
        self.refresh = ts if active and ctx.working else None
        self.waiting = set(ctx.working) if active else set()
        if ctx.working:
            return [Cancel(i) for i in ctx.working]
        return self.quotes(ctx) if active else ()

    def on_order_event(self, ctx, event):
        if (self.refresh is not None and event["order_id"] in self.waiting
                and event["status"] in ("CANCELLED", "FILLED", "REJECTED")):
            self.waiting.remove(event["order_id"])
            if not self.waiting:
                deadline = self.refresh + self.period
                self.refresh = None
                if ctx.now < deadline and not ctx.working:
                    return self.quotes(ctx)
        return ()


class _AlignedSession(Session):
    """Anchor the engine's periodic callback to wall-clock multiples of TTL."""
    def push(self,t,priority,kind,value):
        if kind=="timer":
            step = self.cfg["equity_grid_ns"]
            t = ((t+step-1)//step)*step
        super().push(t,priority,kind,value)


def ground_truth(events, history, base_rule, risk, qty, offset, fee_rate=.00006, base_inventory=None,
                 *, price_special_orders=False):
    start = perf_counter()
    cap = 5*qty
    base = cap if base_inventory is None else base_inventory
    portfolio = Portfolio(5000000)
    portfolio.inventory["BUY","YD"] = base
    rule = dict(base_rule,t_plus=0,commission=fee_rate,minimum=0)
    strategy = SymmetricMM(qty,cap,base,offset,rule["tick"])
    exe = dict(model="historical_fifo",entry_latency_ns=0,resp_latency_ns=0,equity_grid_ns=strategy.period,
               price_special_orders=price_special_orders)
    session = _AlignedSession(events,portfolio,strategy,rule,exe,
                              dict(risk,max_position=max(risk["max_position"],base+cap+1)),history=history).run()
    net = peak = 0
    for trade in session.trades:
        net += trade["qty"]*(1 if trade["side"]=="BUY" else -1)
        peak = max(peak,abs(net))
    pnl = portfolio.cash-5000000+(portfolio.position-base)*Decimal(str(session.mark))
    return dict(daily_pnl=float(pnl),fills=len(session.trades),
                real_full_fills=sum(t["qty"] for t in session.trades)/qty,max_abs_net_inv=peak,elapsed_s=perf_counter()-start)


def spearman(x,y):
    def ranks(a):
        _, idx, counts = np.unique(a,return_inverse=True,return_counts=True)
        return (counts.cumsum()-(counts-1)/2)[idx]
    a,b = ranks(x),ranks(y)
    return float(np.corrcoef(a,b)[0,1]) if np.ptp(a) and np.ptp(b) else None


def top_recall(x,y,k):
    k = min(k,len(x))
    def top(a):
        return set(np.argsort(-np.asarray(a),kind="stable")[:k])
    return len(top(x)&top(y))/k


def coverage(pnl, lower, upper):
    v = np.asarray(pnl)
    return dict(coverage=float(np.mean((lower<=v)&(v<=upper))),below_p5=float(np.mean(v<lower)))
