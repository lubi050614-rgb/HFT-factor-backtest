"""Single fixed retry for a failed discount opening. ETF leg only, no account P&L."""
from bisect import bisect_right
from collections import Counter
from datetime import date
from decimal import Decimal as D
import argparse
import json
from pathlib import Path

from arbbench.protocol import guard
from backtest_review.pilot_input import require
from backtest_review import pilot_input, train_gate, train_budget, nas_check

MS = 1_000_000
DELAY = 1000*MS
ETF = "159915.SZ"


def pack(path, source):
    pilot_input.pack(path,source,"discount_probe",wait_after_cancel_ns=DELAY,
                     attempts=1,price="unchanged",scope="all baseline ETF buys",
                     shadow="subtract reported buys by price, clip on visible ask updates")


class AskDebit:
    """Local-clock estimate. No exchange order IDs, matcher or future fills."""
    def __init__(self):
        self.used = Counter()

    def observe(self, book):
        if not self.used or not book.valid:
            return
        levels = {p:q for p,q in book.asks[:10] if p > 0 and q > 0}
        for p in list(self.used):
            if p in levels:
                self.used[p] = min(self.used[p],levels[p])
            elif len(levels) < 10 or p <= max(levels):
                del self.used[p]

    def reported(self, fills):
        for fill in fills:
            self.used[fill.price] += fill.qty

    def remaining(self, book, limit):
        return sum(max(0,q-self.used[p]) for p,q in book.asks[:10] if 0 < p <= limit)


def incomplete(trade):
    """Frozen baseline trigger for investigating unsold, unredeemed ETF units."""
    return (trade["direction"] == "DISCOUNT" and D(trade["etf_cash_flow"]) < 0
            and D(trade["residual_mark_value"]) > 0 and not D(trade["pending_value"])
            and not D(trade["stock_cash_flow"]) and not D(trade["cr_cash_flow"]))


def simulate(events, targets, mark, observations=None):
    from hft_platform.arb.matcher import HybridMatcher, LiveOrder
    from hft_platform.arb.strategy import _limit
    from hft_platform.arb.feed import exchange_open
    books = [e for e in events if e.kind == "l3_book"]
    stamps = [e.local_ts for e in books]
    engine = HybridMatcher(ETF,"l3_fifo")
    cursor = 0
    seen = 0
    debit = AskDebit()

    def publish(until):
        nonlocal seen
        while seen < len(books) and stamps[seen] <= until:
            debit.observe(books[seen].payload)
            seen += 1

    def at(ts):
        idx = bisect_right(stamps,ts)-1
        if idx < 0:
            raise ArithmeticError("No local book")
        return books[idx].payload

    def advance(ts):
        nonlocal cursor
        while cursor < len(events) and events[cursor].exch_ts <= ts:
            if engine.on_market_exchange(events[cursor]):
                raise ArithmeticError("Unexpected resting order")
            cursor += 1

    def buy(oid, send, limit, qty):
        arrival = send + 2*MS
        advance(arrival)
        order = LiveOrder(oid,ETF,True,"BUY",limit,qty,tif="IOC")
        # Attribution only. These arrival quantities must never enter the decision.
        history = engine.history
        shown = sum(q for p in history.ask_prices if p <= limit*10000
                    for q in history.levels["S",p].values())
        available = sum(q for _, q, _ in engine._opposite(order))
        status, fills = engine.on_order_arrival(order,arrival)
        shares = sum(f.qty for f in fills)
        value = sum((f.price*f.qty for f in fills),D(0))
        require(0 <= shares <= qty and value <= shares*limit and not engine.working, "Overfill")
        require(available <= shown and (status == "REJECTED" or shares == min(qty, available)),
                "Arrival depth drift")
        return status,shares,value,dict(shown=shown, available=available, consumed=shown-available),fills

    def depth(book, limit):
        return sum(q for p,q in book.asks[:10] if 0 < p <= limit)

    rows = []
    for i,t in enumerate(targets):
        ts, qty = t["start_ts"], t["etf_shares"]
        require(not i or ts-targets[i-1]["start_ts"] > DELAY+8*MS, "Overlapping retry")
        limit = _limit(at(ts),True,True,2)
        publish(ts)
        forecast = debit.remaining(at(ts),limit)
        status, first, amount, arrival, fills = buy(2*i+1, ts, limit, qty)
        require(amount == -D(t["etf_cash_flow"]), (t["arb_id"], "Opening cash drift"))
        if observations is not None:
            require(depth(at(ts),limit) >= qty, "Original depth insufficient")
            observations.append(dict(arb_id=t["arb_id"],start=ts,target=qty,local=depth(at(ts),limit),
                                     forecast=forecast,flagged=forecast<qty,filled=first,**arrival))
        # Reports precede local quotes at the same timestamp in ArbSession.
        publish(ts+4*MS-1)
        debit.reported(fills)
        if not incomplete(t):
            require(first == qty, (t["arb_id"], "Unclassified partial buy"))
            continue
        require(first*mark == D(t["residual_mark_value"]), "Inventory drift")
        row = dict(arb_id=t["arb_id"],start=ts,target=qty,limit=limit,original_qty=first,
                   first_cost=amount,missing=qty-first,retry_qty=0,retry_cost=D(0),
                   first_local=depth(at(ts),limit), first_forecast=forecast, first_arrival=arrival)
        left = qty-first
        send = ts + 4*MS + DELAY
        require(exchange_open(ts), "Out of session")
        if status != "CANCELLED" or not 0 < left < qty or left%100:
            row["result"] = "ineligible"
        elif not exchange_open(send+2*MS):
            row["result"] = "out_of_session"
        else:
            # Observe the local book before same-time local delivery. No later prices
            # enter the decision. Restore taken quantities for following originals.
            book = at(send-1)
            publish(send-1)
            row.update(retry_send=send, ask=book.best_ask, retry_local=depth(book,limit),
                       retry_forecast=debit.remaining(book,limit))
            if (not book.valid or not book.best_ask or send-book.exch_ts > 10_000*MS
                    or book.best_ask > limit):
                row["result"] = "not_marketable"
            else:
                advance(send+2*MS)
                saved = engine.taken.copy()
                result, filled, cost, after, _ = buy(2*i+2, send, limit, left)
                engine.taken = saved
                row.update(result=result, retry_qty=filled, retry_cost=cost, retry_arrival=after)
        row["completed"] = row["retry_qty"] == left
        rows.append(row)
    return rows


def run_day(base,day,detail,known,observations):
    from hft_platform.arb.feed import _l3_histories, _l3_events, _price, _rows
    guard("panel",[day])
    targets = [r for r in detail["trades"] if r["direction"]=="DISCOUNT" and D(r["etf_cash_flow"])<0]
    if not targets:
        return []
    folder = train_gate.copy_day(base,day,known[day])
    history = _l3_histories(folder,ETF,{ETF},date.fromisoformat(day).isoformat())[ETF]
    quotes = _rows(folder/"basket_quotes.parquet",("pre_close","limit_down","limit_up"))
    meta = [(ts,_price(q.get("pre_close")),_price(q.get("limit_down")),_price(q.get("limit_up")))
            for ts,q in quotes if q["wind_code"] == ETF]
    events = list(_l3_events(history, ETF, lambda *_:MS,True,True,meta,None))
    tasks = []
    rows = simulate(events,targets,D(detail["etf_mark"]),tasks)
    observations.extend(dict(t,day=day) for t in tasks)
    print(day,len(targets),"original buys matched",len(rows),"partial tasks",flush=True)
    return [dict(r,day=day) for r in rows]


def remote(tag, workspace):
    base,dest = train_gate.start(tag,"retry",workspace)
    meta,data,_ = pilot_input.verified(workspace)
    known,_ = train_gate.recovery()
    rows,observations = [],[]
    for day in train_budget.DAYS:
        detail = data["days"][day]["diagnostics"]["residual"]
        rows.extend(run_day(base,day,detail,known,observations))
    out = dict(meta, run_id=tag, delay_ns=DELAY, rows=rows, observations=observations)
    (dest/"summary.json").write_text(json.dumps(out,default=str,indent=2))
    (dest/"report.md").write_text(f"# Discount probe\n\n{len(rows)} isolated tasks.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote", help=argparse.SUPPRESS)
    parser.add_argument("--workspace", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--source")
    args = parser.parse_args()
    if args.remote:
        remote(args.remote,args.workspace)
    elif args.source:
        folder,tag = nas_check.dispatch_job("etf-srv",None,"retry","discount_probe",
                                            lambda path:pack(path,args.source))
        data = json.loads((folder/"summary.json").read_text())
        require(tag == data["run_id"] and data["source"] == args.source,"Probe mismatch")
        print(data["rows"])
    else:
        parser.error("Supply --source budget_<run ID>")
