"""Compare snapshot boundaries without fitting a time offset to future data."""
from collections import Counter
from collections import defaultdict
from bisect import bisect_left
from .fifo import HistoricalBook


def audit(history, quotes, *, price_special_orders=False):
    book = HistoricalBook(price_special_orders=price_special_orders)
    index = 0
    differences, checks, special = [], [], {}
    totals = Counter()
    last_ts = None
    eligible = False
    first = None
    # Diagnostic only: find the nearest source event whose volume AND ten
    # levels reproduce each snapshot. Never use these future matches to trade.
    targets = defaultdict(list)
    nearest = {}
    confirmations = []
    pending = None
    for t,src,volume,continuous in quotes:
        if continuous:
            targets[volume].append((t,src))

    def accrue(t):
        nonlocal last_ts
        if last_ts is not None and eligible:
            totals["eligible_ns"] += t-last_ts
        last_ts = t

    def apply(event):
        nonlocal eligible,pending
        t, identifier, kind, row = event
        accrue(t)
        book.apply(kind,row)
        if not book.unpriced:
            nearby = [(qt,src) for qt,src in targets.get(book.stats["trade_qty"],())
                      if abs(t-qt)<=3_000_000_000 and
                      (qt not in nearest or abs(t-qt)<abs(nearest[qt][0]-qt))]
            if nearby:
                levels = tuple(book.ladder(s, 10) for s in ("B","S"))
                for qt,src in nearby:
                    if levels==src:
                        nearest[qt] = t,identifier
        if kind=="order" and identifier in book.unpriced:
            special[identifier] = dict(order_id=identifier,start=t,end=None,type=row["order_type"])
            eligible = False
        if kind=="trade":
            for key in ("bid_order_id","ask_order_id"):
                oid = row[key]
                if oid in special and book.orders[oid][2]==0:
                    special[oid]["end"] = t
            if row["trade_code"]=="0":
                totals["eligible_volume" if eligible else "excluded_volume"] += row["volume"]
                sec = (t//10**9+8*3600)%86400
                if 34200<=sec<41400 or 46800<=sec<53820:
                    totals["continuous_volume"] += row["volume"]
                    if not eligible:
                        totals["excluded_continuous_volume"] += row["volume"]
        if pending and not book.unpriced and (index + 1 == len(history) or history[index + 1][0] != t):
            qt, src, volume = pending
            if (0 < t - qt <= 3_000_000_000 and book.stats["trade_qty"] == volume
                    and tuple(book.ladder(s, 10) for s in ("B", "S")) == src):
                confirmations.append((qt, t))
                eligible = True
                pending = None

    for t,src,expected,continuous in quotes:
        while index<len(history) and history[index][0]<t:
            apply(history[index])
            index += 1
        pending = None
        start = index
        states = []
        boundary_end = index
        while boundary_end<len(history) and history[boundary_end][0]==t:
            boundary_end += 1
        for boundary in ("before","after"):
            if boundary=="after":
                while index<len(history) and history[index][0]==t:
                    apply(history[index])
                    index += 1
            levels = tuple(book.ladder(s, 10) for s in ("B","S"))
            volume = book.stats["trade_qty"]
            states.append((levels,volume))
        accrue(t)
        metrics = {}
        for boundary,(levels,volume) in zip(("before","after"),states):
            bbo = all(a[:1]==b[:1] for a,b in zip(src,levels))
            best_prices = all([p for p,_ in a[:1]]==[p for p,_ in b[:1]] for a,b in zip(src,levels))
            depth = all(a==b for a,b in zip(src,levels))
            metrics.update({boundary+"_bbo":bbo,boundary+"_depth":depth,boundary+"_volume":volume==expected})
            if continuous:
                for name,ok in [("bbo",bbo),("best_prices",best_prices),("depth",depth),("volume",volume==expected)]:
                    totals[boundary+"_"+name] += int(ok)
            for side,actual,wanted in zip(("B","S"),levels,src):
                for n in range(max(len(actual),len(wanted))):
                    a = actual[n] if n<len(actual) else (0,0)
                    b = wanted[n] if n<len(wanted) else (0,0)
                    if a!=b:
                        differences.append(dict(ts=t,boundary=boundary,side=side,level=n+1,
                            source_price=b[0],source_qty=b[1],book_price=a[0],book_qty=a[1],same_ms_events=boundary_end-start))
        eligible = continuous and not book.unpriced and metrics["after_depth"] and metrics["after_volume"]
        pending = (t,src,expected) if continuous and not eligible else None
        reason = ("session_or_invalid" if not continuous else "special_order" if book.unpriced else
                  "aligned" if eligible else "same_ms_boundary" if metrics["before_depth"] and metrics["before_volume"]
                  else "unresolved")
        checks.append(dict(ts=t,eligible=eligible,reason=reason,same_ms_events=index-start,
                           source_volume=expected,before_qty=states[0][1],after_qty=states[1][1],**metrics))
        totals[reason] += 1
        totals["continuous"] += int(continuous)
        if continuous and not eligible and first is None:
            first = dict(check=checks[-1],nearby=[dict(ts=h[0],kind=h[2],row=h[3]) for h in history[max(0,start-3):index+3]])
    while index<len(history):
        apply(history[index])
        index += 1
    for check in checks:
        match = nearest.get(check["ts"])
        check["matching_event_id"] = match[1] if match else None
        check["matching_offset_ns"] = match[0]-check["ts"] if match else None
        if match and not check["eligible"]:
            totals["off_boundary_reproduced"] += 1
    confirmed = dict(confirmations)
    examples = {}
    times = [h[0] for h in history]
    for check in checks:
        check["confirmed_at"] = confirmed.get(check["ts"])
        if check["confirmed_at"] is not None:
            check["classification"] = "confirmed_later"
        else:
            check["classification"] = check["reason"]
        if check["classification"]!="session_or_invalid":
            totals["final_"+check["classification"]] += 1
        category = check["classification"]
        if category not in examples:
            i = bisect_left(times,check["ts"])
            examples[category] = dict(snapshot=check,events=[dict(ts=t,kind=k,row=r)
                for t,_,k,r in history[max(0,i-2):i+3]])
    return checks,differences,list(special.values()),dict(totals,confirmations=len(confirmed),
                                                          first_divergence=first,examples=examples)


def evaluate_eligibility(day_stats_by_date: dict[str, dict], *, has_fifo: bool,
                         min_fifo_ratio: float = 0.99) -> tuple[bool, dict]:
    days = {}
    if not has_fifo:
        for date, stats in day_stats_by_date.items():
            checked = stats.get("intraday_checked", 0)
            matched = stats.get("intraday_matched")
            days[date] = dict(intraday_checked=checked, intraday_matched=matched,
                              eligible=checked > 0 and matched == checked)
        return all(day["eligible"] for day in days.values()), dict(mode="snapshot_intraday", days=days)

    for date, stats in day_stats_by_date.items():
        audit = stats.get("fifo_audit", {})
        special = audit.get("final_special_order", 0)
        evaluable = max(0, audit.get("continuous", 0) - special)
        reproduced = audit.get("final_aligned", 0) + audit.get("final_confirmed_later", 0)
        ratio = reproduced / evaluable if evaluable else 0.0
        days[date] = dict(evaluable=evaluable, reproduced=reproduced, ratio=ratio,
                          final_unresolved=audit.get("final_unresolved", 0),
                          final_special_order=special, eligible=evaluable > 0 and ratio >= min_fifo_ratio)
    return bool(days) and all(day["eligible"] for day in days.values()), dict(
        mode="fifo_audit", min_fifo_ratio=min_fifo_ratio, days=days)
