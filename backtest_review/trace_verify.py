"""Recheck the exported tables offline, including missing and unsettled amounts."""
import csv
import json
from collections import Counter
from decimal import Decimal as D
from pathlib import Path

from backtest_review.trace_report import HERE, CAPITAL, PARTS, check, digest, reference


def verify(root=HERE/"trace_1218"):
    meta = json.loads((root/"manifest.json").read_text(encoding="utf8"))
    def read(name):
        p = root/(name+".csv")
        check(digest(p)==meta["tables"][p.name],p)
        with p.open(encoding="utf8",newline="") as f:
            return list(csv.DictReader(f))
    daily, rounds, windows = reference()
    raw = read("daily")
    check(len(raw)==len(daily)==54 and {(r["day"],r["arm"]) for r in raw}==set(daily),"days")
    values = Counter()
    for r in raw:
        k = r["start"],r["arm"]
        w = windows[k]
        d = r["day"]
        check(w["start"]<=d<=w["end"],"wrong block")
        orig = daily[d,r["arm"]]
        check(all(D(orig[n])==D(r[n]) for n in (*PARTS,"pnl")),"prior attribution")
        values[k] += D(r["pnl"])
        check(sum(D(r[n]) for n in PARTS)==D(r["pnl"]) and
              sum(D(r[n]) for n in ("cash_change","confirmed_due","estimated","inventory_value"))
              ==D(r["equity"])-CAPITAL==values[k],"day")
    trade = read("rounds")
    ids = {(r["start"],r["arm"],r["opened"],r["arb_id"]):r for r in trade}
    check(len(trade)==len(ids)==sum(map(len,rounds.values())),"trade count")
    items = read("settlements")
    seen = set()
    totals = Counter()
    for i in items:
        k = (i["start"],i["arm"],i["opened"],i["arb_id"])
        r = ids[k]
        check(i["cr_id"]==r["cr_id"] and i["settlement_id"].startswith(i["cr_id"]+"-")
              and i["settlement_id"] not in seen,"settlement key")
        seen.add(i["settlement_id"])
        status = i["status"]
        check(status in ("settled","estimated","confirmed_due") and
              (status=="settled")==bool(i["settled"]) and
              (status=="estimated")==bool(not i["visible"]), "status")
        check(D(i["value"])==D(i["paid"])+D(i["pending_value"]), "unbalanced item")
        totals[k,"posted"] += D(i["paid"])
        totals[k,status] += D(i["pending_value"])
        totals[k,"pending"] += int(status!="settled")
        totals[k,"uncertain"] += int(status=="estimated")
    blocks = Counter()
    closed_by_side = Counter()
    subs = {i["cr_id"] for i in items if i["kind"]=="CREATE_CASH_SUB" and i["status"]=="estimated"}
    for k,r in ids.items():
        old = rounds[k[2],k[1]][k[3]]
        check(D(r["open_day_pnl"])==D(old.get("net_pnl",old.get("pnl"))),"opening balance")
        check(all(totals[k,n]==D(r[n]) for n in ("posted","pending","estimated","confirmed_due","uncertain")),"rollup")
        net = D(r["marked_pnl"])
        check(D(r["trade_net"])+D(r["posted"])==D(r["cash_change"]) and
              sum(D(r[n]) for n in ("cash_change","confirmed_due","estimated","inventory"))
              ==net==D(r["open_day_pnl"])+D(r["later_change"]),"round")
        closed = not int(r["pending"]) and not json.loads(r["lots"])
        check((D(r["closed_pnl"])==net if closed else r["closed_pnl"]==""),"false realization")
        if k[1]!="dynamic":
            closed_by_side[r["direction"],closed] += 1
            if r["direction"]=="PREMIUM":
                check((r["cr_id"] in subs)==(not closed),"premium closure cause")
        blocks[k[:2]] += net
    check(closed_by_side=={("PREMIUM",True):2, ("PREMIUM",False):79,
                           ("DISCOUNT",True):118, ("DISCOUNT",False):57},"baseline cohort")
    results = read("windows")
    check(len(results)==len(windows)==14 and {(r["start"],r["arm"]) for r in results}==set(windows),"blocks")
    for w in results:
        k = w["start"],w["arm"]
        check(blocks[k]==values[k]==D(w["net"])==D(windows[k]["pnl"]),"window")
    for arm in ("base","dynamic"):
        previous = D(0)
        for r in (x for x in read("case_path") if x["arm"]==arm):
            check(previous+D(r["new_value"])+D(r["revaluation"])==D(r["value"]),"path")
            if r["day"]=="20260721":
                check(D(r["revaluation"])==D(daily[r["day"],arm]["substitutions"]),"path change")
            previous = D(r["value"])
    case = read("case_subs")
    check(len(case)==140 and len({r["settlement_id"] for r in case})==140,"case coverage")
    for r in case:
        check(r["settlement_id"] in seen and not r["visible"] and not r["settled"]
              and D(r["day_change"])==int(r["shares"])*(D(r["prev_mark"])-D(r["mark"])),"case")
    for name in ("case_symbols","case_rounds","case_subs"):
        for arm in ("base","dynamic"):
            delta = sum(D(r["day_change"]) for r in read(name) if r["arm"]==arm)
            check(delta==D(daily["20260721",arm]["substitutions"]),name)
    return dict(accounts=len(results),days=len(raw),rounds=len(ids),items=len(items))


if __name__=="__main__":
    print(verify())
