"""Local verification of the capped run. Only consumes compact JSON receipts."""
from collections import Counter
from decimal import Decimal as D
import argparse
import json
import re

from arbbench.protocol import ROOT, record, sha
from backtest_review.attribution import CASH, PARTS, csv_file, require
from backtest_review.phase_run import ARMS, BLOCKS, DAYS, PLAN, SOURCE, pilot, verify_gate
from backtest_review.phase_policy import threshold, PROTECTED

PAIRS = (("pause","base"),("debit","pause"),("debit","base"),("depth","debit"),
         ("reserve","depth"),("dynamic","reserve"),("dynamic","debit"),("dynamic","base"))
SUMS = ("pnl","rounds","discounts","cr","cr_rejected","orders","fills","partial_buys","partial_orders","sell_incomplete",
        "rejections","risk_batches","above","fees","flat_rounds","flat_pnl","other_pnl",*PARTS)
MAXIMA = ("peak_net","peak_gross","cash_peak")
ENDS = ("buying_power","inventory_value","etf","pending","unannounced","pending_value","pending_delta")


def signature(t):
    return {k:v for k,v in t.items() if k!="cr_id"}


def validate_pause(days):
    """Freeze at the first baseline opening rejected for insufficient remaining asks."""
    hit = None
    for day in days:
        a,b,c = (days[day][arm] for arm in ("base","pause","debit"))
        if not hit:
            index = next((i for i,t in enumerate(a["trades"])
                          if t["direction"]=="DISCOUNT" and t["depth"]<t["etf_shares"]),None)
            prefix = [signature(t) for t in a["trades"][:index]]
            require(prefix==[signature(t) for t in b["trades"]],(day,"Stop drift"))
            if index is not None:
                t = a["trades"][index]
                hit = dict(day=day,arb_id=t["arb_id"],start_ts=t["start_ts"],depth=t["depth"],
                           bought=t["buy"],accepted=t["accepted"],pnl=t["net_pnl"])
                require(prefix==[signature(t) for t in c["trades"][:index]],(day,"Prefix drift"))
            else:
                require(a["daily"]==b["daily"]==c["daily"] and prefix==[signature(t) for t in c["trades"]],
                        (day,"Pre-split account drift"))
        else:
            require(not b["trades"],(day,"Pause reopened"))
        require(b["daily"]["paused"]==bool(hit),(day,"Wrong pause state"))
    return hit


def check_day(row,previous,arm):
    summary,ts = row["daily"],row["trades"]
    require(len(ts)==summary["rounds"]<=50 and len({t["arb_id"] for t in ts})==len(ts),"Count drift")
    require(sum(t["accepted"] for t in ts)==summary["cr"] and
            sum(t["direction"]=="DISCOUNT" for t in ts)==summary["discounts"]
            and sum(0<t["buy"]<t["etf_shares"] for t in ts)==summary["partial_buys"],"Opening drift")
    require(sum(row["partial_by_kind"].values())==summary["partial_orders"] and
            sum(row["rejection_reasons"].values())==summary["rejections"],"Order drift")
    require(D(summary["pnl"])+previous==D(summary["equity"])
            and sum(D(summary[k]) for k in PARTS)==D(summary["pnl"]),"Balance drift")
    last = -10**10
    flat = 0
    flat_pnl = fees = total = D(0)
    for t in ts:
        require(t["start_ts"]>=last+5*10**9 and t["start_ts"]<=t["end_ts"],"Clock drift")
        last = t["start_ts"]
        expected = threshold(t["power"]) if arm=="dynamic" else D(1)
        require(D(t["bp"])==expected,"Threshold drift")
        if arm in PROTECTED:
            require(t["depth"]*10>=11*t["etf_shares"],"Buffer drift")
        if arm=="debit" and t["direction"]=="DISCOUNT":
            require(t["depth"]>=t["etf_shares"],"Debit drift")
        profit = D(t["net_pnl"])
        require(sum(D(t[k]) for k in CASH)-D(t["fees_and_tax"])==profit,"Trade drift")
        fees += D(t["fees_and_tax"])
        total += profit
        # Zero net physical marking is only an accounting proxy. Cash obligations
        # of the round may still be open, including cash-component corrections.
        if t["accepted"] and D(t["residual_mark_value"])==D(t["pending_value"]):
            flat += 1
            flat_pnl += profit
    require(total==D(summary["new_rounds"]) and fees==D(summary["fees"]),"Round total drift")
    return dict(summary,flat_rounds=flat,flat_pnl=flat_pnl,other_pnl=total-flat_pnl)


def reduce_window(start,end,arm,rows):
    result = dict(start=start,end=end,arm=arm,days=len(rows))
    for k in SUMS:
        result[k] = sum(D(r[k]) for r in rows)
    for k in MAXIMA:
        result[k] = max(D(r[k]) for r in rows)
    for k in ENDS:
        result[k] = D(rows[-1][k])
    result["worst_day"] = min(D(r["pnl"]) for r in rows)
    result["zero_days"] = sum(r["rounds"]==0 for r in rows)
    result["inventory_days"] = sum(r["holdings"]>0 for r in rows)
    result["mean_power"] = sum(D(r["buying_power"]) for r in rows)/len(rows)
    result["without_last"] = result["pnl"]-D(rows[-1]["pnl"])
    result["unaccepted"] = result["rounds"]-result["cr"]
    result["partial_rate"] = result["partial_orders"]/result["orders"] if result["orders"] else ""
    peak = D(pilot.CAPITAL)
    drawdown = D(0)
    for row in rows:
        peak = max(peak,D(row["equity"]))
        drawdown = max(drawdown,peak-D(row["equity"]))
    result["closing_drawdown"] = drawdown
    return result


def turnover_stress(totals,rounds):
    """Ex-post additional cost on absolute ETF/stock cash flow, fixed decisions."""
    flow = Counter()
    for t in rounds:
        flow[t["arm"]] += abs(D(t["etf_cash_flow"]))+abs(D(t["stock_cash_flow"]))
    pnl = {t["arm"]:t["pnl"] for t in totals}
    for arm,ref in PAIRS:
        extra = flow[arm]-flow[ref]
        delta = pnl[arm]-pnl[ref]
        yield dict(arm=arm,vs=ref,turnover=flow[arm],reference=flow[ref],additional=extra,
                   pnl_change=delta,half_bp=delta-extra/20000,one_bp=delta-extra/10000,
                   break_even_bp=delta*10000/extra if extra and delta*extra>0 else "")


def analyze(data,blocks=BLOCKS):
    known = sum(blocks,())
    require(set(data)==set(known) and len(known)==len(set(known)),"Dates")
    daily,rounds,windows,splits,comparisons = [],[],[],[],[]
    for block in blocks:
        start,end = block[0],block[-1]
        for day in block:
            require(set(data[day])==set(ARMS),"Missing arm")
        hit = validate_pause({d:data[d] for d in block})
        splits.append(dict(start=start,end=end,triggered=bool(hit),**(hit or {})))
        group = {}
        for arm in ARMS:
            previous = D(pilot.CAPITAL)
            sample = []
            for day in block:
                row = data[day][arm]
                r = check_day(row,previous,arm)
                previous = D(r["equity"])
                sample.append(r)
                daily.append(dict(start=start,day=day,arm=arm,**r,
                                  **{"filter_"+k:v for k,v in row["filtered"].items()}))
                for t in row["trades"]:
                    rounds.append(dict(start=start,day=day,arm=arm,**signature(t)))
            group[arm] = reduce_window(start,end,arm,sample)
            windows.append(group[arm])
        for arm,ref in PAIRS:
            a,b = group[arm],group[ref]
            diff = {k:a[k]-b[k] for k in (*SUMS,*ENDS,"unaccepted","without_last","inventory_days")}
            require(diff["pnl"]==sum(diff[k] for k in PARTS),"Attribution")
            comparisons.append(dict(start=start,end=end,arm=arm,vs=ref,**diff))
        require(group["debit"]["pnl"]-group["base"]["pnl"]==
                (group["pause"]["pnl"]-group["base"]["pnl"])+(group["debit"]["pnl"]-group["pause"]["pnl"]),
                "Path attribution")
    totals,paired = [],[]
    for arm in ARMS:
        sample = [r for r in windows if r["arm"]==arm]
        totals.append(dict(arm=arm,**{k:sum(r[k] for r in sample) for k in (
            *SUMS,"zero_days","inventory_days","unaccepted","unannounced","pending")},
            **{k:max(r[k] for r in sample) for k in MAXIMA},worst_day=min(r["worst_day"] for r in sample),
            closing_drawdown=max(r["closing_drawdown"] for r in sample),
            mean_power=sum(D(r["buying_power"]) for r in daily if r["arm"]==arm)/len(known)))
        totals[-1]["partial_rate"] = (totals[-1]["partial_orders"]/totals[-1]["orders"]
                                      if totals[-1]["orders"] else "")
    for arm,ref in PAIRS:
        sample = [r for r in comparisons if (r["arm"],r["vs"])==(arm,ref)]
        pnl = [r["pnl"] for r in sample]
        paired.append(dict(arm=arm,vs=ref,wins=sum(x>0 for x in pnl),ties=pnl.count(0),
            losses=sum(x<0 for x in pnl),best=max(pnl),worst=min(pnl),without_best=sum(pnl)-max(pnl),
            **{k:sum(r[k] for r in sample) for k in (*SUMS,"unaccepted","without_last","inventory_days")}))
    return dict(daily=daily,rounds=rounds,windows=windows,splits=splits,comparisons=comparisons,
                totals=totals,paired=paired,cost=list(turnover_stress(totals,rounds)))


def report(tag):
    if not re.fullmatch("phase_[0-9a-f]{12}",tag):
        raise ValueError("Expected phase run ID")
    record("phase_report","panel",DAYS,source=tag)
    folder = ROOT/"outputs"/tag
    source = folder/"summary.json"
    data = json.loads(source.read_text())
    gate = ROOT/"outputs"/SOURCE/"summary.json"
    require(data["run_id"]==tag and data["plan"]==json.loads(json.dumps(PLAN))
            and data["receipt"]==dict(source=SOURCE,digest=sha(gate))
            and data["regression"]==dict(base=21,debit=50),"Receipt drift")
    verify_gate(gate)
    tables = analyze(data["days"])
    for name,rows in tables.items():
        csv_file(folder/(name+".csv"),rows)
    files = {k+".csv":sha(folder/(k+".csv")) for k in tables}
    manifest = dict(run=tag,source_sha=sha(source),receipt=data["receipt"],code=data["code"],
                    plan=data["plan"],regression=data["regression"],files=files)
    (folder/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf8",newline="\n")
    print("Account-days",len(tables["daily"]),"rounds",len(tables["rounds"]))
    for r in tables["totals"]:
        print(r["arm"],r["pnl"],r["rounds"],r["partial_buys"],r["unaccepted"],r["inventory_days"])
    for r in tables["paired"]:
        print(r["arm"],r["vs"],r["pnl"],r["wins"],r["ties"],r["losses"],r["without_best"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    report(parser.parse_args().tag)
