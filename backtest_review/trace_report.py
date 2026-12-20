"""Rebuild original-round P&L from daily read-only observations. Decimal CNY."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from decimal import Decimal as D
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAPITAL = D(10_000_000)
PARTS = ("new_rounds","inventory","announced","substitutions")
FLOATING = {"CREATE_CASH_SUB","REDEEM_CASH_SUB"}
COMP = "CASH_COMPONENT_DIFF"


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference():
    """Frozen inputs. Pilot residual replays under the equivalent phase 'base' arm."""
    daily, rounds, windows = {}, defaultdict(dict), {}
    for folder, arms in [("budget_1217",("residual",)), ("phase_1217",("base","dynamic"))]:
        root = HERE/folder
        manifest = json.loads((root/"manifest.json").read_text(encoding="utf8"))
        def read(name):
            p = root/(name+".csv")
            check(digest(p)==manifest.get("tables",manifest.get("files"))[p.name],p)
            with p.open(encoding="utf-8-sig",newline="") as f:
                return list(csv.DictReader(f))
        for w in read("windows"):
            if w["arm"] in arms:
                windows[w["start"],w["arm"]] = w
        for t in read("rounds"):
            if t["arm"] in arms:
                bucket = rounds[t["day"],t["arm"]]
                check(t["arb_id"] not in bucket,"duplicate archived round")
                bucket[t["arb_id"]] = t
        for r in read("daily"):
            if "arm" not in r:
                r = {k.removeprefix("residual_"):v for k,v in r.items() if k.startswith("residual_") or k=="day"}
                r["arm"] = "residual"
            if r["arm"] in arms:
                key = r["day"],r["arm"]
                check(key not in daily and key[0][:6] in ("202607","202608"), key)
                daily[key] = r
    return daily,rounds,windows


def item_value(i, marks, fresh, day):
    kind, symbol = i["kind"],i["symbol"]
    known = i["announced_amount"] is not None
    check(kind in FLOATING | {COMP,"FIXED_SUB"},kind)
    for k in ("trade_date","advanced_on","visible_date","settled_on","clearing_date"):
        check(not i[k] or i[k].replace("-","")<=day, ("future",k))
    check(known==bool(i["visible_date"]) and i["settled"]==bool(i["settled_on"]), "status")
    mark = None
    if known:
        v = D(i["announced_amount"])
    elif kind in FLOATING:
        check(symbol in fresh, ("missing day mark",day,symbol))
        mark = D(marks[symbol])
        v = i["shares"] * mark * (-1 if kind=="CREATE_CASH_SUB" else 1)
    else:
        check(kind==COMP, "unknown fixed")
        v = D(i["reference_amount"])
    if i["settled"]:
        check(known and v==D(i["settled_amount"]), "settled without confirmation")
        paid,status = v,"settled"
    else:
        paid = D(i["advance"]) if i["advanced_on"] else D(0)
        status = "confirmed_due" if known else "estimated"
    return v,paid,status,mark


def compare(t, old):
    check(t["direction"]==old["direction"], "direction")
    aliases = {"net_pnl":"pnl","fees_and_tax":"fees","start_ts":"start_ns","end_ts":"end_ns"}
    for field in ("net_pnl","start_ts","end_ts","fees_and_tax","stock_cash_flow","etf_cash_flow",
                  "cr_cash_flow","settlement_cash_flow","residual_mark_value"):
        other = old[field] if field in old else old[aliases[field]]
        check(D(t[field])==D(other),(t["arb_id"],field,t[field],other))


def ledger_key(i, advance=False):
    return (i["cr_id"],i["symbol"],"SUB_ADVANCE" if advance else i["kind"],
            i["advanced_on"] if advance else i["settled_on"],
            D(i["advance"] if advance else i["settled_amount"]))


def block(days, arm, data, refs):
    daily,rounds,windows = refs
    start = days[0]
    out = defaultdict(list)
    origins, acceptance, previous, prior_marks = {}, {}, {}, {}
    prev_equity = CAPITAL
    for d in days:
        report = data[d]["base" if arm=="residual" else arm]
        a, old = report["daily"], daily[d,arm]
        marks,fresh = report["marks"],set(report["fresh"])
        key = dict(start=start,arm=arm,day=d)
        for k in (*PARTS,"pnl","rounds","cr","orders","fills","pending","holdings","buying_power"):
            check(D(a[k])==D(old[k]),(d,arm,k,a[k],old[k]))
        opened = report["trades"]
        check(len(opened)==len(rounds[d,arm])==a["rounds"],"round count")
        for t in opened:
            rid = (d,t["arb_id"])
            check(rid not in origins and t["accepted"]==bool(t["cr_id"]),rid)
            compare(t,rounds[d,arm][rid[1]])
            origins[rid] = t
            if t["accepted"]:
                check(t["cr_id"] not in acceptance,"duplicate CR")
                acceptance[t["cr_id"]] = rid
        changes, groups, seen, postings = Counter(), defaultdict(Counter), {}, Counter()
        held, counts = Counter(), Counter()
        for i in report["items"]:
            cid,sid,s = i["cr_id"],i["settlement_id"],i["symbol"]
            check(cid in acceptance and sid not in seen and sid.startswith(cid+"-"), ("orphan/duplicate",sid))
            rid = acceptance[cid]
            kind = i["kind"]
            check(rid[0]==i["trade_date"].replace("-","") and
                  i["direction"]==("CREATE" if origins[rid]["direction"]=="PREMIUM" else "REDEEM"),sid)
            counts[cid] += int(kind==COMP)
            v,paid,status,mark = item_value(i,marks,fresh,d)
            g = groups[rid]
            g["paid"] += paid
            g[status] += v-paid
            if status!="settled":
                g["pending"] += 1
                g["uncertain"] += int(status=="estimated")
            if i["advanced_on"] and D(i["advance"]):
                postings[ledger_key(i,True)] += 1
            if i["settled"]:
                postings[ledger_key(i)] += 1
            invariant = tuple(i[k] for k in ("cr_id","symbol","shares","kind","reference_amount","frozen_amount","settle_date"))
            if sid in previous:
                was,prior,oldstatus,prev_price = previous[sid]
                check(invariant==was and (oldstatus=="estimated" or (status!="estimated" and v==prior)) and
                      (oldstatus!="settled" or status=="settled"),sid)
                delta = v-prior
                field = "announced" if kind==COMP else "substitutions"
                changes[field] += delta
                g[field] += delta
            else:
                check(rid[0]==d,("late item",sid))
                delta,prior,prev_price = D(0),None,None
            seen[sid] = invariant,v,status,mark
            if d==days[-1] or (d=="20260721" and rid[0]<d):
                out["settlements" if d==days[-1] else "case"].append(dict(**key,opened=rid[0],arb_id=rid[1],
                    cr_id=cid,settlement_id=sid,kind=kind,symbol=s,shares=i["shares"],reference=i["reference_amount"],
                    frozen=i["frozen_amount"],due=i["settle_date"],visible=i["visible_date"],advanced=i["advanced_on"],
                    settled=i["settled_on"],status=status,prev_mark=prev_price,mark=mark,prev_value=prior,
                    value=v,paid=paid,pending_value=v-paid,day_change=delta))
        check(previous.keys()<=seen.keys() and counts==Counter({cid:1 for cid in acceptance}),"lost item")
        check(postings==Counter((x["cr_id"],x["symbol"],x["kind"],x["paid_on"],D(x["amount"]))
                               for x in report["ledger"]), "cash ledger")
        sums = Counter()
        for rid,t in origins.items():
            g = groups[rid]
            inventory = D(0)
            for s,q in t["lots"].items():
                check(s in fresh and q>0,("ambiguous inventory",rid,s,q))
                held[s] += q
                inventory += q*D(marks[s])
                if rid[0]!=d:
                    g["inventory"] += q*(D(marks[s])-D(prior_marks[s]))
            flow = D(t["stock_cash_flow"])+D(t["etf_cash_flow"])-D(t["fees_and_tax"])
            cash = flow+g["paid"]
            net = cash+g["estimated"]+g["confirmed_due"]+inventory
            if rid[0]==d:
                check(net==D(t["net_pnl"]), ("opening",rid))
                changes["new_rounds"] += net
            else:
                changes["inventory"] += g["inventory"]
            final = not g["pending"] and not t["lots"]
            sums.update(dict(net=net,cash=cash,inventory=inventory,pending=g["pending"],
                             estimated=g["estimated"],confirmed_due=g["confirmed_due"],uncertain=g["uncertain"],
                             closed=int(final),closed_pnl=net if final else 0))
            if d==days[-1]:
                out["rounds"].append(dict(**key,opened=rid[0],arb_id=rid[1],direction=t["direction"],
                    start_ns=t["start_ts"],cr_id=t["cr_id"],fees=t["fees_and_tax"],trade_net=flow,
                    posted=g["paid"],cash_change=cash,confirmed_due=g["confirmed_due"],estimated=g["estimated"],
                    pending=g["pending"],uncertain=g["uncertain"],lots=json.dumps(t["lots"],sort_keys=True),
                    inventory=inventory,open_day_pnl=t["net_pnl"],later_change=net-D(t["net_pnl"]),
                    marked_pnl=net,closed_pnl=net if final else None))
        check(dict(held)==report["held"],"position conservation")
        check(all(changes[k]==D(a[k]) for k in PARTS),("daily attribution",d,changes))
        equity = D(a["equity"])
        check(sums["pending"]==a["pending"] and sums["inventory"]==D(a["inventory_value"])
              and sums["estimated"]+sums["confirmed_due"]==D(a["pending_value"]), "pending balance")
        check(sums["cash"]+CAPITAL==D(report["cash"]) and sums["net"]+CAPITAL==equity
              and sum(changes.values())==equity-prev_equity==D(a["pnl"]),("daily equity",d,arm))
        out["daily"].append(dict(**key,**{k:changes[k] for k in PARTS},pnl=a["pnl"],equity=equity,
                                 cash_change=sums["cash"],confirmed_due=sums["confirmed_due"],
                                 estimated=sums["estimated"],inventory_value=sums["inventory"],
                                 pending=sums["pending"],unconfirmed=sums["uncertain"]))
        prev_equity,previous,prior_marks = equity,seen,marks
    w = windows[start,arm]
    check(w["end"]==days[-1] and sums["net"]==D(w["pnl"]) and len(origins)==int(w["rounds"])
          and len(acceptance)==int(w["cr"]),("window",start,arm))
    for k in PARTS:
        check(sum(row[k] for row in out["daily"])==D(w[k]),("window attribution",k))
    out["windows"].append(dict(start=start,end=days[-1],arm=arm,rounds=len(origins),cr=len(acceptance),**sums))
    return out

def verify_case(rows, quotes):
    result = []
    for r in rows:
        if r["kind"] not in FLOATING:
            continue
        s = r["symbol"]
        before,now = (quotes[d][s] for d in ("20260720","20260721"))
        for quote in (before,now):
            check(quote["local_ts"]==quote["exch_ts"]+1_000_000, "quote delay")
        check(r["prev_mark"]==D(before["mark"]) and r["mark"]==D(now["mark"]),("quote",s))
        check(r["status"]=="estimated" and r["kind"]=="CREATE_CASH_SUB" and
              r["day_change"]==r["shares"]*(r["prev_mark"]-r["mark"]), "case valuation")
        result.append(dict(**r,prev_exch_ns=before["exch_ts"],exch_ns=now["exch_ts"],local_ns=now["local_ts"]))
    for arm,total in (("dynamic","-287698.50"),("base","-293800.50")):
        check(sum(r["day_change"] for r in result if r["arm"]==arm)==D(total), arm)
    return result


def aggregate(rows, keys):
    totals = defaultdict(Counter)
    for r in rows:
        g = totals[tuple(r[k] for k in keys)]
        g.update(dict(items=1,shares=r["shares"],prev_value=r["prev_value"],
                      value=r["value"],day_change=r["day_change"]))
    return [dict(zip(keys,k),**v) for k,v in sorted(totals.items())]


def case_path(data, subs):
    """Post hoc cohort, restricted to obligations behind the July 21 revaluation."""
    out = []
    for arm in ("base","dynamic"):
        ids = {r["settlement_id"] for r in subs if r["arm"]==arm}
        cr_ids = {r["cr_id"] for r in subs if r["arm"]==arm}
        prior = {}
        for d in ("20260716","20260717","20260720","20260721","20260722"):
            r = data[d][arm]
            marks, fresh = r["marks"],set(r["fresh"])
            values,posted = {},D(0)
            settled = 0
            for i in r["items"]:
                sid = i["settlement_id"]
                if sid in ids:
                    v,paid,status,_ = item_value(i,marks,fresh,d)
                    values[sid] = v
                    posted += paid
                    settled += int(status=="settled")
            change = sum((values[k]-v for k,v in prior.items()),D(0))
            new = sum((v for k,v in values.items() if k not in prior),D(0))
            events = [x for x in r["ledger"] if x["kind"]=="SUB_ADVANCE"
                      and x["paid_on"].replace("-","")==d and x["cr_id"] in cr_ids]
            out.append(dict(arm=arm,day=d,items=len(values),settled=settled,value=sum(values.values()),
                            new_value=new,revaluation=change,posted_to_date=posted,advances=len(events),
                            advance_today=sum(D(x["amount"]) for x in events),
                            available_delta=sum(D(x["available_delta"]) for x in events)))
            prior = values
        check(set(prior)==ids,"case continuity")
    return out


def tables(data, quotes):
    refs = reference()
    check(set(data)=={d for d,a in refs[0]} and len(data)==32,"date coverage")
    out = defaultdict(list)
    for (start,arm),w in refs[2].items():
        days = sorted(d for d,a in refs[0] if a==arm and start<=d<=w["end"])
        for name,records in block(days,arm,data,refs).items():
            out[name].extend(records)
    check(len(out["daily"])==54 and len(out["windows"])==14,"account coverage")
    out["case_subs"] = verify_case(out.pop("case"),quotes)
    out["case_path"] = case_path(data,out["case_subs"])
    out["case_symbols"] = aggregate(out["case_subs"],("arm","symbol"))
    out["case_rounds"] = aggregate(out["case_subs"],("arm","opened","arb_id","cr_id"))
    return out


def generate(trace, case, target):
    src, verify = (json.loads(p.read_text(encoding="utf8")) for p in (trace,case))
    manifest = json.loads((HERE/"phase_1217/manifest.json").read_text(encoding="utf8"))
    check(src["code"]["backtest_review/phase_run.py"]==digest(HERE/"phase_run.py"), "runner drift")
    # The original run left an unused timestamp column empty. Only the
    # independent casequote receipt supplies the clocks in the case tables.
    observer = src["code"]["backtest_review/trace_run.py"]
    check(observer in {digest(HERE/"trace_run.py"),
                        "ead03b2fa97096ae0bd91f9c8faf5b927adac3cae57ca8b4d07f25bbb7b84174"},
          "observer drift")
    check(verify["code"]==digest(HERE/"trace_quotes.py"),"quote reader drift")
    check(src["receipt"]==manifest["receipt"], "admission receipt")
    for k,h in manifest["code"].items():
        if k!="backtest_review/phase_run.py":
            check(src["code"][k]==h,("upstream code drift",k))
    replay = verify["replay"]
    check(replay["symbol"]=="159915.SZ" and replay["bbo_checked"]==replay["bbo_matched"]==2400
          and replay["trades"]==replay["engine_trades"]==222294
          and replay["source_volume"]==replay["engine_volume"]==2703863869,"case replay")
    result = tables(src["days"], verify["quotes"])
    info = dict(sources={r["run_id"]:digest(p) for r,p in [(src,trace),(verify,case)]},
                code={k:v for k,v in src["code"].items() if k.endswith(("phase_run.py","trace_run.py"))},
                replay=verify["replay"],quote_code=verify["code"],tables={})
    target.mkdir(parents=True,exist_ok=True)
    for name,rows in result.items():
        p = target/(name+".csv")
        with p.open("w",encoding="utf8",newline="") as f:
            w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        info["tables"][p.name] = digest(p)
    (target/"manifest.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf8",newline="\n")
    print({k:len(v) for k,v in result.items()})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace",type=Path)
    parser.add_argument("quotes",type=Path)
    parser.add_argument("--out",type=Path,default=HERE/"trace_1218")
    args = parser.parse_args()
    generate(args.trace,args.quotes,args.out)
