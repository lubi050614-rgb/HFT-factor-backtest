"""Verify independent controls and summarize the post-hoc stock sizing experiment."""
import argparse
from decimal import Decimal as D
import json
import re
from statistics import median

from arbbench.protocol import ROOT,record,sha
from backtest_review.attribution import require,csv_file
from backtest_review.phase_run import BLOCKS,DAYS,pilot,SOURCE,verify_gate
from backtest_review.phase_report import check_day,signature,report,reduce_window
from backtest_review.phase_size import RULE,MODES
from backtest_review.phase_verify import CONTROL
from backtest_review.phase_view import build


def task_stats(day,mode,row):
    tasks = []
    rec = {t["arb_id"]:t for t in row["trades"]}
    for key,x in row["tasks"].items():
        t = rec[key]
        require(t["accepted"] and t["direction"]=="DISCOUNT" and t["start_ts"]<=x["start"]<=t["end_ts"],
                "Unknown task")
        require(0<=x["initial"]<=x["within_5s"]<=x["filled"]<=x["qty"] and
                (x["completed"] is not None)==(x["filled"]==x["qty"]),"Invalid parent fills")
        if x["completed"] is not None:
            require(x["completed"]>=0 and (x["completed"]<=5_000_000_000)==(x["within_5s"]==x["qty"]),
                    "Clock mismatch")
        tasks.append(dict(day=day,arm=mode,arb_id=key,entry=t["start_ts"],**x))
    return tasks


def execution(tasks):
    delays = sorted(D(t["completed"])/10**6 for t in tasks if t["completed"] is not None)
    return dict(baskets=len(tasks),initial_complete=sum(t["qty"]==t["initial"] for t in tasks),
                complete_5s=sum(t["qty"]==t["within_5s"] for t in tasks),completed=len(delays),
                quantity=sum(t["qty"] for t in tasks),initial=sum(t["initial"] for t in tasks),
                within_5s=sum(t["within_5s"] for t in tasks),filled=sum(t["filled"] for t in tasks),
                median_ms=median(delays) if delays else "",
                p95_ms=delays[(95*len(delays)+99)//100-1] if delays else "")


def sizing(data,reference):
    require(set(data)==set(DAYS),"Sizing dates")
    daily,windows,tasks = [],[],[]
    for b in BLOCKS:
        for k in MODES:
            sample = []
            for day in b:
                r = data[day][k]
                if k=="dynamic":
                    orig = reference[day][k]
                    require(r["daily"]==orig["daily"] and list(map(signature,r["trades"]))==
                            list(map(signature,orig["trades"])),"Different control")
                previous = D(sample[-1]["equity"]) if sample else D(pilot.CAPITAL)
                s = check_day(r,previous,"dynamic")
                parents = task_stats(day,k,r)
                tasks.extend(parents)
                sample.append(s)
                daily.append(dict(day=day,arm=k,**s,**execution(parents),changed=r["changed"],
                                  stock_sell_orders=r["stock_sell_orders"],
                                  stock_sell_partials=r["stock_sell_partials"]))
            windows.append(reduce_window(b[0],b[-1],k,sample))
    stats = []
    keyed = {}
    for k in MODES:
        group = [r for r in daily if r["arm"]==k]
        def summed(key):
            return sum(D(t[key]) for t in group)
        subset = [t for t in tasks if t["arm"]==k]
        keyed[k] = {(t["day"],t["entry"]):t for t in subset}
        require(len(keyed[k])==len(subset),"Repeated purchase")
        stats.append(dict(arm=k,**{key:summed(key) for key in (
            "pnl","rounds","cr","orders","partial_orders","fees","changed","stock_sell_partials",
            "stock_sell_orders","rejections","risk_batches","above","sell_incomplete","partial_buys")},
            **execution(subset),inventory_days=sum(t["holdings"]>0 for t in group),
            worst_day=min(D(t["pnl"]) for t in group),peak_cash=max(D(t["cash_peak"]) for t in group)))
    common = sorted(set(keyed["dynamic"]) & set(keyed["sized"]))
    aligned = [dict(arm=k,**execution([keyed[k][key] for key in common])) for k in MODES]
    return dict(stock_daily=daily,stock_windows=windows,stock_tasks=tasks,stock_summary=stats,stock_matched=aligned)


def archive(tag,verification,sized):
    report(tag)
    record("phase_archive","panel",DAYS,source=tag,recheck=verification,sizing=sized)
    folder = ROOT/"outputs"/tag
    src = folder/"summary.json"
    parent = json.loads(src.read_text())
    manifest = json.loads((folder/"manifest.json").read_text())
    def load(prefix,name):
        require(re.fullmatch(prefix+r"_[0-9a-f]{12}",name),"Invalid follow-up ID")
        path = folder.parent/name/"summary.json"
        result = json.loads(path.read_text())
        require(result["source"]==tag and result["run_id"]==name and result["digest"]==sha(src),"Wrong receipt")
        manifest[name] = sha(path)
        return result
    v = load("recheck",verification)
    require(set(v["replay"])==set(DAYS) and v["control_day"]==CONTROL,"Incomplete CLI")
    gate = verify_gate(folder.parent/SOURCE/"summary.json")
    for day in DAYS:
        require(gate["days"][day]["replay"]==v["replay"][day],"Input change")
    for arm in ("base","debit"):
        d = parent["days"][CONTROL][arm]["daily"]
        require(v["control"][arm]=={k:d[k] for k in ("pnl","rounds","fills")},"Reference mismatch")
    manifest.update(control=v["control"],control_day=CONTROL)
    pair = load("sizing",sized)
    require(pair["rule"]==RULE,"Rule change")
    manifest.update(sizing_code=pair["code"],sizing_rule=RULE)
    tables = sizing(pair["days"],parent["days"])
    tables["cli"] = [dict(day=d,**v["replay"][d]) for d in DAYS]
    for k,rows in tables.items():
        path = folder/(k+".csv")
        csv_file(path,rows)
        manifest["files"][path.name]=sha(path)
    view = build(folder)
    manifest["files"][view.name] = sha(view)
    (folder/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf8",newline="\n")
    for r in tables["stock_summary"]:
        print(r["arm"],r["pnl"],r["stock_sell_partials"],r["stock_sell_orders"],r["baskets"],r["complete_5s"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("tag","verification","sized"):
        parser.add_argument(key)
    archive(**vars(parser.parse_args()))
