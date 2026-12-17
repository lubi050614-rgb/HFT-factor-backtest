"""Reconcile the three follow-up receipts with the frozen budget pilot on Windows."""
import argparse
from decimal import Decimal as D
import json
import re

from arbbench.protocol import ROOT, record, sha
from backtest_review import train_budget as pilot
from backtest_review.attribution import PARTS, csv_file, require
from backtest_review.budget_summary import report, trades


def check_batches(rows, original):
    expected = {(day,arm) for day in pilot.WINDOWS[1][:3] for arm in pilot.ARMS}
    batches = []
    for r in rows:
        day,arm = r["day"],r["arm"]
        require((day,arm) in expected,"Unknown batch")
        expected.remove((day,arm))
        groups = r["groups"]
        rejected = original[day]["daily"][arm]["order_rejections"].get("max_unhedged_notional",0)
        require(sum(g["rejected_orders"] for g in groups.values()) == r["legs"] == rejected
                and sum(g["count"] for g in groups.values()) == r["batches"]
                and r["clock_only"] == rejected-r["batches"], "Batch totals")
        for key,g in groups.items():
            require(key in original[day]["diagnostics"][arm]["openings"],"No such round")
            require(D(g["projected"]) == D(g["net"])-D(g["value"])
                    and abs(D(g["projected"])) > max(5000000,abs(D(g["net"]))), "Wrong risk cause")
            batches.append(dict(day=day,arm=arm,arb_id=key,**g))
    require(not expected,"Missing batch")
    return batches


def check_buys(probe,original):
    baseline = {(day,t["arb_id"]):t for day in pilot.DAYS
                for t in original[day]["diagnostics"]["residual"]["trades"]
                if t["direction"]=="DISCOUNT" and D(t["etf_cash_flow"])<0}
    partial = {(t["day"],t["arb_id"]):t for t in probe["rows"]}
    require(probe["delay_ns"]==10**9 and len(partial)==len(probe["rows"]), "Probe settings")
    for r in probe["observations"]:
        key = r["day"],r["arb_id"]
        t = baseline.pop(key)
        require(r["start"] == t["start_ts"] and r["target"] == t["etf_shares"]
                and 0 <= r["forecast"] <= r["local"] and r["flagged"] == (r["forecast"] < r["target"])
                and r["available"]+r["consumed"] == r["shown"]
                and min(r["available"],r["target"]) == r["filled"], "Buy mismatch")
        if r["filled"] < r["target"]:
            p = partial.pop(key)
            require(p["original_qty"]==r["filled"] and D(p["first_cost"])==-D(t["etf_cash_flow"])
                    and 0 <= p["retry_qty"] <= p["missing"] == r["target"]-r["filled"],"Partial mismatch")
    require(not baseline and not partial,"Missing buys")


def check_debit(debit,original):
    ledger,rounds = [],[]
    equity = D(pilot.CAPITAL)
    require(set(debit["days"])==set(pilot.WINDOWS[0]),"Window dates")
    for day in pilot.WINDOWS[0]:
        row = debit["days"][day]
        r,g = row["daily"],row["diagnostics"]
        base = original[day]["daily"]["residual"]
        equity += D(r["pnl"])
        require(r["day"] == day and not r["stale_marks"] and not D(r["shortfall"])
                and equity == D(r["equity"]) and sum(D(g["parts"][k]) for k in PARTS)==D(r["pnl"]),
                "Account mismatch")
        rounds.extend(trades(day,"debit",r,g))
        ledger.append(dict(day=day,baseline=base["pnl"],debit=r["pnl"],delta=D(r["pnl"])-D(base["pnl"]),
            cumulative=equity-D(base["equity"]),**g["parts"],rounds=r["rounds"],cr=r["cr"],
            etf=r["inventory"].get("159915.SZ",0),holdings=r["holdings"],power=r["buying_power"],
            pending=r["pending"],pending_delta=r["pending_delta"],peak_net=r["peak_net"],
            peak_gross=r["peak_gross"],cash_peak=r["cash_peak"],fees_to_date=r["fees_to_date"],
            blocked_updates=sum(g["blocked"].values()),above_limit_samples=g["above_limit"],
            rejections=r["order_rejections"].get("max_unhedged_notional",0)))
    require(equity-pilot.CAPITAL==D(debit["pnl"]) and ledger[-1]["cumulative"]==D(debit["delta"]),
            "Window mismatch")
    return ledger,rounds


def review(source,reject,retry,debit):
    report(source)
    record("budget_followup","panel",pilot.DAYS,source=source,reject=reject,retry=retry,debit=debit)
    folder = ROOT/"outputs"/source
    src = folder/"summary.json"
    original = json.loads(src.read_text())["days"]
    def load(prefix,tag):
        require(re.fullmatch(prefix+r"_[0-9a-f]{12}",tag),"Invalid receipt")
        data = json.loads((folder.parent/tag/"summary.json").read_text())
        require(data["run_id"]==tag and data["source"]==source and data["digest"]==sha(src),"Wrong pilot")
        return data
    groups = check_batches(load("reject",reject)["rows"],original)
    probe = load("retry",retry)
    check_buys(probe,original)
    ledger,rounds = check_debit(load("debit",debit),original)
    for name,rows in [("rejections",groups),("buys",probe["observations"]),
                      ("debit_daily",ledger),("debit_rounds",rounds)]:
        if rows:
            csv_file(folder/(name+".csv"),rows)
    print("Batches",len(groups),"ETF buys",len(probe["observations"]),"July rounds",len(rounds))
    for r in ledger:
        print(r["day"],r["debit"],r["delta"],r["cumulative"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source","reject","retry","debit"):
        parser.add_argument(name)
    review(**vars(parser.parse_args()))
