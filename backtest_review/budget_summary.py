"""Verify the admission receipt and independently reconcile both rolling accounts."""
import argparse
from collections import Counter
from decimal import Decimal as D
import json
import re

from arbbench.protocol import ROOT, record, sha
from backtest_review import train_budget as pilot, train_gate
from backtest_review.attribution import require, csv_file, CASH, PARTS


def admission_rows(gate):
    known, failed = train_gate.recovery()
    totals = Counter()
    records = []
    for day in train_gate.DAYS:
        item = gate["days"][day]
        state = item["status"]
        totals[state] += 1
        if day in failed:
            require(state == "unresolved" and item["reason"] == failed[day], day)
        elif known[day]["halted"]:
            require(state == "halted" and item["symbols"] == known[day]["halted"], day)
        else:
            require(state in ("verified", "blocked"), day)
            if state == "verified":
                t = item["replay"]
                require(item["sha256"] == known[day]["sha256"] and item["rows"] == known[day]["rows"]
                        and t["symbol"] == "159915.SZ" and t["bbo_checked"] == t["bbo_matched"] > 0
                        and t["trades"] == t["engine_trades"] > 0
                        and t["source_volume"] == t["engine_volume"] > 0, day)
        records.append(dict(day=day, status=state, in_pilot=day in pilot.DAYS,
            reason=item.get("reason", ",".join(item.get("symbols",[]))),
            **item.get("replay",{}), **item.get("sha256",{})))
    require(totals == gate["counts"], "Gate totals")
    return records


def trades(day, arm, row, detail):
    seen = set()
    net = D(0)
    for t in detail["trades"]:
        key = t["arb_id"]
        opening = detail["openings"][key]
        require(key not in seen and t["start_ts"] == opening["ts"], "Duplicate or shifted round")
        seen.add(key)
        profit = D(t["net_pnl"])
        require(sum(D(t[k]) for k in CASH) - D(t["fees_and_tax"]) == profit, "Trade P&L")
        net += profit
        obs = detail["exits"].get(key,{})
        risk = obs.get("first",{}).get("max_unhedged_notional",{})
        if risk and not risk["working"]:
            require(D(risk["projected"]) == D(risk["net"])-D(risk["price"])*risk["qty"],
                    "Preflight amount")
            require(abs(D(risk["projected"])) > max(D(5000000),abs(D(risk["net"]))), "Risk reason")
        if t["direction"] == "PREMIUM":
            require(D(opening["net"])+D(opening["new_substitution"]) == D(opening["after_exit"]),
                    "Bad projection")
            if arm == "budget":
                require(not opening["warning"] and abs(D(opening["after_exit"])) <= D(5000000), "Entry check")
        yield dict(day=day,arm=arm,arb_id=key,direction=t["direction"],start_ns=t["start_ts"],
            end_ns=t["end_ts"],target_shares=t["etf_shares"],
            buying_power=opening["power"], before=opening.get("net",""), old_pending=opening.get("pending",""),
            additional_sub=opening.get("new_substitution",""), expected_exit=opening.get("after_exit",""),
            warning=opening.get("warning") or "", etf_sell_passed=obs.get("counts",{}).get("passed",0),
            etf_sell_rejections=obs.get("counts",{}).get("max_unhedged_notional",0),
            first_reject_ns=risk.get("ts",""), rejected_qty=risk.get("qty",""),
            sellable=risk.get("available",""), rejected_net=risk.get("projected",""),
            holdings=D(t["residual_mark_value"])-D(t["pending_value"]), pending=t["pending_value"],
            **{k:t[k] for k in CASH}, fees=t["fees_and_tax"], pnl=profit)
    require(len(seen) == row["rounds"] and seen == set(detail["openings"]), "Round coverage")
    require(net == D(detail["parts"]["new_rounds"]), "Trade sum")


def reconcile(data):
    require(data["complete"] and tuple(map(tuple,data["windows"])) == pilot.WINDOWS
            and set(data["days"]) == set(pilot.DAYS) and data["capital"] == pilot.CAPITAL, "Incomplete pilot")
    daily, details = [], []
    for window in pilot.WINDOWS:
        equity = dict.fromkeys(pilot.ARMS, D(pilot.CAPITAL))
        for day in window:
            current = data["days"][day]
            pair = dict(day=day, reset=day==window[0])
            for arm in pilot.ARMS:
                r = current["daily"][arm]
                g = current["diagnostics"][arm]
                require(r["day"] == day and not r["stale_marks"] and not D(r["shortfall"])
                        and D(r["available"]) >= D(r["buying_power"]) >= 0, "Account integrity")
                require(max(D(0),D(r["available"])-D(r["known_topups"])) == D(r["buying_power"]),
                        "Buying power")
                require(0 <= g["above_limit"] <= g["samples"]
                        and bool(g["above_limit"]) == (D(r["peak_net"]) > 5000000), "Risk samples")
                require(arm == "budget" or not g["blocked"], "Unexpected baseline filter")
                require(sum(D(g["parts"][k]) for k in PARTS) == D(r["pnl"]), "Daily P&L")
                equity[arm] += D(r["pnl"])
                require(equity[arm] == D(r["equity"]), "Rolling balance")
                if day == window[-1]:
                    require(D(g["reconciled_window"]) == equity[arm]-pilot.CAPITAL, "Window ledger")
                items = list(trades(day, arm, r, g))
                details.extend(items)
                prefix = arm+"_"
                for key in ("pnl","rounds","cr","orders","fills","cash_peak","buying_power",
                            "pending","unannounced","peak_net","peak_gross","holdings","pending_delta",
                            "marked_pending","settled","fees_to_date"):
                    pair[prefix+key] = r[key]
                for key in PARTS:
                    pair[prefix+key] = g["parts"][key]
                pair[prefix+"etf"] = r["inventory"].get("159915.SZ",0)
                pair[prefix+"rejections"] = r["order_rejections"].get("max_unhedged_notional",0)
                pair[prefix+"other_rejections"] = sum(r["order_rejections"].values())-pair[prefix+"rejections"]
                pair[prefix+"rejected_etf_rounds"] = sum(t["etf_sell_rejections"]>0 for t in items)
                pair[prefix+"blocked_updates"] = sum(g["blocked"].values())
                pair[prefix+"above_limit_samples"] = g["above_limit"]
                pair[prefix+"samples"] = g["samples"]
                pair[prefix+"mark"] = g["etf_mark"]
            pair["delta"] = D(pair["budget_pnl"])-D(pair["residual_pnl"])
            pair["cumulative"] = equity["budget"]-equity["residual"]
            daily.append(pair)
    return daily, details


def aggregate(daily, details):
    for window in pilot.WINDOWS:
        sample = [r for r in daily if r["day"] in window]
        for arm in pilot.ARMS:
            prefix = arm+"_"
            def total(k):
                return sum(D(r[prefix+k]) for r in sample)
            pnl = total("pnl")
            parts = {k:total(k) for k in PARTS}
            require(sum(parts.values()) == pnl, "Window attribution")
            trades_in_window = [t for t in details if t["arm"] == arm and t["day"] in window]
            premiums = [t for t in trades_in_window if t["direction"] == "PREMIUM"]
            yield dict(start=window[0], end=window[-1], arm=arm, pnl=pnl, **parts,
                       worst_day=min(D(r[prefix+"pnl"]) for r in sample),
                       no_entry_days=sum(r[prefix+"rounds"] == 0 for r in sample),
                       rounds=total("rounds"), cr=total("cr"), premiums=len(premiums),
                       flagged_premiums=sum(bool(t["warning"]) for t in premiums),
                       blocked_updates=total("blocked_updates"), rejections=total("rejections"),
                       rejected_etf_rounds=total("rejected_etf_rounds"), other_rejections=total("other_rejections"),
                       peak_net=max(D(r[prefix+"peak_net"]) for r in sample),
                       peak_gross=max(D(r[prefix+"peak_gross"]) for r in sample),
                       peak_cash=max(D(r[prefix+"cash_peak"]) for r in sample),
                       above_limit_samples=total("above_limit_samples"),
                       etf=sample[-1][prefix+"etf"], power=sample[-1][prefix+"buying_power"],
                       pending=sample[-1][prefix+"pending"], unannounced=sample[-1][prefix+"unannounced"],
                       pending_delta=sample[-1][prefix+"pending_delta"])


def report(run_id):
    if not re.fullmatch("budget_[0-9a-f]{12}", run_id):
        raise ValueError("Expected budget run ID")
    record("budget_report","panel",train_gate.DAYS,run_id=run_id)
    folder = ROOT/"outputs"/run_id
    src = folder/"summary.json"
    data = json.loads(src.read_text())
    source = data["receipt"]["source"]
    require(run_id == data["run_id"] and re.fullmatch("admit_[0-9a-f]{12}", source), "Receipt")
    receipt = folder.parent/source/"summary.json"
    require(sha(receipt) == data["receipt"]["digest"], "Receipt changed")
    inputs = admission_rows(pilot.admission(receipt,source))
    daily, details = reconcile(data)
    windows = list(aggregate(daily,details))
    for key, rows in [("calendar",inputs), ("daily",daily), ("rounds",details), ("windows",windows)]:
        if rows:
            csv_file(folder/(key+".csv"),rows)
    print("Receipt",source,"verified",sum(r["status"]=="verified" for r in inputs))
    for r in daily:
        print(r["day"], r["residual_pnl"], r["delta"],r["cumulative"],r["budget_blocked_updates"])
    print("Rounds",len(details),"source",sha(src))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    report(parser.parse_args().run_id)
