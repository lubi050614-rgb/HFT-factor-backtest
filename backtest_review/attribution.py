"""Reconcile previously downloaded diagnostics without opening any raw market data."""
import argparse
import csv
from datetime import datetime, timezone, timedelta
from decimal import Decimal as D
import json
from pathlib import Path
import re

from arbbench.protocol import ROOT, record, sha
from backtest_review import crossday, verify_results as audit

MODES = ("residual", "factor")
PARTS = ("inventory", "announced", "substitutions", "new_rounds")
CATEGORIES = ("same_qty", "different_qty", "factor_only", "residual_only")
CASH = ("etf_cash_flow", "stock_cash_flow", "cr_cash_flow", "settlement_cash_flow",
        "residual_mark_value")
TZ = timezone(timedelta(hours=8))


def require(test, detail):
    if not test:
        raise ArithmeticError(detail)


def csv_file(path, rows):
    with path.open("w", newline="", encoding="utf8") as stream:
        fields = dict.fromkeys(k for row in rows for k in row)
        writer = csv.DictWriter(stream, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def rounds(day, mode, daily, trace):
    mark = D(trace["closing_mark"])
    rows = {}
    fills = trace["etf_fills"]
    ids = {r["arb_id"] for r in trace["rounds"]}
    require(len(ids) == len(trace["rounds"]) == daily["rounds"] and ids == set(trace["openings"]),
            (day, mode, "round count"))
    require(all(f["tag"].split(":")[0] in ids for f in fills), "Orphan fill")
    for r in trace["rounds"]:
        key = r["arb_id"]
        opening = trace["openings"][key]
        ts = r["start_ts"]
        clock = datetime.fromtimestamp(ts//10**9, TZ)
        require(opening["ts"] == ts and clock.strftime("%Y%m%d") == day, "Opening drift")
        side = "SELL" if r["direction"] == "PREMIUM" else "BUY"
        trades = [f for f in fills if f["tag"].startswith(key+":")]
        require(all(f["side"] == side for f in trades), "Unexpected fill side")
        qty = sum(f["qty"] for f in trades)
        value = sum((D(f["value"]) for f in trades), D(0))
        require(value * (1 if side == "SELL" else -1) == D(r["etf_cash_flow"]), "Fill cash")
        pnl = D(r["net_pnl"])
        require(sum(D(r[k]) for k in CASH) - D(r["fees_and_tax"]) == pnl, "Round P&L")
        left = r["etf_shares"]-qty
        holdings = D(r["residual_mark_value"]) - D(r["pending_value"])
        if side == "SELL":
            require(0 <= left and left*mark == holdings, "Inventory mark")
        sale = trace["sales"].get(key)
        if sale:
            require(sale["left"] == left == sale["deadline_left"], "Deadline inventory")
            for stage, child in sale["children"].items():
                actual = sum(f["qty"] for f in trades if f["tag"] == key+":ETF_SELL_"+stage)
                require(actual == child["filled"] <= child["qty"], "Child volume")
        pair = (ts, r["direction"], r["etf_shares"])
        require(pair not in rows, "Ambiguous pairing")
        rows[pair] = dict(day=day, time_cn=clock.strftime("%H:%M:%S")+f".{ts%10**9:09d}",
            mode=mode, category="", arb_id=key, direction=r["direction"], target=r["etf_shares"],
            buying_power=opening["power"], qty=qty, vwap=round(value/qty, 9) if qty else "",
            post_qty=sum(f["qty"] for f in trades if f["tag"].endswith("_post")),
            retry_qty=sum(f["qty"] for f in trades if f["tag"].endswith(("_mid","_last",":CHASE"))),
            unfilled=left, mark=mark, holdings=holdings, pending=r["pending_value"],
            **{k:r[k] for k in CASH}, fees=r["fees_and_tax"], pnl=pnl)
    parts = {k:D(trace["parts"][k]) for k in PARTS}
    require(sum(t["pnl"] for t in rows.values()) == parts["new_rounds"], "Daily rounds")
    require(sum(parts.values()) == D(daily["pnl"]), "Daily P&L")
    return rows, parts


def paired(day, daily, trace):
    (a, x), (b, y) = [rounds(day, m, daily[m], trace[m]) for m in MODES]
    pairs, amounts = [], dict.fromkeys(CATEGORIES, D(0))
    for key in sorted(a.keys() | b.keys()):
        if key not in a:
            category = "factor_only"
        elif key not in b:
            category = "residual_only"
        else:
            category = "same_qty" if a[key]["qty"] == b[key]["qty"] else "different_qty"
        for table, sign in ((a,-1), (b,1)):
            if key in table:
                row = table[key]
                row["category"] = category
                amounts[category] += sign * row["pnl"]
                pairs.append(row)
    parts = {k:y[k]-x[k] for k in PARTS}
    require(sum(amounts.values()) == parts["new_rounds"], "Paired reconciliation")
    return dict(day=day, **parts, **amounts, delta=sum(parts.values())), pairs


def sales_report(run_id, folder, data):
    from backtest_review.fixed_sales import POLICIES
    if not re.fullmatch(r"fixed_[0-9a-f]{12}", run_id):
        raise ValueError("Require a valid fixed sales run ID")
    src = json.loads((folder.parent/run_id/"summary.json").read_text(encoding="utf8"))
    require(src["digest"] == sha(folder/"summary.json") and src["source"] == folder.name
            and src["run_id"] == run_id, "Different source run")
    sales = {(day,k):sale for w in data["windows"].values() for day,d in w["diagnostics"].items()
             for k,sale in d["factor"]["sales"].items()}
    expected = {(day,k,p) for day,k in sales for p in POLICIES}
    for r in src["rows"]:
        day, k, policy = r["day"], r["arb_id"], r["policy"]
        expected.remove((day,k,policy))
        sale = sales[day,k]
        require((sale["start"],sale["limit"],sale["ask"]) == (r["start"],r["limit"],r["ask"]),
                "Mismatched decision")
        qty = sum(r[s+"_qty"] for s in ("first","post","mid","last"))
        require(0 <= r["left"] == 1000000-qty, "Volume")
        value = D(r["value"])
        require(D(r["fees"]) == value*D(".00006") and D(r["end_mid"]) > 0 and
                D(r["marked"]) == value-D(r["fees"])+r["left"]*D(r["end_mid"]), "Valuation")
        r.update(vwap=round(value/qty,9) if qty else "", account_gated_left=sale["deadline_left"])
    require(not expected, "Missing policy or task")
    csv_file(folder/"fixed.csv", src["rows"])
    for policy in POLICIES:
        rows = [r for r in src["rows"] if r["policy"] == policy]
        print(policy, len(rows), sum(D(r["marked"]) for r in rows), sum(r["left"] for r in rows))


def report(run_id, fixed=None):
    if not __debug__ or not re.fullmatch(r"cross_[0-9a-f]{12}", run_id):
        raise ValueError("Require assertions and a valid crossday run ID")
    record("crossday_attribution", "panel", sum(audit.WINDOWS.values(), []), run_id=run_id)
    folder = ROOT/"outputs"/run_id
    data = crossday.verify(folder, run_id)
    daily, details, inputs = [], [], []
    for window, days in audit.WINDOWS.items():
        src = data["windows"][window]
        local = folder/window
        local.mkdir(exist_ok=True)
        for name in ("inputs", "summary"):
            (local/(name+".json")).write_text(json.dumps(src[name], indent=2), encoding="utf8")
        _, _, accounts = audit.check(local, days)
        total = D(0)
        for i, day in enumerate(days):
            inputs.append(dict(day=day, **src["checks"][day]))
            current = {m:accounts[m]["daily"][i] for m in MODES}
            diag = src["diagnostics"][day]
            row, pairs = paired(day, current, diag)
            total += row["delta"]
            row["cumulative"] = total
            for m in MODES:
                prev = accounts[m]["daily"][i-1]["inventory"] if i else {}
                old_mark = D(src["diagnostics"][days[i-1]][m]["closing_mark"]) if i else D(0)
                mark = D(diag[m]["closing_mark"])
                require(set(prev) <= {"159915.SZ"} and
                        prev.get("159915.SZ",0)*(mark-old_mark) == D(diag[m]["parts"]["inventory"]),
                        "Old position revaluation")
                row[m+"_shares"] = current[m]["inventory"].get("159915.SZ", 0)
                for field in ("rounds","buying_power","pending","unannounced","marked_pending"):
                    row[m+"_"+field] = current[m][field]
            require(total == D(current["factor"]["equity"])-D(current["residual"]["equity"]),
                    "Rolling account difference")
            daily.append(row)
            details.extend(pairs)
            print(day, *(f"{row[k]:.2f}" for k in (*CATEGORIES,"delta","cumulative")))
    for name, rows in (("daily",daily), ("rounds",details), ("inputs",inputs)):
        csv_file(folder/(name+".csv"), rows)
    if fixed:
        sales_report(fixed, folder, data)
    print(folder, "source SHA-256", sha(folder/"summary.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--fixed")
    args = parser.parse_args()
    report(args.run_id, args.fixed)
