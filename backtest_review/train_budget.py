"""A frozen two-arm, two-window training pilot. All P&L includes open obligations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from decimal import Decimal as D
import json
from multiprocessing import get_context
from pathlib import Path
import re
from time import monotonic
from zipfile import ZipFile, ZIP_DEFLATED

from arbbench.protocol import BT, ROOT, RESULT, guard, record, sha
from backtest_review import train_gate, nas_check, crossday

WINDOWS = (("20260702","20260703","20260706","20260707","20260708"),
           ("20260803","20260804","20260805","20260806","20260807"))
DAYS = sum(WINDOWS, ())
CAPITAL = 10_000_000
ARMS = ("residual","budget")


def admission(path, source):
    known, failed = train_gate.recovery()
    gate = json.loads(path.read_text(encoding="utf8"))
    if (gate["run_id"] != source or gate["archive_sha"] != sha(train_gate.MANIFEST)
            or set(gate["days"]) != set(train_gate.DAYS)):
        raise ValueError("Wrong training receipt")
    for day in DAYS:
        row = gate["days"][day]
        if (day in failed or known[day]["halted"] or row["status"] != "verified"
                or row["sha256"] != known[day]["sha256"] or row["rows"] != known[day]["rows"]):
            raise ValueError(f"Not admitted {day}")
        m = row["replay"]
        if not (m["symbol"] == nas_check.SYMBOL and m["bbo_checked"] == m["bbo_matched"] > 0
                and m["trades"] == m["engine_trades"] > 0 and m["source_volume"] == m["engine_volume"] > 0):
            raise ValueError("Replay drift")
    return gate


def pack(path, source):
    if not re.fullmatch("admit_[0-9a-f]{12}", source):
        raise ValueError("Expected admission run ID")
    record("budget_receipt", "panel", train_gate.DAYS, source=source)
    receipt = ROOT/"outputs"/source/"summary.json"
    admission(receipt, source)
    train_gate.pack(path)
    with ZipFile(path, "a", compression=ZIP_DEFLATED) as z:
        for module in ("train_budget", "exit_budget"):
            name = f"backtest_review/{module}.py"
            z.write(ROOT/name, name)
        z.writestr("receipt.json", json.dumps(dict(source=source, digest=sha(receipt))))


def run_window(base, days, known, output, save):
    from arbbench.panel import CAL, ETF
    from backtest_review import replay_stages as stages
    from backtest_review.exit_budget import Experiment
    from hft_platform.arb import MultiAssetPortfolio
    from hft_platform.arb.runner import _calendar
    from hft_platform.arb.analytics import _analyze
    guard("panel", days)
    schedule = [date.fromisoformat(d) for d in days]
    due = _calendar(CAL, schedule)
    if any(due(d,1) != n for d,n in zip(schedule, schedule[1:])):
        raise ValueError("Non-contiguous trading window")
    accounts = {k:MultiAssetPortfolio(CAPITAL) for k in ARMS}
    daily = {k:[] for k in ARMS}
    logs = {k:[] for k in ARMS}
    start = monotonic()
    for day in days:
        before = accounts
        train_gate.copy_day(base, day, known[day])
        exp = Experiment(known[day])
        with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as worker:
            accounts, journal, rows, hashes, diag = worker.submit(
                stages.run_day, day, accounts, daily, start, experiment=exp).result()
        if any(known[day]["sha256"][k] != v for k,v in hashes.items()):
            raise ArithmeticError("Input drift")
        for k in ARMS:
            p = accounts[k]
            orders, fills, events, meta = journal[k]
            trades = _analyze(orders, fills, events, ETF, p, p.last_marks, D(0), meta)
            if len(trades) != rows[k]["rounds"] or rows[k]["shortfall"] or rows[k]["stale_marks"]:
                raise ArithmeticError((day,k,"Accounting or risk failure"))
            diag[k]["parts"] = crossday.attribute(before[k], p, trades, rows[k]["pnl"])
            diag[k]["trades"] = trades
            diag[k]["etf_mark"] = p.last_marks[ETF]
            logs[k].append(journal[k])
            daily[k].append(rows[k])
        output[day] = dict(daily=rows, diagnostics=diag)
        save()
    for k,p in accounts.items():
        net = D(0)
        for orders, fills, events, meta in logs[k]:
            trades = _analyze(orders, fills, events, ETF, p, p.last_marks, D(0), meta)
            if len(trades) != len(meta):
                raise ArithmeticError("Lost rounds")
            net += sum(t["net_pnl"] for t in trades)
        if net != daily[k][-1]["equity"] - CAPITAL:
            raise ArithmeticError((k, "Window reconciliation", net))
        output[days[-1]]["diagnostics"][k]["reconciled_window"] = net


def remote(tag, workspace):
    base,dest = train_gate.start(tag,"budget",workspace)
    receipt = json.loads((ROOT/"receipt.json").read_text())
    source = receipt["source"]
    path = workspace/"outputs"/source/"summary.json"
    if sha(path) != receipt["digest"]:
        raise ValueError("Different gate result")
    gate = admission(path,source)
    if gate["metadata"] != train_gate.metadata(base):
        raise ValueError("Metadata changed")
    known,_ = train_gate.recovery()
    record("exit_budget_pilot","panel",DAYS,source=source,windows=WINDOWS,run_id=tag)
    (dest/"access.jsonl").write_bytes((RESULT/"access.jsonl").read_bytes())
    files = [*sorted((BT/"src/hft_platform/arb").glob("*.py")), BT/"configs/runs/arb_159915.yaml",
             *sorted((ROOT/"backtest_review").glob("*.py")), *sorted((ROOT/"arbbench").glob("*.py"))]
    result = dict(run_id=tag, receipt=receipt, windows=WINDOWS, capital=CAPITAL, complete=False,
                  code={str(p.relative_to(ROOT)):sha(p) for p in files}, days={})
    def save():
        tmp = dest/"summary.part"
        tmp.write_text(json.dumps(result, default=str, indent=2))
        tmp.replace(dest/"summary.json")
    save()
    for days in WINDOWS:
        run_window(base, days, known, result["days"], save)
        save()
    result["complete"] = True
    save()
    (dest/"report.md").write_text("# Exit budget pilot\n\nAll four rolling accounts reconciled.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote", help=argparse.SUPPRESS)
    parser.add_argument("--workspace", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--source")
    args = parser.parse_args()
    if args.remote:
        remote(args.remote, args.workspace)
    elif args.source:
        folder, tag = nas_check.dispatch_job("etf-srv", None, "budget", "train_budget",
                                             lambda path:pack(path,args.source))
        result = json.loads((folder/"summary.json").read_text())
        if not result["complete"] or result["run_id"] != tag or set(result["days"]) != set(DAYS):
            raise ValueError("Incomplete experiment")
        print("Verified", tag, len(DAYS), "trading days")
    else:
        parser.error("Supply --source admit_<run ID>")
