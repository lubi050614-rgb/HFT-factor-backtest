"""Reproduce the two frozen review windows using verified server-side inputs."""
import argparse
from collections import Counter
from decimal import Decimal as D
import json
import os
from pathlib import Path
import re
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

from arbbench.protocol import AF, BT, ROOT, RESULT, guard, record, sha
from backtest_review import nas_check

SOURCES = {"june": "arb_june_1215", "september": "arb_sep_1215"}
LOCK = ".local_out/explore/holdout_locks.jsonl"
SUITE = Path(__file__).parent


def reference(window, name):
    return SUITE / SOURCES[window] / window / (name + ".json")


def pack(path):
    nas_check.pack(path)
    with ZipFile(path, "a", compression=ZIP_DEFLATED) as z:
        for folder, names in [
            ("arbbench", "audit grid panel panel_run sell sell_report"),
            ("microbench", "factors execution"),
            ("taskbench", "tasks split"),
            ("backtest_review", "replay_stages verify_cash crossday nas_check")]:
            for name in names.split():
                src = ROOT / folder / (name + ".py")
                if src.relative_to(ROOT).as_posix() not in z.namelist():
                    z.write(src, src.relative_to(ROOT).as_posix())
        for window in SOURCES:
            for name in ("inputs", "summary"):
                src = reference(window, name)
                z.write(src, src.relative_to(ROOT).as_posix())


def merge_locks(base):
    logs = [base / tag / "hft-autofactor" / LOCK
            for tag in (*SOURCES.values(), "arb_recover_1215", "arb_1215_1706")]
    for root in [Path.home() / "projects/hft-autofactor", Path.home() / "projects/ETF/hft-autofactor"]:
        logs.extend(p for p in root.glob(".local_out*/explore/holdout_locks.jsonl")
                    if "daily" not in p.parent.parent.name)
    blocked = set()
    for log in logs:
        for line in log.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                dates = json.loads(line)["holdout_dates"]
                if not isinstance(dates, list):
                    raise ValueError("Invalid lock")
                for value in dates:
                    day = str(value).replace("-", "")
                    if not re.fullmatch(r"\d{8}", day):
                        raise ValueError("Invalid lock date")
                    blocked.add(day)
    target = AF / ".local_out_server/explore/holdout_locks.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"holdout_dates": sorted(blocked)}) + "\n", encoding="utf8")
    return len(logs)


def copy_input(old, target, expected=None):
    src = old / target.relative_to(ROOT)
    if src.resolve(strict=True) != old / target.relative_to(ROOT):
        raise ValueError(f"Unexpected input link {src}")
    digest = sha(src)
    if expected is not None and digest != expected:
        raise ValueError(f"Baseline changed {src}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        shutil.copyfile(src, target)
    if sha(target) != digest:
        raise ValueError(f"Conflicting input {target}")
    return digest


def stage(window, base):
    from arbbench.panel import CAL, PCF, META, STORE, ETF
    from backtest_review.replay_stages import WINDOWS, prepare
    days = guard("panel", WINDOWS[window])
    if any(day >= "20260915" for day in days):
        raise ValueError("Outside development period")
    old = base / SOURCES[window]
    frozen = json.loads(reference(window, "inputs").read_text(encoding="utf8"))
    if set(frozen) != {*days, "calendar", "strategy"}:
        raise ValueError("Date list changed")
    strategy = BT / "configs/runs/arb_159915.yaml"
    if sha(strategy) != frozen["strategy"]:
        # Git on Windows may have checked out the archived LF file as CRLF.
        import hashlib
        lf = strategy.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(lf).hexdigest() != frozen["strategy"]:
            raise ValueError("Strategy changed")
        strategy.write_bytes(lf)
    checks = {"calendar": copy_input(old, CAL, frozen["calendar"]), "strategy": sha(strategy)}
    for target in [PCF / "etf_cash_components_2026.parquet", PCF / "etf_components_2026.parquet",
                   META / "instrument_stock_2026.parquet"]:
        checks[target.name] = copy_input(old, target)
    for day in days:
        checked = STORE / ETF / day / "checked.json"
        checks[day] = {"checked.json": copy_input(old, checked)}
        folder = STORE / "p0_1" / ETF / day
        required = {"etf_order.parquet", "etf_trade.parquet", "basket_quotes.parquet", "pcf.json"}
        if set(frozen[day]) != required:
            raise ValueError("Incomplete input manifest")
        # The June rerun linked the original 1706 cache. Admit only that exact source.
        feed_base = base / "arb_1215_1706" if window == "june" else old
        checks[day]["feed_run"] = feed_base.name
        for name in sorted(required | {"manifest.json"}):
            checks[day][name] = copy_input(feed_base, folder / name, frozen[day].get(name))
        prepare(day)  # Original field-level checks and independent PCF reconstruction.
        print("verified", day, flush=True)
    return checks


def attribute(before, after, rows, pnl):
    """Old inventory, old obligations and today's marked rounds are disjoint."""
    marks = after.last_marks
    inventory = sum((bucket.total() * (marks[s] - before.last_marks[s])
                     for s, bucket in before.positions.items() if bucket.total()), D(0))
    change = Counter()
    for prior, now in zip(before.pending_settlements,
                          after.pending_settlements[:len(before.pending_settlements)], strict=True):
        if prior.settlement_id != now.settlement_id or prior.cr_id != now.cr_id:
            raise ArithmeticError("Settlement order changed")
        if not prior.settled:
            change[now.kind] += now.signed_value(marks) - prior.signed_value(before.last_marks)
    current = sum((r["net_pnl"] for r in rows), D(0))
    parts = dict(inventory=inventory, announced=change.pop("CASH_COMPONENT_DIFF", D(0)),
                 substitutions=sum(change.values(), D(0)), new_rounds=current)
    if sum(parts.values()) != pnl:
        raise ArithmeticError((parts, pnl))
    return parts


def observe(day, before, after, logs, daily, diag):
    from hft_platform.arb.analytics import _analyze
    from arbbench.panel import ETF
    for mode, details in diag.items():
        account = after[mode]
        orders, fills, events, meta = logs[mode]
        rows = _analyze(orders, fills, events, ETF, account, account.last_marks, D(0), meta)
        details["parts"] = attribute(before[mode], account, rows, daily[mode]["pnl"])
        details["rounds"] = rows
        details["closing_mark"] = account.last_marks[ETF]
        details["etf_fills"] = [dict(tag=f["tag"], side=f["side"], qty=f["qty"], value=f["value"])
                                for f in fills if f["symbol"] == ETF]


def remote(tag, workspace):
    from backtest_review import replay_stages as stages
    from arbbench.grid import write
    base = Path.home() / "projects/ETFbacktest/.tmp_disk"
    if (not re.fullmatch(r"cross_[a-f0-9]{12}", tag) or ROOT != base / tag
            or not os.path.ismount("/mnt/nas") or workspace != Path("/mnt/nas") / Path.home().name / "etf_workspace"):
        raise ValueError("Expected isolated dispatch and NAS mount")
    dest = workspace / "outputs" / tag
    dest.mkdir(exist_ok=False)
    result = dict(run_id=tag, lock_files=merge_locks(base), windows={})
    days = sum(stages.WINDOWS.values(), ())
    record("crossday_preflight", "panel", days, run_id=tag, sources=SOURCES)
    shutil.copyfile(RESULT / "access.jsonl", dest / "access.jsonl")
    for window in SOURCES:
        checks = stage(window, base)
        result["windows"][window] = dict(checks=checks, diagnostics={})
    write(dest / "preflight.json", result)
    for window, row in result["windows"].items():
        def capture(day, *args):
            observe(day, *args)
            row["diagnostics"][day] = args[-1]
        stages.run(window, capture)
        for name, prefix in [("inputs","inputs"), ("summary","final")]:
            actual = json.loads((SUITE / f"{prefix}_{window}.json").read_text(encoding="utf8"))
            row[name] = actual
            row[name+"_match"] = actual == json.loads(reference(window,name).read_text(encoding="utf8"))
        print(window, row["inputs_match"], row["summary_match"], flush=True)
        write(dest / "summary.json", result)
        shutil.copyfile(RESULT / "access.jsonl", dest / "access.jsonl")
    report = ["# 159915.SZ rolling accounts", ""]
    for window, row in result["windows"].items():
        report.append(f"- {window} inputs matched {row['inputs_match']}, accounts matched {row['summary_match']}")
    (dest / "report.md").write_text("\n".join(report)+"\n", encoding="utf8")


def verify(dest, tag):
    from backtest_review.verify_results import WINDOWS
    guard("panel", sum(WINDOWS.values(), []))
    result = json.loads((dest / "summary.json").read_text(encoding="utf8"))
    if result["run_id"] != tag or set(result["windows"]) != set(SOURCES):
        raise ValueError("Unexpected run")
    for window, row in result["windows"].items():
        if set(row["diagnostics"]) != set(WINDOWS[window]):
            raise ValueError("Wrong diagnostic dates")
        for name in ("inputs", "summary"):
            if row[name] != json.loads(reference(window,name).read_text(encoding="utf8")):
                raise ValueError(f"{window} {name} drift in {dest}")
        for day in WINDOWS[window]:
            if any(row["checks"][day][k] != v for k, v in row["inputs"][day].items()):
                raise ValueError("Preflight drift")
        print(window, "matched", len(row["diagnostics"]), "days")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote", help=argparse.SUPPRESS)
    parser.add_argument("--workspace", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.remote:
        remote(args.remote, args.workspace)
    else:
        verify(*nas_check.dispatch_job("etf-srv", None, "cross", "crossday", pack))
