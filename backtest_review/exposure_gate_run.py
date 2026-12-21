"""Capped six-arm post-exit gate verification for 159915, July and August 2026."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import date
from decimal import Decimal as D
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from backtest_review.exposure_gate import ARM_CONFIG, ARMS, GateEntry
from backtest_review import account_run, direction_run as dr, nas_check, train_gate
from backtest_review import opportunity_run as op, phase_run as ph
from backtest_review.pilot_input import require
from arbbench.panel import CAL
from arbbench.protocol import RESULT, ROOT, record, sha


def pack(path):
    account_run.pack(path)
    with ZipFile(path, "a", compression=ZIP_DEFLATED) as bundle:
        for name in ("backtest_review/exposure_gate.py", "backtest_review/exposure_gate_run.py"):
            bundle.write(ROOT / name, name)


def training_days():
    days = sum(op.BLOCKS, ())
    require(len(op.BLOCKS) == 8 and all(op.BLOCKS) and len(days) == len(set(days)) == 32
            and all(d[:6] in ("202607", "202608") for d in days), "training calendar")
    return days


def run_day(base, day, accounts, prev, high, ref):
    require(day in training_days() and set(accounts) == set(ARMS), "day or accounts")
    folder, pcf = op.inputs(base, day)
    require(not (folder / "substitution_confirmations.json").exists(), "changed inputs")
    cfg = ph.panel_run.config(day)
    require(cfg.risk.max_unhedged_notional == 5_000_000
            and cfg.execution.equity_grid_ns == 10**9, "config")
    params = dict(cfg.strategy.params, min_premium_bps=1, min_discount_bps=1,
                  exit_mode="residual", rejection_retry_ns=5_000_000_000)
    due = ph._calendar(CAL, [date.fromisoformat(day)])
    before = deepcopy(accounts)
    extra = set().union(*(p.last_marks for p in accounts.values())) - set(pcf.all_symbols())
    sessions = []
    for arm in ARMS:
        p = accounts[arm]
        p.rollover_day()
        p.peak_cash_used = p.initial_cash - p.cash_available
        s = account_run.Session(
            [], pcf, p, ph.CreationRedemptionEngine(settlement_date=due), GateEntry(arm, params),
            ph.FeeSchedule(), ph.ArbRiskGuard(cfg.risk), etf_mode="l3_fifo",
            equity_grid_ns=cfg.execution.equity_grid_ns,
        )
        require(s.entry_latency_ns == 2_000_000, "latency")
        sessions.append(s)
    scan = account_run.Feed(sessions, params)
    for s in sessions:
        s.strategy.feed, s.strategy.session = scan, s
    ph.phase_stream.run(sessions, ph.phase_stream.stream(folder, pcf, extra), scan.deliver)

    data = {}
    for arm, s in zip(ARMS, sessions, strict=True):
        st = s.strategy
        require(not st.paused, "timer outstanding")
        now = ph.account(s, before[arm], prev[arm])
        d = now["daily"]
        prev[arm] = d["equity"]
        if arm == "base":
            require(json.loads(json.dumps(d, default=str)) == ref["daily"], "base daily")
            require(s.messages.hexdigest() == ref["orders_sha"] and
                    hashlib.sha256(repr(s.trades_log).encode()).hexdigest() == ref["fills_sha"],
                    "execution")
        opens = account_run.details(s, now["trades"])
        stats = st.stats
        if st.timed:
            require(stats["wait"] == stats["invalid"] + stats["declined"] + stats["gate_skip"]
                    + stats["sent"] and stats["sent"] == len(opens), "wake accounting")
        else:
            require(not stats["wait"], "unexpected delay")
        require(all(x["send"] - x["trigger"] == account_run.WAIT * st.timed for x in opens),
                "opening clock")
        draw = D(0)
        for sample in s.equity_curve:
            high[arm] = max(high[arm], sample["equity"])
            draw = max(draw, high[arm] - sample["equity"])
        p = s.portfolio
        pending = [i for i in p.pending_settlements if not i.settled
                   and i.announced_amount is None and i.kind.endswith("_CASH_SUB")]
        d.update(drawdown=draw, unconfirmed=len(pending),
                 reprice=sum(i.signed_value() - i.signed_value(p.last_marks) for i in pending))
        data[arm] = dict(daily=d, trades=now["trades"], stats=stats, opens=opens)
        st.session = st.feed = None
    return data


def block(base, days, dest):
    allowed = training_days()
    require(tuple(days) in op.BLOCKS and all(d in allowed for d in days), "training block")
    dates = [date.fromisoformat(day) for day in days]
    due = ph._calendar(CAL, dates)
    require(all(due(d, 1) == n for d, n in zip(dates, dates[1:])), "dates")
    original = dest.parent / dr.SOURCE / "summary.json"
    require(sha(original) == dr.EXPECTED, "receipt")
    refs = json.loads(original.read_text())["days"]
    accounts = {arm: ph.MultiAssetPortfolio(op.CAPITAL) for arm in ARMS}
    prev = dict.fromkeys(ARMS, D(op.CAPITAL))
    high = prev.copy()
    result = {}
    for day in days:
        rows = run_day(base, day, accounts, prev, high, refs[day]["arms"]["base"])
        result[day] = rows
        print(day, [len(r["opens"]) for r in rows.values()], flush=True)
    ph.finish_block(result, accounts)
    for day, rows in result.items():
        for r in rows.values():
            del r["trades"]
        ph.save(dest, day, rows)


def totals(data):
    days = training_days()
    require(set(data) == set(days) and all(set(data[d]) == set(ARMS) for d in days), "coverage")
    result = {}
    for arm in ARMS:
        rows = [data[day][arm]["daily"] for day in days]
        # A pending claim may carry through many closes in one independent block.
        ends = [data[b[-1]][arm]["daily"] for b in op.BLOCKS]
        pnl = sum(D(r["pnl"]) for r in rows)
        reprice = sum(D(r["reprice"]) for r in ends)
        result[arm] = dict(
            rounds=sum(r["rounds"] for r in rows), cr=sum(r["cr"] for r in rows),
            pnl=pnl, fees=sum(D(r["fees"]) for r in rows), reference_pnl=pnl + reprice,
            worst_day=min(D(r["pnl"]) for r in rows), drawdown=max(D(r["drawdown"]) for r in rows),
            cash_peak=max(D(r["cash_peak"]) for r in rows),
            rejections=sum(r["rejections"] for r in rows),
            risk_batches=sum(r["risk_batches"] for r in rows),
            eod_etf_days=sum(r["etf"] != 0 for r in rows),
            gate_skip=sum(data[d][arm]["stats"].get("gate_skip", 0) for d in days),
            unconfirmed=sum(r["unconfirmed"] for r in ends),
        )
    return result


def report(summary):
    columns = list(summary["base"])
    lines = [
        "# 159915 post-exit exposure gate", "",
        "32 matched trading days in July and August 2026 across 8 independent blocks. "
        "The unhedged limit is 5,000,000 CNY. Fresh entries wait 1 ms.",
        "",
        "Reference P&L adds block-end repricing to P&L. Unconfirmed claims are counted "
        "at block ends. Drawdown is the largest within-block decline.",
        "",
        "| arm | " + " | ".join(columns) + " |",
        "|---|" + "---:|" * len(columns),
    ]
    for arm in ARMS:
        values = [summary[arm][k] for k in columns]
        cells = [f"{v:,.2f}" if isinstance(v, D) else str(v) for v in values]
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def remote(tag, workspace):
    days = training_days()
    base, dest = train_gate.start(tag, "expgate", workspace)
    gate = workspace / "outputs" / ph.SOURCE / "summary.json"
    require(json.loads((ROOT / "receipt.json").read_text()) ==
            dict(source=ph.SOURCE, digest=sha(gate)), "receipt")
    require(ph.verify_gate(gate)["metadata"] == train_gate.metadata(base), "metadata")
    files = [*sorted((ph.BT / "src/hft_platform/arb").glob("*.py")),
             ph.BT / "configs/runs/arb_159915.yaml", *sorted(ph.SUITE.glob("*.py")),
             *sorted((ROOT / "arbbench").glob("*.py"))]
    code = {p.relative_to(ROOT).as_posix(): sha(p) for p in files}
    meta = dict(run_id=tag, code=code, source=dr.SOURCE, digest=dr.EXPECTED, trace=op.REF_SHA,
                protocol=sha(ROOT / account_run.PLAN), arms=ARMS, blocks=op.BLOCKS,
                wait=account_run.WAIT, arm_config=ARM_CONFIG)
    record("expgate", "panel", days, **meta)
    (dest / "access.jsonl").write_bytes((RESULT / "access.jsonl").read_bytes())
    with ProcessPoolExecutor(2, mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:
        jobs = [pool.submit(block, base, b, dest) for b in sorted(op.BLOCKS, key=len, reverse=True)]
        for job in as_completed(jobs):
            job.result()
    data = {d: json.loads((dest / (d + ".json")).read_text()) for d in sorted(days)}
    summary = totals(data)
    ph.save(dest, "summary", dict(**meta, days=data, totals=summary))
    (dest / "report.md").write_text(report(summary), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote")
    parser.add_argument("--workspace", type=Path)
    args = parser.parse_args()
    if args.remote:
        if args.workspace is None:
            parser.error("--remote requires --workspace")
        remote(args.remote, args.workspace)
    else:
        print(nas_check.dispatch_job("etf-srv", None, "expgate", "exposure_gate_run", pack))
