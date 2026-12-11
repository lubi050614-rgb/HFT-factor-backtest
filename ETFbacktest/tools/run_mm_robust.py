"""Paired historical FIFO ETF backtest with a chronological parameter freeze."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from decimal import Decimal
import json
from math import sqrt
from pathlib import Path
from statistics import fmean, stdev

from hft_platform.arr_mc import NS, SymmetricMM, _AlignedSession, order_qty
from hft_platform.data import load_day
from hft_platform.ledger import Portfolio
from hft_platform.mm_strategy import ASOFIMM
from hft_platform.runner import read
from experiment_arr_mc import verified_dates

SYMBOLS = "159967.SZ,159792.SZ,159567.SZ,159992.SZ,159941.SZ,159509.SZ"
GRID = {name: dict(skew_ticks=s, imb_threshold=i, ofi_threshold=o)
        for name, s, i, o in (("tight", 1., .50, .35), ("medium", 1., .65, .50),
                              ("strong_skew", 2., .60, .45))}
CASH = 5_000_000
PERIOD = 15*NS
FEED = 1_000_000
EXECUTION = dict(model="historical_fifo", entry_latency_ns=2_000_000,
                 resp_latency_ns=2_000_000, equity_grid_ns=PERIOD)
METRICS = ("net", "gross", "discounted", "fills", "turnover", "max_abs_net_inventory",
           "ofi_cancels", "skew_cancels", "age_cancels", "quotes_sent")


def simulate(events, history, rule, risk, qty, mode):
    cap = 5*qty
    if mode == "baseline_sym":
        strategy = SymmetricMM(qty, cap, cap, 0, rule["tick"])
    else:
        strategy = ASOFIMM(qty, cap, cap, rule["tick"], ofi_enabled=mode != "as_only",
                           **GRID.get(mode, {}))
    p = Portfolio(CASH)
    p.inventory["BUY", "YD"] = cap
    session = _AlignedSession(events, p, strategy, rule, EXECUTION,
                             dict(risk, max_position=max(risk["max_position"], 2*cap+1)),
                             history=history).run()
    net = p.cash-CASH+(p.position-cap)*Decimal(str(session.mark))
    turnover = sum((Decimal(t["value_exact"]) for t in session.trades), Decimal(0))
    gross = net+p.fees["commission"]
    assert net == gross-turnover*Decimal(".00006")
    inv = peak = 0
    for t in session.trades:
        inv += t["qty"] if t["side"] == "BUY" else -t["qty"]
        peak = max(peak, abs(inv))
    assert peak <= cap
    row = dict(net=float(net), gross=float(gross), discounted=float(gross-turnover*Decimal(".00002")),
               turnover=float(turnover), gross_exact=str(gross), turnover_exact=str(turnover),
               fills=len(session.trades), max_abs_net_inventory=peak,
               quotes_sent=len(session.orders), qty=qty)
    for field in ("ofi_cancels", "skew_cancels", "age_cancels"):
        row[field] = getattr(strategy, field, 0)
    row["path"] = {r["ts"]: r["cash"]-CASH+(r["position"]-cap)*r["mark"] for r in session.curve}
    return row


def run_day(job):
    symbol, day, modes, args, rule, risk = job
    folder = (args.split_root/symbol/day).resolve()
    cfg = dict(instrument=symbol, exchange="SZSE", raw_path_template=str(folder),
               cache_dir=str(args.cache_dir.resolve()), feed_latency_ns=FEED)
    events, stats = load_day(cfg, folder, date.fromisoformat(day).isoformat(), fifo=True)
    history = stats.pop("_fifo")[0]
    first = min((e for e in events if e.kind == "quote" and not e.invalid), key=lambda e: e.local)
    qty = order_qty((first.value[0][0][0]+first.value[1][0][0])/2)
    rows = {m: simulate(events, history, rule, risk, qty, m) for m in modes}
    print(symbol, day, flush=True)
    return symbol, day, rows


def drawdown(values):
    peak = loss = 0.
    for x in values:
        peak = max(peak, x)
        loss = max(loss, peak-x)
    return loss


def combine(rows):
    row = {k: fmean(r[k] for r in rows) for k in METRICS}
    # Align local grid marks, carrying forward each sleeve's final mark.
    updates = sorted((ts, i, v) for i, r in enumerate(rows) for ts, v in r["path"].items())
    current = [0.]*len(rows)
    path = {}
    for ts, i, v in updates:
        current[i] = v
        path[ts] = fmean(current)
    row["path"] = path
    return row


def metrics(rows):
    pnl = [r["net"] for r in rows]
    sd = stdev(pnl) if len(rows) > 1 else 0
    total = 0.
    closes = []
    for x in pnl:
        total += x
        closes.append(total)
    return dict({k: fmean(r[k] for r in rows) for k in METRICS},
                sharpe=fmean(pnl)/sd*sqrt(252) if sd else None,
                positive=sum(x > 0 for x in pnl), days=len(rows),
                worst_day_loss=max(0., -min(pnl)),
                intraday_dd=max(drawdown(r["path"].values()) for r in rows),
                cumulative_dd=drawdown(closes))


def best(scores):
    def key(name):
        s = scores[name]
        return (s["sharpe"] if s["sharpe"] is not None else float("-inf"), s["net"])
    return max(GRID, key=key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("split-root", "data/etf_split"), ("cache-dir", ".cache/mm_robust_days"),
                          ("output", "outputs/mm_robust_report.json"), ("report", "outputs/mm_robust_report.md")):
        parser.add_argument("--"+name, type=Path, default=Path(default))
    parser.add_argument("--symbols", default=SYMBOLS)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--train-days", type=int, default=8)
    parser.add_argument("--limit-days", type=int)
    args = parser.parse_args()
    syms = args.symbols.split(",")
    dates = sorted(set.intersection(*(verified_dates(args.split_root/s) for s in syms)))[:args.limit_days]
    train, test = dates[:args.train_days], dates[args.train_days:]
    if not train or not test or args.train_days < 1:
        parser.error("both train and holdout must contain verified common dates")
    config = Path(__file__).resolve().parents[1]/"configs"
    rule = dict(next(r for r in read(config/"rules/instruments.yaml") if r["symbol"] == "159915.SZ"),
                commission=.00006, minimum=0, t_plus=0)
    risk = read(config/"risk/default.yaml")
    daily = {s: {} for s in syms}
    scores = {}
    picks = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for phase in (train, test):
            jobs = []
            for s in syms:
                modes = list(GRID) if phase is train else list(dict.fromkeys((picks[s], picks["portfolio"])))
                jobs.extend((s, d, ["baseline_sym", "as_only", *modes], args, rule, risk) for d in phase)
            for s, d, rows in pool.map(run_day, jobs):
                daily[s][d] = rows
            if phase is train:
                for s in [*syms, "portfolio"]:
                    scores[s] = {}
                    for m in GRID:
                        rows = [daily[s][d][m] if s != "portfolio" else
                                combine([daily[k][d][m] for k in syms]) for d in train]
                        scores[s][m] = metrics(rows)
                    picks[s] = best(scores[s])
    summary = {}
    for s in [*syms, "portfolio"]:
        summary[s] = {}
        for mode in ("baseline_sym", "as_only", "as_ofi", "as_ofi_global"):
            def row(k, d):
                m = picks[k] if mode == "as_ofi" else picks["portfolio"] if mode == "as_ofi_global" else mode
                return daily[k][d][m]
            rows = [row(s, d) if s != "portfolio" else combine([row(k, d) for k in syms]) for d in dates]
            summary[s][mode] = {p: metrics(part) for p, part in
                                (("train", rows[:len(train)]), ("test", rows[len(train):]), ("full", rows))}
    for days in daily.values():
        for modes in days.values():
            for r in modes.values():
                r["intraday_dd"] = drawdown(r.pop("path").values())
    report = dict(train=train, test=test, execution=dict(EXECUTION, feed_latency_ns=FEED),
                  grid=GRID, selected=picks, train_scores=scores, summary=summary, daily=daily,
                  fees=dict(net=.00006, discounted=.00002, gross=0., minimum=0),
                  initial_cash=CASH, inventory_cap_in_quotes=5, t_plus=rule["t_plus"],
                  lot=rule["lot"], tick=rule["tick"], risk=risk)
    lines = ["# Paired historical FIFO market making", "", "Training dates " + ", ".join(train),
             "", "Holdout dates " + ", ".join(test), "",
             "Daily-reset CNY PnL excludes base inventory drift. Gross, discounted and net use 0, 0.2 and 0.6 bps per side. "
             "Portfolio rows average simultaneous equal-weight sleeves. Sharpe uses sample daily SD and 252 days. "
             "Selection ranks defined training Sharpes first, then mean net PnL, then grid order.",
             "", "All variants use 1 ms feed, 2 ms entry and 2 ms response latency, a 20,000 CNY quote sized at the first valid local midpoint, a five-quote inventory cap and T+0 accounting. "
             "The original SymmetricMM waits until a subsequent 15 s timer to replace a quote when its cancellation is acknowledged after the refresh timestamp. "
             "DD columns show worst intraday drawdown on the 15 s grid and drawdown of cumulative daily closing PnL. "
             "Activity columns are daily means, including the daily maximum absolute inventory in shares.",
             "", "## Frozen configurations", "", *[f"- {k} — {v}" for k, v in picks.items()]]
    for s, modes in summary.items():
        lines += ["", "## "+s, "", "|Strategy|Period|Net|Gross|Discounted|Sharpe|Positive|Worst day loss|Intraday DD|Cumulative DD|Fills|Turnover|Peak inventory|OFI cancels|Skew cancels|Age cancels|Quotes|",
                  "|"+"---|"*17]
        for m, periods in modes.items():
            for period, v in periods.items():
                cols = [m, period, *[f"{v[k]:.2f}" for k in ("net", "gross", "discounted")],
                        f"{v['sharpe']:.2f}" if v["sharpe"] is not None else "n/a",
                        f"{v['positive']}/{v['days']}"]
                cols.extend(f"{v[k]:.2f}" for k in ("worst_day_loss", "intraday_dd", "cumulative_dd", *METRICS[3:]))
                lines.append("|"+"|".join(cols)+"|")
    for path in (args.output, args.report):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    args.report.write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()

