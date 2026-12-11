"""Paired L3 ASOFIMM ablation on the Task 1 universe and chronological split."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
import json
from pathlib import Path
from statistics import fmean

from experiment_arr_mc import verified_dates
from run_mm_robust import CASH, EXECUTION, FEED
from run_mm_stress import PROFILES
from scan_l3_universe import FEES, TIGHT, metrics, score
from hft_platform.arr_mc import _AlignedSession, order_qty, spearman
from hft_platform.data import load_day
from hft_platform.fifo import build_l3_market_events
from hft_platform.ledger import Portfolio
from hft_platform.mm_strategy import ASOFIMM
from hft_platform.runner import read

VARIANTS = {
    "v1_as_ofi": dict(tfi_enabled=False, l5_enabled=False),
    "v2_tfi": dict(tfi_enabled=True, l5_enabled=False),
    "v2_l5": dict(tfi_enabled=False, l5_enabled=True),
    "v2_full": dict(tfi_enabled=True, l5_enabled=True),
}
CANCELS = ("ofi_cancels", "tfi_cancels", "l5_cancels")
ROOT = Path(__file__).resolve().parents[1]


def simulate(events, history, qty, rule, risk, execution, name):
    cap = 5 * qty
    strategy = ASOFIMM(qty, cap, cap, rule["tick"], **TIGHT, **VARIANTS[name])
    portfolio = Portfolio(CASH)
    portfolio.inventory["BUY", "YD"] = cap
    session = _AlignedSession(events, portfolio, strategy, rule, execution,
                              dict(risk, max_position=max(risk["max_position"], 2*cap+1)),
                              history=history).run()
    net = portfolio.cash - CASH + (portfolio.position-cap)*Decimal(str(session.mark))
    turnover = sum((Decimal(t["value_exact"]) for t in session.trades), Decimal(0))
    gross = net + portfolio.fees["commission"]
    if gross - net != turnover * Decimal(".00006"):
        raise ArithmeticError("Fill turnover and ledger fees disagree")
    return dict(net_pnl=float(net), gross_pnl=float(gross),
                discounted_pnl=float(gross-turnover*Decimal(".00002")),
                turnover=float(turnover), fills=len(session.trades), qty=qty,
                **{key: getattr(strategy, key) for key in CANCELS})


def run_day(job):
    symbol, day, rule, risk, profile, variants = job
    folder = ROOT/"data/etf_split"/symbol/day
    cfg = dict(instrument=symbol, exchange="SZSE", raw_path_template=str(folder),
               cache_dir=str(ROOT/".cache/l3_universe_days"), feed_latency_ns=FEED,
               price_special_orders=True)
    snapshots, stats = load_day(cfg, folder, day, fifo=True)
    history = stats.pop("_fifo")[0]
    del snapshots, stats
    feed, entry, resp = PROFILES[profile]
    # The builder stamps every local event at exch + feed for this profile.
    events = build_l3_market_events(history, feed_latency_ns=feed, price_special_orders=True)
    first = next(e.value for e in events if e.kind == "quote")
    qty = order_qty((first[0][0][0] + first[1][0][0]) / 2)
    execution = dict(EXECUTION, entry_latency_ns=entry, resp_latency_ns=resp, price_special_orders=True)
    rows = {v: simulate(events, history, qty, rule, risk, execution, v) for v in variants}
    return symbol, day, rows


def train_selection(daily, train, variant):
    scores = {s: metrics([days[d][variant]["net_pnl"] for d in train]) for s, days in daily.items()}
    ranked = sorted(scores, key=lambda s: (-score(scores[s]), -scores[s]["mean"], s))
    sleeves = {"All-25": sorted(ranked), **{f"Top-{k}": ranked[:k] for k in (8, 5, 3)},
               "Train-Positive": [s for s in ranked if scores[s]["mean"] > 0]}
    return scores, sleeves


def portfolio(daily, members, dates, variant):
    if not members:
        return None
    rows = [[daily[s][d][variant] for s in members] for d in dates]
    fees = {bps: metrics([fmean(r[key] for r in day) for day in rows])
            for bps, key in zip(("0.0", "0.2", "0.6"), FEES, strict=True)}
    return dict(fees=fees, mean_daily_fills=fmean(sum(r["fills"] for r in day) for day in rows),
                **{k: sum(r[k] for day in rows for r in day) for k in CANCELS})


def markdown(report):
    def fmt(x):
        return "n/a" if x is None else f"{x:,.2f}"

    lines = ["# ASOFIMM v2 paired ablation", "", "Train " + ", ".join(report["train"]),
             "", "Holdout " + ", ".join(report["holdout"]), "",
             "U1-priced historical FIFO, CNY 20,000 per quote, five-quote inventory cap. "
             "Each variant freezes sleeves by train Sharpe at 0.6 bps, then mean net PnL and symbol. "
             "Train-Positive requires positive mean net PnL. PnL sums equal-weight daily means in CNY. "
             "Sharpe annualizes daily PnL with sample SD and 252 days. Fills/day sums fills across members. "
             "Cancel counts are holdout totals with exclusive attribution in OFI, TFI, L5 priority order.", "",
             "|Variant|Train/holdout Sharpe rho|ETF pairs|", "|---|---:|---:|"]
    for name, result in report["variants"].items():
        rho = result["sharpe_spearman"]
        lines.append(f"|{name}|{rho:.4f}|{result['spearman_pairs']}|" if rho is not None else
                     f"|{name}|n/a|{result['spearman_pairs']}|")
    for profile, title in (("L2_base", "L2 base (1/2/2 ms)"), ("L4_slow", "L4 slow (5/10/10 ms)")):
        lines += ["", f"## {title}", "",
                  "|Variant|Sleeve|ETFs|0 bps PnL|Sharpe|0.2 bps PnL|Sharpe|0.6 bps PnL|Sharpe|Fills/day|OFI cancels|TFI cancels|L5 cancels|",
                  "|" + "---|"*13]
        for name, result in report["variants"].items():
            for sleeve, row in result[profile].items():
                cells = [name, sleeve, len(result["sleeves"][sleeve])]
                if row:
                    cells.extend(fmt(m[k]) for m in row["fees"].values() for k in ("pnl", "sharpe"))
                    cells.extend([fmt(row["mean_daily_fills"]), *(row[k] for k in CANCELS)])
                else:
                    cells.extend(["n/a"] * 10)
                lines.append("|" + "|".join(map(str, cells)) + "|")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    split = ROOT/"data/etf_split"
    symbols = sorted(p.name for p in split.glob("*.SZ") if p.is_dir())
    dates = sorted(set.intersection(*(verified_dates(split/s) for s in symbols))) if symbols else []
    if len(symbols) != 25 or len(dates) != 17:
        parser.error("Expected 25 ETFs and 17 common verified dates")
    train, test = dates[:8], dates[8:]
    config = ROOT/"configs"
    rule = dict(next(r for r in read(config/"rules/instruments.yaml") if r["symbol"] == "159915.SZ"),
                commission=.00006, minimum=0, t_plus=0)
    risk = read(config/"risk/default.yaml")
    daily = {s: {} for s in symbols}
    slow = {}
    results = {}

    def collect(pool, dest, jobs):
        for n, (s, d, rows) in enumerate(pool.map(run_day, jobs), 1):
            dest.setdefault(s, {})[d] = rows
            if n % 10 == 0 or n == len(jobs):
                print(f"{jobs[0][4]} {jobs[0][1]}..{jobs[-1][1]} {n}/{len(jobs)}", flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for phase in (train, test):
            collect(pool, daily, [(s, d, rule, risk, "L2_base", tuple(VARIANTS)) for d in phase for s in symbols])
            if phase == train:
                for v in VARIANTS:
                    scores, sleeves = train_selection(daily, train, v)
                    results[v] = dict(train_scores=scores, sleeves=sleeves)
        jobs = []
        for d in test:
            for s in symbols:
                variants = [v for v in VARIANTS if s in results[v]["sleeves"]["Top-8"]]
                if variants:
                    jobs.append((s, d, rule, risk, "L4_slow", variants))
        collect(pool, slow, jobs)

    for v, result in results.items():
        hold = {s: metrics([daily[s][d][v]["net_pnl"] for d in test]) for s in symbols}
        pairs = [(result["train_scores"][s]["sharpe"], hold[s]["sharpe"]) for s in symbols]
        pairs = [pair for pair in pairs if None not in pair]
        sleeves = result["sleeves"]
        result.update(holdout_scores=hold, sharpe_spearman=spearman(*zip(*pairs)) if len(pairs)>1 else None,
                      spearman_pairs=len(pairs), L2_base={k: portfolio(daily, m, test, v) for k, m in sleeves.items()},
                      L4_slow={"Top-8": portfolio(slow, sleeves["Top-8"], test, v)})
    report = dict(train=train, holdout=test, variants=results, daily=daily, slow_daily=slow,
                  price_special_orders=True, profiles_ns={k: PROFILES[k] for k in ("L2_base", "L4_slow")},
                  parameters=dict(**TIGHT, tfi_half_life_ns=2_000_000_000, tfi_threshold=.65,
                                  tfi_min_vol="qty", l5_threshold=.55, variants=VARIANTS))
    path = ROOT/"outputs/mm_v2_ablation_report"
    path.parent.mkdir(exist_ok=True)
    path.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    path.with_suffix(".md").write_text(markdown(report), encoding="utf-8")


if __name__ == "__main__":
    main()
