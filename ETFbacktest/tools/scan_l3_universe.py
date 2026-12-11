"""Compare frozen passive market makers on verified, common SZSE L3 days."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
import json
from math import isfinite, sqrt
from pathlib import Path
from statistics import fmean, stdev

from experiment_arr_mc import verified_dates
from run_mm_robust import CASH, EXECUTION, FEED
from hft_platform.arr_mc import SymmetricMM, _AlignedSession, order_qty, spearman
from hft_platform.data import load_day
from hft_platform.fifo import build_l3_market_events
from hft_platform.ledger import Portfolio
from hft_platform.mm_strategy import ASOFIMM
from hft_platform.runner import read

BASE = "baseline_sym"
AS = "as_ofi_tight"
TIGHT = dict(skew_ticks=1., imb_threshold=.50, ofi_threshold=.35)
FEES = ("gross_pnl", "discounted_pnl", "net_pnl")


def simulate(events, history, strategy, rule, risk, cap, pricing):
    portfolio = Portfolio(CASH)
    portfolio.inventory["BUY", "YD"] = cap
    session = _AlignedSession(events, portfolio, strategy, rule,
                              dict(EXECUTION, price_special_orders=pricing),
                              dict(risk, max_position=max(risk["max_position"], 2*cap+1)),
                              history=history).run()
    net = portfolio.cash - CASH + (portfolio.position-cap)*Decimal(str(session.mark))
    turnover = sum((Decimal(t["value_exact"]) for t in session.trades), Decimal(0))
    gross = net + portfolio.fees["commission"]
    if gross - net != turnover * Decimal(str(rule["commission"])):
        raise ArithmeticError("Fill turnover and ledger fees disagree")
    return dict(net_pnl=float(net), gross_pnl=float(gross),
                discounted_pnl=float(gross-turnover*Decimal(".00002")),
                turnover=float(turnover), fills=len(session.trades),
                ofi_cancels=getattr(strategy, "ofi_cancels", 0))


def run_day(job):
    symbol, day, args, rule, risk = job
    folder = (args.split_root/symbol/day).resolve()
    cfg = dict(exchange="SZSE", instrument=symbol, raw_path_template=str(folder),
               cache_dir=str(args.cache_dir.resolve()), feed_latency_ns=FEED,
               price_special_orders=args.price_special_orders)
    snapshots, stats = load_day(cfg, folder, day, fifo=True)
    history = stats.pop("_fifo")[0]
    del snapshots
    events = build_l3_market_events(history, feed_latency_ns=FEED,
                                    price_special_orders=args.price_special_orders)
    first = next(e for e in events if e.kind == "quote")
    qty = order_qty((first.value[0][0][0] + first.value[1][0][0])/2)
    cap = 5*qty
    strategies = {BASE: SymmetricMM(qty, cap, cap, 0, rule["tick"]),
                  AS: ASOFIMM(qty, cap, cap, rule["tick"], **TIGHT)}
    day_result = dict(qty=qty, special_snaps=stats["fifo_audit"].get("final_special_order", 0))
    for name, strategy in strategies.items():
        day_result[name] = simulate(events, history, strategy, rule, risk, cap, args.price_special_orders)
    print(symbol, day, flush=True)
    return symbol, day, day_result


def metrics(values):
    sd = stdev(values) if len(values) > 1 else 0
    return dict(pnl=sum(values), mean=fmean(values), sharpe=fmean(values)*sqrt(252)/sd if sd else None,
                positive_days=sum(x > 0 for x in values))


def score(m):
    return m["sharpe"] if m["sharpe"] is not None else float("-inf")


def select(daily, train):
    scores = {s: metrics([days[d][AS]["net_pnl"] for d in train]) for s, days in daily.items()}
    ranked = sorted(scores, key=lambda s: (-score(scores[s]), -scores[s]["mean"], s))
    return {f"All-{len(ranked)}": sorted(ranked), **{f"Top-{k}": ranked[:k] for k in (8, 5, 3)},
            "Train-Positive": [s for s in ranked if scores[s]["mean"] > 0]}


def summarize(daily, sleeves, train, test):
    portfolios = {}
    for name, members in sleeves.items():
        portfolios[name] = {mode: {fee: metrics([fmean(daily[s][d][mode][fee] for s in members)
                                                  for d in test]) if members else None for fee in FEES}
                            for mode in (AS, BASE)}
    leaders = []
    for s, days in daily.items():
        row = dict(symbol=s)
        for period, dates in (("train", train), ("holdout", test), ("full", train+test)):
            row[period] = metrics([days[d][AS]["net_pnl"] for d in dates])
        row.update(holdout_discounted=sum(days[d][AS]["discounted_pnl"] for d in test),
                   holdout_baseline=sum(days[d][BASE]["net_pnl"] for d in test),
                   holdout_fills_per_day=fmean(days[d][AS]["fills"] for d in test))
        leaders.append(row)
    leaders.sort(key=lambda r: (-r["holdout"]["pnl"], -score(r["holdout"]), r["symbol"]))
    pairs = [(r["train"]["sharpe"], r["holdout"]["sharpe"]) for r in leaders
             if all(r[p]["sharpe"] is not None for p in ("train", "holdout"))]
    rho = spearman(*zip(*pairs)) if len(pairs) >= 2 else None
    return dict(portfolios=portfolios, leaderboard=leaders, sharpe_spearman=rho, spearman_pairs=len(pairs))


def markdown(report):
    def fmt(x):
        return "n/a" if x is None else f"{x:,.2f}"

    def table(header, rows):
        return ["|"+"|".join(header)+"|", "|"+"---|"*len(header),
                *["|"+"|".join(map(str, row))+"|" for row in rows]]

    fee = report["fee_rate"]*10000
    lines = ["# SZSE L3 market-making scan", "", "Training days " + ", ".join(report["train"]),
             "", "Holdout days " + ", ".join(report["holdout"]), "",
             f"U1 pricing {report['price_special_orders']}. Each day starts with CNY 5M and five quotes of "
             "yesterday's inventory under the T+0 model. Daily PnL excludes the starting inventory's price change. "
             "The first delivered L3 midpoint sizes a CNY 20,000 quote in board lots. Both strategies use "
             "historical FIFO with 1/2/2 ms feed, entry and response latency. The symmetric baseline uses "
             "zero offset and a 15 s refresh. AS/OFI uses 1 tick skew and 0.50/0.35 imbalance and OFI thresholds.",
             "", "Sleeves freeze after training, ranked by annualized daily net PnL Sharpe, then mean net PnL, "
             "then symbol. Undefined Sharpes rank last. Portfolio PnL sums equal-weight daily means in CNY. "
             "Sharpe uses sample daily SD and 252 trading days.", "", "## Holdout portfolios", ""]
    rows = []
    for name, modes in report["portfolios"].items():
        for strategy, fees in modes.items():
            rows.append([name, len(report["sleeves"][name]), strategy,
                         *[fmt(fees[k]["pnl"] if fees[k] else None) for k in FEES],
                         fmt(fees["net_pnl"]["sharpe"] if fees["net_pnl"] else None)])
    lines += table(["Sleeve", "ETFs", "Strategy", "0 bps", "0.2 bps", f"{fee:g} bps", "Net Sharpe"], rows)
    lines += ["", "## ETF leaderboard", "",
              f"Train vs holdout Sharpe Spearman {fmt(report['sharpe_spearman'])} "
              f"across {report['spearman_pairs']} ETFs with both Sharpes defined.", ""]
    rows = [[r["symbol"], *[fmt(r[p][k]) for p in ("train", "holdout", "full") for k in ("pnl", "sharpe")],
             r["holdout"]["positive_days"], fmt(r["holdout_fills_per_day"]),
             fmt(r["holdout_discounted"]), fmt(r["holdout_baseline"])] for r in report["leaderboard"]]
    lines += table(["ETF", "Train net", "Train Sharpe", "Holdout net", "Holdout Sharpe", "Full net",
                    "Full Sharpe", "Holdout positive days", "Holdout fills/day", "Holdout 0.2 bps",
                    "Baseline holdout net"], rows)
    return "\n".join(lines)+"\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name, default in (("split-root", "data/etf_split"), ("cache-dir", ".cache/l3_universe_days"),
                          ("output", "outputs/l3_universe_25etf_report.json"),
                          ("report", "outputs/l3_universe_25etf_report.md")):
        p.add_argument("--"+name, type=Path, default=Path(default))
    p.add_argument("--symbols")
    p.add_argument("--train-days", type=int, default=8)
    p.add_argument("--limit-days", type=int)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--fee-rate", type=float, default=.00006)
    p.add_argument("--price-special-orders", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()
    symbols = (sorted({s.strip() for s in args.symbols.split(",")}) if args.symbols else
               sorted(path.name for path in args.split_root.glob("*.SZ") if path.is_dir()))
    if not symbols or args.workers < 1 or not isfinite(args.fee_rate) or args.fee_rate < 0:
        p.error("Expected symbols, positive workers and a finite nonnegative fee rate")
    dates = sorted(set.intersection(*(verified_dates(args.split_root/s) for s in symbols)))
    if args.limit_days is not None and args.limit_days < 1:
        p.error("Expected a positive day limit")
    dates = dates[:args.limit_days]
    if not 0 < args.train_days < len(dates):
        p.error("Both training and holdout need verified common dates")
    train, test = dates[:args.train_days], dates[args.train_days:]
    config = Path(__file__).resolve().parents[1]/"configs"
    rule = dict(next(r for r in read(config/"rules/instruments.yaml") if r["symbol"] == "159915.SZ"),
                commission=args.fee_rate, minimum=0, t_plus=0)
    risk = read(config/"risk/default.yaml")
    daily = {s: {} for s in symbols}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for phase in (train, test):
            jobs = ((s, d, args, rule, risk) for d in phase for s in symbols)
            for s, d, result in pool.map(run_day, jobs):
                daily[s][d] = result
            if phase is train:
                sleeves = select(daily, train)
    report = dict(train=train, holdout=test, sleeves=sleeves, daily=daily, fee_rate=args.fee_rate,
                  quote_source="l3_book", price_special_orders=args.price_special_orders,
                  execution=dict(EXECUTION, feed_latency_ns=FEED), parameters=TIGHT,
                  **summarize(daily, sleeves, train, test))
    for path, content in ((args.output, json.dumps(report, indent=2, allow_nan=False)),
                          (args.report, markdown(report))):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
