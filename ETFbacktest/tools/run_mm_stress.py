"""Stress a frozen AS+OFI strategy on verified common historical FIFO days."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from decimal import Decimal
import json
from math import sqrt
from pathlib import Path
from statistics import fmean, stdev

from experiment_arr_mc import verified_dates
from run_mm_robust import CASH, EXECUTION, FEED, GRID
from hft_platform.arr_mc import SymmetricMM, _AlignedSession
from hft_platform.fifo import build_l3_market_events
from hft_platform.data import load_day
from hft_platform.ledger import Portfolio
from hft_platform.mm_strategy import ASOFIMM
from hft_platform.runner import audited_events, read
from hft_platform.strategy import OrderIntent

PROFILES = {name: tuple(int(v * 1_000_000) for v in delays) for name, delays in (
    ("L1_fast", (.5, 1, 1)), ("L2_base", (1, 2, 2)), ("L3_mid", (2, 5, 5)),
    ("L4_slow", (5, 10, 10)), ("L5_stress", (10, 20, 20)))}
SIZES = (10000, 20000, 50000, 100000)
TIERS = ("0.0", "0.2", "0.6", "0.8")


def shifted(events, feed):
    return [replace(e, local=e.exch + feed) for e in events]


def sizing(mid, notional, lot):
    qty = max(lot, int(notional // (mid * lot)) * lot)
    return qty, 5 * qty


def pnl(gross, turnover, bps):
    return Decimal(gross) - Decimal(turnover) * Decimal(bps) / 10000


class StressSession(_AlignedSession):
    """Observe local same-side BBO on submission, including rejected intents."""
    ratio_sum = depth_sum = quantity_sum = over = measured = 0

    def submit(self, intents):
        for i in intents or ():
            if isinstance(i, OrderIntent):
                depth = self.depth[0 if i.side == "BUY" else 1][0][1]
                self.ratio_sum += i.qty / depth
                self.depth_sum += depth
                self.quantity_sum += i.qty
                self.over += 20 * i.qty > depth
                self.measured += 1
        super().submit(intents)


def simulate(events, history, rule, risk, mid, size, delays, config, strategy_name="as_ofi"):
    qty, cap = sizing(mid, size, rule["lot"])
    if strategy_name == "baseline_sym":
        strategy = SymmetricMM(qty, cap, cap, 0, rule["tick"])
    else:
        strategy = ASOFIMM(qty, cap, cap, rule["tick"], ofi_enabled=strategy_name == "as_ofi",
                           **GRID[config])
    book = Portfolio(CASH)
    book.inventory["BUY", "YD"] = cap
    execution = dict(EXECUTION, entry_latency_ns=delays[1], resp_latency_ns=delays[2])
    session = StressSession(events, book, strategy, rule, execution,
                            dict(risk, max_position=max(risk["max_position"], 2*cap+1)),
                            history=history).run()
    net = book.cash - CASH + (book.position-cap) * Decimal(str(session.mark))
    gross = net + book.fees["commission"]
    turnover = sum((Decimal(t["value_exact"]) for t in session.trades), Decimal(0))
    assert net == pnl(gross, turnover, "0.6")
    inventory = peak = 0
    for trade in session.trades:
        inventory += trade["qty"] if trade["side"] == "BUY" else -trade["qty"]
        peak = max(peak, abs(inventory))
    assert peak <= cap and session.measured == len(session.orders)
    return dict(qty=qty, max_inventory_qty=cap, peak_inventory_qty=peak,
                gross_exact=str(gross), turnover_exact=str(turnover), fills=len(session.trades),
                ofi_cancels=getattr(strategy, "ofi_cancels", 0), quotes=session.measured, over=session.over,
                ratio_sum=session.ratio_sum, depth_sum=session.depth_sum, quantity_sum=session.quantity_sum)


def run_day(job):
    symbol, day, args, rule, risk = job
    folder = (args.split_root / symbol / day).resolve()
    cfg = dict(instrument=symbol, exchange="SZSE", raw_path_template=str(folder),
               feed_latency_ns=FEED, cache_dir=str(args.cache_dir.resolve()))
    events, stats = load_day(cfg, folder, day, fifo=True)
    if args.quote_source != "l3_book" and any(stats[k + "_clock"] != "simulated" for k in ("order", "trade", "quote")):
        raise ValueError(f"{symbol} {day} has recorded clocks, cannot shift a synthetic feed")
    audit = stats.pop("_fifo")
    history = audit[0]
    if args.quote_source == "l3_book":
        events = build_l3_market_events(history, feed_latency_ns=FEED)
    elif args.quote_source == "audited":
        events = audited_events(events, audit)
    results = sweep_day(events, history, rule, risk, args.config)
    print(symbol, day, flush=True)
    return symbol, day, results


def sweep_day(events, history, rule, risk, config):
    first = next(e for e in events if e.kind == "quote" and not e.invalid)
    mid = (first.value[0][0][0] + first.value[1][0][0]) / 2
    rows = {}
    for profile, delays in PROFILES.items():
        local = events if delays[0] == FEED else shifted(events, delays[0])
        for size in SIZES if profile == "L2_base" else (20000,):
            rows[f"{profile}/{size}"] = simulate(local, history, rule, risk, mid, size, delays, config)
    comparison = {name: simulate(events, history, rule, risk, mid, 20000, PROFILES["L2_base"], config, name)
                  for name in ("baseline_sym", "as_only")}
    comparison["as_ofi"] = rows["L2_base/20000"]
    return rows, comparison


def summarize(days, size):
    # Each entry is one calendar day with simultaneous, equally weighted sleeves.
    flat = [r for day in days for r in day]
    tiers = {}
    for fee in TIERS:
        sums = [sum(pnl(r["gross_exact"], r["turnover_exact"], fee) for r in day) for day in days]
        count = len(days[0])
        total = sum(sums) / count
        daily = [float(v / count) for v in sums]
        sd = stdev(daily) if len(days) > 1 else 0
        tiers[fee] = dict(total_pnl=str(total), mean_daily_pnl=float(total / len(days)),
                          sharpe=fmean(daily) * sqrt(252) / sd if sd else None)
    quotes = sum(r["quotes"] for r in flat)
    depth = sum(r["depth_sum"] for r in flat)
    return dict(days=len(days), fees=tiers, fills_per_day=fmean(r["fills"] for r in flat),
                ofi_cancels_per_day=fmean(r["ofi_cancels"] for r in flat),
                annual_return_pct=100 * 252 * tiers["0.6"]["mean_daily_pnl"] / (5 * size),
                mean_bbo_ratio_pct=100 * sum(r["ratio_sum"] for r in flat) / quotes if quotes else None,
                quotes_over_5pct_bbo=100 * sum(r["over"] for r in flat) / quotes if quotes else None,
                qty_to_mean_bbo_pct=100 * sum(r["quantity_sum"] for r in flat) / depth if depth else None)


def summarize_universe(daily, dates, test, *, comparison=False):
    symbols = list(daily)
    summary = {}
    for symbol in [*symbols, "portfolio"]:
        sleeves = symbols if symbol == "portfolio" else [symbol]
        summary[symbol] = {period: {key: summarize([[daily[s][d][key] for s in sleeves] for d in part],
                                                    20000 if comparison else int(key.split("/")[1]))
                                    for key in daily[sleeves[0]][dates[0]]}
                           for period, part in (("train", dates[:len(dates)-len(test)]),
                                                ("test", test), ("full", dates)) if part}
    return summary


def markdown(report):
    feed_description = {
        "l3_book": "L3 quotes use the first ten price levels after all orders and executions at each exchange "
                   "timestamp. Changed valid depth is delivered after the simulated feed delay. "
                   "Snapshots serve as offline audit benchmarks.",
        "audited": "The feed uses snapshots with FIFO audit eligibility and confirmation events.",
        "raw": "The feed uses the original snapshot timestamps.",
    }[report["quote_source"]]
    lines = [f"# Frozen AS+OFI historical FIFO stress test ({report['quote_source']})", "",
             "Training dates " + ", ".join(report["train"]), "",
             "Holdout dates " + (", ".join(report["test"]) or "(none in this run)"), "",
             feed_description, "",
             f"Frozen {report['config']} configuration ({', '.join(f'{k}={v:g}' for k, v in report['parameters'].items())}). "
             "PnL is mean daily CNY unless labeled total. "
             "Portfolio PnL and activity average simultaneous equal-weight sleeves. "
             "Net and its Sharpe use 0.6 bps per side, discounted PnL uses 0.2 bps, and gross uses zero fees. "
             "Fee sensitivity reprices the same simulated fills at each tier. "
             "Sharpe uses sample daily SD and 252 trading days. Each sleeve starts each day with five quote quantities "
             "of base inventory. Closing PnL excludes the change in value of that base inventory.", ""]
    lines += ["## Strategy Comparison", "", "L2_base, 20,000 CNY per quote, 0.6 bps per side.", "",
              "|Sleeve|Period|Strategy|Mean daily net CNY|Sharpe|Fills/day|", "|---|---|---|---|---|---|"]
    for sleeve, periods in report["strategy_comparison"].items():
        for period, strategies in periods.items():
            for name, row in strategies.items():
                net = row["fees"]["0.6"]
                sharpe = "n/a" if net["sharpe"] is None else f"{net['sharpe']:.2f}"
                lines.append(f"|{sleeve}|{period}|{name}|{net['mean_daily_pnl']:.2f}|{sharpe}|{row['fills_per_day']:.2f}|")
    lines.append("")
    lines.extend(matrix_lines(report["summary"]))
    return "\n".join(lines)


def matrix_lines(summary, heading="##"):
    lines = []
    for section, name in enumerate(("Latency Stress Matrix", "Capacity & Market-Impact Matrix", "Fee Sensitivity Summary"), 1):
        lines.extend([f"{heading} {section}. {name}", ""])
        if section == 1:
            lines.extend(["20,000 CNY per quote. Feed / entry / response latencies (ms): "
                          + ", ".join(k + " " + "/".join(f"{v/1e6:g}" for v in vs) for k, vs in PROFILES.items()), ""])
            headers = ["Profile", "Net", "Sharpe", "Discounted", "Gross", "Fills/day", "OFI cancels/day"]
        elif section == 2:
            lines.extend(["L2_base. Annual return divides annualized mean net by five times quote notional. "
                          "Impact pools submissions across days and sleeves. Mean ratio averages individual qty/depth ratios. "
                          "Qty/depth uses total quote qty divided by total observed same-side depth. "
                          "The 5% statistic counts strict exceedances at local submission. Historical depth is fixed, "
                          "so this measures exposure to market impact without estimating its cost.", ""])
            headers = ["Quote CNY", "Net", "Sharpe", "Annual return %", "Fills/day", "Mean ratio %", "Qty/depth %", "Quotes >5% BBO (%)"]
        else:
            lines.extend(["L2_base, 20,000 CNY per quote.", ""])
            headers = ["Fee (bps)", "Total PnL (CNY)", "Mean daily PnL", "Sharpe"]
        headers = ["Sleeve", "Period", *headers]
        lines.extend(["|" + "|".join(headers) + "|", "|" + "---|" * len(headers)])
        for symbol, periods in summary.items():
            for period, scenarios in periods.items():
                for key, row in scenarios.items():
                    profile, size = key.split("/")
                    fees = row["fees"]
                    net = fees["0.6"]
                    if section == 1 and size == "20000":
                        values = [[profile, net["mean_daily_pnl"], net["sharpe"], fees["0.2"]["mean_daily_pnl"],
                                   fees["0.0"]["mean_daily_pnl"], row["fills_per_day"], row["ofi_cancels_per_day"]]]
                    elif section == 2 and profile == "L2_base":
                        values = [[size, net["mean_daily_pnl"], net["sharpe"], row["annual_return_pct"], row["fills_per_day"],
                                   row["mean_bbo_ratio_pct"], row["qty_to_mean_bbo_pct"], row["quotes_over_5pct_bbo"]]]
                    elif section == 3 and key == "L2_base/20000":
                        values = [[fee, v["total_pnl"], v["mean_daily_pnl"], v["sharpe"]] for fee, v in fees.items()]
                    else:
                        continue
                    for cells in values:
                        lines.append("|" + "|".join("n/a" if x is None else f"{x:.2f}" if isinstance(x, float)
                                                   else str(x) for x in [symbol, period, *cells]) + "|")
        lines.append("")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key, default in (("split-root", "data/etf_split"), ("cache-dir", ".cache/mm_stress_days")):
        parser.add_argument("--" + key, type=Path, default=Path(default))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--symbols", default="159992.SZ,159792.SZ,159967.SZ")
    parser.add_argument("--train-days", type=int, default=8)
    parser.add_argument("--quote-source", choices=("l3_book", "audited", "raw"), default="l3_book")
    parser.add_argument("--limit-days", type=int)
    parser.add_argument("--config", choices=("tight", "medium"), default="tight")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    source_label = "l3" if args.quote_source == "l3_book" else args.quote_source
    stem = Path("outputs") / f"mm_{source_label}_stress_report"
    args.output = args.output or stem.with_suffix(".json")
    args.report = args.report or stem.with_suffix(".md")
    symbols = [s.strip() for s in args.symbols.split(",")]
    if (len(set(symbols)) != len(symbols) or min(args.train_days, args.workers) < 1
            or args.limit_days is not None and args.limit_days < 1):
        parser.error("expected distinct symbols and positive day/worker counts")
    dates = sorted(set.intersection(*(verified_dates(args.split_root/s) for s in symbols)))
    if len(dates) <= args.train_days:
        parser.error("expected verified common training and holdout dates")
    dates = dates[:args.limit_days]
    train, test = dates[:args.train_days], dates[args.train_days:]
    configs = Path(__file__).resolve().parents[1] / "configs"
    rule = dict(next(r for r in read(configs/"rules/instruments.yaml") if r["symbol"] == "159915.SZ"),
                commission=.00006, minimum=0, t_plus=0)
    risk = read(configs/"risk/default.yaml")
    daily = {s: {} for s in symbols}
    comparisons = {s: {} for s in symbols}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = ((s, d, args, rule, risk) for s in symbols for d in dates)
        for symbol, day, rows in pool.map(run_day, jobs):
            daily[symbol][day], comparisons[symbol][day] = rows
    result = dict(config=args.config, parameters=GRID[args.config], profiles_feed_entry_resp_ns=PROFILES,
                  train=train, test=test, quote_source=args.quote_source,
                  daily=daily, summary=summarize_universe(daily, dates, test), strategy_daily=comparisons,
                  strategy_comparison=summarize_universe(comparisons, dates, test, comparison=True))
    for path in (args.report, args.output):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    args.report.write_text(markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
