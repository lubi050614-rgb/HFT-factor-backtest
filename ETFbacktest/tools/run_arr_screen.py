"""Screen verified SZSE ETF days and compare representative ranks with FIFO."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import date
import json
from pathlib import Path

from hft_platform import arr_screen as screen
from hft_platform.runner import read


def markdown(result):
    cfg = result["config"]
    rows = result["ranking"]
    lines = ["# Stage 5 ARR screening", "",
             f'{len(result["coarse"]["symbols"])} ETFs observed, {len(rows)} screened. '
             f'{len(result["dates"])} dates, fee {cfg["fee_rate"]:g}, {cfg["n_paths"]} paths, seed {cfg["seed"]}.',
             "", "First training block used for coarse selection — " + ", ".join(result["train_dates"]),
             "", "Second training block — " + ", ".join(result["holdout_dates"]),
             "", "Ranking and tiers describe both blocks. No independent test is reported.",
             "", "|Rank|Symbol|MC Sharpe|P5 PnL|Blocked|Formula 5s|Formula 1s|Top 30% (5s / 1s)|Tier|Reason|Flags|",
             "|---:|---|---:|---:|---:|---:|---:|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        lines.append(f'|{i}|{r["symbol"]}|{r["mc_sharpe"]:.2f}|{r["p5_pnl"]:.2f}|{r["blocked_ratio"]:.1%}'
                     f'|{r["formula_pnl_5s"]:.2f}|{r["formula_pnl_1s"]:.2f}|{r["top30_day_ratio"]:.0%} / '
                     f'{r["top30_day_ratio_1s"]:.0%}|{r["tier"]}|{r["reason"]}|{", ".join(r["flags"])}|')
    def fmt(x):
        return "undefined" if x is None else f"{x:.4g}"
    lines += ["", "## Arrival curves", "", "|Symbol|Side|A|k|R²|Fit status|Method|eta|sign_ac1|",
              "|---|---|---:|---:|---:|---|---|---:|---:|"]
    for r in rows:
        for side in ("buy", "sell"):
            f = r[side]
            lines.append(f'|{r["symbol"]}|{side}|{fmt(f["A"])}|{fmt(f["k"])}|{fmt(f["r2"])}|{f["flag"]}|'
                         f'{f.get("method", "log_ols")}|{fmt(r.get("eta"))}|{fmt(r.get("sign_ac1"))}|')
    lines += ["", "## Within-training stability", ""]
    for metric, rho in result["oos_rank_rho"].items():
        lines.append(f"- {metric} Spearman ρ = {fmt(rho)}")
    lines += ["", "## Experiment C", ""]
    exp = result["experiment_c"]
    if exp["symbols"]:
        lines += ["|Symbol|MC Sharpe|Formula 5s|FIFO Sharpe|FIFO mean daily PnL|",
                  "|---|---:|---:|---:|---:|"]
        for r in exp["symbols"]:
            lines.append(f'|{r["symbol"]}|{r["mc_sharpe"]:.2f}|{r["formula_pnl_5s"]:.2f}|'
                         f'{r["real_sharpe"]:.2f}|{r["real_mean_pnl"]:.2f}|')
        lines.append("")
        for metric, comparisons in exp["spearman"].items():
            for target, rho in comparisons.items():
                lines.append(f"- {metric} vs {target} Spearman ρ = {fmt(rho)}")
    else:
        lines.append("No paired FIFO runs.")
    return "\n".join(lines)+"\n"


def run(args, dates):
    screen.check_dates(dates, training=True)
    coarse = screen.coarse_filter_quotes(args.raw_root, dates[:len(dates)//2], args.min_daily_amount,
                                         args.min_daily_trades, args.top_n)
    symbols = coarse["selected"]
    explicit = [s.strip() for s in args.exp_c_symbols.split(",")] if args.exp_c_symbols else []
    if set(explicit)-set(symbols):
        raise ValueError("Experiment C symbols must belong to the screened pool")
    print(f"Coarse filter selected {len(symbols)} of {len(coarse['symbols'])} ETFs", flush=True)
    if not args.skip_etl:
        screen.split_candidates(args.raw_root, args.split_root, dates, symbols)
    daily = defaultdict(dict)
    coarse_rows = {r["symbol"]: r for r in coarse["symbols"]}
    rows = []
    truth = defaultdict(dict)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = ((s, d, args) for s in symbols for d in dates)
        for s, d, record in pool.map(screen.estimate_job, jobs):
            daily[s][d] = record
        for s in symbols:
            scores = screen.summarize_symbol(daily[s], dates, args)
            rows.append(dict(coarse_rows[s], daily=daily[s], **scores))
        rho = screen.stability(rows, dates)
        for row in rows:
            row.update(screen.classify(row, args.min_stability_ratio))
        rows.sort(key=lambda r: (-r["mc_sharpe"], r["symbol"]))
        count = min(args.exp_c_count, len(rows))
        selected = explicit or [rows[round(i*(len(rows)-1)/max(1, count-1))]["symbol"] for i in range(count)]
        if count:
            config = Path(__file__).resolve().parents[1]/"configs"
            rule = next(r for r in read(config/"rules/instruments.yaml") if r["symbol"] == "159915.SZ")
            risk = read(config/"risk/default.yaml")
            jobs = ((s, d, args, dict(rule, symbol=s), risk, daily[s][d]["arr"]["ref_mid"])
                    for s in selected for d in dates)
            for s, d, record in pool.map(screen.truth_job, jobs):
                truth[s][d] = record
    return dict(config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                dates=dates, train_dates=dates[:len(dates)//2], holdout_dates=dates[len(dates)//2:],
                coarse=coarse, ranking=rows, oos_rank_rho=rho, experiment_c=screen.compare_fifo(rows, truth),
                tiers={t: [r["symbol"] for r in rows if r["tier"] == t]
                       for t in ("candidate", "confirm_robust", "rejected")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("raw-root", "202609_sync"), ("split-root", "data/etf_split"),
                          ("cache-dir", ".cache/arr_mc_days"), ("output", "outputs/arr_screen_report.json"),
                          ("report", "outputs/arr_screen_report.md")):
        parser.add_argument("--"+name, type=Path, default=Path(default))
    for name, default in (("top-n", 25), ("min-daily-trades", 5000), ("n-paths", 500),
                          ("seed", 42), ("workers", 4), ("exp-c-count", 3)):
        parser.add_argument("--"+name, type=int, default=default)
    for name, default in (("min-daily-amount", 50_000_000.), ("fee-rate", .00006), ("min-stability-ratio", .5)):
        parser.add_argument("--"+name, type=float, default=default)
    parser.add_argument("--dates")
    parser.add_argument("--exp-c-symbols")
    parser.add_argument("--skip-etl", action="store_true")
    args = parser.parse_args()
    dates = (sorted(d.strip() for d in args.dates.split(",")) if args.dates else
             [d for d in screen.common_dates(args.split_root) if d < "20260901"])
    if (len(set(dates)) != len(dates) or len(dates) < 2 or screen.BAD_DATES.intersection(dates)
            or any(len(d) != 8 or date.fromisoformat(d).strftime("%Y%m%d") != d for d in dates)):
        parser.error("require at least two distinct clean YYYYMMDD dates")
    if (not 1 <= args.workers <= 4 or args.n_paths < 1 or min(args.top_n, args.exp_c_count, args.seed) < 0
            or not 0 <= args.min_stability_ratio <= 1):
        parser.error("invalid workers, paths, count, seed or stability threshold")
    result = run(args, dates)
    for path, content in ((args.output, json.dumps(result, indent=2, allow_nan=False)),
                          (args.report, markdown(result))):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf8")


if __name__ == "__main__":
    main()

