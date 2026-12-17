"""Compare calibrated ARR screens with subsequent historical FIFO strategy returns."""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import re
from statistics import fmean, median
from tempfile import NamedTemporaryFile

import numpy as np

from hft_platform import arr_mc, arr_screen, fast_arr, fast_engine, fifo
from hft_platform.data import load_day
from hft_platform.mm_strategy import ASOFIMM

MODELS = ("legacy", "v2")
ASOFI = {
    "asofi_medium": dict(skew_ticks=1., imb_threshold=.65, ofi_threshold=.50),
    "asofi_strong_skew": dict(skew_ticks=2., imb_threshold=.60, ofi_threshold=.45),
    "asofi_v2_l5": dict(skew_ticks=1., imb_threshold=.50, ofi_threshold=.35, l5_enabled=True),
}
STRATEGIES = ("baseline_sym", *ASOFI)
EXECUTION = dict(model="historical_fifo", entry_latency_ns=2_000_000,
                 resp_latency_ns=2_000_000, equity_grid_ns=15 * 10**9)
FACTORS = ("mc_sharpe", "formula_pnl_5s", "eta", "sign_ac1", "queue_fill_prob_gap",
           "queue_net_edge_gap", "lock_1tick_ratio", "queue_depth_ratio",
           "sig_noise_ratio", "mean_fill_prob")


def split_dates(dates, train_days=9):
    dates = sorted(dates)
    if len(set(dates)) != len(dates):
        raise ValueError("duplicate dates could overlap calibration and holdout")
    if not 0 < train_days < len(dates):
        raise ValueError("both calibration and holdout require at least one date")
    train, test = dates[:train_days], dates[train_days:]
    assert max(train) < min(test)
    return train, test


def discover(split_root, subset=None):
    verified = {}
    for folder in split_root.iterdir():
        if re.fullmatch(arr_screen.ETF, folder.name) and folder.is_dir():
            dates = {d.name for d in folder.glob("????????") if d.name.isdigit()
                     and arr_screen._verified(d)}
            if dates:
                verified[folder.name] = dates
    dates = sorted(set.intersection(*verified.values()) - arr_screen.BAD_DATES) if verified else []
    symbols = sorted(verified if subset is None else {s.strip() for s in subset.split(",")})
    if not symbols or set(symbols) - verified.keys():
        raise ValueError("expected verified ETF symbols under split-root")
    return symbols, dates


def json_safe(value):
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not math.isfinite(value) else value


def numeric_keys(pairs):
    # JSON stringifies ARR offset and horizon keys, including nested intraday horizons.
    return {int(k) if k.isdecimal() else k: v for k, v in pairs}


def calibration_day(job):
    symbol, ymd, args = job
    arr_screen.check_dates([ymd])
    folder = (args.split_root / symbol / ymd).resolve()
    cache = args.arr_cache_dir / f"{symbol}_{ymd}_v3_{args.arr_engine}.json"

    def signature():
        sources = []
        for name in ("order", "trade", "quote"):
            with (folder / f"{name}.parquet").open("rb") as stream:
                sources.append(hashlib.file_digest(stream, "sha256").hexdigest())
        return [3, args.arr_engine, "L3+U1", list(arr_screen.OFFSETS), str(folder), sources,
                list(map(list, arr_mc.WINDOWS)), list(arr_mc.HORIZONS), .001, 15, 15]

    sig = signature()
    if cache.exists():
        entry = json.loads(cache.read_text(encoding="utf-8"), object_pairs_hook=numeric_keys)
        if (entry.get("signature") == sig and isinstance(entry.get("day"), dict)
                and {"arr","mean_bid1_vol","mean_vol_per_min"} <= entry["day"].keys()
                and isinstance(entry["day"]["arr"], dict)):
            return symbol, ymd, entry["day"]

    if args.arr_engine == "numba":
        cache_key = hashlib.sha256("".join(sig[5]).encode()).hexdigest()
        path = fast_engine.prepare_fast_day(args.split_root, symbol, ymd, args.fast_cache_dir/cache_key)
        arr = fast_arr.estimate_day_arr_fast(fast_engine.load_fast_day(path),
                                            offsets=arr_screen.OFFSETS, tick=.001,
                                            price_special_orders=True)
    else:
        cfg = dict(instrument=symbol, exchange="SZSE", raw_path_template=str(folder),
                   feed_latency_ns=0, price_special_orders=True)
        snapshots, stats = load_day(cfg, folder, ymd, fifo=True)
        history = stats["_fifo"][0]
        del snapshots, stats
        events = fifo.build_l3_market_events(history, feed_latency_ns=0, price_special_orders=True)
        arr = arr_mc.estimate_day_arr(events, history, offsets=arr_screen.OFFSETS, tick=.001,
                                      price_special_orders=True)
    quotes = arr_screen._quote_day(folder / "quote.parquet", 10)[symbol]
    if not quotes["valid"]:
        raise ValueError(f"no valid calibration quotes for {symbol} {ymd}")
    day = dict(arr=arr, mean_bid1_vol=quotes["depth"] / quotes["valid"],
               mean_vol_per_min=quotes["acc_volume"] / 240)
    if sig != signature():
        raise RuntimeError(f"calibration inputs changed for {symbol} {ymd}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(dict(signature=sig, day=json_safe(day)), allow_nan=False)
    tmp = NamedTemporaryFile(dir=cache.parent, mode="w", encoding="utf-8", delete=False)
    path = Path(tmp.name)
    try:
        with tmp:
            tmp.write(payload)
        path.replace(cache)
    finally:
        path.unlink(missing_ok=True)
    return symbol, ymd, day


def arrival_fit(days, side):
    offsets = arr_screen.OFFSETS
    half = fmean(d["mean_half_spread_px"] for d in days) / .001
    deltas = [half + offset for offset in offsets]
    rates, counts, exposures = [], [], []
    for offset in offsets:
        cells = [d["offsets"][offset][side] for d in days]
        rates.append(fmean(c["lam"] for c in cells))
        if all("fill_count" in c and "alive_sec" in c for c in cells):
            counts.append(sum(c["fill_count"] for c in cells))
            exposures.append(sum(c["alive_sec"] for c in cells))
        elif all("filled_qty_sum" in c for c in cells):
            counts.append(sum(c["filled_qty_sum"] / d["probe_qty"] for c, d in zip(cells, days)))
            exposures.append(sum(c["probe_count"] * d["ttl_s"] for c, d in zip(cells, days)))
    opts = dict(counts=counts, exposures=exposures) if len(counts) == len(offsets) else {}
    return arr_screen.fit_arrival_curve(deltas, rates, **opts)


def summarize_calibration_model(symbol, daily, model, *, fee_rate=.00006, n_paths=2000, seed=42):
    """Score one symbol's date-keyed calibration observations before cross-sectional classification."""
    if model not in MODELS:
        raise ValueError(f"unknown ARR model {model}")
    days = [v["arr"] for v in daily.values()]

    def scores(sample):
        result = {}
        for h in (1, 5):
            p, opts = arr_screen.period_parameters(sample, h, offset=0, model=model)
            p["fee_rate"] = fee_rate
            result[f"formula_pnl_{h}s"] = arr_mc.formula_daily_pnl(**p)["daily_pnl"]
        return result, p, opts

    row, p, opts = scores(days)
    mc = arr_mc.simulate_vectorized_mc(**p, **opts, max_inventory_qty=5*p["qty"],
                                       n_paths=n_paths, seed=seed)
    for key in ("mean_pnl", "std_pnl", "sharpe", "p5_pnl", "p50_pnl", "p95_pnl", "mean_fills"):
        row["mc_" + key] = mc[key]
    row.update(symbol=symbol, model=model, blocked_ratio=mc["blocked_ratio"],
               daily={d: scores([v["arr"]])[0] for d, v in daily.items()},
               buy=arrival_fit(days, "B"), sell=arrival_fit(days, "S"))
    for key in ("eta", "sign_ac1", "sig_noise_ratio", "lock_1tick_ratio"):
        row[key] = fmean(d[key] for d in days)
    for key in ("mean_bid1_vol", "mean_vol_per_min"):
        row[key] = fmean(v[key] for v in daily.values())
    row["queue_depth_ratio"] = row["mean_bid1_vol"] / max(row["mean_vol_per_min"], 1e-12)
    cells = [d["offsets"][0][side] for d in days for side in ("B", "S")]
    row["mean_fill_prob"] = fmean(c["fill_prob"] for c in cells)
    regimes = [c["queue_regimes"] for c in cells]

    def net_edge(group):
        return group["half_edge"] - group["as_px_5s"]

    row["queue_fill_prob_gap"] = fmean(r["thin"]["fill_prob"] - r["thick"]["fill_prob"] for r in regimes)
    row["queue_net_edge_gap"] = fmean(net_edge(r["thin"]) - net_edge(r["thick"]) for r in regimes)
    return row


def classify_calibration(rows, train, threshold):
    cutoff = math.ceil(.3 * len(rows))
    for h, field in ((1, "top30_day_ratio_1s"), (5, "top30_day_ratio")):
        counts = dict.fromkeys(rows, 0)
        for date in train:
            ranked = sorted(rows, key=lambda s: (-rows[s]["daily"][date][f"formula_pnl_{h}s"], s))
            for s in ranked[:cutoff]:
                counts[s] += 1
        for s, count in counts.items():
            rows[s][field] = count / len(train)
    for row in rows.values():
        row.update(arr_screen.classify(row, min_stability_ratio=threshold))


def robust_day(job):
    symbol, ymd, args = job
    arr_screen.check_dates([ymd])
    path = fast_engine.prepare_fast_day(args.split_root, symbol, ymd, args.fast_cache_dir)
    day = fast_engine.load_fast_day(path)
    qty = arr_mc.order_qty(day.first_mid)
    cap = 5 * qty
    strategies = {"baseline_sym": arr_mc.SymmetricMM(qty, cap, cap, 0, .001)}
    strategies.update({s: ASOFIMM(qty, cap, cap, .001, ofi_enabled=True, **p) for s, p in ASOFI.items()})
    rows = {}
    for name, strategy in strategies.items():
        res = fast_engine.run_fast_day(day, strategy=strategy, execution=EXECUTION,
                                       feed_latency_ns=1_000_000, price_special_orders=True,
                                       aligned_timer=True, commission=args.fee_rate)
        rows[name] = {k: res[k] for k in ("net_pnl", "gross_pnl", "discounted_pnl", "fills",
                                          "turnover", "max_abs_net_inv")}
        rows[name].update(qty=qty, real_full_fills=sum(t["qty"] for t in res["trades"]) / qty)
    return symbol, ymd, rows


def aggregate_robust(daily):
    pnls = [v["net_pnl"] for v in daily.values()]
    mean = fmean(pnls)
    sd = float(np.std(pnls, ddof=1)) if len(pnls) > 1 else 0.
    return dict(mean_pnl=mean, std_pnl=sd, pop_std_pnl=np.std(pnls), daily=daily, daily_pnls=pnls,
                sharpe=mean / sd * math.sqrt(252) if sd else 0., positive_days=sum(p > 0 for p in pnls),
                mean_full_fills=fmean(v["real_full_fills"] for v in daily.values()),
                mean_fills=fmean(v["fills"] for v in daily.values()))


def paired_symbols(arr_rows, robust):
    """Both inputs are mappings keyed by the same nonempty universe of symbols."""
    if not arr_rows or arr_rows.keys() != robust.keys():
        raise ValueError("comparison requires identical nonempty symbol sets")
    return sorted(arr_rows)


def correlation(arr_rows, robust, symbols, feature, target):
    pairs = [(arr_rows[s][feature], robust[s][target]) for s in symbols]
    pairs = [(x, y) for x, y in pairs if x is not None and y is not None
             and math.isfinite(x) and math.isfinite(y)]
    return arr_mc.spearman(*zip(*pairs)) if len(pairs) >= 2 else None


def evaluate_comparison_a(arr_rows, robust_baseline):
    real = robust_baseline
    symbols = paired_symbols(arr_rows, real)
    result = {key: correlation(arr_rows, real, symbols, feature, target) for key, feature, target in (
        ("spearman_mc_pnl", "mc_mean_pnl", "mean_pnl"),
        ("spearman_formula_pnl", "formula_pnl_5s", "mean_pnl"),
        ("spearman_sharpe", "mc_sharpe", "sharpe"))}
    for label, num, denom in (("sd", "mc_std_pnl", "pop_std_pnl"),
                              ("full_fills", "mc_mean_fills", "mean_full_fills")):
        ratios = [arr_rows[s][num] / real[s][denom] for s in symbols if real[s][denom] > 0]
        for key, stat in (("median", median), ("mean", fmean)):
            result[f"mc_over_real_{label}_{key}"] = stat(ratios) if ratios else None
    coverage = []
    for s in symbols:
        lo, hi = arr_rows[s]["mc_p5_pnl"], arr_rows[s]["mc_p95_pnl"]
        pnl = real[s]["daily_pnls"]
        n = len(pnl)
        hits = sum(lo <= x <= hi for x in pnl)
        below = sum(x < lo for x in pnl)
        coverage.append(dict(symbol=s, days=n, hits=hits, below=below,
                             coverage_p5_p95=hits/n, below_p5=below/n))
    total = sum(r["days"] for r in coverage)
    return dict(result, per_symbol_coverage=coverage, symbol_days=total,
                coverage_p5_p95=sum(r["hits"] for r in coverage)/total,
                below_p5=sum(r["below"] for r in coverage)/total)


def evaluate_comparison_b(arr_rows, robust_strat):
    real = robust_strat
    symbols = paired_symbols(arr_rows, real)
    ranked = sorted(symbols, key=lambda s: (-real[s]["sharpe"], s))
    recall = {}
    for feature in ("mc_sharpe", "formula_pnl_5s"):
        order = sorted(symbols, key=lambda s: (-arr_rows[s][feature], s))
        recall[feature] = {f"top{k}_hit_top{j}": len(set(order[:k]).intersection(ranked[:j]))
                           / min(j, len(symbols)) for k in (5, 10) for j in (3, 5)}
    cutoff = math.ceil(.30 * len(symbols))
    top = sorted(symbols, key=lambda s: (-real[s]["sharpe"], -real[s]["mean_pnl"], s))[:cutoff]
    rejected = {s for s in symbols if arr_rows[s]["tier"] == "rejected"}
    missed = [dict(symbol=s, reason=arr_rows[s]["reason"], arr_mc_sharpe=arr_rows[s]["mc_sharpe"],
                   robust_sharpe=real[s]["sharpe"], robust_rank=top.index(s)+1)
              for s in sorted(rejected.intersection(top))]
    attribution = {f: {t: correlation(arr_rows, real, symbols, f, t) for t in ("sharpe", "mean_pnl")}
                   for f in FACTORS}
    # README diagnostic only. It must never change the classified or simulated pool.
    queue = sorted(symbols, key=lambda s: (arr_rows[s]["queue_net_edge_gap"], s))
    keep = len(queue) - (2 * len(queue)) // 5
    excluded = queue[keep:]
    misses = [s for s in top if s in excluded]
    queue_rule = dict(score="-queue_net_edge_gap", ranking="descending, then symbol ascending",
                      fraction="floor(2*n/5) lowest", kept_symbols=queue[:keep],
                      rejected_symbols=excluded, false_negatives=misses,
                      fnr_of_top30=len(misses)/cutoff,
                      fnr_of_rejected=len(misses)/len(excluded) if excluded else None)
    return dict(top_k_recall=recall, top30_cutoff=cutoff, robust_top30=top,
                queue_rule=queue_rule,
                rejected_symbols=sorted(rejected), false_negatives=missed,
                fnr_of_rejected=len(missed)/len(rejected) if rejected else 0.,
                fnr_of_top30=len(missed)/cutoff, attribution=attribution)


def benchmark(args):
    symbols, dates = discover(args.split_root, args.symbols)
    train, test = split_dates(dates, args.train_days)
    arr_screen.check_dates(train, training=True)
    arr_screen.check_dates(test)
    cal = {s: {} for s in symbols}
    arr = {}
    held = {name: {s: {} for s in symbols} for name in STRATEGIES}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = ((s, d, args) for s in symbols for d in train)
        for s, d, day in pool.map(calibration_day, jobs):
            cal[s][d] = day
        for model in MODELS:
            rows = {s: summarize_calibration_model(s, cal[s], model, fee_rate=args.fee_rate,
                                                   n_paths=args.n_paths, seed=args.seed) for s in symbols}
            classify_calibration(rows, train, args.min_stability_ratio)
            arr[model] = rows
        jobs = ((s, d, args) for s in symbols for d in test)
        for s, d, day in pool.map(robust_day, jobs):
            for name, values in day.items():
                held[name][s][d] = values

    robust = {name: {s: aggregate_robust(days) for s, days in group.items()}
              for name, group in held.items()}
    return dict(symbols=symbols, train_dates=train, test_dates=test,
                config=dict(split_root=str(args.split_root), n_paths=args.n_paths, seed=args.seed,
                            fee_rate=args.fee_rate, min_stability_ratio=args.min_stability_ratio,
                            execution=EXECUTION, feed_latency_ns=1_000_000, arr_feed_latency_ns=0,
                            price_special_orders=True, aligned_timer=True, asofi=ASOFI),
                arr=arr, robust=robust,
                comparison_a={m: evaluate_comparison_a(arr[m], robust["baseline_sym"]) for m in MODELS},
                comparison_b={name: {m: evaluate_comparison_b(arr[m], robust[name]) for m in MODELS}
                              for name in ASOFI})


def markdown(report):
    cfg = report["config"]
    symbols, train, test = (report[k] for k in ("symbols", "train_dates", "test_dates"))
    lines = ["# ARR screening against Robust Tier", "",
             f"{len(symbols)} ETFs. Calibration ({len(train)} days) — {', '.join(train)}.",
             "", f"Development comparison ({len(test)} days) — {', '.join(test)}.", "",
             "Both stages use L3+U1. The comparison uses historical FIFO with "
             f"1/2/2 ms feed/entry/response latency and {cfg['fee_rate']*10000:g} bps commission per side.",
             "", f"Monte Carlo uses {cfg['n_paths']} paths and seed {cfg['seed']}. "
             f"The minimum top-30% stability ratio is {cfg['min_stability_ratio']:g}.",
             "", "## Comparison A · baseline_sym", "",
             "Sharpe uses sample daily SD and 252 trading days. MC/real SD uses population SD. "
             "Full fills count filled shares divided by order size. Coverage includes both endpoints."]

    def table(headers, rows):
        lines.extend(["", "| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)])
        for row in rows:
            cells = ["n/a" if v is None else f"{v:.4g}" if isinstance(v, float) else str(v) for v in row]
            lines.append("| " + " | ".join(cells) + " |")

    header = ["Metric", "ARR legacy", "ARR v2"]
    a = report["comparison_a"]
    table(header, ([k, *(a[m][k] for m in MODELS)] for k in a["legacy"] if k != "per_symbol_coverage"))
    for name, b in report["comparison_b"].items():
        lines.extend(["", f"## Comparison B · {name}"])
        metrics = [[f"{ranker} / {k}", *(b[m]["top_k_recall"][ranker][k] for m in MODELS)]
                   for ranker, values in b["legacy"]["top_k_recall"].items() for k in values]
        for key in ("fnr_of_rejected", "fnr_of_top30"):
            metrics.append([key, *(b[m][key] for m in MODELS)])
            metrics.append(["Queue diagnostic / "+key, *(b[m]["queue_rule"][key] for m in MODELS)])
        table(header, metrics)
        for m in MODELS:
            q = b[m]["queue_rule"]
            lines.extend(["", f"{m} queue diagnostic ranks thick minus thin descending, then symbol "
                          f"ascending. Dropping the last floor(2n/5) would miss "
                          f"{len(q['false_negatives'])} of {b[m]['top30_cutoff']} top ETFs "
                          f"({', '.join(q['false_negatives']) or 'none'})."])
            misses = b[m]["false_negatives"]
            labels = ", ".join(f"{r['symbol']} (#{r['robust_rank']}, {r['reason']})" for r in misses)
            lines.extend(["", f"**{m} falsely rejected** — {labels or 'none'}. "
                          f"{len(misses)} of {len(b[m]['rejected_symbols'])} rejected ETFs, "
                          f"{len(misses)} of {b[m]['top30_cutoff']} top-30% ETFs."])
        targets = ("sharpe", "mean_pnl")
        table(["Factor (Spearman)", *(f"{m} / {t}" for m in MODELS for t in targets)],
              ([f, *(b[m]["attribution"][f][t] for m in MODELS for t in targets)] for f in FACTORS))
    lines.extend(["", "## Per-symbol ARR v2 and development results"])
    fields = ("tier", "mc_sharpe", "formula_pnl_5s", "eta", "sign_ac1", "queue_fill_prob_gap",
              "queue_net_edge_gap")
    table(["ETF", *fields, *(f"{n} / {t}" for n in STRATEGIES for t in ("Sharpe", "mean PnL"))],
          ([s, *(report["arr"]["v2"][s][f] for f in fields),
            *(report["robust"][n][s][t] for n in STRATEGIES for t in ("sharpe", "mean_pnl"))]
           for s in symbols))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("split-root", "data/etf_split"), ("fast-cache-dir", ".cache/fast_days"),
                          ("arr-cache-dir", ".cache/arr_vs_robust_cal"),
                          ("output", "outputs/arr_vs_robust_report.json"),
                          ("report", "outputs/arr_vs_robust_report.md")):
        parser.add_argument("--" + name, type=Path, default=Path(default))
    parser.add_argument("--symbols")
    parser.add_argument("--arr-engine", choices=("numba", "python"), default="numba")
    parser.add_argument("--train-days", type=int, default=9)
    parser.add_argument("--n-paths", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fee-rate", type=float, default=.00006)
    parser.add_argument("--min-stability-ratio", type=float, default=.5)
    parser.add_argument("--workers", type=int, default=4, choices=range(1,5))
    args = parser.parse_args()
    if args.n_paths < 1 or args.workers < 1 or not 0 <= args.min_stability_ratio <= 1:
        parser.error("expected positive paths and workers, and stability ratio within [0, 1]")
    if args.seed < 0 or not math.isfinite(args.fee_rate) or args.fee_rate < 0:
        parser.error("expected a nonnegative seed and finite nonnegative fee")
    report = json_safe(benchmark(args))
    for path in (args.output, args.report):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    args.report.write_text(markdown(report), encoding="utf-8")


if __name__ == "__main__":
    main()

