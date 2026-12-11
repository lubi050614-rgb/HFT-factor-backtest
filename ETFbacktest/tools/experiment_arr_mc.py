"""Paired daily-reset ARR screening experiment on split SZSE ETF data."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import date
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from hft_platform.arr_mc import (coverage, estimate_day_arr, formula_daily_pnl, ground_truth,
                                 order_qty, simulate_vectorized_mc, spearman, top_recall)
from hft_platform.arr_screen import period_parameters
from hft_platform.data import load_day
from hft_platform.runner import read


def fit(days, d, model="v2"):
    params, options = period_parameters([day["arr"] for day in days], 5, d, model)
    return dict(params, **options)


def evaluate(rows):
    real = [r["real_mean"] for r in rows]
    metrics = {}
    for model,field in (("formula","daily_pnl"),("mc","mean_pnl"),("mc_no_cap","mean_pnl"),("mc_sharpe","sharpe")):
        pred = [r["mc" if model=="mc_sharpe" else model][field] for r in rows]
        truth = [r["real_sharpe"] for r in rows] if model=="mc_sharpe" else real
        metrics[model] = dict(rho=spearman(pred,truth),top3=top_recall(pred,truth,3),top5=top_recall(pred,truth,5))
    observations = [(v,r["mc"]) for r in rows for v in r["real_pnl"]]
    metrics.update(coverage([v for v,_ in observations],np.array([m["p5_pnl"] for _,m in observations]),
                            np.array([m["p95_pnl"] for _,m in observations])))
    for model,field,den in (("mc","std_pnl","real_std"),("mc","mean_fills","real_fills"),
                            ("formula","expected_fills","real_fills")):
        ratios = [r[model][field]/r[den] for r in rows if r[den]>0]
        metrics[model+"_"+field+"_ratio"] = float(np.median(ratios)) if ratios else None
    ratios = [r["mc"]["mean_fills"]/r["real_full_fills"] for r in rows if r["real_full_fills"] > 0]
    metrics["mc_full_fill_ratio"] = float(np.median(ratios)) if ratios else None
    return metrics


def verified_dates(root):
    dates = set()
    for path in root.glob("????????/manifest.json"):
        record = json.loads(path.read_text(encoding="utf-8-sig"))
        if record["status"]=="ok" and record["reconciliation"]["verified"]:
            dates.add(path.parent.name)
    return dates


def run_day(job):
    sym,ymd,args,offsets,rule,risk = job
    folder = (args.split_root/sym/ymd).resolve()
    cfg = dict(instrument=sym,exchange="SZSE",raw_path_template=str(folder),
               cache_dir=str(args.cache_dir.resolve()),feed_latency_ns=0)
    events,stats = load_day(cfg,folder,date.fromisoformat(ymd).isoformat(),fifo=True)
    history = stats.pop("_fifo")[0]
    start = perf_counter()
    arr = estimate_day_arr(events,history,offsets,rule["tick"])
    elapsed = perf_counter()-start
    truth = {d:ground_truth(events,history,rule,risk,order_qty(arr["ref_mid"]),d,args.fee_rate)
             for d in offsets}
    print(sym,ymd,flush=True)
    return sym,dict(date=ymd,arr=arr,truth=truth,arr_estimate_s=elapsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name,default in (("split-root","data/etf_split"),("cache-dir",".cache/arr_mc_days"),
                         ("output","outputs/arr_mc_experiment.json"),("report","outputs/arr_mc_experiment.md")):
        parser.add_argument("--"+name,type=Path,default=Path(default))
    parser.add_argument("--model", choices=("v2", "legacy"), default="v2")
    parser.add_argument("--symbols")
    parser.add_argument("--train-days",type=int,default=8)
    parser.add_argument("--limit-days",type=int,help="use the earliest N complete common days")
    parser.add_argument("--offsets",default="0,1")
    parser.add_argument("--fee-rate",type=float,default=.00006)
    parser.add_argument("--n-paths",type=int,default=500)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--workers",type=int,default=1)
    args = parser.parse_args()
    symbols = sorted(args.symbols.split(",") if args.symbols else
                     [p.name for p in args.split_root.glob("*.SZ") if p.is_dir()])
    offsets = list(map(int,args.offsets.split(",")))
    if not symbols or not set(offsets)<= {0,1} or args.n_paths<1:
        parser.error("require symbols, offsets 0/1 and positive path count")
    dates = sorted(set.intersection(*[verified_dates(args.split_root/s) for s in symbols]))[:args.limit_days]
    if not 0 < args.train_days < len(dates):
        parser.error("require nonempty train and test dates")
    config = Path(__file__).resolve().parents[1]/"configs"
    rule = next(r for r in read(config/"rules/instruments.yaml") if r["symbol"]=="159915.SZ")
    risk = read(config/"risk/default.yaml")
    times = dict(arr_estimate_s=0.,ground_truth_fifo_s=0.,formula_s=0.,mc_s=0.)
    result = dict(config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                  dates=dates,daily={},evaluation={},timings=times)
    jobs = [(sym,ymd,args,offsets,rule,risk) for sym in symbols for ymd in dates]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for sym,day in pool.map(run_day,jobs):
            times["arr_estimate_s"] += day["arr_estimate_s"]
            times["ground_truth_fifo_s"] += sum(g["elapsed_s"] for g in day["truth"].values())
            result["daily"].setdefault(sym,[]).append(day)
    lines = ["# SZSE ETF ARR experiment","",f"{len(symbols)} ETFs, {len(dates)} dates, {args.train_days} training days. "
             f"Model {args.model}, fee {args.fee_rate:g}, {args.n_paths} paths, seed {args.seed}.",
             "", "| Sample | Offset | Score | Spearman | Top-3 recall | Top-5 recall |",
             "|---|---:|---|---:|---:|---:|"]
    calibration = []
    for sample in ("out_of_sample","in_sample"):
        group = result["evaluation"][sample] = {}
        for d in offsets:
            rows = []
            for sym in symbols:
                daily = result["daily"][sym]
                train,test = (daily[:args.train_days],daily[args.train_days:]) if sample=="out_of_sample" else (daily,daily)
                p = dict(fit(train,d,args.model),fee_rate=args.fee_rate)
                start = perf_counter()
                formula = formula_daily_pnl(**{k:v for k,v in p.items() if k not in ("markov_buy", "markov_sell", "coupled_as")})
                times["formula_s"] += perf_counter()-start
                mc,b0 = [simulate_vectorized_mc(**p,max_inventory_qty=cap,n_paths=args.n_paths,seed=args.seed)
                         for cap in (5*p["qty"],None)]
                times["mc_s"] += mc["elapsed_s"]+b0["elapsed_s"]
                pnl = [day["truth"][d]["daily_pnl"] for day in test]
                std = np.std(pnl)
                rows.append(dict(symbol=sym,params=p,formula=formula,mc=mc,mc_no_cap=b0,real_pnl=pnl,
                                 real_mean=np.mean(pnl),real_std=std,real_sharpe=np.mean(pnl)/std*np.sqrt(252) if std else 0.,
                                 real_full_fills=np.mean([day["truth"][d]["real_full_fills"] for day in test]),
                                 real_fills=np.mean([day["truth"][d]["fills"] for day in test])))
            m = evaluate(rows)
            group[d] = dict(symbols=rows,metrics=m)
            for model in ("formula","mc","mc_no_cap","mc_sharpe"):
                v = m[model]
                rho = "undefined" if v["rho"] is None else f'{v["rho"]:.3f}'
                lines.append(f'| {sample} | {d} | {model} | {rho} | {v["top3"]:.1%} | {v["top5"]:.1%} |')
            ratios = ["undefined" if m[k] is None else f"{m[k]:.3f}" for k in
                      ("mc_std_pnl_ratio","mc_mean_fills_ratio","formula_expected_fills_ratio","mc_full_fill_ratio")]
            calibration.append(f'| {sample} | {d} | {m["coverage"]:.1%} | {m["below_p5"]:.1%} | '+
                               " | ".join(ratios)+" |")
    lines += ["","| Sample | Offset | Coverage | Below P5 | MC/real SD | MC/real fills | Formula/real fills | MC/real full-fills |",
              "|---|---:|---:|---:|---:|---:|---:|---:|",*calibration,"",
              "Ratios exclude zero denominators. Top-K ties use symbol order. FIFO fills count execution reports.",
              "",*(f"- {k} = {v:.2f} s" for k,v in times.items())]
    for path in (args.output,args.report):
        path.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    args.report.write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
