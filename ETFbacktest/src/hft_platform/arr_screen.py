"""Two-stage SZSE ETF screening with daily-reset FIFO shadow orders."""
from collections import defaultdict
from datetime import date
import json
import math
from pathlib import Path
import re
from statistics import fmean

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import arr_mc, etl, fifo
from .data import load_day

ETF = r"^159[0-9]{3}\.SZ$"
OFFSETS = (0, 1, 2, 3, 4)
BAD_DATES = {"20260915", "20260917", "20260921", "20260923"}
TOTALS = ("acc_amount", "acc_volume", "trade_count")
COLUMNS = ["wind_code", "ts", *TOTALS, "bid_price_1", "ask_price_1",
           "bid_volume_1", "ask_volume_1"]


def _locked(ymd):
    root = Path(__file__).resolve().parents[3]/"hft-autofactor"
    for log in root.glob(".local_out*/explore/holdout_locks.jsonl"):
        if "daily" in log.parent.parent.name:
            continue
        for line in log.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                dates = json.loads(line)["holdout_dates"]
                if not isinstance(dates, list):
                    raise ValueError("Malformed intraday lock")
                if ymd in {str(d).replace("-", "") for d in dates}:
                    return True
    return False


def allowed_date(ymd):
    if not re.fullmatch(r"2026[0-9]{4}", ymd) or not "20260701" <= ymd <= "20260914":
        return False
    try:
        valid = date.fromisoformat(ymd).weekday() < 5
    except ValueError:
        return False
    return valid and not _locked(ymd)


def check_dates(dates, *, training=False):
    for day in dates:
        if not allowed_date(day) or (training and day >= "20260901"):
            raise ValueError(f"Outside ARR {'training' if training else 'development'} calendar: {day}")


def _quote_day(path, tick_units):
    day = {}
    with pq.ParquetFile(path) as quotes:
        for batch in quotes.iter_batches(columns=COLUMNS):
            table = pa.Table.from_batches([batch])
            table = table.filter(pc.match_substring_regex(table["wind_code"], ETF))
            if not len(table):
                continue
            stamp = table["ts"]
            if stamp.type.tz:
                stamp = stamp.cast(pa.timestamp(stamp.type.unit, tz="Asia/Shanghai"))
            # Compare time-of-day including fractional seconds at the endpoints.
            clock = pc.cast(pc.local_timestamp(stamp) if stamp.type.tz else stamp, pa.time64("ns"))
            ns = clock.cast(pa.int64()).to_numpy()
            active = np.zeros(len(table), dtype=bool)
            for begin, end in arr_mc.WINDOWS:
                active |= (ns >= begin * arr_mc.NS) & (ns <= end * arr_mc.NS)
            bid, ask = (table[c].to_numpy() for c in ("bid_price_1", "ask_price_1"))
            valid = active & (bid > 0) & (ask > bid)
            metrics = dict(valid=valid.astype("int64"), mid=np.where(valid, (ask+bid)/20000, 0.),
                           spread=np.where(valid, (ask-bid)/tick_units, 0.),
                           locked=(valid & (ask-bid == round(tick_units))).astype("int64"),
                           depth=np.where(valid, pc.fill_null(table["bid_volume_1"], 0).to_numpy(), 0))
            compact = table.select(["wind_code", *TOTALS])
            for name, values in metrics.items():
                compact = compact.append_column(name, pa.array(values))
            grouped = compact.group_by("wind_code").aggregate(
                [(k, "max") for k in TOTALS] + [(k, "sum") for k in metrics])
            for row in grouped.to_pylist():
                acc = day.setdefault(row["wind_code"], defaultdict(float))
                for k in TOTALS:
                    acc[k] = max(acc[k], row[k+"_max"] or 0)
                for k in metrics:
                    acc[k] += row[k+"_sum"]
    return day


def coarse_filter_quotes(raw_root, dates, min_daily_amount=50_000_000., min_daily_trades=5000,
                         top_n=25, tick=.001):
    if not dates or len(set(dates)) != len(dates) or top_n < 0 or tick <= 0:
        raise ValueError("require distinct dates, nonnegative top_n and positive tick")
    check_dates(dates)
    days = defaultdict(list)
    for ymd in dates:
        for symbol, row in _quote_day(Path(raw_root)/ymd/"quote.parquet", tick*10000).items():
            days[symbol].append(row)
    rows = []
    for symbol, sample in days.items():
        row = {f"mean_{k}": fmean(d[k] for d in sample) for k in TOTALS}
        count = sum(d["valid"] for d in sample)
        row.update(symbol=symbol, days_present=len(sample), valid_quotes=int(count),
                   valid_quotes_per_day=count/len(sample))
        for k, field in (("mid", "mean_mid"), ("spread", "mean_spread_ticks"),
                         ("locked", "lock_1tick_ratio"), ("depth", "mean_bid1_vol")):
            row[field] = sum(d[k] for d in sample)/count if count else None
        row["mean_vol_per_min"] = row["mean_acc_volume"]/240
        row["tick_over_mid"] = tick/row["mean_mid"] if count else None
        row["queue_depth_ratio"] = row["mean_bid1_vol"]/max(row["mean_vol_per_min"], 1) if count else None
        row["reasons"] = [reason for failed, reason in (
            (len(sample) != len(dates), "missing_days"),
            (row["mean_acc_amount"] < min_daily_amount, "low_amount"),
            (row["mean_trade_count"] < min_daily_trades, "low_trade_count"),
            (row["valid_quotes_per_day"] < 1000, "insufficient_quotes")) if failed]
        rows.append(row)
    rows.sort(key=lambda r: (-r["mean_trade_count"], -r["mean_acc_amount"], r["symbol"]))
    selected = []
    for row in rows:
        if not row["reasons"]:
            if len(selected) < top_n:
                selected.append(row["symbol"])
            else:
                row["reasons"].append("outside_top_n")
    return dict(selected=selected, symbols=rows)


def _verified(folder):
    if not allowed_date(folder.name):
        return False
    manifest = folder/"manifest.json"
    if not manifest.is_file():
        return False
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    return data.get("status") == "ok" and data.get("reconciliation", {}).get("verified") is True


def common_dates(split_root):
    sets = [{d.name for d in folder.glob("????????") if _verified(d)}
            for folder in Path(split_root).iterdir() if re.fullmatch(ETF, folder.name)]
    return sorted(set.intersection(*sets) - BAD_DATES) if sets else []


def split_candidates(raw_root, split_root, dates, symbols):
    check_dates(dates)
    for ymd in dates:
        etl.split_day(Path(raw_root)/ymd, ymd, symbols, Path(split_root), skip_existing=True, verify=True)


def _poisson_fit(deltas, counts, exposures):
    x, n, t = (np.asarray(values, dtype=float) for values in (deltas, counts, exposures))
    if x.shape != n.shape or x.shape != t.shape:
        raise ValueError("counts and exposures must align with deltas")
    valid = np.isfinite(x) & np.isfinite(n) & np.isfinite(t) & (n >= 0) & (t > 0)
    x, n, t = x[valid], n[valid], t[valid]
    fit = dict(A=None, k=None, r2=None, valid_points=len(x), method="poisson_mle", flag="insufficient_data")
    if len(np.unique(x)) < 3 or len(np.unique(x[n > 0])) < 2:
        return fit
    total = n.sum()
    target = n @ x / total
    lo, hi, k = -5., 20., 0.
    for _ in range(100):
        log_weights = np.log(t) - k*x
        shift = log_weights.max()
        weights = np.exp(log_weights - shift)
        norm = weights.sum()
        weights /= norm
        mean = weights @ x
        gradient = total*(mean-target)
        if abs(gradient) < 1e-10 or hi-lo < 1e-14:
            break
        if gradient > 0:
            lo = k
        else:
            hi = k
        variance = weights @ ((x-mean)**2)
        candidate = k + (mean-target)/variance if variance else math.inf
        k = candidate if lo < candidate < hi else (lo+hi)/2
    log_a = math.log(total/norm) - shift
    def deviance(log_mu):
        positive = n > 0
        return 2*(sum(n[positive]*(np.log(n[positive])-log_mu[positive])) + np.exp(log_mu).sum()-total)
    null = deviance(np.log(t) + math.log(total/t.sum()))
    model = deviance(log_weights + log_a)
    r2 = 1-max(0., model)/null if null > 0 and np.ptp(n/t) else 0.
    return dict(fit, A=math.exp(log_a), k=float(k), r2=float(r2),
                flag="ok" if r2 >= .8 and k > 0 else "model_unfit")


def fit_arrival_curve(deltas, lambdas, *, counts=None, exposures=None):
    if len(deltas) != len(lambdas):
        raise ValueError("deltas and lambdas must align")
    if counts is not None and exposures is not None:
        return _poisson_fit(deltas, counts, exposures)
    points = [(x, math.log(rate)) for x, rate in zip(deltas, lambdas) if rate > 0]
    fit = dict(A=None, k=None, r2=None, valid_points=len(points), flag="insufficient_data")
    if len(points) < 3:
        return fit
    fit["method"] = "log_ols"
    x, y = np.array(points).T
    dx, dy = x-x.mean(), y-y.mean()
    if dx @ dx == 0:
        return dict(fit, flag="model_unfit")
    slope = float(dx @ dy / (dx @ dx))
    r2 = float(1 - sum((dy-slope*dx)**2)/(dy @ dy)) if np.ptp(y) else 0.
    return dict(fit, A=math.exp(y.mean()-slope*x.mean()), k=-slope, r2=r2,
                flag="ok" if r2 >= .8 and slope < 0 else "model_unfit")


def load_fifo_day(symbol, ymd, split_root, cache_dir):
    check_dates([ymd])
    folder = (Path(split_root)/symbol/ymd).resolve()
    if not _verified(folder):
        raise ValueError(f"Expected verified split for {symbol} {ymd}")
    cfg = dict(instrument=symbol, exchange="SZSE", raw_path_template=str(folder),
               cache_dir=str(Path(cache_dir).resolve()), feed_latency_ns=0, price_special_orders=True)
    _, stats = load_day(cfg, folder, date.fromisoformat(ymd).isoformat(), fifo=True)
    history = stats["_fifo"][0]
    return fifo.build_l3_market_events(history, feed_latency_ns=0, price_special_orders=True), history


def _parameters(arr, horizon, offset):
    p = dict(mid_px=arr["mean_mid"], trading_seconds=arr["trading_seconds"], sigma_px=arr["sigma_px"])
    for side, name in (("B", "buy"), ("S", "sell")):
        cell = arr["offsets"][offset][side]
        p["lam_"+name] = cell["lam"]
        p["half_edge_"+name] = cell["half_edge"]
        p["as_"+name] = cell["as_px"][horizon]
    return p


def period_parameters(days, horizon, offset=0, model="v2"):
    """Pool a representative day's windows, weighting conditional costs by effective fills."""
    rows = [_parameters(day, horizon, offset) for day in days]
    p = {k: fmean(row[k] for row in rows) for k in rows[0]}
    p["qty"] = arr_mc.order_qty(p["mid_px"])
    mc = {}
    if model == "legacy" or any("ttl_s" not in day for day in days):
        return p, mc
    p.update(ttl_s=days[0]["ttl_s"], sigma_px=fmean(d.get("sigma_gk_px", d["sigma_px"]) for d in days))
    if len(days) == 1:
        p["qty"] = days[0].get("probe_qty", p["qty"])
    for side, name in (("B", "buy"), ("S", "sell")):
        cells = [day["offsets"][offset][side] for day in days]
        probes = sum(c["probe_count"] for c in cells)
        p["fill_prob_"+name] = sum(c["probe_count"]*c["fill_prob"] for c in cells)/max(1, probes)
        mc["markov_"+name] = tuple(fmean(c.get(key, c["fill_prob"]) for c in cells)
                                   for key in ("p_stay_fill", "p_enter_fill"))
    if all("intraday" in day["offsets"][offset]["B"] for day in days):
        regimes = []
        for bucket, _, _ in arr_mc.INTRADAY_BUCKETS:
            r = {}
            for side, name in (("B", "buy"), ("S", "sell")):
                groups = [d["offsets"][offset][side]["intraday"][bucket] for d in days]
                probes = sum(g["probes"] for g in groups)
                fills = [g["probes"]*g["fill_prob"] for g in groups]
                total = sum(fills)
                r.update(probes=probes/len(days))
                r["fill_prob_"+name] = total/max(1, probes)
                r["half_edge_"+name] = sum(f*g["half_edge"] for f, g in zip(fills, groups))/total if total else 0.
                r["as_"+name] = sum(f*g["as_px"][horizon] for f, g in zip(fills, groups))/total if total else 0.
            r["sigma_px"] = math.sqrt(sum(g["probes"] * d.get("intraday_sigma_px", {}).get(bucket, p["sigma_px"])**2
                                          for g, d in zip(groups, days))/max(1, probes))
            regimes.append(r)
        p["intraday_regimes"] = regimes
    return p, mc


def score_period(days, fee_rate, n_paths, seed):
    scores = {}
    for horizon in (1, 5):
        p, options = period_parameters(days, horizon)
        p["fee_rate"] = fee_rate
        scores[f"formula_pnl_{horizon}s"] = arr_mc.formula_daily_pnl(**p)["daily_pnl"]
    mc = arr_mc.simulate_vectorized_mc(**p, **options, max_inventory_qty=5*p["qty"], n_paths=n_paths, seed=seed)
    return dict(scores, mc_sharpe=mc["sharpe"], p5_pnl=mc["p5_pnl"], blocked_ratio=mc["blocked_ratio"])


def estimate_job(job):
    symbol, ymd, args = job
    events, history = load_fifo_day(symbol, ymd, args.split_root, args.cache_dir)
    arr = arr_mc.estimate_day_arr(events, history, offsets=OFFSETS, tick=.001, price_special_orders=True)
    return symbol, ymd, dict(arr=arr, **score_period([arr], args.fee_rate, args.n_paths, args.seed))


def summarize_symbol(daily, dates, args):
    days = [daily[d]["arr"] for d in dates]
    def score(sample):
        return score_period(sample, args.fee_rate, args.n_paths, args.seed)
    mid = len(days)//2
    result = dict(score(days), train=score(days[:mid]), holdout=score(days[mid:]))
    half = fmean(day["mean_half_spread_px"] for day in days)/.001
    deltas = [half+d for d in OFFSETS]
    for side, name in (("B", "buy"), ("S", "sell")):
        rates = [fmean(day["offsets"][d][side]["lam"] for day in days) for d in OFFSETS]
        counts, exposures = [], []
        for d in OFFSETS:
            pairs = []
            for day in days:
                c = day["offsets"][d][side]
                if "fill_count" in c and "alive_sec" in c:
                    pairs.append((c["fill_count"], c["alive_sec"]))
                elif "filled_qty_sum" in c:
                    pairs.append((c["filled_qty_sum"]/day["probe_qty"], c["probe_count"]*day["ttl_s"]))
            if len(pairs) == len(days):
                counts.append(sum(n for n, _ in pairs))
                exposures.append(sum(t for _, t in pairs))
        fit = (fit_arrival_curve(deltas, rates, counts=counts, exposures=exposures)
               if len(counts) == len(rates) else fit_arrival_curve(deltas, rates))
        probs = [day["offsets"][0][side]["fill_prob"] for day in days if "fill_prob" in day["offsets"][0][side]]
        result["mean_fill_prob_"+name] = fmean(probs) if probs else None
        used = [fit["A"]*math.exp(-fit["k"]*d) for d in deltas] if fit["flag"] == "ok" else rates
        result[name] = dict(fit, delta_ticks=deltas, empirical_lambda=rates, curve_lambda=used)
    for key in ("eta", "sign_ac1", "sig_noise_ratio"):
        values = [day[key] for day in days if key in day]
        result[key] = fmean(values) if values else None
    return result


def stability(rows, dates):
    cutoff = math.ceil(.3*len(rows))
    for horizon, key in ((5, "top30_day_ratio"), (1, "top30_day_ratio_1s")):
        hits = defaultdict(int)
        for day in dates:
            ranked = sorted(rows, key=lambda r: (-r["daily"][day][f"formula_pnl_{horizon}s"], r["symbol"]))
            for r in ranked[:cutoff]:
                hits[r["symbol"]] += 1
        for r in rows:
            r[key] = hits[r["symbol"]]/len(dates)
    return {key: arr_mc.spearman([r["train"][key] for r in rows], [r["holdout"][key] for r in rows])
            if len(rows) >= 2 else None for key in ("formula_pnl_5s", "mc_sharpe")}


def classify(row, min_stability_ratio=.5):
    flags = {row[k]["flag"] for k in ("buy", "sell")} - {"ok"}
    if row.get("eta") is not None and row["eta"] >= .45:
        flags.add("trending_flow")
    if row["lock_1tick_ratio"] >= .90:
        flags.add("spread_locked")
    if row["queue_depth_ratio"] > 10:
        flags.add("queue_too_long")
    a = [row[k]["A"] for k in ("buy", "sell")]
    if None not in a and max(a)/max(min(a), 1e-12) > 2:
        flags.add("asymmetric_liquidity")
    if "queue_too_long" in flags:
        tier, reason = "rejected", "queue_too_long"
    elif row["top30_day_ratio"] < min_stability_ratio:
        tier, reason = "rejected", "unstable_or_low_rank"
    elif "spread_locked" in flags:
        tier, reason = "confirm_robust", "spread_locked_needs_fifo_confirm"
    else:
        tier, reason = "candidate", "passed_arr_and_stability"
    return dict(tier=tier, reason=reason, flags=sorted(flags), positive_formula_5s=row["formula_pnl_5s"] > 0,
                positive_formula_1s=row["formula_pnl_1s"] > 0)


def truth_job(job):
    symbol, ymd, args, rule, risk, ref_mid = job
    events, history = load_fifo_day(symbol, ymd, args.split_root, args.cache_dir)
    truth = arr_mc.ground_truth(events, history, rule, risk, arr_mc.order_qty(ref_mid), 0, args.fee_rate,
                                price_special_orders=True)
    return symbol, ymd, truth


def compare_fifo(rows, truth):
    pairs = []
    for row in rows:
        symbol = row["symbol"]
        if symbol not in truth:
            continue
        pnl = [day["daily_pnl"] for day in truth[symbol].values()]
        mean, sd = fmean(pnl), np.std(pnl)
        pairs.append(dict(symbol=symbol, daily=truth[symbol], real_mean_pnl=mean,
                          real_sharpe=mean/sd*math.sqrt(252) if sd else 0.,
                          mc_sharpe=row["mc_sharpe"], formula_pnl_5s=row["formula_pnl_5s"]))
    rho = {key: {target: arr_mc.spearman([r[key] for r in pairs], [r[target] for r in pairs])
                 if len(pairs) >= 2 else None for target in ("real_sharpe", "real_mean_pnl")}
           for key in ("mc_sharpe", "formula_pnl_5s")}
    return dict(symbols=pairs, spearman=rho)

