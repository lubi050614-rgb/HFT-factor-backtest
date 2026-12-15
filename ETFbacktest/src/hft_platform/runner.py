from collections import Counter, deque
from dataclasses import replace
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4
import json
import re
import random

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from .data import load_day, Market
from .fifo import build_l3_market_events
from .config import RunConfig,RiskConfig
from .fifo_audit import evaluate_eligibility
from .risk import compliance_metrics
from .engine import Session
from .ledger import Portfolio, dec
from .latency import EmpiricalLatency
from .native import NativeBook
from .strategy import load_strategy


def read(path):
    return yaml.safe_load(path.read_text(encoding="utf-8-sig"))


def pick_rule(rows, data, date):
    symbol = data["instrument"]
    matches = [r for r in rows if r["exchange"] == data["exchange"] and str(r["effective"]) <= date
               and r["type"] == data.get("instrument_type",r["type"])
               and (r["symbol"] == symbol or (r["type"]=="future" and re.fullmatch(r["symbol"]+r"\d{3,4}",symbol)))]
    if not matches:
        raise ValueError(f"No effective rule for {symbol} on {date}")
    return max(matches,key=lambda r:(r["symbol"]==symbol,str(r["effective"])))


def win_rate(trades, *, quantity_weighted=False):
    lots = deque()
    wins = total = 0
    for row in trades:
        sign = 1 if row["side"]=="BUY" else -1
        qty = row["qty"]
        unit = (row["value"]+sign*row["fee"])/qty
        while qty and lots and lots[0][0] != sign:
            s,old,entry = lots.popleft()
            n = min(qty,old)
            weight = n if quantity_weighted else 1
            wins += weight * ((unit-entry)*s > 0)
            total += weight
            qty -= n
            if old > n:
                lots.appendleft((s,old-n,entry))
        if qty:
            lots.append((sign,qty,unit))
    return wins/total if total else None


def audited_events(events,audit):
    history,checks,_,special = audit
    allowed = {r["ts"]:r["eligible"] for r in checks}
    snapshots = {e.exch:e for e in events if e.kind=="quote"}
    events = [replace(e,invalid=True) if e.kind=="quote" and not allowed[e.exch] else e for e in events]
    received = {}
    prefix_local = 0
    for t,_,_,row in history:
        prefix_local = max(prefix_local,row["local_ts"])
        received[t] = prefix_local
    for r in special:
        t = r["start"]
        events.append(Market(t,received[t],"invalid",(),True))
    for r in checks:
        t = r["confirmed_at"]
        if t is not None:
            snap = snapshots[r["ts"]]
            events.append(replace(snap,exch=t,local=max(snap.local,received[t])))
    events.sort(key=lambda e:e.exch)
    return events


def run(path):
    path = Path(path).resolve()
    cfg = RunConfig.model_validate(read(path)).model_dump(mode="json",exclude_none=True)
    base = path.parent
    data,exe = cfg["data"],cfg["execution"]
    risk = RiskConfig.model_validate(read(base/cfg["risk_guard"]["config_path"])).model_dump(exclude_none=True)
    if risk["spread_warn_ticks"]>risk["spread_burst_ticks"]:
        raise ValueError("Spread warning threshold exceeds halt threshold")
    rules = read(base/exe["rules_path"])
    if cfg["risk_guard"].get("enabled",True) is False:
        raise ValueError("Phase one requires the external risk guard")
    if exe.get("allow_partial_fill",True) is False:
        raise ValueError("Partial-fill exchange required")
    if min(exe["entry_latency_ns"],exe["resp_latency_ns"],data.get("feed_latency_ns",0))<0 or min(exe["equity_grid_ns"],risk["stale_ns"])<=0:
        raise ValueError("Invalid clock configuration")
    dates = list(map(str,data["dates"]))
    if not dates or dates!=sorted(set(dates)):
        raise ValueError("Expected unique chronological dates")
    models = exe["queue_models"]
    if data["quote_source"] == "l3_book":
        if "historical_fifo" not in models:
            raise ValueError("L3 quotes require historical_fifo")
        data.setdefault("feed_latency_ns", 1_000_000)
    if not models or len(set(models))!=len(models) or set(models)-{"conservative","power_prob_3","historical_fifo"}:
        raise ValueError("Invalid queue models")
    adapter = data.get("adapter","nas_tick_parquet_v1")
    if adapter == "nas_tick_parquet_v1":
        loader = load_day
    else:
        module,name = adapter.split(":")
        loader = getattr(import_module(module),name)
    start = perf_counter()
    latency = EmpiricalLatency(base/exe["latency_path"]) if "latency_path" in exe else None
    days, audits = [], {}
    for date in dates:
        if "historical_fifo" in models:
            if loader is not load_day or data["exchange"]!="SZSE":
                raise ValueError("Historical FIFO requires SZSE order-level input")
            events,stats = loader(data,base,date,fifo=True)
            audits[date] = stats.pop("_fifo")
            if data["quote_source"] == "l3_book":
                events = build_l3_market_events(audits[date][0], exchange=data["exchange"],
                                                feed_latency_ns=data["feed_latency_ns"],
                                                price_special_orders=data["price_special_orders"])
            else:
                events = audited_events(events,audits[date])
        else:
            events,stats = loader(data,base,date)
        days.append((date,events,stats,pick_rule(rules,data,date)))
    summary = dict(config_hash=sha256(json.dumps([cfg,rules,risk],sort_keys=True,default=str).encode()).hexdigest(),
                   data_version={date:stats for date,_,stats,_ in days},models={},timings={},
                   coverage={},clock="nanoseconds")
    summary["timings"]["load_s"] = perf_counter()-start
    eligible, detail = evaluate_eligibility(
        summary["data_version"], has_fifo="historical_fifo" in models,
        min_fifo_ratio=data.get("fifo_align_min_ratio", 0.99))
    summary["robust_results_eligible"] = eligible
    summary["eligibility_detail"] = detail
    tables = {"orders":[],"trades":[],"equity_curve":[]}
    traces = []
    for model in models:
        start = perf_counter()
        portfolio = Portfolio(exe["initial_cash"])
        np.random.seed(cfg["seed"])
        random.seed(cfg["seed"])
        strategy = load_strategy(cfg["strategy"])
        daily,curve,trades = [],[],[]
        triggers = Counter()
        orders_sent = cancels_sent = peak_msgs = rate_rejects = 0
        invalid = duration = 0
        previous_mark = 0
        for date,events,stats,rule in days:
            portfolio.rollover()
            session = Session(events,portfolio,strategy,rule,
                              dict(exe,model=model,price_special_orders=data["price_special_orders"],
                                   latency_profile=latency,initial_mark=previous_mark,trace_fifo=bool(audits)),risk,
                              history=audits[date][0] if model=="historical_fifo" else None)
            tail = max([exe["entry_latency_ns"],*(latency.entry if latency else [])])+max(
                [exe["resp_latency_ns"],*(latency.response if latency else [])])
            cache = (base/data["cache_dir"]/(stats["data_hash"]+"-"+summary["config_hash"]+".npz")
                     if "cache_dir" in data else None)
            native = None
            if model!="historical_fifo":
                native = NativeBook(events,rule["tick"],model,session.end+tail+2,cache)
            session.native = native
            try:
                session.run()
            finally:
                if native:
                    native.bot.close()
            for key,rows in zip(tables,(session.history,session.trades,session.curve)):
                tables[key].extend(dict(row,model=model,date=date) for row in rows)
            traces.extend(dict(r,date=date,model=model) for r in session.queue_trace)
            curve.extend(row["equity"] for row in session.curve)
            trades.extend(session.trades)
            daily.append(curve[-1])
            previous_mark = session.mark
            orders_sent += session.orders_sent
            cancels_sent += session.cancels_sent
            peak_msgs = max(peak_msgs, session.peak_1s_msgs)
            rate_rejects += session.rate_limit_rejects
            triggers.update(session.triggers)
            invalid += session.invalid_ns
            duration += session.end-session.start
        initial = exe["initial_cash"]
        fees = sum(portfolio.fees.values())
        equity = portfolio.equity(session.mark,rule)
        signed = sum((dec(r["value_exact"])*(1 if r["side"]=="SELL" else -1) for r in trades),dec(0))
        trade_fees = sum((dec(r["fee_exact"]) for r in trades),dec(0))
        net_qty = sum(r["qty"]*(1 if r["side"]=="BUY" else -1) for r in trades)
        msg_fee = risk.get("msg_fee", 0.0)
        msg_fees = (orders_sent + cancels_sent) * dec(msg_fee)
        residual = equity-(dec(initial)+signed-trade_fees-msg_fees+net_qty*dec(session.mark)*rule["multiplier"])
        if trade_fees + msg_fees != fees or net_qty != portfolio.position:
            raise ArithmeticError("Fee or inventory reconciliation failed")
        if residual:
            raise ArithmeticError(f"ledger reconciliation difference {residual}")
        values = np.array([initial,*curve])
        daily_values = np.array([initial,*daily])
        ret = np.diff(daily_values)/daily_values[:-1]
        neg = np.sqrt(np.mean(np.minimum(ret,0)**2))
        annualize = len(ret) >= 252 and np.all(daily_values > 0)
        summary["models"][model] = dict(net_pnl=float(equity-dec(initial)),gross_pnl=float(equity-dec(initial)+fees),
            ending_equity=float(equity),fees=float(fees),fee_breakdown={k:float(v) for k,v in portfolio.fees.items()},
            compliance=compliance_metrics(orders_sent, cancels_sent, peak_msgs, rate_rejects, len(trades), msg_fee),
            reconciliation_difference=float(residual),daily_mean_trades=len(trades)/len(dates),
            turnover=sum(r["value"] for r in trades)/initial,win_rate=win_rate(trades),
            win_rate_basis="fifo_fragment",fifo_quantity_win_rate=win_rate(trades,quantity_weighted=True),
            day_win_rate=float(np.mean(ret > 0)), worst_daily_pnl=float(np.min(np.diff(daily_values))),
            max_drawdown=float(np.max(1-values/np.maximum.accumulate(values))),
            sharpe=float(np.mean(ret)/np.std(ret,ddof=1)*np.sqrt(252)) if annualize and np.std(ret)>0 else None,
            sortino=float(np.mean(ret)/neg*np.sqrt(252)) if annualize and neg else None,
            halt_triggers=dict(triggers),halt_count=sum(triggers.values()))
        summary["coverage"][model] = dict(invalid_ns=invalid,span_ns=duration)
        orders = [r for r in tables["orders"] if r["model"]==model]
        accepted = sum(r["qty"] for r in orders if r["status"]=="ACCEPTED")
        cancels = {(r["date"],r["order_id"]):r["ts"] for r in orders if r["status"]=="PENDING_CANCEL"}
        filled = sum(r["qty"] for r in trades)
        positive_orders = {(r["date"],r["order_id"]) for r in tables["trades"] if r["model"]==model}
        complete_orders = {(r["date"],r["order_id"]) for r in orders if r["status"]=="FILLED"}
        summary["models"][model].update(
            positive_order_rate=len(positive_orders)/orders_sent if orders_sent else None,
            full_order_rate=len(complete_orders)/orders_sent if orders_sent else None)
        summary["models"][model].update(filled_qty=filled,fill_rate=filled/accepted if accepted else None,
            mean_wait_ns=sum(r["wait_ns"]*r["qty"] for r in trades)/filled if filled else None,
            cancel_requests=len(cancels),qty_filled_before_cancel_request=sum(r["qty"] for r in tables["trades"]
            if r["model"]==model and (r["date"],r["order_id"]) in cancels and
            r["exchange_ts"]<=cancels[r["date"],r["order_id"]]))
        summary["timings"][model+"_s"] = perf_counter()-start
    pnls = [m["net_pnl"] for m in summary["models"].values()]
    summary["queue_sensitivity"] = [min(pnls),max(pnls)]
    if audits:
        by_print = {}
        for r in traces:
            by_print.setdefault((r["ts"],r["trade_id"]),[]).append(r)
        summary["first_fill_divergence"] = None
        for (ts,tid),rows in sorted(by_print.items()):
            qty = Counter({m:0 for m in models})
            for r in rows:
                qty[r["model"]] += r["filled"]
            if len(set(qty.values()))>1:
                summary["first_fill_divergence"] = dict(ts=ts,trade_id=tid,quantity=qty,decisions=rows)
                break
    out = base/cfg["output"]["dir"]
    out.mkdir(parents=True,exist_ok=True)
    target = out/uuid4().hex
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)/"run"
        stage.mkdir()
        for date,(_,checks,diffs,special) in audits.items():
            for label,rows in (("checks",checks),("differences",diffs),("special",special)):
                pq.write_table(pa.Table.from_pylist(rows),stage/f"fifo_{label}_{date}.parquet")
        for name,rows in tables.items():
            if cfg["output"].get("save_"+name,True):
                cols = {"orders":"ts order_id status qty side price tif offset reason exchange_ts",
                        "trades":"ts exchange_ts order_id side offset qty price value fee value_exact fee_exact wait_ns source_order_id source_trade_id ahead_before source_qty",
                        "equity_curve":"ts equity position cash available_cash mark"}[name].split()+["model","date"]
                strings = {"status","reason","side","tif","offset","model","date","value_exact","fee_exact"}
                integers = {"ts","order_id","qty","exchange_ts","position","wait_ns","source_order_id","source_trade_id","source_qty"}
                schema = pa.schema([(c,pa.string() if c in strings else pa.int64() if c in integers else pa.float64()) for c in cols])
                pq.write_table(pa.Table.from_pylist(rows,schema=schema),stage/(name+".parquet"))
        (stage/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
        stage.rename(target)
    return target
