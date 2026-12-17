"""Fixed-policy rolling accounts on admitted, continuous development windows."""
from collections import Counter
from copy import copy
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from dataclasses import replace
from datetime import date
from decimal import Decimal as D
from pathlib import Path
from time import monotonic
import json
import hashlib
import pyarrow.parquet as pq
from hft_platform.data import ORDER, TRADE, DEPTH
import sys

from arbbench import grid, panel_run
from arbbench.panel import BT, CAL, ETF, META, PCF, STORE, prepare_basket_day
from arbbench.protocol import guard, record, sha
from backtest_review.verify_cash import read_pcf
from hft_platform.arb import (ArbRiskGuard, CreationRedemptionEngine, FeeSchedule,
    MultiAssetPortfolio, PCFSnapshot, load_basket_events)
from hft_platform.arb.analytics import _analyze
from hft_platform.arb.runner import _calendar

ROOT = STORE / "p0_1"
OUT = Path(__file__).parent
MODES = {"original": "legacy", "strict": "strict", "residual": "residual", "factor": "residual"}
WINDOWS = {"june": ("20260615","20260616","20260617"),
           "september": ("20260909","20260910","20260911","20260914")}


class Scan(grid.Scan):
    """The admission test only asks whether any expiry precedes the signal."""
    def _open(self, ctx, book, premium, threshold):
        super()._open(ctx, book, premium, threshold)
        group = self.signals.get(self.key)
        if group and group[-1].expiry:
            group[-1].expiry = {"earliest":min(group[-1].expiry.values())}


class Replay(panel_run.PanelReplay):
    diagnostics = None

    def _callback(self,method,*args):
        st = self.strategy
        if (self.diagnostics is not None and method.__name__ == "on_market"
                and id(args[0]) in st.candidates):
            return self._observe_candidate(method, args)
        return self._dispatch(method, args)

    def _observe_candidate(self, method, args):
        st, p = self.strategy, self.portfolio
        n = st.daily_rounds
        power = p.buying_power
        reason = (st.state if st.state != "IDLE" else "round_limit" if n >= st.max_daily_rounds
                  else "cooldown" if self.now < st.next_open else "not_opened")
        result = self._dispatch(method, args)
        if st.daily_rounds > n:
            reason = "opened"
        diag = self.diagnostics
        diag["counts"][reason] += 1
        if reason not in diag["first"] or reason == "opened":
            obs = dict(ts=self.now, power=power, directions=[
                "premium" if x.premium else "discount" for x in st.candidates[id(args[0])]])
            diag["first"].setdefault(reason, obs)
            if reason == "opened":
                diag["openings"][st.arb_id] = obs
        return result

    def _dispatch(self, method, args):
        st = self.strategy
        if (method.__name__ in ("on_market","on_timer") and st.state.startswith("SELLING")
                and not st._pending and self.now < st.next_retry):
            # Screened reloads the complete signal at the next entry.
            return
        return super()._callback(method,*args)

    def _account_view(self):
        # The fixed strategies only consume free cash, fee methods and sellable buckets.
        p = copy(self.portfolio)
        p.positions = {s: copy(b) for s, b in p.positions.items()}
        p.pending_settlements = [copy(i) for i in p.pending_settlements
                                 if not i.settled and i.announced_amount is not None]
        p.cash_ledger = []
        p.fees, p.last_marks, p._orders = p.fees.copy(), p.last_marks.copy(), {}
        return p


def payload_digest(path):
    """Hash exactly the feed fields in file order, excluding converter provenance."""
    feed = {"etf_order.parquet":ORDER,"etf_trade.parquet":TRADE,
            "basket_quotes.parquet":(*DEPTH,"price","last_price","pre_close","iopv","limit_up","limit_down",
                "valid","halted","acc_volume","trade_count","acc_amount","amount")}
    h = hashlib.sha256()
    with pq.ParquetFile(path) as f:
        cols = [c for c in ("wind_code","ts",*feed[path.name]) if c in f.schema_arrow.names]
        for batch in f.iter_batches(batch_size=32768,columns=cols,use_threads=False):
            h.update(batch.replace_schema_metadata(None).serialize())
    return h.hexdigest()


def prepare(day):
    guard("panel", [day])
    root = ROOT / ETF / day
    if not (root / "pcf.json").exists():
        prepare_basket_day(ETF, day, BT / day[:6], PCF, META, ROOT)
    meta = json.loads((STORE / ETF / day / "checked.json").read_text())
    for name in ("basket_quotes.parquet", "etf_order.parquet", "etf_trade.parquet", "manifest.json"):
        # Windows baseline JSON used CRLF. The NAS v2 converter adds provenance columns.
        digest = sha(root/name)
        if name=="manifest.json":
            digest = hashlib.sha256((root/name).read_bytes().replace(b"\r\n",b"\n").replace(b"\n",b"\r\n")).hexdigest()
        expected = meta.get("feed_sha256",{}).get(name)
        if digest != meta["hashes"][name] and (not expected or payload_digest(root/name)!=expected):
            raise ArithmeticError((day, name))
    pcf = PCFSnapshot.from_dict(json.loads((root / "pcf.json").read_text(encoding="utf8")))
    if pcf.trade_date != date.fromisoformat(day).isoformat() or pcf.etf_symbol != ETF or not pcf.pre_date:
        raise ValueError("Invalid PCF")
    if pcf != read_pcf(day):
        raise ValueError("Stale PCF cache")
    return root, pcf


def screened(raw, mode, fees):
    # The strict and discounted rules can only remove legacy opportunities.
    if mode == "legacy":
        return raw
    out = {}
    for key, group in raw.items():
        for signal in group:
            missing = {s: l for s, l in signal.legs.items() if l.residual_qty}
            if missing and mode == "strict":
                continue
            if missing:
                legs, adjustment = signal.legs.copy(), D(0)
                for s, leg in missing.items():
                    loss = leg.residual_value * D(".001")
                    fee = MultiAssetPortfolio.calc_trade_fee(s,False,"SELL",leg.value-loss,fees)["total"]
                    adjustment += loss + fee - leg.fee
                    legs[s] = replace(leg, value=leg.value-loss, stress_loss=loss, fee=fee)
                signal = replace(signal,legs=legs,total=signal.total-adjustment,
                                 numerator=signal.numerator-adjustment*10000)
            if signal.clears(1,1):
                out.setdefault(key,[]).append(signal)
    return out


def run_day(d,accounts,daily,start,trace=False,experiment=None):
    calendar = _calendar(CAL,[date.fromisoformat(d)])
    cr = CreationRedemptionEngine(settlement_date=calendar)
    fees = FeeSchedule()
    logs,rows,diagnostics = {},{},{}
    root, pcf = prepare(d) if experiment is None else experiment.prepare(d)
    hashes = {name:sha(root/name) for name in ("pcf.json","basket_quotes.parquet",
                                                 "etf_order.parquet","etf_trade.parquet")}
    cfg = panel_run.config(d)
    params = dict(cfg.strategy.params,min_premium_bps=1,min_discount_bps=1,exit_mode="legacy",
                  rejection_retry_ns=5_000_000_000)
    carried = set().union(*(p.last_marks.keys() for p in accounts.values()))
    tape = load_basket_events(root,pcf,etf_mode="l3_fifo",feed_latency_ns=cfg.data.feed_latency_ns,
                              extra_symbols=carried-set(pcf.all_symbols()))
    signals, _ = Scan(**params).scan(tape,pcf,cfg.execution)
    print(d,"screen",len(signals),round(monotonic()-start),flush=True)
    for k, mode in (MODES if experiment is None else experiment.modes).items():
        p = accounts[k]
        p.rollover_day()
        p.peak_cash_used = p.initial_cash - p.cash_available
        options = dict(params,exit_mode=mode)
        st = (panel_run.Routed("gated_post" if k=="factor" else "original",**options)
              if experiment is None else experiment.strategy(k, cfg.risk, options))
        st.candidates = screened(signals,mode,fees)
        session = Replay if experiment is None else experiment.session
        s = session(tape,pcf,p,cr,st,fees,ArbRiskGuard(cfg.risk),etf_mode="l3_fifo",
                   equity_grid_ns=cfg.execution.equity_grid_ns)
        if trace and k in ("factor","residual"):
            s.diagnostics = diagnostics[k] = dict(counts=Counter(),first={},openings={},sales=st.sales)
        s.run()
        equity = s.equity_curve[-1]["equity"]
        previous = daily[k][-1]["equity"] if daily[k] else p.initial_cash
        logs[k] = (s.orders_log,s.trades_log,s.cr_events_log,st.round_triggers)
        needed = {sym for sym,b in p.positions.items() if b.total()}
        needed.update(i.symbol for i in p.pending_settlements if not i.settled
                      and i.kind.endswith("_CASH_SUB") and i.announced_amount is None)
        exposure = s.risk_guard.exposures(p,s.market)
        if exposure[3] or needed-s.market.marks().keys():
            raise ArithmeticError((d,k,"missing marks"))
        item = dict(day=d,equity=equity,pnl=equity-previous,orders=s.risk_guard.orders,
                    fills=len(s.trades_log),rounds=len(st.round_triggers),
                    cr=sum(e.status=="ACCEPTED" for e in s.cr_events_log),
                    rejected=dict(Counter(e.reason for e in s.cr_events_log if e.status=="REJECTED")),
                    order_rejections=dict(Counter(o.reason for o in s.orders_log if o.status=="REJECTED")),
                    cash_peak=p.peak_cash_used, available=p.cash_available,shortfall=p.peak_shortfall,
                    pending=sum(not i.settled for i in p.pending_settlements),
                    unannounced=sum(i.kind=="CASH_COMPONENT_DIFF" and i.announced_amount is None
                                    for i in p.pending_settlements),
                    buying_power=p.buying_power, known_topups=p.known_topups,
                    settled=sum(i.settled for i in p.pending_settlements),
                    fees_to_date=sum(p.fees.values()), payments_to_date=len(p.cash_ledger),
                    marked_pending=p.pending_net_value(p.last_marks),
                    holdings=sum(b.total()>0 for b in p.positions.values()),
                    inventory={x:b.total() for x,b in p.positions.items() if b.total()},
                    peak_gross=max(r["gross_notional"] for r in s.equity_curve),
                    peak_net=max(r["unhedged_notional"] for r in s.equity_curve),
                    pending_delta=s.equity_curve[-1]["pending_delta"],
                    stale_marks=sorted({sym for sym,b in p.positions.items() if b.total()}-s.market.books.keys()),
                    exit_short=sum(t["residual_qty"]>0 for t in st.round_triggers.values()),
                    residual_value=sum(t["residual_value"] for t in st.round_triggers.values()),
                    stress_loss=sum(t["stress_loss"] for t in st.round_triggers.values()),
                    factor_actions=sum(t["post"] for t in st.sales.values()))
        rows[k] = item
        if experiment is not None:
            diagnostics[k] = experiment.diagnostics(s)
        print(d,k,item["rounds"],item["pnl"],round(monotonic()-start),flush=True)
        del s,st
    return accounts,logs,rows,hashes,diagnostics


def run(window, observer=None):
    days = WINDOWS[window]
    record("stage_replay","panel",days,threshold_bp=1,stress_bp=10,execution="gated_post",retry_s=5)
    calendar = _calendar(CAL, [date.fromisoformat(d) for d in days])
    if any(calendar(date.fromisoformat(d),1)!=date.fromisoformat(e) for d,e in zip(days,days[1:])):
        raise ValueError("Non-contiguous dates")
    accounts = {k:MultiAssetPortfolio(10000000) for k in MODES}
    logs = {k:[] for k in MODES}
    daily = {k:[] for k in MODES}
    start = monotonic()
    inputs = {"calendar":sha(CAL),"strategy":sha(BT/"configs/runs/arb_159915.yaml")}
    for d in days:
        # Reclaim the complete tape and native allocation pools between days.
        # Only account state and compact order/round records cross the process boundary.
        with ProcessPoolExecutor(1,mp_context=get_context("spawn")) as worker:
            before = accounts
            accounts,day_logs,day_rows,hashes,diag = worker.submit(
                run_day,d,accounts,daily,start,observer is not None).result()
        if observer is not None:
            observer(d,before,accounts,day_logs,day_rows,diag)
        inputs[d] = hashes
        for k in MODES:
            logs[k].append(day_logs[k])
            daily[k].append(day_rows[k])
    result = {}
    for k,p in accounts.items():
        rows=[]
        for day,(orders,trades,events,meta) in zip(days,logs[k],strict=True):
            group = _analyze(orders,trades,events,ETF,p,p.last_marks,D(0),meta)
            if len(group)!=len(meta):
                raise ArithmeticError("Missing round")
            rows.extend(dict(r,day=day) for r in group)
        pnl = sum((r["net_pnl"] for r in rows),D(0))
        if pnl != daily[k][-1]["equity"] - p.initial_cash:
            raise ArithmeticError((window,k,pnl,daily[k][-1]))
        result[k] = dict(whole_account_pnl=pnl,delta=pnl-sum(x["pnl"] for x in daily["original"]),
                         reconciliation_diff=pnl-daily[k][-1]["equity"]+p.initial_cash,
                         paired_daily=[a["pnl"]-b["pnl"] for a,b in zip(daily[k],daily["original"])],
                         positive_rounds=sum(r["net_pnl"]>0 for r in rows),
                         longest_round_ns=max((r["end_ts"]-r["start_ts"] for r in rows),default=None),
                         worst_round=min((r["net_pnl"] for r in rows),default=None),
                         worst_day=min(x["pnl"] for x in daily[k]),peak=max(x["cash_peak"] for x in daily[k]),
                         pending=daily[k][-1]["pending"],rounds=len(rows),daily=daily[k])
    grid.write(OUT/("inputs_"+window+".json"),inputs)
    grid.write(OUT/("final_"+window+".json"),result)


if __name__ == "__main__":
    for name in sys.argv[1:] or WINDOWS:
        run(name)
