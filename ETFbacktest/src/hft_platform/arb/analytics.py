"""Reconstruct cash flows from tagged fills and the original CR obligations."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from decimal import Decimal

import numpy as np

from .feed import MarketView
from .pcf import SubstituteFlag
from .portfolio import ZERO


@dataclass
class RoundTripRecord:
    arb_id: str
    direction: str
    start_ts: int
    end_ts: int
    baskets: int
    etf_shares: int
    theoretical_edge: Decimal = ZERO
    etf_slippage: Decimal = ZERO
    basket_slippage: Decimal = ZERO
    cash_sub_pnl: Decimal = ZERO
    legging_pnl: Decimal = ZERO
    fees_and_tax: Decimal = ZERO
    net_pnl: Decimal = ZERO
    etf_cash_flow: Decimal = ZERO
    stock_cash_flow: Decimal = ZERO
    cr_cash_flow: Decimal = ZERO
    settlement_cash_flow: Decimal = ZERO
    residual_mark_value: Decimal = ZERO
    pending_value: Decimal = ZERO
    message_fee: Decimal = ZERO
    cash_component_pnl: Decimal = ZERO  # Included in cash_sub_pnl.
    residual_qty: int = 0
    residual_value: Decimal = ZERO
    stress_loss: Decimal = ZERO
    executable_value: Decimal = ZERO
    immediate_net_edge: Decimal | None = None


def _obligation(item, marks):
    """Return realized cash or the fair value of the pending cash receipt."""
    return item.frozen_amount + item.signed_value(marks)


def _slice_value(levels, qty):
    # VWAP can be a recurring decimal. Keep the original price ladder for partial fills.
    amount = ZERO
    for price, size in levels:
        take = min(qty, size)
        amount += price * take
        qty -= take
        if not qty:
            break
    return amount


def _round(arb_id, meta, orders, fills, events, etf, obligations, marks, msg_fee):
    times = [o["ts"] for o in orders] + [e.ts for e in events]
    if not times:
        return
    premium = any(o["tag"].endswith((":BASKET_BUY", ":ETF_SELL")) for o in orders)
    if events:
        premium = events[0].direction == "CREATE"
    direction = meta.get("direction", "PREMIUM" if premium else "DISCOUNT")
    sign = 1 if direction == "PREMIUM" else -1
    accepted = [e for e in events if e.status == "ACCEPTED"]
    record = RoundTripRecord(
        arb_id, direction, meta.get("start_ts", min(times)), max(times),
        meta.get("baskets", sum(e.baskets for e in accepted)),
        meta.get("etf_shares", sum(e.etf_shares for e in accepted)),
    )
    inventory = Counter()
    for key in ("residual_qty", "residual_value", "stress_loss", "executable_value", "immediate_net_edge"):
        if key in meta:
            setattr(record, key, meta[key])
    ordinary_qty, ordinary_flow = Counter(), Counter()
    chase = ZERO
    record.message_fee = msg_fee * sum(o["status"] in ("PENDING_NEW", "PENDING_CANCEL") for o in orders)
    record.fees_and_tax = record.message_fee
    for fill in fills:
        symbol = fill["symbol"]
        side = 1 if fill["side"] == "SELL" else -1
        flow = side * fill["value"]
        inventory[symbol] -= side * fill["qty"]
        record.fees_and_tax += fill["fee"]
        if symbol == etf:
            record.etf_cash_flow += flow
        else:
            record.stock_cash_flow += flow
        if fill["tag"].endswith(":CHASE"):
            chase += flow
        else:
            ordinary_qty[symbol] += side * fill["qty"]
            ordinary_flow[symbol] += flow

    for event in accepted:
        factor = 1 if event.direction == "CREATE" else -1
        inventory[etf] += factor * event.etf_shares
        for s, qty in event.physical_deliveries.items():
            inventory[s] -= factor * qty
        record.fees_and_tax += event.cr_fee
        for item in obligations[event.cr_id]:
            record.cr_cash_flow -= item.frozen_amount
            if item.kind == "CASH_COMPONENT_DIFF":
                record.cash_component_pnl += item.component_value - item.reference_amount
            cash = _obligation(item, marks)
            if item.settled:
                record.settlement_cash_flow += cash
            elif item.advanced_on:
                record.settlement_cash_flow += item.advance + item.frozen_amount
                record.pending_value += item.signed_value(marks) - item.advance
            else:
                record.pending_value += cash

    holdings = sum((qty * marks[s] for s, qty in inventory.items() if qty), ZERO)
    record.residual_mark_value = holdings + record.pending_value
    record.net_pnl = (record.etf_cash_flow + record.stock_cash_flow + record.cr_cash_flow
                      + record.settlement_cash_flow + record.residual_mark_value - record.fees_and_tax)

    # Price ordinary fills against their own slice of the trigger notional.
    # Assign the rest of the original hedge to chase/marks, never to ordinary slippage.
    values = dict(meta.get("basket_values", {}))
    if "etf_value" in meta:
        values[etf] = meta["etf_value"]
    levels = meta.get("benchmark_levels", {})
    references = {}
    benchmark = ZERO
    for s, flow in ordinary_flow.items():
        reference = flow
        if s in levels:
            reference = _slice_value(levels[s], abs(ordinary_qty[s]))
            if ordinary_qty[s] < 0:
                reference = -reference
        references[s] = reference
        benchmark += reference
        if s == etf:
            record.etf_slippage += reference - flow
        else:
            record.basket_slippage += reference - flow

    cr_value = record.cr_cash_flow + record.settlement_cash_flow + record.pending_value
    if "theoretical_edge" in meta and etf in values:
        record.theoretical_edge = meta["theoretical_edge"]
        planned = sign * (values[etf] - sum((v for s, v in values.items() if s != etf), ZERO))
        planned_cash = -sign * (meta["est_cash_component"] + meta["cash_sub_value"])
        if accepted:
            # A buy shortfall covered by additional cash substitution avoids
            # paying the unfilled slice of the physical basket.
            replaced = ZERO
            if sign == 1:
                for s in values.keys() - {etf}:
                    replaced += values[s] + references.get(s, ZERO)
            record.cash_sub_pnl = cr_value - planned_cash + replaced
            record.legging_pnl = chase + holdings - (planned + replaced - benchmark)
        else:
            # Failed opening: reverse the unrealized opportunity, mark actual inventory.
            record.legging_pnl = holdings + chase + benchmark - record.theoretical_edge
    else:
        # No trigger snapshot (custom strategy): use execution prices as the benchmark.
        record.cash_sub_pnl = record.cash_component_pnl
        record.theoretical_edge = benchmark + cr_value - record.cash_component_pnl
        record.legging_pnl = chase + holdings
    attributed = (record.theoretical_edge - record.etf_slippage - record.basket_slippage
                  + record.cash_sub_pnl + record.legging_pnl - record.fees_and_tax)
    if attributed != record.net_pnl:
        raise ArithmeticError(f"Attribution mismatch for {arb_id}: {attributed} != {record.net_pnl}")
    return asdict(record)


def _analyze(orders, fills, cr_events, etf, portfolio, marks, msg_fee, trigger_meta):
    groups = defaultdict(lambda: ([], [], []))
    for i, entries in enumerate((orders, fills, cr_events)):
        for entry in entries:
            tag = entry.tag if i == 2 else entry["tag"]
            arb_id, sep, _ = tag.partition(":")
            if arb_id and sep:
                groups[arb_id][i].append(entry)
            else:
                groups["__UNATTRIBUTED__"][i].append(entry)
    obligations = defaultdict(list)
    for item in portfolio.pending_settlements:
        obligations[item.cr_id].append(item)
    rows = []
    for arb_id, logs in groups.items():
        row = _round(arb_id, trigger_meta.get(arb_id, {}), *logs, etf, obligations, marks, msg_fee)
        if row:
            rows.append(row)
    return sorted(rows, key=lambda r: (r["start_ts"], r["arb_id"]))


def analyze_round_trips(session, trigger_meta=None) -> list[dict]:
    if trigger_meta is None:
        trigger_meta = getattr(session.strategy, "round_triggers", {})
    return _analyze(session.orders_log, session.trades_log, session.cr_events_log,
                    session.pcf.etf_symbol, session.portfolio, {**session.portfolio.last_marks, **session.market.marks()},
                    session.risk_guard.config.msg_fee, trigger_meta)


def cash_attribution(daily, obligations):
    """Move published surprises to trade dates in a separate, ex-post view."""
    published, earned, missing = Counter(), Counter(), Counter()
    for item in obligations:
        if item.kind != "CASH_COMPONENT_DIFF":
            continue
        if item.announced_amount is None:
            missing[item.trade_date] += 1
            continue
        change = item.announced_amount - item.reference_amount
        published[item.visible_date] += change
        earned[item.trade_date] += change
    rows = []
    for record in daily:
        day = record["trade_date"]
        asof = record["net_pnl"]
        rows.append(dict(trade_date=day, asof_net_pnl=asof,
                         announcement_pnl=published.get(day, ZERO),
                         trade_date_adjustment=earned.get(day, ZERO),
                         unannounced=missing[day],
                         restated_net_pnl=None if missing[day] else asof - published[day] + earned[day]))
    return rows


def _iopv_diffs(events, pcf, max_samples=5000):
    view = MarketView()
    required = {c.symbol for c in pcf.components if c.shares and c.substitute_flag != SubstituteFlag.MUST}
    missing = required.copy()
    diffs = []
    for event in events:
        if len(diffs) >= max_samples:
            break
        if event.kind == "l3_raw":
            continue
        book = event.payload
        view.update(book)
        if event.symbol in required:
            if book.valid and book.mark_price > 0:
                missing.discard(event.symbol)
            else:
                missing.add(event.symbol)
        if (event.symbol != pcf.etf_symbol or missing or not book.iopv
                or not book.iopv.is_finite() or book.iopv <= 0):
            continue
        calculated = view.calc_iopv(pcf)
        if calculated is not None:
            diffs.append(float((calculated - book.iopv) * 10000 / book.iopv))
    return diffs


def _iopv_stats(diffs):
    absolute = np.abs(diffs)
    return dict(samples=len(diffs), mean_diff_bps=float(np.mean(diffs)) if diffs else None,
                median_abs_diff_bps=float(np.median(absolute)) if diffs else None,
                p95_abs_diff_bps=float(np.percentile(absolute, 95)) if diffs else None,
                max_abs_diff_bps=float(np.max(absolute)) if diffs else None)


def compare_iopv_accuracy(events, pcf, max_samples=5000) -> dict:
    return _iopv_stats(_iopv_diffs(events, pcf, max_samples))


def build_arb_report_md(summary: dict, round_trips: list[dict], iopv_stats: dict | None = None) -> str:
    def fmt(x):
        if x is None:
            return "—"
        return f"{x:,.6f}" if isinstance(x, (float, Decimal)) else str(x)

    lines = [f"# ETF 套利回测评审 · {summary.get('etf_symbol', '')}"]

    def table(title, rows):
        lines.extend(["", f"## {title}", "", "| 指标 | 数值 |", "|---|---:|"])
        lines.extend(f"| {label} | {fmt(value)} |" for label, value in rows)

    table("核心绩效", [
        ("交易日数", summary.get("trading_days")), ("期初权益", summary.get("initial_equity")),
        ("期末权益", summary.get("final_equity")), ("净盈亏", summary.get("net_pnl")),
        ("累计收益率", summary.get("total_return")), ("年化收益率（252 日）", summary.get("annualized_return")),
        ("成交笔数", summary.get("trades")), ("套利回合数", len(round_trips)),
        ("未平残仓（股）", summary.get("residual_positions") or "无"),
        ("交易日胜率", summary.get("day_win_rate")), ("期末估值回合胜率", summary.get("round_win_rate")),
        ("最差日损益", summary.get("worst_day")), ("峰值资金占用", summary.get("peak_cash_used")),
        ("历史最大资金缺口", summary.get("peak_shortfall")),
        ("最大回撤", summary.get("max_drawdown")), ("回撤谷底日期", summary.get("drawdown_day")),
        ("峰值总敞口", summary.get("peak_gross_notional")), ("未归类损益", summary.get("unattributed_pnl")),
    ])
    fees = summary.get("fees", {})
    table("费用与印花税", [(label, fees.get(key, 0)) for label, key in [
        ("佣金", "commission"), ("过户费", "transfer_fee"), ("印花税", "stamp_duty"),
        ("申购费", "create_fee"), ("赎回费", "redeem_fee"), ("报单费", "message"),
    ]])
    table("申赎与退补款", [
        ("申购", summary.get("creates")), ("赎回", summary.get("redeems")),
        ("申赎拒绝", summary.get("cr_rejected")), ("已结算笔数", summary.get("settlements")),
        ("已结算退补及现金差额损益", summary.get("settlement_pnl")),
        ("现金差额待公告笔数", summary.get("unannounced_components")),
        ("代买卖待确认笔数", summary.get("unconfirmed_substitutions")),
        ("应收含估值", summary.get("pending_receivables")), ("应付含估值", summary.get("pending_payables")),
        ("现金差额冻结额", summary.get("cash_frozen_component")),
        ("期末可用资金", summary.get("available_cash")),
        ("待结算笔数", summary.get("pending_settlements")), ("待结算净值", summary.get("pending_net_value")),
    ])
    lines.extend(["", "日账户按公告可见日计损益。现金差额按交易日重述的结果单列，缺公告时留空。"])
    lines.extend(["", "未收到代买卖确认的部分保留估值。消息延迟及费用按配置模拟，未做实盘校准。",
                  "有未结义务、资金缺口、缺价或连续交易不足 252 日时不展示年化。"])
    stats = iopv_stats if iopv_stats is not None else summary.get("iopv_stats")
    if stats is not None:
        table("IOPV 对账误差（bps）", [(label, stats.get(key)) for label, key in [
            ("样本数", "samples"), ("平均偏差", "mean_diff_bps"), ("绝对偏差中位数", "median_abs_diff_bps"),
            ("绝对偏差 P95", "p95_abs_diff_bps"), ("最大绝对偏差", "max_abs_diff_bps"),
        ]])
        if not stats.get("samples"):
            lines.extend(["", "没有同时具备正值源 IOPV 和完整成分股报价的快照，无法计算误差。"])
    lines.extend(["", "## 回合归因明细", "",
                  "| 日期 | 回合 | 方向 | 篮数 | 理论毛利 | ETF 滑点 | 篮子滑点 | 现金替代及差额 | 残仓损益 | 费用税费 | 净盈亏 |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for row in round_trips:
        lines.append("| " + " | ".join(fmt(row.get(k)) for k in (
            "trade_date", "arb_id", "direction", "baskets", "theoretical_edge", "etf_slippage",
            "basket_slippage", "cash_sub_pnl", "legging_pnl", "fees_and_tax", "net_pnl",
        )) + " |")
    if not round_trips:
        lines.extend(["", "本次回测无带回合标记的委托或申赎。"])
    diff = summary.get("reconciliation_diff")
    result = "未校验" if diff is None else ("通过" if Decimal(str(diff)) == 0 else "未通过")
    table("资金权益勾稽", [("回合净盈亏合计", summary.get("round_pnl")),
                       ("底仓盯市损益", summary.get("seed_position_pnl")),
                       ("勾稽差额", diff), ("零差额断言", result)])
    return "\n".join(lines) + "\n"
