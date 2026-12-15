"""Risk decisions over locally visible market state."""
from collections.abc import Mapping
from decimal import Decimal
from statistics import pstdev


def assess(now, last_quote, depth, valid, baseline, tick, position, changes,
           reference_outlier, cooldown_until, config):
    reason = ""
    if not valid:
        reason = "DATA_INVALID"
    elif now-last_quote >= config["stale_ns"]:
        reason = "stale"
    elif reference_outlier:
        reason = "reference_deviation"
    else:
        bids,asks = depth
        spread = round((asks[0][0]-bids[0][0])/tick)
        if spread >= config["spread_burst_ticks"]:
            reason = "spread"
        elif min(bids[0][1],asks[0][1]) < baseline*config["depth_crit_ratio"]:
            reason = "depth"
    if reason:
        return "HALT_AND_PULL",reason,now+config["cooldown_ns"]
    if now < cooldown_until:
        return "HALT_AND_PULL","cooldown",cooldown_until
    if spread >= config["spread_warn_ticks"] or abs(position)>=config["max_position"]:
        return "REDUCE_ONLY","soft_limit",cooldown_until
    if ("volatility_warn_ticks" in config and len(changes)>1
            and pstdev(changes)>=config["volatility_warn_ticks"]):
        return "REDUCE_ONLY","volatility",cooldown_until
    return "NORMAL","",cooldown_until


def compliance_metrics(orders, cancels, peak, rejects, fills, msg_fee):
    total = orders + cancels
    return dict(orders_sent=orders, cancels_sent=cancels, total_msgs=total,
                peak_1s_msgs=peak, cancel_ratio=cancels / max(1, orders),
                fill_to_order_ratio=fills / max(1, orders), rate_limit_rejects=rejects,
                msg_fee_total=float(Decimal(total) * Decimal(str(msg_fee))))


def aggregate_portfolio_compliance(msg_timestamps_by_symbol, *, max_1s=300, max_daily=20000):
    """Audit merged local nanosecond timestamps. Unnamed streams use their list index."""
    streams = msg_timestamps_by_symbol
    counts, timestamps = {}, []
    for symbol, stream in (streams.items() if isinstance(streams, Mapping) else enumerate(streams)):
        before = len(timestamps)
        timestamps.extend(stream)
        counts[symbol] = len(timestamps) - before
    timestamps.sort()
    head = peak = 0
    for index, now in enumerate(timestamps):
        while now - timestamps[head] >= 1_000_000_000:
            head += 1
        peak = max(peak, index - head + 1)
    return dict(daily_total_msgs=len(timestamps), peak_1s_msgs=peak,
                reached_1s=peak >= max_1s, reached_daily=len(timestamps) >= max_daily,
                breached_1s=peak > max_1s, breached_daily=len(timestamps) > max_daily,
                per_symbol_msgs=counts)
