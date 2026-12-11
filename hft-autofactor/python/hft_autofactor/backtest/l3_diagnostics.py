"""L3 FIFO execution accounting and post-fill markout diagnostics.

Separates parent-order fill rate, share-quantity fill rate, and partial-fill
fragmentation so fill ratios are strictly bounded in [0, 1] rather than
dividing partial-fill match events by parent orders sent.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

DEFAULT_MARKOUT_HORIZONS_S: tuple[int, ...] = (1, 3, 15, 60, 300)


def compute_fill_accounting(
    trades: Sequence[Mapping[str, Any]],
    *,
    orders_sent: int,
    total_ordered_qty: int | None = None,
) -> dict[str, Any]:
    """Compute bounded fill rates and partial-fill fragmentation from L3 trades."""
    n_orders = int(orders_sent)
    if n_orders < 0:
        raise ValueError("orders_sent must be nonnegative")
    if total_ordered_qty is not None and int(total_ordered_qty) < 0:
        raise ValueError("total_ordered_qty must be nonnegative")

    n_trade_fills = len(trades)
    filled_order_ids = {t["order_id"] for t in trades if "order_id" in t}
    n_filled_orders = len(filled_order_ids)
    total_filled_qty = sum(int(t.get("qty", 0)) for t in trades)

    if n_orders > 0 and n_filled_orders > n_orders:
        raise ValueError(
            f"n_filled_orders ({n_filled_orders}) exceeds orders_sent ({n_orders})"
        )
    order_fill_rate = (n_filled_orders / n_orders) if n_orders > 0 else 0.0
    fills_per_filled_order = (n_trade_fills / n_filled_orders) if n_filled_orders > 0 else 0.0

    qty_fill_rate: float | None = None
    ordered_qty_int: int | None = None
    if total_ordered_qty is not None:
        ordered_qty_int = int(total_ordered_qty)
        if ordered_qty_int > 0:
            if total_filled_qty > ordered_qty_int:
                raise ValueError(
                    f"total_filled_qty ({total_filled_qty}) exceeds total_ordered_qty ({ordered_qty_int})"
                )
            qty_fill_rate = total_filled_qty / ordered_qty_int
        else:
            qty_fill_rate = 0.0

    return {
        "orders_sent": n_orders,
        "n_filled_orders": n_filled_orders,
        "n_trade_fills": n_trade_fills,
        "order_fill_rate": round(order_fill_rate, 4),
        "total_filled_qty": total_filled_qty,
        "total_ordered_qty": ordered_qty_int,
        "qty_fill_rate": round(qty_fill_rate, 4) if qty_fill_rate is not None else None,
        "fills_per_filled_order": round(fills_per_filled_order, 3),
    }


def extract_bbo_mid_series(
    feed_flags: np.ndarray,
    feed_fields: np.ndarray,
    ts_ns: np.ndarray,
    *,
    price_scale: float = 10000.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract sorted valid BBO timestamps (ns) and bid/ask/mid prices from FastDay arrays."""
    idx = np.flatnonzero(np.asarray(feed_flags) > 0)
    if idx.size == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_f, empty_f, empty_f
    slots = np.asarray(feed_flags)[idx] - 1
    fields = np.asarray(feed_fields)
    bbo_ts = np.asarray(ts_ns, dtype=np.int64)[idx]
    bid = fields[slots, 0].astype(np.float64) / price_scale
    ask = fields[slots, 1].astype(np.float64) / price_scale
    mid = 0.5 * (bid + ask)
    return bbo_ts, bid, ask, mid


def compute_post_fill_markout(
    trades: Sequence[Mapping[str, Any]],
    bbo_ts_ns: np.ndarray,
    bbo_mid: np.ndarray,
    *,
    horizons_s: Sequence[int] = DEFAULT_MARKOUT_HORIZONS_S,
    ts_key: str = "exchange_ts",
) -> dict[str, Any]:
    """Compute notional-weighted immediate spread capture, markout, and adverse selection (bps).

    Definitions (side = +1 for BUY, -1 for SELL):
    - ``immediate_spread_capture_bps`` = side * (mid(t_fill) - fill_px) / mid(t_fill) * 1e4
    - ``markout_bps[h]``               = side * (mid(t_fill + h) - fill_px) / fill_px * 1e4
    - ``adverse_selection_bps[h]``     = side * (mid(t_fill + h) - mid(t_fill)) / mid(t_fill) * 1e4
      (negative adverse_selection_bps means mid-price moved against the maker after fill).
    """
    horizons = tuple(int(h) for h in horizons_s)
    bbo_ts = np.asarray(bbo_ts_ns, dtype=np.int64)
    mids = np.asarray(bbo_mid, dtype=np.float64)

    spread_num = 0.0
    spread_den = 0.0
    markout_num = {h: 0.0 for h in horizons}
    markout_den = {h: 0.0 for h in horizons}
    adv_num = {h: 0.0 for h in horizons}
    adv_den = {h: 0.0 for h in horizons}
    n_valid = {h: 0 for h in horizons}

    if not trades or bbo_ts.size == 0:
        return _finalize_markout(spread_num, spread_den, markout_num, markout_den, adv_num, adv_den, n_valid, horizons)

    t_fill = np.empty(len(trades), dtype=np.int64)
    side_arr = np.empty(len(trades), dtype=np.float64)
    px_arr = np.empty(len(trades), dtype=np.float64)
    notional_arr = np.empty(len(trades), dtype=np.float64)

    for i, tr in enumerate(trades):
        t_fill[i] = int(tr[ts_key] if ts_key in tr else tr["ts"])
        s = str(tr["side"]).upper()
        side_arr[i] = 1.0 if s in ("BUY", "B", "1") else -1.0
        px = float(tr["price"])
        qty = float(tr["qty"])
        px_arr[i] = px
        notional_arr[i] = px * qty

    idx0 = np.searchsorted(bbo_ts, t_fill, side="right") - 1
    valid0 = (idx0 >= 0) & (px_arr > 0.0) & (notional_arr > 0.0)
    mid0 = np.where(valid0, mids[np.clip(idx0, 0, mids.size - 1)], np.nan)
    valid0 &= np.isfinite(mid0) & (mid0 > 0.0)

    if np.any(valid0):
        w0 = notional_arr[valid0]
        sc = side_arr[valid0] * (mid0[valid0] - px_arr[valid0]) / mid0[valid0] * 1e4
        spread_num = float(np.sum(sc * w0))
        spread_den = float(np.sum(w0))

    last_ts = int(bbo_ts[-1])
    for h in horizons:
        target_ts = t_fill + np.int64(h) * np.int64(1_000_000_000)
        idx_h = np.searchsorted(bbo_ts, target_ts, side="right") - 1
        in_session = valid0 & (target_ts <= last_ts) & (idx_h >= 0)
        if not np.any(in_session):
            continue
        mid_h = mids[idx_h[in_session]]
        ok = np.isfinite(mid_h) & (mid_h > 0.0)
        if not np.any(ok):
            continue
        w = notional_arr[in_session][ok]
        s = side_arr[in_session][ok]
        px = px_arr[in_session][ok]
        m0 = mid0[in_session][ok]
        mh = mid_h[ok]
        mk = s * (mh - px) / px * 1e4
        adv = s * (mh - m0) / m0 * 1e4
        markout_num[h] = float(np.sum(mk * w))
        markout_den[h] = float(np.sum(w))
        adv_num[h] = float(np.sum(adv * w))
        adv_den[h] = float(np.sum(w))
        n_valid[h] = int(w.size)

    return _finalize_markout(spread_num, spread_den, markout_num, markout_den, adv_num, adv_den, n_valid, horizons)


def _finalize_markout(
    spread_num: float,
    spread_den: float,
    markout_num: dict[int, float],
    markout_den: dict[int, float],
    adv_num: dict[int, float],
    adv_den: dict[int, float],
    n_valid: dict[int, int],
    horizons: tuple[int, ...],
) -> dict[str, Any]:
    return {
        "immediate_spread_capture_bps": round(spread_num / spread_den, 3) if spread_den > 0 else None,
        "markout_bps": {
            f"{h}s": (round(markout_num[h] / markout_den[h], 3) if markout_den[h] > 0 else None)
            for h in horizons
        },
        "adverse_selection_bps": {
            f"{h}s": (round(adv_num[h] / adv_den[h], 3) if adv_den[h] > 0 else None)
            for h in horizons
        },
        "n_valid_fills": {f"{h}s": int(n_valid[h]) for h in horizons},
        "_accum": {
            "spread_num": spread_num,
            "spread_den": spread_den,
            "markout_num": {str(h): markout_num[h] for h in horizons},
            "markout_den": {str(h): markout_den[h] for h in horizons},
            "adv_num": {str(h): adv_num[h] for h in horizons},
            "adv_den": {str(h): adv_den[h] for h in horizons},
            "n_valid": {str(h): n_valid[h] for h in horizons},
        },
    }


def merge_markout_reports(
    reports: Sequence[Mapping[str, Any]],
    *,
    horizons_s: Sequence[int] = DEFAULT_MARKOUT_HORIZONS_S,
) -> dict[str, Any]:
    """Merge multiple per-day markout reports using exact notional-weighted sums."""
    horizons = tuple(int(h) for h in horizons_s)
    spread_num = sum(float(r["_accum"]["spread_num"]) for r in reports)
    spread_den = sum(float(r["_accum"]["spread_den"]) for r in reports)
    mk_num = {h: sum(float(r["_accum"]["markout_num"][str(h)]) for r in reports) for h in horizons}
    mk_den = {h: sum(float(r["_accum"]["markout_den"][str(h)]) for r in reports) for h in horizons}
    ad_num = {h: sum(float(r["_accum"]["adv_num"][str(h)]) for r in reports) for h in horizons}
    ad_den = {h: sum(float(r["_accum"]["adv_den"][str(h)]) for r in reports) for h in horizons}
    nv = {h: sum(int(r["_accum"]["n_valid"][str(h)]) for r in reports) for h in horizons}
    merged = _finalize_markout(spread_num, spread_den, mk_num, mk_den, ad_num, ad_den, nv, horizons)
    merged.pop("_accum", None)
    return merged
