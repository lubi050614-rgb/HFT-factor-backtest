"""Unit tests for L3 fill accounting invariants and post-fill markout curves."""
import numpy as np
import pytest

from hft_autofactor.backtest.l3_diagnostics import (
    compute_fill_accounting,
    compute_post_fill_markout,
    extract_bbo_mid_series,
    merge_markout_reports,
)


def test_partial_fills_keep_order_and_qty_fill_rates_bounded():
    # 1 parent order (order_id=9, qty=10_000) split across 4 partial fills; 2nd parent order unfilled
    trades = [
        {"order_id": 9, "qty": 6000, "price": 3.253, "side": "SELL"},
        {"order_id": 9, "qty": 100, "price": 3.253, "side": "SELL"},
        {"order_id": 9, "qty": 900, "price": 3.253, "side": "SELL"},
        {"order_id": 9, "qty": 3000, "price": 3.253, "side": "SELL"},
    ]
    acc = compute_fill_accounting(trades, orders_sent=2, total_ordered_qty=20_000)
    assert acc["n_trade_fills"] == 4
    assert acc["n_filled_orders"] == 1
    assert 0.0 <= acc["order_fill_rate"] <= 1.0
    assert acc["order_fill_rate"] == pytest.approx(0.5)
    assert 0.0 <= acc["qty_fill_rate"] <= 1.0
    assert acc["qty_fill_rate"] == pytest.approx(0.5)
    # Fragmentation metric is >= 1.0 and explains why old len(trades)/orders_sent exceeded 1
    assert acc["fills_per_filled_order"] == pytest.approx(4.0)


def test_fill_accounting_rejects_impossible_counts():
    trades = [{"order_id": 1, "qty": 500}, {"order_id": 2, "qty": 500}]
    with pytest.raises(ValueError, match="n_filled_orders"):
        compute_fill_accounting(trades, orders_sent=1)
    with pytest.raises(ValueError, match="total_filled_qty"):
        compute_fill_accounting(trades, orders_sent=2, total_ordered_qty=800)


def test_extract_bbo_and_adverse_selection_markout():
    # BBO mid starts at 1.0000 (bid=0.9995, ask=1.0005), then rises to 1.0020 at +1s and 1.0050 at +15s
    ns = 1_000_000_000
    ts_ns = np.array([10 * ns, 11 * ns, 13 * ns, 25 * ns, 80 * ns], dtype=np.int64)
    feed_flags = np.array([1, 2, 0, 3, 4], dtype=np.int64)
    feed_fields = np.array([
        [9995, 10005],  # mid = 1.0000 at t=10s
        [10015, 10025], # mid = 1.0020 at t=11s
        [10045, 10055], # mid = 1.0050 at t=25s
        [10045, 10055], # mid = 1.0050 at t=80s
    ], dtype=np.int64)
    bbo_ts, bid, ask, mid = extract_bbo_mid_series(feed_flags, feed_fields, ts_ns)
    np.testing.assert_allclose(mid, [1.0000, 1.0020, 1.0050, 1.0050])

    # Maker SELL filled at ask=1.0005 at t=10s -> captures +5bp spread immediately,
    # then gets run over as mid rises to 1.0020 (+1s: -20bp adverse selection, -15bp markout)
    # and 1.0050 (+15s: -50bp adverse selection, -45bp markout)
    trades = [{"exchange_ts": 10 * ns, "side": "SELL", "price": 1.0005, "qty": 1000}]
    mk = compute_post_fill_markout(trades, bbo_ts, mid, horizons_s=(1, 15, 60, 300))
    assert mk["immediate_spread_capture_bps"] == pytest.approx(5.0, abs=0.05)
    assert mk["adverse_selection_bps"]["1s"] == pytest.approx(-20.0, abs=0.05)
    assert mk["markout_bps"]["1s"] == pytest.approx(-14.993, abs=0.05)
    assert mk["adverse_selection_bps"]["15s"] == pytest.approx(-50.0, abs=0.05)
    assert mk["adverse_selection_bps"]["60s"] == pytest.approx(-50.0, abs=0.05)
    # +300s is past last_ts (80s), so strictly in-session valid fills = 0 -> None
    assert mk["markout_bps"]["300s"] is None
    assert mk["n_valid_fills"]["300s"] == 0

    merged = merge_markout_reports([mk, mk], horizons_s=(1, 15, 60, 300))
    assert merged["adverse_selection_bps"]["15s"] == mk["adverse_selection_bps"]["15s"]
    assert merged["n_valid_fills"]["15s"] == 2
