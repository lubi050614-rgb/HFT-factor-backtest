import unittest
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from hft_platform.arr_mc import SymmetricMM
from hft_platform.engine import Session
from hft_platform.fast_engine import (
    build_fast_day_from_history,
    load_fast_day,
    prepare_fast_day,
    run_fast_day,
)
from hft_platform.fifo import build_l3_market_events
from hft_platform.ledger import Portfolio
from hft_platform.mm_strategy import ASOFIMM

MS = 10**6
OPEN = 5580 * 10**9
RULE = {
    "type": "etf",
    "tick": 0.001,
    "lot": 100,
    "t_plus": 0,
    "commission": 0.00006,
    "minimum": 0,
    "multiplier": 1,
}
RISK = {
    "stale_ns": 100 * MS,
    "cooldown_ns": MS,
    "spread_warn_ticks": 4,
    "spread_burst_ticks": 8,
    "depth_crit_ratio": 0.01,
    "max_position": 10**5,
}


def history():
    rows = []

    def add(t, i, kind, **row):
        rows.append((OPEN + t * MS, i, kind, row))

    def order(t, i, side, price, qty, typ="0"):
        add(
            t,
            i,
            "order",
            exchange_order_id=i,
            order_code=side,
            order_type=typ,
            price=price,
            volume=qty,
        )

    def trade(t, i, b, a, q, price=10000):
        add(
            t,
            i,
            "trade",
            trade_id=i,
            bid_order_id=b,
            ask_order_id=a,
            trade_code="0" if a and b else "C",
            bs_flag="S",
            price=price,
            volume=q,
        )

    order(0, 100, "B", 10000, 100)
    order(0, 101, "S", 10010, 100)
    order(5, 105, "B", 0, 100, "U")
    trade(5, 106, 100, 0, 100)
    order(6, 107, "S", 10020, 5000)
    order(8, 108, "S", 0, 60, "1")
    trade(8, 109, 105, 108, 60)
    order(9, 110, "S", 0, 40, "1")
    trade(9, 111, 105, 110, 40)
    order(10, 112, "B", 10000, 100)
    trade(20, 113, 0, 107, 5000)
    order(50, 114, "B", 9990, 100)
    return rows


class FastReplay(unittest.TestCase):
    def compare(
        self,
        s,
        *,
        special=True,
        rows=None,
        feed=MS,
        entry=3 * MS,
        resp=2 * MS,
        risk=None,
        cash=50000,
        grid=5 * MS,
    ):
        rows = history() if rows is None else rows
        events = build_l3_market_events(rows, feed_latency_ns=feed, price_special_orders=special)
        cfg = {
            "model": "historical_fifo",
            "entry_latency_ns": entry,
            "resp_latency_ns": resp,
            "equity_grid_ns": grid,
            "price_special_orders": special,
        }
        risk = risk or RISK
        p = Portfolio(cash)
        p.inventory["BUY", "YD"] = s.base
        actual = run_fast_day(
            build_fast_day_from_history(rows),
            strategy=s,
            execution=cfg,
            risk=risk,
            initial_cash=cash,
            feed_latency_ns=feed,
        )
        expected = Session(events, p, s, RULE, cfg, risk, history=rows).run()
        self.assertEqual(actual["fills"], len(expected.trades))
        for a, b in zip(actual["trades"], expected.trades):
            self.assertEqual(a, {k: b[k] for k in a})
        self.assertEqual(actual["ending_position"], p.position)
        self.assertEqual(actual["close_mark"], expected.mark)
        pnl = p.cash - cash + (p.position - s.base) * Decimal(str(expected.mark))
        self.assertEqual(actual["net_pnl"], float(pnl))
        turnover = sum((Decimal(t["value_exact"]) for t in expected.trades), Decimal(0))
        gross = pnl + p.fees["commission"]
        self.assertEqual(actual["turnover"], float(turnover))
        self.assertEqual(actual["gross_pnl"], float(gross))
        self.assertEqual(actual["discounted_pnl"], float(gross - turnover * Decimal(".00002")))
        net = peak = 0
        for trade in expected.trades:
            net += trade["qty"] if trade["side"] == "BUY" else -trade["qty"]
            peak = max(peak, abs(net))
        self.assertEqual(actual["max_abs_net_inv"], peak)
        self.assertEqual(actual["quotes_sent"], len(expected.orders))
        for k in ("l5_cancels", "ofi_cancels", "tfi_cancels", "skew_cancels", "age_cancels"):
            self.assertEqual(actual[k], getattr(s, k, 0), k)
        return actual

    def test_u1_and_pending_cancel_prints(self):
        s = ASOFIMM(100, 500, 500, l5_enabled=True)
        result = self.compare(s)
        self.assertEqual([t["source_trade_id"] for t in result["trades"]], [109, 111])
        self.assertEqual(result["l5_cancels"], 1)
        self.assertEqual(self.compare(ASOFIMM(100, 500, 500), special=False)["fills"], 0)

    def test_as_ofi_tfi_skew_and_response_order(self):
        for kwargs in (
            {"ofi_enabled": False},
            {"tfi_enabled": True, "tfi_min_vol": 50},
            {"l5_enabled": True, "tfi_enabled": True},
            {"skew_ticks": 8},
        ):
            for latency in (0, MS, 4 * MS):
                with self.subTest(params=kwargs, latency=latency):
                    self.compare(
                        ASOFIMM(100, 500, 500, min_repost_ns=MS, max_quote_age_ns=MS, **kwargs),
                        entry=latency,
                        resp=latency,
                    )

    def test_shared_print_taken_and_historical_deduction(self):
        from hft_platform.fast_engine import RawDay, _allocate_print, _apply, _book

        day = build_fast_day_from_history(history())
        raw = RawDay(*(getattr(day, k) for k in RawDay._fields))
        b = _book(day.n_orders, len(day.unique_prices))
        for i in range(3):
            _apply(b, raw, i, True)
        level = day.px_idx[0]
        b.taken[0] = 99

        def allocate(left, remaining):
            return _allocate_print(b, 0, level, 10000, 1, 10000, 2, left, remaining)

        self.assertEqual(allocate(18, 10), (0, 18))
        b.taken[0] = 100
        q, left = allocate(18, 10)
        self.assertEqual(q, 10)
        self.assertEqual(allocate(left, 10), (8, 0))
        _apply(b, raw, 3, True)
        self.assertEqual((b.taken[0], b.head[0, level]), (0, 2))

    def test_signal_attribution_and_skew_on_partial_report(self):
        skew = self.compare(ASOFIMM(100, 500, 500, skew_ticks=8, ofi_enabled=False))
        self.assertGreater(skew["skew_cancels"], 0)
        flow = self.compare(
            ASOFIMM(100, 500, 500, ofi_enabled=False, tfi_enabled=True, tfi_min_vol=50),
            feed=0,
            resp=0,
        )
        self.assertGreater(flow["tfi_cancels"], 0)
        # Add size behind the original ask, preserving its queue position.
        rows = history()
        rows[4][3]["price"] = 10010
        result = self.compare(ASOFIMM(100, 500, 500), rows=rows)
        self.assertGreater(result["ofi_cancels"], 0)

    def test_sym_refresh_stale_and_risk(self):
        for lag in (0, MS):
            self.compare(
                SymmetricMM(100, 500, 500, 0, 0.001, ttl_s=0.005),
                feed=lag,
                entry=lag,
                resp=lag,
                risk=dict(RISK, stale_ns=8 * MS, volatility_warn_ticks=0.5),
            )

    def test_natural_ties_sparse_ids(self):
        rows = history()
        day = build_fast_day_from_history(reversed(rows))
        self.assertEqual(day.orig_id.tolist(), [r[1] for r in rows])
        self.assertEqual(day.bid_slot[3], 0)
        self.assertEqual(day.oid_slot[3], -1)
        self.assertEqual(day.price.dtype, np.int32)
        self.assertLess(len(day.unique_prices), 10)

    def test_real_opening_prefix(self):
        from datetime import datetime

        import pyarrow as pa
        import pyarrow.parquet as pq

        from hft_platform.data import ORDER, TRADE

        folder = Path(__file__).resolve().parents[1] / "data/etf_split/159967.SZ/20260901"
        if not folder.is_dir():
            self.skipTest("optional split symbol-day is unavailable")
        stop = datetime.fromisoformat("2026-09-01T09:35:00+08:00")
        rows = []
        for kind, names in (("order", ORDER), ("trade", TRADE)):
            path = folder / (kind + ".parquet")
            bound = pa.scalar(stop, type=pq.read_schema(path).field("ts").type)
            table = pq.read_table(path, columns=["ts", *names], filters=[("ts", "<=", bound)])
            col = table["ts"]
            scale = {"ns": 1, "us": 1000, "ms": 10**6, "s": 10**9}[col.type.unit]
            times = col.cast("int64").to_numpy() * scale
            rows.extend(
                (int(t), r[names[0]], kind, r)
                for t, r in zip(times, table.select(names).to_pylist())
            )
        rows.sort(key=lambda r: r[:3])
        result = self.compare(
            ASOFIMM(100, 500, 500, l5_enabled=True, tfi_enabled=True),
            rows=rows,
            risk=dict(RISK, stale_ns=10**10),
            grid=15 * 10**9,
        )
        self.assertGreater(result["quotes_sent"], 0)

    def test_exact_cash_reservation(self):
        for cash, fills in ((Decimal("100.006"), 2), (Decimal("100.005999999999999999"), 0)):
            result = self.compare(ASOFIMM(100, 500, 500, ofi_enabled=False), cash=cash)
            self.assertEqual(result["fills"], fills)

    def test_order_only_day_preserves_int64_ids_and_nanoseconds(self):
        rows = []
        for j, s in enumerate(("B", "S")):
            t = 1_800_000_000_000_000_001 + j
            oid = 2**54 + 1 + j
            rows.append(
                (
                    t,
                    oid,
                    "order",
                    {
                        "exchange_order_id": oid,
                        "order_code": s,
                        "order_type": "0",
                        "price": 10 + 10**8 * j,
                        "volume": 100,
                    },
                )
            )
        day = build_fast_day_from_history(rows)
        self.assertEqual(day.ts.tolist(), [r[0] for r in rows])
        self.assertEqual(day.orig_id.tolist(), [r[1] for r in rows])
        self.assertEqual(day.unique_prices.tolist(), [10, 100000010])

    def test_binary_roundtrip_and_stat_check(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "ETF" / "20260901"
            folder.mkdir(parents=True)
            rows = history()
            for kind in ("order", "trade"):
                records = [dict(r, wind_code="ETF", ts=t) for t, _, k, r in rows if k == kind]
                table = pa.Table.from_pylist(records)
                table = table.set_column(
                    table.schema.get_field_index("ts"), "ts", table["ts"].cast(pa.timestamp("ns"))
                )
                pq.write_table(table, folder / (kind + ".parquet"))
            pq.write_table(pa.table({"x": [1]}), folder / "quote.parquet")

            def prepare():
                return prepare_fast_day(tmp, "ETF", "2026-09-01", tmp)

            path = prepare()
            before = path.stat().st_mtime_ns
            loaded = load_fast_day(prepare())
            self.assertEqual(path.stat().st_mtime_ns, before)
            direct = build_fast_day_from_history(rows)
            for k in set(direct._fields) - {"src_sig"}:
                np.testing.assert_equal(getattr(loaded, k), getattr(direct, k))
            pq.write_table(pa.table({"x": [1, 2, 3]}), folder / "quote.parquet")
            self.assertFalse(np.array_equal(loaded.src_sig, load_fast_day(prepare()).src_sig))
