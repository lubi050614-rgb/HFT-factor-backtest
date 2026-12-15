"""Fill-level parity against the independent historical FIFO Session."""

import unittest
from decimal import Decimal
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from numba import njit

from hft_platform import fast_engine as fast
from hft_platform.data import ORDER, TRADE
from hft_platform.engine import Session
from hft_platform.fifo import build_l3_market_events
from hft_platform.ledger import Portfolio
from hft_platform.strategy import BaseStrategy, Cancel, JoinAndCancel, OrderIntent, Smoke

MS = 10**6
OPEN = 5580 * 10**9
RULE = dict(type="etf", tick=0.001, lot=100, t_plus=0, commission=0.00006, minimum=0, multiplier=1)
RISK = dict(
    stale_ns=10**10,
    cooldown_ns=0,
    spread_warn_ticks=20,
    spread_burst_ticks=40,
    depth_crit_ratio=0.01,
    max_position=10**7,
)
REAL = Path(__file__).resolve().parents[1] / "data/etf_split/159915.SZ/20260901"


def book_history():
    def order(t, oid, side, px, qty):
        return (
            OPEN + t * MS,
            oid,
            "order",
            dict(exchange_order_id=oid, order_code=side, order_type="0", price=px, volume=qty),
        )

    def execution(t, tid, b, a, qty, px):
        return (
            OPEN + t * MS,
            tid,
            "trade",
            dict(
                trade_id=tid,
                bid_order_id=b,
                ask_order_id=a,
                trade_code="0" if a and b else "C",
                bs_flag="S",
                price=px,
                volume=qty,
            ),
        )

    return [
        order(0, 1, "B", 10000, 100),
        order(0, 2, "S", 10010, 60),
        order(0, 3, "S", 10010, 40),
        order(0, 4, "S", 10020, 300),
        order(2, 5, "B", 9980, 500),
        execution(2, 6, 1, 0, 100, 10000),
        order(3, 7, "S", 9980, 150),
        execution(3, 8, 5, 7, 150, 9980),
        order(15, 9, "B", 9970, 100),
    ]


class Grid(BaseStrategy):
    def on_timer(self, ctx, ts):
        if ctx.working:
            return [Cancel(i) for i in ctx.working]
        b, a = self.depth
        return [
            OrderIntent(side, round(px, 3), 100, "GTX")
            for side, px in (("BUY", b), ("BUY", b - 0.001), ("SELL", a), ("SELL", a + 0.001))
        ]

    def on_market(self, ctx, depth, trades):
        self.depth = depth[0][0][0], depth[1][0][0]


class Cross(BaseStrategy):
    sent = False

    def on_market(self, ctx, depth, trades):
        if not self.sent:
            self.sent = True
            return [OrderIntent("BUY", depth[1][0][0], 300, "LIMIT")]


@njit(cache=True, boundscheck=True)
def batch_strategy(
    ev_type,
    now,
    position,
    cash_avail,
    bid_px,
    ask_px,
    bid_qty,
    ask_qty,
    l5_bid,
    l5_ask,
    tr_side,
    tr_px,
    tr_qty,
    rep_oid,
    rep_side,
    rep_status,
    rep_qty,
    rep_px,
    working_ids,
    working_sides,
    working_px,
    working_rem,
    n_working,
    state,
    params,
    out_cmds,
):
    """Submit rows from params once and log local order reports in state."""
    if ev_type == fast.EV_INIT:
        state[0] += 1
    elif ev_type == fast.EV_MARKET and state[1] == 0:
        state[1] = 1
        count = len(params) // 4
        for j in range(count):
            out_cmds[j, 0] = fast.CMD_NEW
            for i in range(4):
                out_cmds[j, i + 1] = int(params[4 * j + i])
        return count
    elif ev_type == fast.EV_ORDER:
        i = 3 + 8 * int(state[2])
        state[i : i + 7] = (
            rep_oid,
            rep_status,
            rep_qty,
            rep_px,
            n_working,
            working_ids[0] if n_working else 0,
            working_rem[0] if n_working else 0,
        )
        state[i + 7] = cash_avail
        state[2] += 1
    return 0


class Batch(BaseStrategy):
    def __init__(self, rows):
        self.intents = [
            OrderIntent(("BUY", "SELL")[side], px / 10000, qty, ("GTX", "LIMIT", "IOC")[tif])
            for side, px, qty, tif in rows
        ]
        self.reports = []

    def on_market(self, ctx, depth, trades):
        intents, self.intents = self.intents, ()
        return intents

    def on_order_event(self, ctx, event):
        self.reports.append((ctx, event))


class StrategyParity(unittest.TestCase):
    def compare(
        self,
        fn,
        params,
        strategy,
        *,
        base=0,
        risk=RISK,
        feed=0,
        entry=0,
        resp=MS,
        grid=10 * MS,
        rows=None,
        day=None,
        events=None,
        speed=False,
        **kwargs,
    ):
        rows = book_history() if rows is None else rows
        if events is None:
            events = build_l3_market_events(rows, price_special_orders=True, feed_latency_ns=feed)
        if day is None:
            day = fast.build_fast_day_from_history(rows)
        cfg = dict(
            model="historical_fifo",
            price_special_orders=True,
            entry_latency_ns=entry,
            resp_latency_ns=resp,
            equity_grid_ns=grid,
        )
        cash = kwargs.get("initial_cash", 5000000)
        portfolio = Portfolio(cash)
        portfolio.inventory["BUY", "YD"] = base
        expected = Session(events, portfolio, strategy, RULE, cfg, risk, history=rows).run()
        timing = {}

        def run():
            return fast.run_fast_strategy(
                day,
                fn,
                params,
                base_inventory=base,
                execution=cfg,
                feed_latency_ns=feed,
                risk=risk,
                timings=timing,
                **kwargs,
            )

        actual = run()
        if speed:
            actual = run()
            print(
                f"{fn.py_func.__name__} warm kernel {timing['kernel_s']:.4f}s, {actual['fills']} fills"
            )
            self.assertLess(timing["kernel_s"], 0.5)
        self.assertEqual(len(expected.trades), actual["fills"])
        for fill, reference in zip(actual["trades"], expected.trades):
            self.assertEqual(fill, {k: reference.get(k, -1) for k in fill})
        self.assertEqual(actual["ending_position"], portfolio.position)
        self.assertEqual(actual["close_mark"], expected.mark)
        pnl = (
            portfolio.cash
            - Decimal(str(cash))
            + (portfolio.position - base) * Decimal(str(expected.mark))
        )
        self.assertEqual(actual["net_pnl"], float(pnl))
        self.assertEqual(actual["quotes_sent"], len(expected.orders))
        return actual, expected

    def test_ioc_sweeps_two_orders_then_cancels(self):
        actual, _ = self.compare(fast.jit_smoke_taker, [200], Smoke(200))
        self.assertEqual([t["qty"] for t in actual["trades"]], [60, 40])

    def test_join_and_cancel(self):
        actual, _ = self.compare(
            fast.jit_join_and_cancel, [100, 5 * MS], JoinAndCancel(100, 5 * MS)
        )
        self.assertTrue(actual["fills"])
        # With no intervening print, the first timer after the lifetime pulls the bid.
        _, expected = self.compare(
            fast.jit_join_and_cancel, [100, MS], JoinAndCancel(100, MS), grid=MS
        )
        self.assertIn(
            OPEN + MS, [r["ts"] for r in expected.history if r["status"] == "PENDING_CANCEL"]
        )

    def test_join_lifetime_at_epoch_nanosecond_precision(self):
        # Sent time rounds down in float64. One nanosecond changes whether
        # the timer cancels before the print at the same exchange timestamp.
        shift = 20_000 * 86_400 * 10**9 + 19
        rows = [(ts + shift, oid, kind, row) for ts, oid, kind, row in book_history()]
        actual, _ = self.compare(
            fast.jit_join_and_cancel,
            [100, 3 * MS],
            JoinAndCancel(100, 3 * MS),
            rows=rows,
            grid=3 * MS - 1,
        )
        self.assertEqual(actual["fills"], 1)
        self.assertGreaterEqual(actual["state"].view(np.int64)[0], rows[0][0])

    def test_no_aligned_tick_inside_session(self):
        result = fast.run_fast_strategy(
            fast.build_fast_day_from_history(book_history()),
            fast.jit_multi_level_grid,
            [100],
            aligned_timer=True,
            execution={"equity_grid_ns": OPEN + 1000 * MS},
            base_inventory=500,
        )
        self.assertEqual(result["quotes_sent"], 0)

    def test_grid_allocates_one_print_across_two_levels(self):
        actual, _ = self.compare(fast.jit_multi_level_grid, [100], Grid(), base=500)
        self.assertEqual(
            [(t["order_id"], t["qty"], t["source_trade_id"]) for t in actual["trades"]],
            [(1, 100, 8), (2, 50, 8)],
        )

    def test_limit_cross_then_rest(self):
        actual, _ = self.compare(fast.jit_limit_cross_and_rest, [300], Cross())
        self.assertEqual(
            [(t["source_trade_id"], t["qty"]) for t in actual["trades"]],
            [(-1, 60), (-1, 40), (8, 150)],
        )

    def test_risk_pulls_four_before_next_print(self):
        actual, expected = self.compare(
            fast.jit_multi_level_grid,
            [100],
            Grid(),
            base=500,
            risk=dict(RISK, spread_burst_ticks=3),
        )
        self.assertEqual(actual["fills"], 0)
        self.assertEqual(
            [r["order_id"] for r in expected.history if r["status"] == "CANCELLED"], [1, 2, 3, 4]
        )

    def batch(self, commands, **kwargs):
        reference = Batch(commands)
        state = np.zeros(3 + 8 * max(128, 3 * len(commands)))
        actual, _ = self.compare(
            batch_strategy, np.ravel(commands), reference, state=state, **kwargs
        )
        self.assertIs(actual["state"], state)
        self.assertEqual(state[0], 1)
        reports = state[3 : 3 + 8 * int(state[2])].reshape(-1, 8)
        self.assertEqual(len(reports), len(reference.reports))
        statuses = dict(ACCEPTED=0, PARTIAL_FILL=1, FILLED=1, REJECTED=2, CANCELLED=3)
        fills = iter(actual["trades"])
        remaining = {}
        for row, (ctx, event) in zip(reports, reference.reports):
            oid, status, qty = event["order_id"], statuses[event["status"]], event["qty"]
            price = next(fills)["price"] if status == fast.STATUS_FILL else event["price"]
            if status == fast.STATUS_ACCEPT:
                remaining[oid] = qty
            elif oid in remaining:
                remaining[oid] -= qty
            self.assertEqual(
                tuple(row[:6]),
                (
                    oid,
                    status,
                    qty,
                    round(price * 10000),
                    len(ctx.working),
                    ctx.working[0] if ctx.working else 0,
                ),
            )
            if not ctx.working or ctx.working[0] in remaining:
                self.assertEqual(row[6], remaining[ctx.working[0]] if ctx.working else 0)
            self.assertAlmostEqual(row[7], ctx.available_cash, places=8)
        return actual

    def test_multi_order_reservations(self):
        capped = self.batch([(0, 10000, 100, 0)]*2,risk=dict(RISK,max_position=100))
        self.assertEqual([t["order_id"] for t in capped["trades"]],[1])
        commands = [(0, 10000, 100, 0)] * 2 + [(1, 10010, 100, 0)] * 2
        for cash, ids in ((Decimal("200.012"), [1, 2]), (Decimal("200.011999999999"), [1])):
            actual = self.batch(commands, base=100, initial_cash=cash)
            self.assertEqual([t["order_id"] for t in actual["trades"]], ids)

    def test_sweep_price_improvement_taken_and_ioc_reports(self):
        actual = self.batch([(0, 10020, 200, 2), (0, 10020, 300, 2), (1, 10000, 100, 2)], base=100)
        self.assertEqual(
            [(t["order_id"], t["source_order_id"], t["qty"]) for t in actual["trades"]],
            [(1, 2, 60), (1, 3, 40), (1, 4, 100), (2, 4, 200), (3, 1, 100)],
        )

    def test_price_priority_then_time_priority(self):
        actual = self.batch([(0, 9990, 100, 0), (0, 10000, 100, 0), (0, 10000, 100, 0)])
        self.assertEqual([(t["order_id"], t["qty"]) for t in actual["trades"]], [(2, 100), (3, 50)])

    def test_illegal_orders_and_crossing_post_only(self):
        actual = self.batch([(0, 10001, 100, 0), (0, 10000, 99, 1), (0, 10020, 100, 0)])
        self.assertEqual(actual["fills"], 0)

    def test_default_capacity_64(self):
        commands = [(0, 10000, 100, 0), (1, 10010, 100, 0)] * 32
        actual = self.batch(commands, base=3200)
        self.assertEqual(actual["quotes_sent"], 64)
        self.assertEqual([(t["order_id"], t["qty"]) for t in actual["trades"]], [(1, 100), (3, 50)])
        self.assertEqual(actual["state"][3 + 4], 64)

    def test_capacity_rejects_excess_in_flight(self):
        state = np.zeros(1024)
        actual = fast.run_fast_strategy(
            fast.build_fast_day_from_history(book_history()),
            batch_strategy,
            np.tile([0, 10000, 100, 0], 3),
            state,
            max_working=2,
        )
        reports = state[3 : 3 + 8 * int(state[2])].reshape(-1, 8)
        self.assertEqual(actual["quotes_sent"], 3)
        self.assertEqual(tuple(reports[0, :6]), (3, fast.STATUS_REJECT, 100, 10000, 2, 1))

    @unittest.skipUnless(REAL.is_dir(), "159915.SZ 20260901 split day unavailable")
    def test_real_day_parity_and_speed(self):
        rows = []
        for kind, names in (("order", ORDER), ("trade", TRADE)):
            table = pq.read_table(
                REAL / (kind + ".parquet"),
                columns=["ts", *names],
                filters=[("wind_code", "=", "159915.SZ")],
            )
            col = table["ts"]
            times = (
                col.cast("int64").to_numpy()
                * {"s": 10**9, "ms": MS, "us": 1000, "ns": 1}[col.type.unit]
            )
            rows.extend(
                (int(t), r[names[0]], kind, r)
                for t, r in zip(times, table.select(names).to_pylist())
            )
        rows.sort(key=lambda r: r[:3])
        day = fast.build_fast_day_from_history(rows)
        events = build_l3_market_events(rows, price_special_orders=True, feed_latency_ns=MS)
        for fn, params, strategy in (
            (fast.jit_join_and_cancel, [100, 6 * 10**9], JoinAndCancel()),
            (fast.jit_multi_level_grid, [100], Grid()),
        ):
            with self.subTest(strategy=fn.py_func.__name__):
                actual, _ = self.compare(
                    fn,
                    params,
                    strategy,
                    base=50000,
                    rows=rows,
                    day=day,
                    events=events,
                    feed=MS,
                    entry=2 * MS,
                    resp=2 * MS,
                    grid=15 * 10**9,
                    speed=True,
                )
                self.assertGreater(actual["fills"], 0)
