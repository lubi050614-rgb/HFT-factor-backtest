import random
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from hft_platform.data import Market, _hash_table, load_day
from hft_platform.engine import Session
from hft_platform.fifo import HistoricalBook
from hft_platform.fifo_audit import audit
from hft_platform.ledger import Portfolio
from test_etl import A, DAY, make_day
from test_fifo_session import OPEN, Pair, execution, order


class Stage4(unittest.TestCase):
    def test_historical_book_top10_matches_sorted_ladder(self):
        rng = random.Random(412)
        book = HistoricalBook()

        def check():
            for side in ("B", "S"):
                prices = sorted((p for s, p in book.depth if s == side), reverse=side == "B")
                expected = [(p, book.depth[side, p]) for p in prices]
                self.assertEqual(book.ladder(side), expected)
                for k in (0, 1, 10, 100):
                    self.assertEqual(book.ladder(side, k), expected[:k])

        for oid in range(1, 201):
            book.add(dict(order(oid, rng.choice("BS"), rng.randint(2, 100)),
                          price=rng.randrange(9990, 10030)))
            check()
            if oid % 4 == 0:
                sides = [[i for i, (s, _, q) in book.orders.items() if s == side and q]
                         for side in ("B", "S")]
                if all(sides):
                    bid, ask = map(rng.choice, sides)
                    qty = rng.randint(1, min(book.orders[i][2] for i in (bid, ask)))
                    book.execution(execution(oid, bid, ask, qty))
                    check()
        ids = list(book.orders)
        rng.shuffle(ids)
        for oid in ids:
            side, _, qty = book.orders[oid]
            if qty:
                book.execution(execution(oid, oid if side == "B" else 0, oid if side == "S" else 0, qty))
                check()
        self.assertEqual((book.bid_prices, book.ask_prices), ([], []))

    def test_linear_history_cursor_matches_heap_push(self):
        depth = (((1., 20),), ((1.001, 20),))
        events = [Market(OPEN+t, OPEN+t+1, "quote", depth) for t in (0, 7, 20)]
        history = [(OPEN-9, 1, "order", order(1, "B", 20)),
                   (OPEN+4, 2, "order", order(2, "B", 30)),
                   (OPEN+6, 3, "trade", execution(3, 1, 0, 20)),
                   (OPEN+8, 4, "order", order(4, "S", 18)),
                   (OPEN+8, 5, "trade", execution(5, 2, 4, 18)),
                   (OPEN+200, 6, "order", order(6, "S", 1))]
        # Pair submits on an opening quote. Deliver it at OPEN, after its exchange stamp.
        events[0] = Market(OPEN-1, OPEN, "quote", depth)
        rule = dict(type="etf", tick=.001, lot=1, t_plus=1, commission=.0001, minimum=0, multiplier=1)
        exe = dict(model="historical_fifo", entry_latency_ns=2, resp_latency_ns=1, equity_grid_ns=10)
        risk = dict(stale_ns=100, max_position=1000, spread_burst_ticks=10,
                    spread_warn_ticks=4, depth_crit_ratio=.1, cooldown_ns=0)
        def run(cursor):
            session = Session(events, Portfolio(1000), Pair(), rule, exe, risk,
                              history=history if cursor else None)
            if not cursor:
                for t, _, kind, row in history:
                    session.push(t, -1, "history", (kind, row))
            return session.run()
        cursor, heap = run(True), run(False)
        self.assertTrue(heap.trades)
        self.assertEqual(heap.invalid_ns, 1)
        for attr in ("trades", "history", "curve", "invalid_ns"):
            self.assertEqual(getattr(cursor, attr), getattr(heap, attr))
        self.assertEqual(cursor.p.equity(cursor.mark, rule), heap.p.equity(heap.mark, rule))
        self.assertEqual(cursor.book.orders, heap.book.orders)

    def test_day_cache_hit_and_invalidation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            tables = make_day(root / DAY)
            cfg = dict(instrument=A, exchange="SZSE", feed_latency_ns=10,
                       raw_path_template="{ymd}", cache_dir="cache")
            with patch("hft_platform.fifo_audit.audit", wraps=audit) as audited:
                cold = load_day(cfg, root, DAY, fifo=True)
                self.assertEqual(load_day(cfg, root, DAY, fifo=True), cold)
                self.assertEqual(audited.call_count, 1)
                table = tables["trade"]
                prices = table["price"].to_pylist()
                prices[0] += 10
                table = table.set_column(table.schema.get_field_index("price"), "price", pa.array(prices))
                pq.write_table(table, root / DAY / "trade.parquet")
                changed = load_day(cfg, root, DAY, fifo=True)
                self.assertEqual(audited.call_count, 2)
                self.assertNotEqual(changed[0], cold[0])
                self.assertNotEqual(changed[1]["data_hash"], cold[1]["data_hash"])
                self.assertEqual(len(list((root / "cache").glob("day_*.pkl"))), 2)

    def test_hash_ignores_chunk_layout_and_dictionary_indices(self):
        def digest(codes, flags):
            result = sha256()
            _hash_table(result, "order", pa.table({"codes": codes, "flags": flags}))
            return result.digest()

        codes = pa.array(["B", None, "S", "B"]).dictionary_encode()
        flags = pa.array([True, None, False, True])
        chunks = [codes[:2], pa.array(["S", "B"]).dictionary_encode()]
        self.assertEqual(digest(codes, flags), digest(pa.chunked_array(chunks), pa.chunked_array([flags[:1], flags[1:]])))
        self.assertNotEqual(digest(codes, flags), digest(codes, pa.array([True, False, False, True])))
