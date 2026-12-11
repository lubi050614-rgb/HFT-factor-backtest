import unittest

from hft_platform.fifo import HistoricalBook, build_l3_market_events
from hft_platform.fifo_audit import audit
from test_l3_feed import OPEN, MS, order, execution, opening


class SpecialPricingTests(unittest.TestCase):
    def test_order_type_u_and_1_pricing_and_empty_book_fallback(self):
        for side in ("B", "S"):
            for ot in ("U", "1"):
                with self.subTest(side=side, ot=ot):
                    book = HistoricalBook(price_special_orders=True)
                    reference_side = side if ot == "U" else ("S" if side == "B" else "B")
                    for ts, oid, kind, row in opening():
                        if row["order_code"] != reference_side:
                            book.add(row)
                    book.add(order(OPEN, 3, side, 39660, ot)[3])
                    self.assertEqual(book.unpriced, {3})
                    book.add(order(OPEN, 4, reference_side, 9990)[3])
                    best = 10000 if reference_side == "B" else 9980
                    book.add(order(OPEN, 5, reference_side, best)[3])
                    book.add(order(OPEN, 6, side, 0, ot)[3])
                    self.assertEqual(book.orders[6], (side, (side, best), 100))
                    self.assertEqual(book.queue(side, best)[-1], (6, 100))
                    self.assertIn((best, book.depth[side, best]), book.ladder(side))
                    self.assertEqual(book.stats["priced_special_orders"], 1)

    def test_default_flag_preserves_legacy_blocking(self):
        book = HistoricalBook()
        for _, _, _, row in opening() + [order(OPEN, 3, "B", 39660, "U"), order(OPEN, 4, "S", 0, "1")]:
            book.add(row)
        self.assertEqual(book.unpriced, {3, 4})
        self.assertEqual(book.stats["priced_special_orders"], 0)

    def test_l3_feed_continues_without_invalid_when_u1_priced(self):
        t = OPEN+MS
        # Counterparty-best buy exhausts the best ask; half rests at its arrival price.
        rows = opening() + [order(OPEN, 3, "S", 10020), execution(OPEN, 4, 0, 2, 50),
                            order(t, 5, "B", 0, "U"), order(t, 6, "B", 39660, "1"),
                            execution(t, 7, 6, 2, 50)]
        events = build_l3_market_events(rows, price_special_orders=True)
        self.assertEqual([e.kind for e in events], ["quote", "quote", "trade"])
        self.assertEqual(events[1].value, (((1.001, 50), (1., 200)), ((1.002, 100),)))
        self.assertEqual(events[1].local, t+MS)

    def test_fifo_audit_reproduces_priced_special_depth(self):
        t = OPEN+MS
        rows = opening() + [order(t, 3, "S", 0, "U"), order(t, 4, "B", 0, "1"),
                            execution(t, 5, 4, 2, 100)]
        quotes = [(t, ([(10000, 100)], [(10010, 100)]), 100, True)]
        checks, _, special, stats = audit(rows, quotes, price_special_orders=True)
        self.assertTrue(checks[0]["eligible"])
        self.assertEqual(stats["final_aligned"], 1)
        self.assertEqual(special, [])
        self.assertEqual(audit(rows, quotes)[3]["final_special_order"], 1)

