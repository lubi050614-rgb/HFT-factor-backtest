import unittest

from hft_platform.fifo import HistoricalBook


class HistoricalFifoTests(unittest.TestCase):
    def test_partial_fill_and_targeted_cancel_preserve_queue(self):
        book = HistoricalBook()
        for oid, side in [(1,"B"),(2,"B"),(3,"B"),(4,"S")]:
            book.add(dict(exchange_order_id=oid,order_code=side,order_type="0",price=20200,volume=100))
        book.execution(dict(trade_id=5,trade_code="0",bid_order_id=1,ask_order_id=4,volume=40))
        book.execution(dict(trade_id=6,trade_code="C",bid_order_id=2,ask_order_id=0,volume=100))
        self.assertEqual(book.queue("B",20200),[(1,60),(3,100)])
        with self.assertRaises(ValueError):
            book.execution(dict(trade_id=7,trade_code="0",bid_order_id=1,ask_order_id=99,volume=10))
        self.assertEqual(book.queue("B",20200),[(1,60),(3,100)])
