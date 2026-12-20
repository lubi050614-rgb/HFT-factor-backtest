import unittest
from decimal import Decimal as D

from backtest_review.trace_report import item_value, compare, reference
from backtest_review.trace_verify import verify


class SettlementTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(kind="CREATE_CASH_SUB",symbol="A",shares=100,trade_date="2026-07-16",
                        advance="-1500",advanced_on=None,visible_date=None,announced_amount=None,
                        settled=False,settled_on=None,clearing_date=None,reference_amount="900")

    def value(self, **kwargs):
        return item_value({**self.row,**kwargs},{"A":"12.35"},{"A"},"20260721")

    def test_mark_and_transfer_are_different(self):
        before = self.value()
        after = self.value(advanced_on="2026-07-21")
        self.assertEqual(before,(D("-1235"),0,"estimated",D("12.35")))
        self.assertEqual(after[:3],(before[0],-1500,"estimated"))
        self.assertEqual(after[0]-after[1],265)
        self.assertEqual(self.value(kind="REDEEM_CASH_SUB")[0],1235)

    def test_confirmed_not_paid(self):
        known = dict(announced_amount="-1100",visible_date="2026-07-20")
        self.assertEqual(self.value(**known),(-1100,0,"confirmed_due",None))
        self.assertEqual(self.value(**known,settled=True,settled_on="2026-07-21",
                                    settled_amount="-1100"),(-1100,-1100,"settled",None))

    def test_pcf(self):
        self.assertEqual(self.value(kind="CASH_COMPONENT_DIFF"),(900,0,"estimated",None))
        self.assertEqual(self.value(kind="CASH_COMPONENT_DIFF",announced_amount="0",
                                    visible_date="2026-07-20"),(0,0,"confirmed_due",None))

    def test_reject_leaks_and_orphans(self):
        with self.assertRaises(ValueError):
            self.value(announced_amount="40",visible_date="2026-07-22")
        with self.assertRaises(ValueError):
            self.value(settled=True,settled_on="2026-07-20")
        with self.assertRaises(ValueError):
            item_value(self.row,{"A":"12.35"},set(),"20260721")
        with self.assertRaises(ValueError):
            self.value(kind="OTHER")

    def test_archived_round_identity(self):
        _,rounds,_ = reference()
        old = rounds["20260716","base"]["ARB-0001"]
        compare(old,old)
        with self.assertRaises(ValueError):
            compare({**old,"start_ts":int(old["start_ts"])+1},old)

    def test_portable_tables(self):
        counts = verify()
        self.assertEqual((counts["accounts"],counts["days"],counts["rounds"]),(14,54,543))
