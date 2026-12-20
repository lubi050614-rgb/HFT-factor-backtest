"""Synthetic input-quality regressions. No stored market data required."""
from datetime import datetime
from zoneinfo import ZoneInfo
from unittest import TestCase
import polars as pl
from backtest_review import history_admit as qa


def stamp(s):
    return datetime.fromisoformat("2026-01-05T"+s).replace(tzinfo=ZoneInfo("Asia/Shanghai"))


def tapes():
    times=[stamp(t) for t in ("09:15","09:30","13:00","14:59")]
    orders=pl.DataFrame(dict(ts=times,exchange_order_id=[1,2,3,4],volume=[100]*4))
    trades=pl.DataFrame(dict(ts=[stamp(t) for t in ("09:30","13:01","15:00")],
        trade_id=[5,6,7],bid_order_id=[1,3,4],ask_order_id=[2,0,0],
        trade_code=["0","C","C"],volume=[100]*3,price=[10000,0,0]))
    return orders,trades


def quotes():
    t=[stamp(h) for h in ("09:30","11:29","13:00","14:56","15:00")]
    return pl.DataFrame(dict(ts=t,wind_code=[qa.ETF]*5,acc_volume=[100]*5,trade_count=[1]*5,
                             pre_close=[10000]*5))


class InputTests(TestCase):
    def test_day_totals_ignore_cancels(self):
        r,errors={},set()
        qa.l3(*tapes(),r,errors)
        qa.book_check(quotes(),{qa.ETF},r,errors)
        self.assertEqual(errors,set())
        self.assertEqual((r["prints"],r["volume"]),(1,100))

    def test_missing_reference_and_excess(self):
        o,t=tapes()
        r,errors={},set()
        qa.l3(o,t.with_columns(pl.Series("bid_order_id",[1,1,44])),r,errors)
        self.assertEqual(errors,{"missing_order","overdraw"})
        self.assertEqual(r["missing_example"],[44])
        self.assertEqual(r["overdraw_example"],[1])

    def test_clock_and_duplicate_ids(self):
        o,t=tapes()
        r,errors={},set()
        qa.l3(o,t.with_columns(pl.Series("trade_id",[2,3,3]),pl.Series("bid_order_id",[4,3,1])),r,errors)
        self.assertEqual(errors,{"trade_ids","backward"})
        self.assertFalse(qa.issues_clock(o,"20260105"))
        self.assertTrue(qa.issues_clock(o,"20260106"))

    def test_missing_symbol_session_and_wrong_totals(self):
        r,errors=dict(prints=2,volume=200),set()
        qa.book_check(quotes().slice(1),{qa.ETF,"300001.SZ"},r,errors)
        self.assertEqual(errors,{"missing_quotes","quote_session","close_totals"})
        self.assertEqual(r["missing_quotes"],["300001.SZ"])

    def test_end_of_day_cannot_be_inferred(self):
        r,errors=dict(prints=1,volume=100),set()
        qa.book_check(quotes().head(4),{qa.ETF},r,errors)
        self.assertEqual(errors,{"close_missing"})

    def test_separate_blocks_across_holes_and_versions(self):
        from backtest_review.history_report import intervals
        rows=[dict(year="2025",day=d,version=v,status=s) for d,v,s in (
            ("20250603","v1","qa_pass"),("20250604","v1","qa_pass"),
            ("20250605","v1","quarantine"),("20250606","v1","qa_pass"),
            ("20250609","v2","qa_pass"))]
        self.assertEqual([r["days"] for r in intervals(rows)],[2,1,1])
        self.assertFalse(rows[2]["block"])

    def test_null_tape_is_not_a_volume_mismatch(self):
        from backtest_review.history_report import flags
        self.assertEqual(flags(dict(issues=["trade_null","close_totals"])),["totals_unchecked","trade_null"])
        self.assertEqual(flags(dict(prints=5,issues=["close_totals"])),["close_totals"])

    def test_archived_calendar_and_exclusion(self):
        from backtest_review import history_report as report
        years=report.verify(report.OUT)
        self.assertEqual(years["2026"]["passed"],103)
        self.assertEqual(sum(i["candidates"] for i in years.values()),600)
        rows=report.read(report.OUT/"days.csv")
        self.assertEqual(len(rows),601)
        self.assertTrue(all(r["day"]<"20260701" for r in rows))
        self.assertEqual([r["day"] for r in rows if r["status"]=="archive_only"],["20250930"])
        self.assertTrue(all(not r["block"] for r in rows if r["status"]!="qa_pass"))
        self.assertEqual(max(int(r["days"]) for r in report.read(report.OUT/"blocks.csv")
                             if r["year"]=="2026"),69)
