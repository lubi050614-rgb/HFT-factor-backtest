"""Offline unit tests for the review's data gates, ledger and fixed order clock."""
from dataclasses import replace
from decimal import Decimal as D
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from backtest_review import attribution, crossday, factor_audit, fixed_sales
from hft_platform.arb.portfolio import PendingSettlement


class ReviewTests(TestCase):
    def test_pinned_hash_and_dependencies(self):
        import polars as pl
        source = b"first\r\nlast\r\n"
        expected = factor_audit.digest(b"first\nlast\r\n")
        self.assertEqual(factor_audit.version(source, expected), "final_CRLF")
        with self.assertRaises(ValueError):
            factor_audit.version(source.replace(b"last",b"lost"), expected)
        frame = factor_audit.InputTrace().select((pl.col("a") + pl.col("b")).alias("sum"))
        self.assertEqual(frame.select(pl.col("sum").diff().alias("v"))["v"], {"a","b"})
        with self.assertRaisesRegex(ValueError, "Dynamic"):
            factor_audit.dependencies({}, "pl.col(variable)")

    def test_checked_copy(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            old, new = root/"old", root/"new"
            old.mkdir()
            src = old/"a"
            src.write_bytes(b"reference")
            with patch.object(crossday, "ROOT", new):
                digest = crossday.copy_input(old, new/"a")
                with self.assertRaises(FileNotFoundError):
                    crossday.copy_input(old, new/"absent")
                src.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "Baseline changed"):
                    crossday.copy_input(old, new/"a", digest)
                with self.assertRaisesRegex(ValueError, "Conflicting"):
                    crossday.copy_input(old, new/"a")
                with patch.object(Path, "resolve", return_value=old/"unknown"):
                    with self.assertRaisesRegex(ValueError, "link"):
                        crossday.copy_input(old, new/"a")

    def test_old_inventory_and_settlements(self):
        prior = PendingSettlement("a", "CASH_COMPONENT_DIFF", "cr", "etf", "", 0,
                                  D(0), D(3), "day1", "day2")
        sub = replace(prior, settlement_id="b", kind="CREATE_CASH_SUB", symbol="stock", shares=2)
        before = SimpleNamespace(last_marks={"etf":D(4), "stock":D(5)},
            positions={"etf":SimpleNamespace(total=lambda:10)}, pending_settlements=[prior, sub])
        after = SimpleNamespace(last_marks={"etf":D(5), "stock":D(7)}, pending_settlements=[
            replace(prior, settled=True, announced_amount=D(5)), sub, replace(sub, settlement_id="c")])
        rows = [{"net_pnl":D(1)}]
        self.assertEqual(crossday.attribute(before, after, rows, D(9)),
                         dict(inventory=10, announced=2, substitutions=-4, new_rounds=1))
        with self.assertRaises(ArithmeticError):
            crossday.attribute(before, after, rows, D(8))
        after.pending_settlements.reverse()
        with self.assertRaisesRegex(ArithmeticError, "order"):
            crossday.attribute(before, after, rows, D(9))

    def test_reject_corrupt_ledger(self):
        daily = dict(rounds=0, pnl="1")
        trace = dict(closing_mark="2", etf_fills=[], rounds=[], openings={},
                     parts=dict.fromkeys(attribution.PARTS,"0"))
        with self.assertRaisesRegex(ArithmeticError, "Daily"):
            attribution.rounds("20260615","factor",daily,trace)
        trace["etf_fills"].append(dict(tag="missing:CHASE"))
        with self.assertRaisesRegex(ArithmeticError, "Orphan"):
            attribution.rounds("20260615","factor",daily,trace)

    def test_locks_before_read(self):
        with patch("arbbench.protocol.locks", return_value={"20260911"}):
            with self.assertRaisesRegex(ValueError, "unauthorized"):
                crossday.verify(Path("absent"), "cross_000000000000")

    def test_fixed_fifo(self):
        from hft_platform.arb.feed import _l3_events
        from arbbench.panel import ETF
        start = 5580*10**9
        history = [(start, i, "order", dict(exchange_order_id=i, order_code=side,
                   price=p, volume=q, order_type="0"))
                   for i, side, p, q in [(1,"B",10000,1000000),(2,"S",10010,100000)]]
        events = list(_l3_events(history, ETF, lambda *_:10**6, True, True, [], None))
        task = dict(start=start+10**7, post=True, key="ARB-1", limit=".998", ask="1.001")
        for policy in fixed_sales.POLICIES:
            sale, = fixed_sales.simulate(events,[task],policy)
            self.assertEqual(sale["value"], 1000000)
            self.assertEqual(sale["marked"], 999940)
            self.assertEqual(sale["mid_qty"], 500000 if policy in ("gated_post","half_wait") else 0)

    def test_crossed_book_without_print(self):
        from hft_platform.arb.feed import _l3_events
        from arbbench.panel import ETF
        t = 5580*10**9
        def order(ms, i, side, price, qty):
            return (t+ms*10**6, i, "order", dict(exchange_order_id=i, order_code=side,
                    price=price, volume=qty, order_type="0"))
        cancel = (t+100*10**6, 4, "trade", dict(trade_id=4, trade_code="C", bs_flag="S",
                  volume=100000, price=0, bid_order_id=0, ask_order_id=2))
        tape = [order(0,1,"B",10000,1000000), order(0,2,"S",10010,100000),
                order(0,3,"S",10030,500000), cancel, order(110,5,"B",10020,100000)]
        events = list(_l3_events(tape, ETF, lambda *_:10**6, True, True, [], None))
        task = dict(start=t+10**7, post=True, key="ARB-1", limit=".998", ask="1.001")
        default, = fixed_sales.simulate(events,[task],"gated_post")
        strict, = fixed_sales.simulate(events,[task],"gated_post",prints_only=True)
        self.assertEqual(default["post_by_book"],100000)
        self.assertEqual(default["post_by_print"],0)
        self.assertEqual(strict["post_qty"],0)
        self.assertEqual(strict["left"],0)
