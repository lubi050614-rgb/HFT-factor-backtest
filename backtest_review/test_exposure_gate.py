"""Local synthetic A1 counterexamples, clock checks and runner verification."""
from dataclasses import replace
from datetime import timedelta
from decimal import Decimal as D
import hashlib
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from backtest_review.exposure_gate import (
    ARMS, GateEntry, check_post_exit_gate, projected_post_exit_exposure,
)
from backtest_review import account_run, exposure_gate_run as runner
from backtest_review.test_phase import (
    ETF, MS, OPTIONS, PCF, START, STOCK, MultiAssetPortfolio, stream, tape,
)
from hft_platform.arb import (
    ArbRiskConfig, ArbRiskGuard, CreationRedemptionEngine, FeeSchedule, SubstituteFlag,
)
from hft_platform.arb.portfolio import PendingSettlement, PositionBuckets


LIMIT = D(5_000_000)
CAPITAL = D(10_000_000)
BASKET = replace(PCF, trade_date="2026-07-02")


def pending(symbol=STOCK, shares=1, direction="CREATE"):
    return PendingSettlement("previous", direction + "_CASH_SUB", "prior", ETF, symbol,
                             shares, D(0), D(10) * shares, "2026-07-01", "2026-07-03",
                             direction=direction)


def quote(price, exch_ts=90, local_ts=95, valid=True):
    return NS(valid=valid, exch_ts=exch_ts, local_ts=local_ts, mark_price=price)


class ProjectionTests(TestCase):
    def setUp(self):
        self.portfolio = MultiAssetPortfolio(CAPITAL)
        self.portfolio.pending_settlements.append(pending())
        self.market = {}
        self.components = {"optional": NS(substitute_flag=SubstituteFlag.ALLOW)}
        self.legs = {"optional": NS(cash=D("1056388.0"))}

    def inputs(self, premium):
        return self.portfolio, self.market, 100, 10, self.components, self.legs, premium

    def gate(self, premium, buffer="0", base=None):
        return check_post_exit_gate(*self.inputs(premium), LIMIT, D(buffer), base)

    def test_july_17_premium_deadlock(self):
        self.market[STOCK] = quote(D("4330091.5"))
        for buffer in ("0", "0.02"):
            with self.subTest(buffer=buffer):
                self.assertEqual(self.gate(True, buffer), (False, D("5386479.5")))

    def test_august_5_discount_deadlock_ignores_new_cash(self):
        self.market[STOCK] = quote(D("5059176.5"))
        self.assertEqual(self.gate(False), (False, D("5059176.5")))

    def test_buffer_and_inclusive_limits(self):
        self.market[STOCK] = quote(D(4_950_000))
        self.assertEqual(self.gate(False), (True, D(4_950_000)))
        self.assertEqual(self.gate(False, "0.02"), (False, D(4_950_000)))
        for ratio, cap in (("0", LIMIT), ("0.02", D(4_900_000))):
            self.market[STOCK] = quote(cap)
            self.assertEqual(self.gate(False, ratio), (True, cap))
            self.market[STOCK] = quote(cap + D("0.01"))
            self.assertEqual(self.gate(False, ratio), (False, cap + D("0.01")))

    def test_only_optional_creation_cash_is_marked(self):
        self.market[STOCK] = quote(D(3_000_000))
        self.components["fixed"] = NS(substitute_flag=SubstituteFlag.MUST)
        self.legs["fixed"] = NS(cash=D(2_000_000))
        self.assertEqual(self.gate(True), (True, D("4056388.0")))
        self.assertEqual(self.gate(False), (True, D(3_000_000)))

    def test_unusable_pending_and_held_quotes_fail_closed(self):
        bad = [None, quote(D(1), exch_ts=89), quote(D(1), valid=False),
               quote(D(1), local_ts=101), quote(D(1), local_ts=89),
               quote(D(1), exch_ts=101, local_ts=101), quote(None), quote(D(0)),
               quote(D(-1)), quote(D("NaN")), quote(D("Infinity"))]
        self.portfolio.positions[ETF] = PositionBuckets(yd=10)
        self.portfolio.last_marks.update({ETF: D(2), STOCK: D(10)})
        for symbol in (STOCK, ETF):
            for book in bad:
                with self.subTest(symbol=symbol, book=book):
                    self.market = {ETF: quote(D(2)), STOCK: quote(D(10))}
                    if book is None:
                        del self.market[symbol]
                    else:
                        self.market[symbol] = book
                    self.assertIsNone(projected_post_exit_exposure(*self.inputs(True)))
                    self.assertEqual(self.gate(True), (False, None))

    def test_held_netting_including_base_only_symbol_and_both_signs(self):
        self.market = {STOCK: quote(D(100)), ETF: quote(D(2)), "short": quote(D(5))}
        self.portfolio.positions[ETF] = PositionBuckets(yd=80, created_today=20)
        self.portfolio.positions["flat"] = PositionBuckets(yd=5)
        base = {ETF: 20, "short": 10, "flat": 5}
        # Held net is 80 * 2 - 10 * 5 = 110, including the base-only short.
        self.assertEqual(self.gate(False, base=base), (True, D(10)))
        self.assertEqual(self.gate(True, base=base), (True, D("1056378.0")))
        del self.market["short"]
        self.assertEqual(self.gate(False, base=base), (False, None))

    def test_redeem_offsets_create_and_known_obligations_need_no_marks(self):
        self.market = {STOCK: quote(D(100)), ETF: quote(D(2))}
        self.portfolio.pending_settlements.extend([
            pending(ETF, 70, "REDEEM"), replace(pending("settled"), settled=True),
            replace(pending("known"), announced_amount=D(0)),
        ])
        self.assertEqual(self.gate(False), (True, D(40)))
        self.assertEqual(self.gate(True), (True, D("1056348.0")))


def due(day, lag):
    return day + timedelta(days=lag)


def replay(events, shares=0, entry=GateEntry, arms=ARMS, basket=BASKET):
    sessions = []
    for arm in arms:
        portfolio = MultiAssetPortfolio(CAPITAL)
        if shares:
            portfolio.pending_settlements.append(pending(shares=shares))
        st = entry(arm, OPTIONS)
        guard = ArbRiskGuard(ArbRiskConfig(max_unhedged_notional=LIMIT))
        st.session = account_run.Session(
            [], basket, portfolio, CreationRedemptionEngine(settlement_date=due),
            st, FeeSchedule(), guard, etf_mode="l3_fifo",
        )
        sessions.append(st.session)
    scan = account_run.Feed(sessions, OPTIONS)
    for s in sessions:
        s.strategy.feed = scan
    stream.run(sessions, events, scan.deliver)
    return dict(zip(arms, sessions, strict=True))


def update(events, lag, price, valid=True):
    original = events[-1]
    ts = START + lag
    book = replace(original.payload, exch_ts=ts, local_ts=ts + MS, valid=valid,
                   bids=((D(price), 100),), asks=((D(price) + D("0.01"), 100),))
    return events + [replace(original, exch_ts=ts, local_ts=ts + MS, payload=book)]


class EntryTests(TestCase):
    def assert_wakes(self, session, outcome):
        stats = session.strategy.stats
        self.assertEqual(stats["wait"], 1)
        self.assertEqual(stats[outcome], 1)
        self.assertEqual(stats["wait"], stats["invalid"] + stats["declined"]
                         + stats["gate_skip"] + stats["sent"])
        self.assertFalse(session.strategy.paused)

    def test_premium_optional_shortfall_blocks_before_basket_purchase(self):
        # Existing exposure is 4,999,995. Only half the 200 shares are offered.
        component = replace(BASKET.components[0], shares=200, substitute_flag=SubstituteFlag.ALLOW)
        basket = replace(BASKET, components=(component,))
        events = tape(premium=True)[:3]
        stock = events[-1]
        book = replace(stock.payload, bids=((D(5), 100),), asks=((D("5.01"), 100),),
                       pre_close=D(5), last_price=D(5))
        events[-1] = replace(stock, payload=book)
        sessions = replay(events, shares=999_000, basket=basket)
        for name in ("base", "fresh"):
            s = sessions[name]
            self.assertEqual(s.cr_events_log[0].cash_substitutions[STOCK]["shares"], 100)
            self.assertEqual(s.portfolio.positions[ETF].total(), 1000)
            self.assertGreater(s.batches["max_unhedged_notional"], 0)
        for name in ("base_gate0", "fresh_gate0"):
            s = sessions[name]
            self.assertEqual(s.strategy.stats["gate_skip"], 1)
            self.assertFalse(s.orders_log or s.cr_events_log)

    def test_discount_deadlock_reaches_real_guard_only_for_controls(self):
        # 499,800 shares at 10.005 leave 5,000,499 after the basket sale.
        sessions = replay(tape()[:3], shares=499_800)
        for name, s in sessions.items():
            with self.subTest(name=name):
                self.assertEqual(s.risk_guard.config.max_unhedged_notional, LIMIT)
                if name in ("base", "fresh"):
                    self.assertEqual(s.strategy.daily_rounds, 1)
                    self.assertEqual(s.cr_events_log[0].status, "ACCEPTED")
                    self.assertGreater(s.batches["max_unhedged_notional"], 0)
                    self.assertEqual(s.portfolio.positions[STOCK].total(), 100)
                else:
                    self.assertEqual(s.strategy.stats["gate_skip"], 1)
                    self.assertEqual(s.strategy.daily_rounds, 0)
                    self.assertFalse(s.strategy.round_triggers)
                    self.assertFalse(s.orders_log or s.trades_log or s.cr_events_log)
        self.assert_wakes(sessions["fresh_gate0"], "gate_skip")
        self.assert_wakes(sessions["fresh_gate2"], "gate_skip")

    def test_control_order_fill_and_clock_parity_in_both_directions(self):
        for premium in (True, False):
            expected = replay(tape(premium=premium), entry=account_run.Entry, arms=("base", "fresh"))
            for name, s in replay(tape(premium=premium)).items():
                with self.subTest(name=name, premium=premium):
                    control = expected[name.split("_")[0]]
                    self.assertTrue(control.trades_log)
                    self.assertEqual(s.orders_log, control.orders_log)
                    self.assertEqual(s.trades_log, control.trades_log)
                    self.assertEqual(s.strategy.stats, control.strategy.stats)
                    self.assertEqual(s.strategy.links, control.strategy.links)
                    for link in s.strategy.links.values():
                        self.assertEqual(link["send"] - link["trigger"], MS if "fresh" in name else 0)

    def test_fresh_reprices_before_wake_but_cannot_see_deadline_quote(self):
        for lag, outcome in ((MS // 2, "gate_skip"), (MS, "sent")):
            with self.subTest(lag=lag):
                sessions = replay(update(tape()[:3], lag, "10.02"), shares=499_500)
                self.assertEqual(sessions["base_gate0"].strategy.daily_rounds, 1)
                self.assert_wakes(sessions["fresh_gate0"], outcome)

    def test_invalid_and_declined_are_distinct_from_gate_refusals(self):
        for valid, outcome in ((False, "invalid"), (True, "declined")):
            events = update(tape(premium=True)[:3], MS // 2, "11.1", valid)
            self.assert_wakes(replay(events)["fresh_gate0"], outcome)


class RunnerTests(TestCase):
    def test_bundle_extends_frozen_pack(self):
        buf = BytesIO()
        with ZipFile(buf, "w") as bundle:
            bundle.writestr("receipt.json", "{}")
        with patch.object(account_run, "pack") as base_pack:
            runner.pack(buf)
            base_pack.assert_called_once_with(buf)
        with ZipFile(buf) as bundle:
            self.assertEqual(bundle.namelist(), ["receipt.json", "backtest_review/exposure_gate.py",
                                                "backtest_review/exposure_gate_run.py"])

    def test_training_lock_precedes_input_reads(self):
        self.assertEqual(len(runner.training_days()), 32)
        self.assertEqual(len(runner.op.BLOCKS), 8)
        for day in ("20260901", "20261001"):
            blocks = runner.op.BLOCKS
            altered = ((day, *blocks[0][1:]), *blocks[1:])
            with patch.object(runner.op, "BLOCKS", altered), self.assertRaises(ArithmeticError):
                runner.training_days()
            with self.assertRaises(ArithmeticError):
                runner.block(None, (day,), None)

    def test_daily_and_execution_receipts_against_frozen_entry(self):
        # Keep the local session open past the final fill, inside the 5 s cooldown.
        events = update(tape()[:3], 1000 * MS, "10")
        control = replay(events, entry=account_run.Entry, arms=("base",))["base"]
        day = runner.ph.account(control, MultiAssetPortfolio(CAPITAL), CAPITAL)["daily"]
        ref = dict(daily=json.loads(json.dumps(day, default=str)), orders_sha=control.messages.hexdigest(),
                   fills_sha=hashlib.sha256(repr(control.trades_log).encode()).hexdigest())

        def run(receipt):
            accounts = {arm: MultiAssetPortfolio(CAPITAL) for arm in ARMS}
            prev = dict.fromkeys(ARMS, CAPITAL)
            return runner.run_day(None, "20260702", accounts, prev, prev.copy(), receipt)

        with (patch.object(runner.op, "inputs", return_value=(Path(__file__).parent, BASKET)),
              patch.object(runner.ph, "_calendar", return_value=due),
              patch.object(stream, "stream", return_value=events)):
            rows = run(ref)
            self.assertEqual(tuple(rows), ARMS)
            for row in rows.values():
                self.assertEqual(len(row["opens"]), row["daily"]["rounds"])
            for key in ref:
                with self.subTest(key=key), self.assertRaises(ArithmeticError):
                    run({**ref, key: "tampered"})

    def test_totals_use_terminal_claims_and_daily_extremes(self):
        days = runner.training_days()
        data = {}
        for i, day in enumerate(days):
            daily = dict(rounds=2, cr=1, pnl="-1.25" if i == 0 else "1.25", fees="0.5",
                         drawdown=str(i), cash_peak=str(100 - i), rejections=2, risk_batches=1,
                         etf=50 if i < 2 else 0, unconfirmed=3, reprice="-2.5")
            data[day] = {a: dict(daily=daily, stats={"gate_skip": 2} if "gate" in a else {})
                         for a in ARMS}
        totals = runner.totals(data)
        self.assertEqual(totals["base"], dict(rounds=64, cr=32, pnl=D("37.50"), fees=16,
                         reference_pnl=D("17.50"), worst_day=D("-1.25"), drawdown=31,
                         cash_peak=100, rejections=64, risk_batches=32, eod_etf_days=2,
                         gate_skip=0, unconfirmed=24))
        self.assertEqual(totals["fresh_gate2"]["gate_skip"], 64)
        page = runner.report(totals)
        for name in (*ARMS, *totals["base"]):
            self.assertIn(f"| {name} |", page)
        del data[days[-1]]
        with self.assertRaises(ArithmeticError):
            runner.totals(data)
