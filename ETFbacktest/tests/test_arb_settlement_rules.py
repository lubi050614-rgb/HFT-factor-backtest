"""Synthetic settlement examples, using the real CR and risk ledgers."""

from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal as D
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from backtest_review import rules_benchmark as benchmark
from hft_platform.arb import (
    ArbRiskGuard, CreationRedemptionEngine, FeeSchedule, MultiAssetPortfolio,
    PCFComponent, PCFSnapshot, SubstituteFlag,
)
from hft_platform.arb.settlement_rules import (
    DailyStockBar, FIFODemand, FIFOExecution, SingleMarketSubSettler,
    allocate_fifo_buybacks, pcf_rounding_drift,
)


ETF, STOCK, REMOTE = "159915.SZ", "300001.SZ", "600001.SH"
DAYS = [day.isoformat() for i in range(36)
        if (day := date(2026, 7, 2) + timedelta(days=i)).weekday() < 5]
LOCAL = PCFComponent(STOCK, "SZSE", 1000, SubstituteFlag.ALLOW, False, D(".2"))
PCF = PCFSnapshot(ETF, "SZSE", DAYS[0], 10000, D(0), None, D(1), D(20000), (LOCAL,))


def bar(i, vwap="9", close="9.50", suspended=False):
    return DailyStockBar(DAYS[i], D(9), D(10), D(8), D(close), D(vwap),
                         0 if suspended else 10000, suspended)


class AllocationTests(TestCase):
    demands = [FIFODemand("C", 3, 400), FIFODemand("A", 1, 200), FIFODemand("B", 2, 600)]
    fills = [FIFOExecution(300, D(3000)), FIFOExecution(100, D(1010)), FIFOExecution(800, D(8160))]

    def test_manual_fifo(self):
        rows = allocate_fifo_buybacks(self.demands, self.fills)
        self.assertEqual(list(rows), ["A", "B", "C"])
        self.assertEqual([r["total_cost"] for r in rows.values()], [D(2000), D(6090), D(4080)])
        self.assertEqual([r["filled_shares"] for r in rows.values()], [200, 600, 400])

    def test_partial_and_forced_close(self):
        rows = allocate_fifo_buybacks(self.demands, self.fills[:2])
        self.assertEqual(rows["B"], dict(filled_shares=200, unfilled_shares=400,
                                         buy_cost=D(2010), forced_cost=D(0), total_cost=D(2010)))
        self.assertEqual(rows["C"]["unfilled_shares"], 400)
        forced = allocate_fifo_buybacks(self.demands, self.fills[:2], D("10.25"))
        self.assertEqual(forced["B"], dict(filled_shares=200, unfilled_shares=0,
                                           buy_cost=D(2010), forced_cost=D(4100), total_cost=D(6110)))
        self.assertEqual(forced["C"]["total_cost"], D(4100))

    def test_fractional_unit_cost_conserved_and_invalid_input_rejected(self):
        demands = [FIFODemand(str(i), i, 1) for i in range(3)]
        rows = allocate_fifo_buybacks(demands, [FIFOExecution(3, D(1))])
        self.assertEqual(sum(r["buy_cost"] for r in rows.values()), D(1))
        with self.assertRaises(ValueError):
            allocate_fifo_buybacks(demands, [FIFOExecution(0, D(0))])
        with self.assertRaises(ValueError):
            allocate_fifo_buybacks(demands * 2, self.fills)


class SettlementTests(TestCase):
    def setUp(self):
        self.p = MultiAssetPortfolio(D(100000))
        self.engine = CreationRedemptionEngine(settlement_date=lambda day, lag: date.fromisoformat(
            DAYS[DAYS.index(day.isoformat()) + lag]))
        self.event = self.engine.create(self.p, PCF, 1, {STOCK: D(10)}, 1, FeeSchedule())
        self.assertEqual(self.event.status, "ACCEPTED")
        self.assertEqual(self.p.cash_frozen_sub_deposit, D(12000))
        self.item = self.p.pending_settlements[-1]
        self.rules = SingleMarketSubSettler()
        self.bars = {(STOCK, DAYS[1]): bar(1)}

    def plan(self, i, **kwargs):
        return self.rules.plan_confirmations(self.p, DAYS[i], DAYS, self.bars, **kwargs)

    def settle(self, i):
        entries = self.engine.settle_end_of_day(self.p, None, {}, DAYS[i])
        self.p.check_invariants()
        return {entry.kind: entry.cash_delta for entry in entries}

    def test_dividend_refund_and_ex_dates(self):
        self.rules = SingleMarketSubSettler(buy_fee_rate=D(0))
        dividends = {(STOCK, DAYS[0]): D(7), (STOCK, DAYS[1]): D("1.00"),
                     (STOCK, DAYS[2]): D(2), (REMOTE, DAYS[1]): D(3)}
        record, = self.plan(2, dividends=dividends)
        self.assertEqual((record.amount, record.dividend_deduction), (D(10000), D(1000)))
        self.rules.apply_confirmations(self.p, [record])
        self.assertEqual(self.settle(2)["CREATE_CASH_SUB"], D(2000))
        self.assertEqual(self.p.cash_available, D(90000))

    def test_next_open_causality_and_pending_risk(self):
        reads = []

        class CheckedBars(dict):
            def get(self, key, default=None):
                reads.append(key)
                if key[1] > DAYS[1]:
                    raise AssertionError("Read beyond buy date")
                return super().get(key, default)

        self.bars = CheckedBars(self.bars)
        self.assertEqual(self.plan(0), [])
        self.assertEqual(self.plan(1), [])
        self.assertFalse(reads)
        self.assertEqual(self.settle(1), {"SUB_ADVANCE": D(0)})
        self.assertEqual(self.p.cash_frozen_sub_deposit, D(0))
        self.assertEqual(self.p.cash_available, D(88000))
        record, = self.plan(2)
        self.assertEqual(record.amount, D("9001.35"))
        self.assertEqual((record.buy_date, record.visible_date, record.payment_date),
                         (DAYS[1], DAYS[2], DAYS[2]))
        self.assertEqual(self.plan(3), [])
        guard = ArbRiskGuard()
        market = {STOCK: SimpleNamespace(mark_price=D(9)), ETF: SimpleNamespace(mark_price=D(1))}
        self.assertEqual(guard.exposures(self.p, market)[2], D(-9000))
        self.rules.apply_confirmations(self.p, [record])
        self.assertEqual(self.item.announced_amount, -record.amount)
        self.assertEqual(guard.exposures(self.p, market)[2], D(0))
        self.assertEqual(self.plan(2), [])
        self.assertEqual(self.settle(2), {"CREATE_CASH_SUB": D("2998.65")})
        self.assertEqual(self.p.cash_available, D("90998.65"))
        self.assertEqual(self.settle(3), {})

    def test_t1_suspension_defers_close_to_t2(self):
        self.rules = SingleMarketSubSettler(price_basis="close")
        self.bars = {(STOCK, DAYS[1]): bar(1, suspended=True), (STOCK, DAYS[2]): bar(2)}
        self.assertEqual(self.plan(2), [])
        record, = self.plan(3)
        self.assertEqual((record.buy_date, record.visible_date, record.amount),
                         (DAYS[2], DAYS[3], D(9500)))
        self.rules = SingleMarketSubSettler(target_normal_day=2)
        self.assertEqual(self.plan(3), [])
        self.bars[STOCK, DAYS[3]] = bar(3, close="8.7")
        forced, = self.plan(4)
        self.assertEqual((forced.reason, forced.amount), ("t2_forced_close", D(8700)))

    def test_unfilled_vwap_forced_at_second_normal_close(self):
        self.bars[STOCK, DAYS[1]] = bar(1, vwap="0")
        self.bars[STOCK, DAYS[2]] = bar(2)
        self.assertEqual(self.plan(2), [])
        record, = self.plan(3)
        self.assertEqual((record.reason, record.amount), ("t2_forced_close", D(9500)))

    def test_suspension_cap_uses_latest_valid_close_and_never_future_price(self):
        self.bars = {(STOCK, DAYS[i]): bar(i, close="0", suspended=True) for i in range(1, 21)}
        self.bars[STOCK, DAYS[21]] = bar(21, close="100")
        self.assertEqual(self.plan(21), [])
        self.bars[STOCK, DAYS[0]] = bar(0, close="10")
        self.assertEqual(self.plan(20), [])
        record, = self.plan(21)
        self.assertEqual((record.buy_date, record.visible_date, record.reason, record.amount),
                         (DAYS[20], DAYS[21], "suspension_20d_cap", D(10000)))

    def test_lag_settlement_floor_and_calendar_boundary(self):
        self.rules = SingleMarketSubSettler(refund_lag_days=1, slippage_bps=D(10))
        for end in (2, 3):
            self.assertEqual(self.rules.plan_confirmations(self.p, DAYS[2], DAYS[:end], self.bars), [])
        record, = self.plan(2)
        self.assertEqual(record.amount, D(9000) * D("1.001") * D("1.00015"))
        self.assertEqual(record.payment_date, DAYS[3])
        self.item.settle_date = DAYS[4]
        delayed, = self.plan(2)
        self.assertEqual(delayed.payment_date, DAYS[4])
        self.rules.apply_confirmations(self.p, [delayed])
        self.assertEqual(self.settle(3), {})
        self.assertEqual(self.settle(4)["CREATE_CASH_SUB"], D(12000) - record.amount)


class BasketTests(TestCase):
    def test_local_ratio_and_remote_redemption_advance(self):
        remote = PCFComponent(REMOTE, "SSE", 500, SubstituteFlag.ALLOW, True, D(".1"))
        basket = replace(PCF, components=(LOCAL, remote), max_cash_ratio=D(".50"))
        prices = {STOCK: D(10), REMOTE: D(8)}
        engine = CreationRedemptionEngine(ratio_scope="local", redeem_discount=D(".30"))
        p = MultiAssetPortfolio(D(100000))
        create = engine.create(p, basket, 1, prices, 1, FeeSchedule())
        self.assertEqual(create.status, "ACCEPTED")
        self.assertEqual((create.cash_ratio_amount, create.cash_sub_ratio), (D(10000), D(".50")))
        self.assertEqual(create.remote_preliminary, D(4400))
        p.rollover_day()
        redeem = engine.redeem(p, basket, 1, prices, 2, FeeSchedule())
        self.assertEqual(redeem.status, "ACCEPTED")
        self.assertEqual(redeem.cash_ratio_amount, D(0))
        self.assertEqual(redeem.cash_substitutions[REMOTE]["advance"], D(2800))
        self.assertEqual(p.pending_settlements[-1].advance, D(2800))
        bars = {(s, DAYS[1]): bar(1) for s in prices}
        records = SingleMarketSubSettler().plan_confirmations(p, DAYS[2], DAYS, bars)
        self.assertEqual([r.symbol for r in records], [STOCK])

    def test_integer_lots_and_zero_share_drift(self):
        zero = replace(LOCAL, symbol="300002.SZ", shares=0)
        basket = replace(PCF, components=(LOCAL, zero))
        drift = pcf_rounding_drift(basket, {STOCK: D(".48"), zero.symbol: D(".03")},
                                   {STOCK: D(10)}, D(20000))
        self.assertEqual(drift["weight_differences"], {STOCK: D(".02"), zero.symbol: D("-.03")})
        self.assertEqual(drift["zero_share_count"], 1)
        self.assertEqual(drift["pcf_weight_sum"], D(".50"))
        self.assertEqual(drift["net_drift"], D("-.01"))
        self.assertEqual(drift["total_abs_drift"], D(".05"))


class BenchmarkTests(TestCase):
    @staticmethod
    def replay_day(pcf, events, accounts, prev, bars):
        from backtest_review.test_exposure_gate import CAPITAL, due, replay

        control = replay(events, entry=benchmark.account_run.Entry, arms=("base",), basket=pcf)["base"]
        daily = benchmark.ph.account(control, MultiAssetPortfolio(CAPITAL), CAPITAL)["daily"]
        ref = dict(daily=json.loads(json.dumps(daily, default=str)),
                   orders_sha=control.messages.hexdigest(),
                   fills_sha=hashlib.sha256(repr(control.trades_log).encode()).hexdigest())
        with (patch.object(benchmark.op, "inputs", return_value=(Path(__file__).parent, pcf)),
              patch.object(benchmark.ph, "_calendar", return_value=due),
              patch.object(benchmark.ph.phase_stream, "stream", return_value=events)):
            return benchmark.run_day(None, pcf.trade_date.replace("-", ""), accounts, prev,
                                     prev.copy(), ref, DAYS, bars)

    def test_daily_volume_weighting_and_missing_suspended_bar(self):
        status = StringIO("market,security_code,trade_date,suspended\n"
                          "XSHE,300001,2026-07-02,0\nXSHE,300001,2026-07-03,1\n")
        data = BytesIO(b"trade_date,order_book_id,open,high,low,close,volume,total_turnover\n"
                       b"2026-07-02,300001.XSHE,10,11,9,10,100.0,1025\n")
        with (patch.object(benchmark, "training_days", return_value=("20260702", "20260703")),
              patch.object(Path, "open", side_effect=[status, data])):
            bars = benchmark.load_daily_bars({STOCK})
        self.assertEqual(bars[STOCK, DAYS[0]].vwap, D("10.25"))
        self.assertTrue(bars[STOCK, DAYS[1]].suspended)

    def test_lock_stops_before_september_bar_payload(self):
        with self.assertRaises(ArithmeticError):
            benchmark.block(None, ("20260901",), None, {})
        stream = BytesIO(b"trade_date,order_book_id,close\n"
                         b"2026-06-30,skip,10\n2026-07-02,300001.XSHE,11\n"
                         b"2026-09-01,forbidden,12\n")
        rows = list(benchmark._bar_rows(stream, set(DAYS)))
        self.assertEqual([row["close"] for row in rows], ["11"])
        self.assertEqual(stream.read(), b",forbidden,12\n")

    def test_wide_buyer_and_base_fingerprints_on_shared_tape(self):
        from backtest_review.test_exposure_gate import BASKET, CAPITAL, tape, update

        component = replace(BASKET.components[0], shares=200, substitute_flag=SubstituteFlag.ALLOW)
        pcf = replace(BASKET, components=(component,))
        events = tape(premium=True)[:3]
        stock = events[-1]
        book = replace(stock.payload, bids=((D(5), 100),),
                       asks=((D("5.01"), 100), (D("5.07"), 100)), pre_close=D(5), last_price=D(5))
        events[-1] = replace(stock, payload=book)
        events = update(events, 10**9, "5")
        accounts = {a: MultiAssetPortfolio(CAPITAL) for a in benchmark.ARMS}
        prev = dict.fromkeys(benchmark.ARMS, CAPITAL)
        rows = self.replay_day(pcf, events, accounts, prev, {})
        self.assertEqual([rows[a]["daily"]["sub_unconfirmed_eod"] for a in benchmark.ARMS],
                         [1, 1, 1, 0])
        self.assertEqual([rows[a]["daily"]["cr"] for a in benchmark.ARMS], [1, 1, 1, 1])
        self.assertEqual(rows[benchmark.WIDE]["daily"]["total_sub_deposit_frozen"], D(0))
        benchmark.ph.finish_block({"20260702": rows}, accounts)
        data = dict.fromkeys(benchmark.training_days(), rows)
        totals = benchmark.totals(data)
        self.assertEqual(totals["base"]["sub_unconfirmed_eod"], 8)
        self.assertEqual(totals[benchmark.WIDE]["premiums"], 32)
        self.assertIn("total_sub_deposit_frozen", benchmark.report(totals))

    def test_opening_confirmation_precedes_replay_and_reconciles_at_close(self):
        from backtest_review.test_exposure_gate import BASKET, CAPITAL, tape, update

        pcf = replace(BASKET, trade_date=DAYS[2])
        events = update(tape()[:3], 10**9, "10")
        accounts = {a: MultiAssetPortfolio(CAPITAL) for a in benchmark.ARMS}
        prev = dict.fromkeys(benchmark.ARMS, CAPITAL)
        for arm in benchmark.ARMS[1:]:
            p = accounts[arm]
            engine = CreationRedemptionEngine()
            engine.create(p, PCF, 1, {STOCK: D(10)}, 1, FeeSchedule())
            engine.settle_end_of_day(p, None, {}, DAYS[1])
            p.last_marks = {STOCK: D(10), ETF: D(1)}
            prev[arm] = p.total_equity(p.last_marks)
        rows = self.replay_day(pcf, events, accounts, prev, {(STOCK, DAYS[1]): bar(1)})
        self.assertEqual([rows[a]["daily"]["sub_settled_count"] for a in benchmark.ARMS],
                         [0, 0, 1, 1])
        for arm in benchmark.SETTLING:
            self.assertEqual(rows[arm]["daily"]["substitutions"], D("998.65"))
            self.assertTrue(accounts[arm].pending_settlements[1].settled)
