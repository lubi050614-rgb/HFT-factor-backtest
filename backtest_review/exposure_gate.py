"""Pre-trade exposure after a complete exit, using only local decision-time marks."""
from decimal import Decimal
import os
from pathlib import Path
import sys

# The Windows review environment keeps these dependencies outside site-packages.
# The isolated Linux bundle already contains them on its import path.
if sys.platform == "win32":
    root = Path(__file__).resolve().parents[1]
    for folder in (root / "hft-autofactor/python", root / "ETFbacktest/.hft-runtime"):
        if folder.is_dir() and str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    if sys.dont_write_bytecode:
        # The local -B review imports fast_engine but never needs its JIT cache.
        os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

from backtest_review import account_run, phase_policy as policy
from hft_platform.arb.pcf import SubstituteFlag


ARMS = ("base", "base_gate0", "base_gate2", "fresh", "fresh_gate0", "fresh_gate2")
ARM_CONFIG = {
    "base": dict(timed=False, buffer=None),
    "base_gate0": dict(timed=False, buffer=Decimal("0")),
    "base_gate2": dict(timed=False, buffer=Decimal("0.02")),
    "fresh": dict(timed=True, buffer=None),
    "fresh_gate0": dict(timed=True, buffer=Decimal("0")),
    "fresh_gate2": dict(timed=True, buffer=Decimal("0.02")),
}


def projected_post_exit_exposure(portfolio, market, now, stale_ns, components, legs,
                                 premium, base_positions=None) -> Decimal | None:
    """Mark residual holdings and substitution claims after selling the new long leg."""
    risk = policy.substitution_risk(portfolio, market, now, stale_ns)
    if not risk.valid_at(now):
        return None

    held_net = Decimal(0)
    base = base_positions or {}
    for symbol in portfolio.positions.keys() | base.keys():
        bucket = portfolio.positions.get(symbol)
        qty = (bucket.total() if bucket else 0) - base.get(symbol, 0)
        if not qty:
            continue
        book = market.get(symbol)
        if (not book or not book.valid
                or not book.exch_ts <= getattr(book, "local_ts", book.exch_ts) <= now
                or now - book.exch_ts > stale_ns):
            return None
        mark = book.mark_price
        if mark is None or not mark.is_finite() or mark <= 0:
            return None
        held_net += mark * qty

    # MUST creates a fixed cash obligation with no market-price delta.
    new_sub_mark = Decimal(0)
    if premium:
        for symbol, leg in legs.items():
            if components[symbol].substitute_flag == SubstituteFlag.ALLOW:
                new_sub_mark += leg.cash
    return abs(held_net - (risk.net + new_sub_mark))


def check_post_exit_gate(portfolio, market, now, stale_ns, components, legs, premium,
                         max_unhedged_notional, buffer_ratio=Decimal("0"),
                         base_positions=None) -> tuple[bool, Decimal | None]:
    limit = Decimal(max_unhedged_notional) * (Decimal("1") - Decimal(buffer_ratio))
    proj = projected_post_exit_exposure(portfolio, market, now, stale_ns, components,
                                        legs, premium, base_positions)
    if proj is None:
        return False, None
    return proj <= limit, proj


class GateEntry(account_run.Entry):
    def __init__(self, name, params):
        super().__init__(name, params)
        self.timed = ARM_CONFIG[name]["timed"]
        self.buffer = ARM_CONFIG[name]["buffer"]

    def admit(self, ctx, signal, premium, depth, bp, risk):
        if not self.timed:
            return self.submit(ctx, signal, premium, depth, risk, signal.seq, ctx.now)
        return super().admit(ctx, signal, premium, depth, bp, risk)

    def resume(self, ctx, w):
        before = self.stats["gate_skip"]
        action = super().resume(ctx, w)
        if self.stats["gate_skip"] != before:
            # Entry.resume classifies every non-gap refusal as declined.
            # Reclassify this wake once, keeping the frozen fresh clock and checks.
            self.stats["declined"] -= 1
            if not self.stats["declined"]:
                del self.stats["declined"]
        return action

    def submit(self, ctx, signal, b, depth, risk, seq, ts):
        if self.buffer is not None:
            guard = self.session.risk_guard
            ok, _ = check_post_exit_gate(
                self.session.portfolio, ctx.market, ctx.now, self.stale_ns,
                self._components, signal._legs[b], b, guard.config.max_unhedged_notional,
                buffer_ratio=self.buffer, base_positions=guard.base_positions,
            )
            if not ok:
                self.stats["gate_skip"] += 1
                return None
        return super().submit(ctx, signal, b, depth, risk, seq, ts)
