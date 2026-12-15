"""Per-venue delays for market data, order routing and primary-market requests."""

from dataclasses import dataclass, field
from math import isfinite

import numpy as np

from hft_platform.latency import EmpiricalLatency

from .pcf import symbol_exchange


@dataclass
class ArbLatencyConfig:
    model: str = "constant"
    entry_latency_ns: int = 2_000_000
    resp_latency_ns: int = 2_000_000
    cr_latency_ns: int = 5_000_000
    feed_latency_ns: int = 1_000_000
    exchange_feed_latency_ns: dict[str, int] = field(default_factory=dict)
    exchange_entry_latency_ns: dict[str, int] = field(default_factory=dict)
    exchange_resp_latency_ns: dict[str, int] = field(default_factory=dict)
    basket_order_spacing_ns: int = 0
    jitter_sigma: float = 0.0
    jitter_min_ratio: float = 0.5
    latency_path: str | None = None
    seed: int = 42


class ArbLatencyModel:
    def __init__(self, config: ArbLatencyConfig):
        if config.model not in ("constant", "lognormal", "empirical"):
            raise ValueError("Unknown latency model")
        if min(config.entry_latency_ns, config.resp_latency_ns, config.cr_latency_ns,
               config.feed_latency_ns, config.basket_order_spacing_ns,
               *config.exchange_feed_latency_ns.values(), *config.exchange_entry_latency_ns.values(),
               *config.exchange_resp_latency_ns.values()) < 0:
            raise ValueError("Negative latency")
        if (not isfinite(config.jitter_sigma) or config.jitter_sigma < 0
                or not isfinite(config.jitter_min_ratio) or config.jitter_min_ratio <= 0):
            raise ValueError("Invalid latency jitter")
        self.config = config
        self._rng = np.random.Generator(np.random.PCG64(config.seed))
        # Preloading a longer feed must not change earlier order or response delays.
        self._feed_rng = np.random.Generator(self._rng.bit_generator.jumped())
        self._empirical = None
        if config.model == "empirical":
            if not config.latency_path:
                raise ValueError("Empirical latency requires latency_path")
            self._empirical = EmpiricalLatency(config.latency_path)

    def _delay(self, kind, symbol, ts, base, overrides=None):
        if overrides:
            base = overrides.get(symbol_exchange(symbol) or symbol.upper(), base)
        # The observation schema contains only request, exchange and response clocks.
        if self._empirical is not None and kind in ("entry", "resp"):
            return int(self._empirical.delay(ts, kind, base))
        sigma = self.config.jitter_sigma
        if self.config.model == "lognormal" and sigma and base:
            rng = self._feed_rng if kind == "feed" else self._rng
            factor = rng.lognormal(-0.5 * sigma * sigma, sigma)
            return int(np.ceil(base * max(self.config.jitter_min_ratio, factor)))
        return base

    def feed_delay(self, symbol_or_exchange: str, ts: int = 0) -> int:
        c = self.config
        return self._delay("feed", symbol_or_exchange, ts, c.feed_latency_ns,
                           c.exchange_feed_latency_ns)

    def entry_delay(self, symbol_or_exchange: str, ts: int = 0, burst_index: int = 0) -> int:
        if burst_index < 0:
            raise ValueError("Negative basket index")
        c = self.config
        delay = self._delay("entry", symbol_or_exchange, ts, c.entry_latency_ns,
                            c.exchange_entry_latency_ns)
        return delay + burst_index * c.basket_order_spacing_ns

    def resp_delay(self, symbol_or_exchange: str, ts: int = 0) -> int:
        c = self.config
        return self._delay("resp", symbol_or_exchange, ts, c.resp_latency_ns,
                           c.exchange_resp_latency_ns)

    def cr_delay(self, symbol_or_exchange: str, ts: int = 0) -> int:
        return self._delay("cr", symbol_or_exchange, ts, self.config.cr_latency_ns)
