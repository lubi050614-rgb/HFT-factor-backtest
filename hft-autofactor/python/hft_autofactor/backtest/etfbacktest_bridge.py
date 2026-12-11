"""Bridge between hft-autofactor causal signals and ETFbacktest L3 FIFO engine.

Strictly read-only with respect to ETFbacktest:
- Exports dev-calibrated (zero Holdout lookahead) 3-second composite signals
  from an hft-autofactor explore workspace to per-(symbol, date) ``.npz`` files
  with Unix-nanosecond timestamps plus a configurable causal publication lag
  (default +1.0s to avoid SZSE quote-vs-L3 timestamp skew).
- Provides ``CausalSignalMakerStrategy`` (implementing ETFbacktest's
  ``BaseStrategy`` callback interface) for zero-lookahead ``L3+U1`` historical
  FIFO execution in Maker (``GTX``) or Taker (``IOC``) mode.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Sequence

import numpy as np

CST = timezone(timedelta(hours=8))


def _cst_midnight_ns(ymd: str) -> int:
    dt = datetime(int(ymd[:4]), int(ymd[4:6]), int(ymd[6:8]), tzinfo=CST)
    return int(dt.timestamp()) * 1_000_000_000


def _ns_to_cst_ymd_and_sec(ts_ns: int) -> tuple[str, float]:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000.0, tz=CST)
    ymd = dt.strftime("%Y%m%d")
    sec = dt.hour * 3600.0 + dt.minute * 60.0 + dt.second + dt.microsecond * 1e-6
    return ymd, sec


def export_causal_signals(
    *,
    config_path: str | Path,
    dev_dates: Sequence[str],
    eval_dates: Sequence[str],
    symbols_sz: Sequence[str],
    factors: Sequence[str],
    horizon_s: int,
    out_dir: str | Path,
    signal_lag_ms: int = 1000,
) -> dict:
    """Fit equal-z signs & z-score stats strictly on ``dev_dates`` and export
    causal composite signals for ``eval_dates`` and ``symbols_sz``.

    ``symbols_sz`` are ETFbacktest wind codes such as ``159919.SZ``; they are
    matched against ``hft-autofactor``'s 6-digit ``instrument`` column.
    """
    import polars as pl
    from ..config import load_config
    from ..eval.ic import ic_stats, rank_ic_time_series
    from ..explore.runner import load_explore_panel

    cfg = load_config(Path(config_path))
    all_dates = list(dict.fromkeys([*dev_dates, *eval_dates]))
    panel = load_explore_panel(cfg, factors[0], all_dates)
    for extra in factors[1:]:
        p_extra = load_explore_panel(cfg, extra, all_dates).select(["date", "instrument", "ts_ms", extra])
        panel = panel.join(p_extra, on=["date", "instrument", "ts_ms"], how="left")

    dev_df = panel.filter(pl.col("date").is_in(list(dev_dates)))
    # Fit factor direction (from dev RankIC) and global dev mean/std strictly on dev_dates
    signs: dict[str, float] = {}
    means: dict[str, float] = {}
    stds: dict[str, float] = {}
    for f in factors:
        st = ic_stats(rank_ic_time_series(dev_df, f, horizon_s), f, horizon_s, max_lag=3)
        sgn = float(np.sign(st.mean_ic)) if np.isfinite(st.mean_ic) and st.mean_ic != 0 else 1.0
        vals = dev_df[f].to_numpy()
        vals = vals[np.isfinite(vals)]
        mu = float(np.mean(vals)) if vals.size else 0.0
        sd = float(np.std(vals)) if vals.size else 1.0
        if not np.isfinite(sd) or sd <= 1e-12:
            sd = 1.0
        signs[f] = sgn
        means[f] = mu
        stds[f] = sd

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    eval_df = panel.filter(pl.col("date").is_in(list(eval_dates)))

    written = 0
    for sym in symbols_sz:
        inst = sym.split(".")[0]
        sym_df = eval_df.filter(pl.col("instrument") == inst)
        for ymd in eval_dates:
            day_df = sym_df.filter(pl.col("date") == ymd).sort("ts_ms")
            if day_df.is_empty():
                continue
            ts_ms = day_df["ts_ms"].to_numpy().astype(np.int64)
            midnight_ns = _cst_midnight_ns(ymd)
            ts_ns = midnight_ns + (ts_ms + int(signal_lag_ms)) * 1_000_000

            comp = np.zeros(len(ts_ms), dtype=np.float64)
            cnt = np.zeros(len(ts_ms), dtype=np.int32)
            for f in factors:
                arr = day_df[f].to_numpy().astype(np.float64)
                z = signs[f] * (arr - means[f]) / stds[f]
                z = np.clip(z, -5.0, 5.0)
                ok = np.isfinite(z)
                comp[ok] += z[ok]
                cnt[ok] += 1
            score = np.where(cnt == len(factors), comp / float(len(factors)), np.nan)
            np.savez_compressed(
                out_root / f"{sym}_{ymd}.npz",
                ts_ns=ts_ns,
                score=score,
            )
            written += 1

    return {
        "written": written,
        "factors": list(factors),
        "signs": signs,
        "means": means,
        "stds": stds,
        "signal_lag_ms": int(signal_lag_ms),
    }


class CausalSignalMakerStrategy:
    """ETFbacktest-compatible strategy consuming pre-exported causal signals.

    Implements ``on_init``, ``on_market``, ``on_timer``, ``on_order_event``
    matching ``hft_platform.strategy.BaseStrategy``.
    """

    def __init__(
        self,
        *,
        signal_dir: str,
        instrument: str,
        mode: str = "maker",
        order_qty: int = 10000,
        z_entry: float = 1.2,
        z_exit: float = 0.8,
        hold_s: float = 900.0,
        entry_ttl_s: float = 30.0,
        exit_ttl_s: float = 60.0,
        warmup_sec: float = 9 * 3600 + 45 * 60,       # 09:45:00 CST
        last_entry_sec: float = 14 * 3600 + 35 * 60,  # 14:35:00 CST
        flatten_sec: float = 14 * 3600 + 52 * 60,     # 14:52:00 CST
        hard_flatten_sec: float = 14 * 3600 + 55 * 60,# 14:55:00 CST
        cooldown_s: float = 10.0,
    ):
        self.signal_dir = Path(signal_dir)
        self.instrument = instrument
        self.mode = mode.lower()
        self.order_qty = int(order_qty)
        self.z_entry = float(z_entry)
        self.z_exit = float(z_exit)
        self.hold_ns = int(hold_s * 1_000_000_000)
        self.entry_ttl_ns = int(entry_ttl_s * 1_000_000_000)
        self.exit_ttl_ns = int(exit_ttl_s * 1_000_000_000)
        self.warmup_sec = float(warmup_sec)
        self.last_entry_sec = float(last_entry_sec)
        self.flatten_sec = float(flatten_sec)
        self.hard_flatten_sec = float(hard_flatten_sec)
        self.cooldown_ns = int(cooldown_s * 1_000_000_000)

        self._ymd: str | None = None
        self._ts_ns: np.ndarray = np.empty(0, dtype=np.int64)
        self._score: np.ndarray = np.empty(0, dtype=np.float64)
        self._idx: int = -1

        self._entry_sent_ns: int = 0
        self._exit_sent_ns: int = 0
        self._pos_open_ns: int = 0
        self._last_action_ns: int = 0
        self._prev_pos: int = 0

    def _ensure_day_loaded(self, ymd: str) -> None:
        if self._ymd == ymd:
            return
        self._ymd = ymd
        self._idx = -1
        self._entry_sent_ns = 0
        self._exit_sent_ns = 0
        self._pos_open_ns = 0
        self._last_action_ns = 0
        self._prev_pos = 0
        p = self.signal_dir / f"{self.instrument}_{ymd}.npz"
        if p.exists():
            data = np.load(p)
            self._ts_ns = data["ts_ns"]
            self._score = data["score"]
        else:
            self._ts_ns = np.empty(0, dtype=np.int64)
            self._score = np.empty(0, dtype=np.float64)

    def _current_score(self, now_ns: int) -> float:
        n = len(self._ts_ns)
        while self._idx + 1 < n and self._ts_ns[self._idx + 1] <= now_ns:
            self._idx += 1
        if self._idx < 0:
            return float("nan")
        return float(self._score[self._idx])

    def on_init(self, ctx):
        return ()

    def on_order_event(self, ctx, event):
        if ctx.position > 0 and self._prev_pos == 0:
            self._pos_open_ns = ctx.now
            self._exit_sent_ns = 0
        elif ctx.position == 0 and self._prev_pos > 0:
            self._pos_open_ns = 0
            self._exit_sent_ns = 0
            self._last_action_ns = ctx.now
        self._prev_pos = ctx.position
        return ()

    def on_timer(self, ctx, ts):
        return ()

    def on_market(self, ctx, depth, trades):
        from hft_platform.strategy import Cancel, OrderIntent, ReferencePrice

        bids, asks = depth
        if not bids or not asks:
            return ()
        best_bid = float(bids[0][0])
        best_ask = float(asks[0][0])
        if best_bid <= 0 or best_ask <= best_bid:
            return ()

        now = ctx.now
        ymd, sec = _ns_to_cst_ymd_and_sec(now)
        self._ensure_day_loaded(ymd)
        score = self._current_score(now)

        # Track position open timestamp defensively in case fills happened between callbacks
        if ctx.position > 0 and self._pos_open_ns == 0:
            self._pos_open_ns = now
        elif ctx.position == 0 and self._pos_open_ns > 0:
            self._pos_open_ns = 0
            self._exit_sent_ns = 0
            self._last_action_ns = now
        self._prev_pos = ctx.position

        actions = [ReferencePrice(0.5 * (best_bid + best_ask))]

        # --- EOD Flatten ---
        if sec >= self.hard_flatten_sec:
            if ctx.working:
                actions.extend(Cancel(oid) for oid in ctx.working)
                return actions
            if ctx.position > 0:
                actions.append(OrderIntent("SELL", best_bid, ctx.position, "IOC"))
            return actions

        if sec >= self.flatten_sec:
            if ctx.position > 0:
                if not ctx.working:
                    self._exit_sent_ns = now
                    tif = "IOC" if self.mode == "taker" else "GTX"
                    px = best_bid if tif == "IOC" else best_ask
                    actions.append(OrderIntent("SELL", px, ctx.position, tif))
                elif now - self._exit_sent_ns >= self.exit_ttl_ns:
                    actions.extend(Cancel(oid) for oid in ctx.working)
            elif ctx.working:
                actions.extend(Cancel(oid) for oid in ctx.working)
            return actions

        # --- Morning warm-up ---
        if sec < self.warmup_sec:
            return actions

        # --- Manage open position (exit logic) ---
        if ctx.position > 0:
            want_exit = (now - self._pos_open_ns >= self.hold_ns) or (
                np.isfinite(score) and score <= -self.z_exit
            )
            if want_exit:
                if ctx.working:
                    if now - self._exit_sent_ns >= self.exit_ttl_ns:
                        actions.extend(Cancel(oid) for oid in ctx.working)
                    return actions
                if self.mode == "taker" or (
                    self._exit_sent_ns > 0 and now - self._exit_sent_ns >= self.exit_ttl_ns
                ):
                    # Taker mode or Maker exit timed out -> cross spread cleanly
                    self._exit_sent_ns = now
                    actions.append(OrderIntent("SELL", best_bid, ctx.position, "IOC"))
                else:
                    self._exit_sent_ns = now
                    actions.append(OrderIntent("SELL", best_ask, ctx.position, "GTX"))
            return actions

        # --- Flat: manage working entry or open new long ---
        if ctx.working:
            if (now - self._entry_sent_ns >= self.entry_ttl_ns) or (
                np.isfinite(score) and score < self.z_entry * 0.5
            ):
                actions.extend(Cancel(oid) for oid in ctx.working)
            return actions

        if sec > self.last_entry_sec:
            return actions
        if now - self._last_action_ns < self.cooldown_ns:
            return actions
        if np.isfinite(score) and score >= self.z_entry:
            self._entry_sent_ns = now
            self._last_action_ns = now
            if self.mode == "taker":
                actions.append(OrderIntent("BUY", best_ask, self.order_qty, "IOC"))
            else:
                actions.append(OrderIntent("BUY", best_bid, self.order_qty, "GTX"))
        return actions
