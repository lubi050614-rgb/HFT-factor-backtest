"""Exchange identification, trading sessions and SSE order-level normalization.

The replay core (``fifo.HistoricalBook``, ``engine.Session``, ``fast_engine``)
consumes SZSE semantics: the order table holds every original order, the trade
table holds prints (``trade_code '0'``) and cancels (``'C'``), and a print
deducts the referenced orders from the book.

SSE order-level data differs (see /mnt/nas/bdeng/hft/docs/06-订单簿重建.md):

* the order table holds only the part of an order that rests on the book
  (``'A'``), plus cancels (``'D'``) and status messages (``'S'``);
* the aggressor of a continuous-auction print never rested on the book, so
  only the passive side of the print may be deducted;
* orders and trades use separate sequences, so within one 10 ms timestamp
  orders are applied before trades.

``normalize_sse`` rewrites raw SSE rows into SZSE semantics so the replay core
runs unchanged: ``'A'`` -> limit order, ``'D'`` -> cancel row in the trade
table, continuous prints keep only the passive reference, call-auction prints
keep both references, ``'S'`` rows and after-hours
fixed-price rows (15:01 on) are dropped.
"""
from dataclasses import dataclass

import numpy as np

NS = 10**9
CST_OFFSET_S = 8 * 3600
AM_OPEN, AM_CLOSE, PM_OPEN = 9 * 3600 + 30 * 60, 11 * 3600 + 30 * 60, 13 * 3600
CLOSE_1457, CLOSE_1500 = 14 * 3600 + 57 * 60, 15 * 3600
# Rows from 15:01 on belong to after-hours fixed-price trading (seen on SSE ETFs
# from 2026-07-06, 15:05-15:30 at the close price). Its orders are not in the
# order table, its prints are not in quote acc_volume, and it never touches the
# continuous book, so normalize_sse drops them.
SSE_POST_CLOSE_SEC = 15 * 3600 + 60

# Code segments that only exist on SSE (docs/03 3.4). SSE funds, ETFs, bonds
# and repos are labelled ".SZ" in the Wind dumps, so classify by code, not suffix.
SSE_PREFIXES = ("60", "68", "90", "50", "51", "52", "53", "55", "56", "58",
                "110", "111", "113", "118", "204")
SSE_ETF_PREFIXES = ("51", "52", "53", "55", "56", "58")
# SSE ETFs gained a 14:57-15:00 closing call auction on this date.
SSE_ETF_CLOSE_AUCTION_FROM = "20260706"


def exchange_of(code: str) -> str:
    """Return SSE or SZSE from the six-digit code, ignoring the (unreliable) suffix."""
    digits = code[:6]
    if len(digits) != 6 or not digits.isdigit():
        raise ValueError(f"Cannot infer exchange from {code!r}")
    return "SSE" if digits.startswith(SSE_PREFIXES) else "SZSE"


def wind_code_candidates(code: str) -> list[str]:
    """Raw ``wind_code`` spellings to filter on for one instrument."""
    if exchange_of(code) == "SSE":
        return [code[:6] + ".SH", code[:6] + ".SZ"]
    return [code]


@dataclass(frozen=True)
class TradingSession:
    """Continuous-auction windows for one instrument-day, in seconds after midnight CST."""
    exchange: str
    close_sec: int = CLOSE_1457
    close_auction: bool = True

    def continuous(self, sec):
        return (AM_OPEN <= sec < AM_CLOSE) | ((PM_OPEN <= sec) & (sec < self.close_sec))

    def call_auction(self, sec):
        """True for prints matched in a call auction (both sides rested on the book)."""
        late = (sec >= self.close_sec) if self.close_auction else np.zeros_like(sec, bool)
        return (sec < AM_OPEN) | late


def trading_session(exchange: str, code: str | None, ymd: str) -> TradingSession:
    ymd = ymd.replace("-", "")
    if exchange == "CFFEX":
        return TradingSession(exchange, CLOSE_1500, False)
    if exchange not in ("SSE", "SZSE"):
        raise ValueError(f"Unsupported exchange {exchange!r}")
    if code is not None and exchange_of(code) != exchange:
        raise ValueError(f"{code} is not an {exchange} code")
    if (exchange == "SSE" and code is not None and code[:6].startswith(SSE_ETF_PREFIXES)
            and ymd < SSE_ETF_CLOSE_AUCTION_FROM):
        return TradingSession(exchange, CLOSE_1500, False)
    return TradingSession(exchange, CLOSE_1457, True)


def seconds_of_day(ts_ns):
    return (np.asarray(ts_ns, np.int64) // NS + CST_OFFSET_S) % 86400


def normalize_sse(order: dict, trade: dict, session: TradingSession):
    """Rewrite one SSE instrument-day into SZSE semantics.

    ``order`` and ``trade`` map column names (``ts`` in int64 nanoseconds plus
    ``data.ORDER`` / ``data.TRADE`` fields) to equal-length arrays. Returns
    ``(order, trade, stats)`` with the same keys; cancel rows carry
    ``trade_id = 0``.
    """
    order = _before_post_close(order)
    n_trade = len(trade["ts"])
    trade = _before_post_close(trade)
    o_ts = np.asarray(order["ts"], np.int64)
    oid = np.asarray(order["exchange_order_id"], np.int64)
    otype = np.asarray(order["order_type"]).astype(str)
    side = np.asarray(order["order_code"]).astype(str)
    o_px = np.asarray(order["price"], np.int64)
    o_qty = np.asarray(order["volume"], np.int64)
    unknown = ~np.isin(otype, ("A", "D", "S"))
    if unknown.any():
        raise ValueError(f"Unsupported SSE order_type {sorted(set(otype[unknown]))}")
    add, cxl = otype == "A", otype == "D"
    if not np.isin(side[add], ("B", "S")).all():
        raise ValueError("SSE 'A' row without B/S side")
    if (o_qty[add | cxl] <= 0).any():
        raise ValueError("SSE order event with non-positive volume")

    add_ids = oid[add]
    by_id = np.argsort(add_ids, kind="stable")
    sorted_ids = add_ids[by_id]
    if (sorted_ids[1:] == sorted_ids[:-1]).any():
        raise ValueError("duplicate SSE 'A' order id")

    def lookup(ids, what):
        loc = np.searchsorted(sorted_ids, ids)
        ok = loc < len(sorted_ids)
        ok[ok] = sorted_ids[loc[ok]] == ids[ok]
        if not ok.all():
            raise ValueError(f"{what} references {int((~ok).sum())} orders without an 'A' row")
        return by_id[loc]

    rows = lookup(oid[cxl], "cancel")
    add_ts, add_side = o_ts[add], side[add]
    if (o_ts[cxl] < add_ts[rows]).any():
        raise ValueError("SSE cancel precedes its 'A' row")
    cxl_side = add_side[rows]

    t_ts = np.asarray(trade["ts"], np.int64)
    flag = np.asarray(trade["bs_flag"]).astype(str)
    bid = np.asarray(trade["bid_order_id"], np.int64)
    ask = np.asarray(trade["ask_order_id"], np.int64)
    auction = session.call_auction(seconds_of_day(t_ts))
    if not np.isin(flag[~auction], ("B", "S")).all():
        raise ValueError("SSE continuous print without B/S aggressor flag")
    # Continuous prints: the aggressor never rested on the book.
    bid = np.where(auction | (flag == "S"), bid, 0)
    ask = np.where(auction | (flag == "B"), ask, 0)
    for refs, name in ((bid, "bid"), (ask, "ask")):
        if (refs != 0).any():
            lookup(refs[refs != 0], f"{name} side of print")

    n_cxl = int(cxl.sum())
    priced = o_px[add] > 0
    out_order = {
        "ts": add_ts,
        "exchange_order_id": add_ids,
        "order_code": add_side,
        # SSE 'A' rows carry the resting price; a zero price stays unpriced.
        "order_type": np.where(priced, "0", "X"),
        "price": o_px[add],
        "volume": o_qty[add],
    }
    out_trade = {
        "ts": np.concatenate((t_ts, o_ts[cxl])),
        "trade_id": np.concatenate((np.asarray(trade["trade_id"], np.int64), np.zeros(n_cxl, np.int64))),
        "bid_order_id": np.concatenate((bid, np.where(cxl_side == "B", oid[cxl], 0))),
        "ask_order_id": np.concatenate((ask, np.where(cxl_side == "S", oid[cxl], 0))),
        "trade_code": np.concatenate((np.full(len(t_ts), "0"), np.full(n_cxl, "C"))),
        "bs_flag": np.concatenate((flag, np.full(n_cxl, " "))),
        "price": np.concatenate((np.asarray(trade["price"], np.int64), np.zeros(n_cxl, np.int64))),
        "volume": np.concatenate((np.asarray(trade["volume"], np.int64), np.asarray(o_qty[cxl], np.int64))),
    }
    stats = dict(sse_add=int(add.sum()), sse_cancel=n_cxl, sse_status=int((otype == "S").sum()),
                 sse_unpriced_add=int((~priced).sum()), sse_auction_prints=int(auction.sum()),
                 sse_continuous_prints=int((~auction).sum()),
                 sse_post_close_prints_dropped=n_trade - len(t_ts))
    return out_order, out_trade, stats


def _before_post_close(columns):
    keep = seconds_of_day(columns["ts"]) < SSE_POST_CLOSE_SEC
    return {k: np.asarray(v)[keep] for k, v in columns.items()}


def sse_sort_class(kind: str, trade_code: str) -> int:
    """Within one timestamp: orders, then prints, then cancels."""
    return 0 if kind == "order" else 2 if trade_code == "C" else 1
