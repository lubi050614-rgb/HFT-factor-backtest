"""Explore-lane prototype spec (iter-003 R8, family R8D).

deep_lev_asym_zvel_15s: fast 15s z-velocity of the deep-book leverage
asymmetry (ln(total_bid_vol/bid1_qty) - ln(total_ask_vol/ask1_qty)) --
which side's reserves are lengthening/shortening behind its touch queue.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
LAG = 5  # 5 x 3s rows = 15s velocity lookback


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _deep_lev_asym() -> pl.Expr:
    """ln(total_bid/bid1) - ln(total_ask/ask1); null on empty queues."""
    bq = pl.col("bid1_qty").cast(pl.Float64)
    aq = pl.col("ask1_qty").cast(pl.Float64)
    tb = pl.col("total_bid_vol").cast(pl.Float64)
    ta = pl.col("total_ask_vol").cast(pl.Float64)
    lb = pl.when((tb > 0.0) & (bq > 0.0)).then(tb.log() - bq.log()).otherwise(
        pl.lit(None, dtype=pl.Float64)
    )
    la = pl.when((ta > 0.0) & (aq > 0.0)).then(ta.log() - aq.log()).otherwise(
        pl.lit(None, dtype=pl.Float64)
    )
    return lb - la


def compute(part: pl.DataFrame) -> pl.Series:
    """15s z-velocity of the deep-leverage asymmetry; warm-up null."""
    z = _z(_deep_lev_asym(), W)
    return part.select((z - z.shift(LAG)).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="deep_lev_asym_zvel_15s",
    mechanism=(
        "Reserve replenishment speed, side against side: "
        "ln(total_bid_vol/bid1_qty) measures how many multiples of "
        "visible depth stand behind the bid touch queue -- the bid "
        "side's deep-book LEVERAGE -- and the bid-minus-ask difference "
        "of this span says which side is backed by reserves. Its 15s "
        "z-velocity catches the fast EDGE of replenishment: a sudden "
        "lengthening of the bid span means fresh hidden support is "
        "being stacked behind the touch right now (hidden-depth "
        "signaling -- patient buyers layering reserves that will keep "
        "refilling the consumed queue), which cushions downside and "
        "precedes upward continuation; a sudden shortening means the "
        "reserves are being pulled -- the support was display, or is "
        "lifting -- and the touch is about to trade through. The "
        "full-book/touch span is a different boundary from the "
        "admitted hidden shares (which stop at level 5) and from "
        "top5/full concentration, so its dynamics are new content; "
        "the log form is scale-free and symmetric across sides."
    ),
    info_set="total_bid_vol, total_ask_vol, bid1_qty, ask1_qty",
    inspiration=(
        "iter-003 R8-D family brief direction 2 (deep-book leverage / "
        "beyond-touch replenishment speed); hidden-depth signaling and "
        "iceberg reserves (Buti & Rindi 2013); fast book-state deltas "
        "carried 15-30s in round 1."
    ),
    compute=compute,
)
