"""Explore-lane prototype spec (iter-003 R8, family R8A).

ev_per_trade_zvel_15s: extremity-weighted z-VELOCITY on a DERIVED
intensity base -- feed events per trade (book_event_intensity_60s /
n_trades_60s, log-compressed). Churn-per-execution dynamics: falling ratio
= each trade consumes more feed activity (sweep regime); rising = quote
churn without fills.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
LAG = 5  # 5 x 3s rows = 15s lookback


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _log_ev_per_trade() -> pl.Expr:
    """log(book_event_intensity_60s / n_trades_60s); null when no trades.

    book_event_intensity_60s is feed events (orders + trades) per second;
    n_trades_60s is the trade count. Their ratio is feed activity per
    execution. Rows with zero trades in the trailing minute are null
    (division undefined), not zero-filled.
    """
    ev = pl.col("book_event_intensity_60s")
    n = pl.col("n_trades_60s")
    ratio = ev / n
    return pl.when(n > 0.0).then(ratio.log()).otherwise(pl.lit(None, dtype=pl.Float64))


def compute(part: pl.DataFrame) -> pl.Series:
    """dz * |z| where dz = 15s z-velocity of log(events-per-trade).

    Warm-up rows null (z warm-up propagates through the shift).
    """
    z = _z(_log_ev_per_trade(), W)
    dz = z - z.shift(LAG)
    return part.select((dz * z.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="ev_per_trade_zvel_15s",
    mechanism=(
        "Churn-per-execution dynamics: the 15s z-velocity of z_300(log "
        "book_event_intensity_60s / n_trades_60s), weighted by |z|. The "
        "ratio measures how much FEED ACTIVITY (order additions + "
        "trades) surrounds each execution -- a composition gauge "
        "between two microstructure modes. HIGH ratio (churn regime): "
        "much order flow per trade -- quotes being rebuilt, layered and "
        "re-priced without executing; typical of market-maker wars and "
        "noisy quote competition where little information is revealed. "
        "LOW ratio (sweep regime): each execution arrives with little "
        "accompanying order flow -- marketable flow consuming a stale "
        "book faster than it is rebuilt, the footprint of urgent "
        "informed aggression. The VELOCITY of the regime z, weighted by "
        "extremity, isolates active TRANSITIONS between the modes: a "
        "falling ratio at stretched levels marks the book thinning into "
        "a sweep (impact imminent in the direction of the consuming "
        "flow), a rising ratio marks quote-churn resumption (aggression "
        "being absorbed, drift stalling). Neither raw component alone "
        "is usable (event-intensity z-levels and z-velocities died in "
        "rounds 2/5; trade count is not informed flow per round-6), but "
        "their RATIO is a new derived economic input -- churn-per-"
        "execution -- with no library counterpart."
    ),
    info_set="book_event_intensity_60s, n_trades_60s (wishlist batch-1/2)",
    inspiration=(
        "iter-003 R8A family brief direction 1: intensity dynamics via a "
        "derived base. Raw event-intensity templates are dead; the "
        "events-per-trade ratio is an untried composition object built "
        "from two dead-on-arrival columns."
    ),
    compute=compute,
)
