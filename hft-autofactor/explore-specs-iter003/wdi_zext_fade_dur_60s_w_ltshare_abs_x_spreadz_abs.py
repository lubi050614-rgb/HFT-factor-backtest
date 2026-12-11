"""Explore-lane prototype spec (iter-003 round 18, family R18B).

wdi_zext_fade_dur_60s_w_ltshare_abs_x_spreadz_abs: the watchlist-targeted
ltshare-weighted wdi fade-duration carrier crossed with |z_300(quoted_spread
_ticks)| -- the spread-z ret>1 OOS-enhancement law applied to the
participation-weighted fade balance; multiplicative differentiation of the
watchlist pair at rho 0.828.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
W2 = 20     # 20 x 3s rows = 60s trailing peak AND share window (wdi sweet spot)
GATE = 1.5  # |z_300| extremity the recent peak must have reached
DROP = 1.0  # |z_300| decay below that peak marking the fade state


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """(-sign(z)) x fade share x |z_300(participation)| x |z_300(spread)|."""
    zw = _z(pl.col("wdi"), W)
    mag = zw.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    zl = _z(pl.col("large_trade_share_60s"), W)
    zs = _z(pl.col("quoted_spread_ticks"), W)
    return part.select(
        (share * (-zw.sign()) * zl.abs() * zs.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="wdi_zext_fade_dur_60s_w_ltshare_abs_x_spreadz_abs",
    mechanism=(
        "Spread-regime crossing of the watchlist-targeted fade carrier: "
        "the admitted wdi_zext_fade_dur_60s_w_ltshare_abs carrier "
        "(trailing-60s fade-state share of |z_300(wdi)|, signed OPPOSITE "
        "the current z-direction, weighted by |z_300("
        "large_trade_share_60s)|) multiplied by |z_300("
        "quoted_spread_ticks)| -- the second differentiator of watchlist "
        "pair 2 (the ltshare-weighted carrier flagged at rho 0.828 "
        "against its magnitude grandparent, inside replacement range). "
        "The spread-z axis carries the ret>1 OOS-enhancement law (seven "
        "ret>1 composites in R16, wdi_fbi double-condition ret 1.58 in "
        "R17): commit-or-unwind decisions under UNUSUAL spread states "
        "are qualitatively different episodes -- a fade resolving while "
        "the quote is WIDE is quoters paying an elevated adverse-"
        "selection premium to step away (costly, deliberate), while the "
        "same unwinding in a TIGHT spread state is urgency without "
        "cover -- so spread-stretched windows concentrate the "
        "participation-weighted fade balance where it has the largest "
        "price consequences, and spread-neutral windows are suppressed. "
        "Multiplicative lens-on-lens weighting reshapes the carrier's "
        "rank enough to stand independent of both watchlist members, or "
        "to beat them where it does not. Split: train 55d / OOS 10d + "
        "1d embargo, purged day-blocked walk-forward. Criteria: "
        "RankIC-primary: per horizon IS+OOS Newey-West |t|>=2.0, "
        "retention>=0.5 same sign, |IS mean IC|>=0.03 and |OOS mean "
        "IC|>=0.03; panel |Spearman|<=0.85; pooled dedup |Spearman|<="
        "0.85. Predicted NEGATIVE RankIC at 15-300s; dedup vs the "
        "admitted fade legs and the R17 x_spreadz plain-carrier sibling "
        "is the primary death channel. Warm-up null, never zero-filled "
        "outside fade-free windows."
    ),
    info_set="wdi, large_trade_share_60s, quoted_spread_ticks",
    inspiration=(
        "iter-003 R18B brief watchlist pair 2: wdi_zext_fade_dur_60s_w_"
        "ltshare_abs x wdi_zext_fade_60s at rho 0.828 -- second "
        "differentiator, the spread-z ret>1 crossing on the ltshare-"
        "weighted carrier."
    ),
    compute=compute,
)
