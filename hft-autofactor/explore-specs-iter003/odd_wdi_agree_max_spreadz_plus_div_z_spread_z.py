"""Explore-lane prototype spec (iter-003 R17, family R17D).

odd_wdi_agree_max_spreadz_plus_div_z_spread_z: balanced SUM composite of the
watchlist negative-rho pair (rho -0.833) -- the odd-wdi agree_max x spreadz
belief composite plus the stress-gated book-structure mismatch, each
trailing-z-balanced before summing. Two-sided negative-rho regime probe.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 100 x 3s rows = 300s trailing window for z AND odd-man share
LAG = 5   # 5 x 3s rows = 15s velocity lookback


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _touch_conc_asym() -> pl.Expr:
    """bid1/depth5_bid - ask1/depth5_ask; null when a top-5 side is empty."""
    bq = pl.col("bid1_qty").cast(pl.Float64)
    aq = pl.col("ask1_qty").cast(pl.Float64)
    db = pl.col("depth_bid5").cast(pl.Float64)
    da = pl.col("depth_ask5").cast(pl.Float64)
    tb_share = pl.when(db > 0.0).then(bq / db).otherwise(pl.lit(None, dtype=pl.Float64))
    ta_share = pl.when(da > 0.0).then(aq / da).otherwise(pl.lit(None, dtype=pl.Float64))
    return tb_share - ta_share


def _fullbook_imb() -> pl.Expr:
    """(total_bid - total_ask)/(total_bid + total_ask); null on empty book."""
    tb = pl.col("total_bid_vol").cast(pl.Float64)
    ta = pl.col("total_ask_vol").cast(pl.Float64)
    den = tb + ta
    return (
        pl.when(den > 0.0)
        .then((tb - ta) / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """z_300(odd-wdi belief composite) + z_300(div-z x spread-z composite)."""
    # component A: odd_wdi_quad_dur_w_agree_max_abs_x_spreadz_abs
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zvc = _z(vc, W)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sw = zo.sign(), zf.sign(), vc.sign(), zw.sign()
    odd = ((so == sf) & (so == st) & (sw != so)).cast(pl.Float64)
    share = odd.rolling_mean(window_size=W, min_samples=W)
    agree_ext = pl.max_horizontal(zo.abs(), zf.abs(), zvc.abs())
    zsp = _z(pl.col("quoted_spread_ticks").cast(pl.Float64), W)
    comp_a = share * sw * agree_ext * zsp.abs()
    # component B: div_z_x_spread_z
    div_z = _z(pl.col("wdi") - _fullbook_imb(), W)
    comp_b = div_z * zsp
    # trailing-z balance both components before the sum
    za = _z(comp_a, W)
    zb = _z(comp_b, W)
    return part.select((za + zb).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="odd_wdi_agree_max_spreadz_plus_div_z_spread_z",
    mechanism=(
        "Balanced sum composite of the watchlist negative-rho pair: the "
        "admitted odd_wdi agree_max x spreadz belief composite (deep "
        "odd-man dissent duration weighted by the agreeing trio's max "
        "conviction and |spread z|, signed by the odd depth layer -- a "
        "continuation factor) PLUS the admitted div_z_x_spread_z "
        "stress-gated book-structure mismatch (z_300(wdi - full-book "
        "imbalance) x z_300(spread) -- also a continuation factor), "
        "each trailing-z-balanced over 300s before summing. The R16 "
        "watchlist measured rho -0.833 between the two: they fire in "
        "OPPOSITION, so their balanced sum cancels in the routine "
        "regime where the belief composite is exactly offset by the "
        "structural mismatch, and fires only where the anti-correlation "
        "BREAKS -- the regime-switch rows where both continuation votes "
        "point the same way or one dominates unusually, i.e. where the "
        "usual offset fails and a non-cancelled sum marks the "
        "transition. Both components "
        "carry positive RankIC in their own sign conventions, so the "
        "net directional vote inherits a POSITIVE RankIC prediction at "
        "15-900s; the novel content is the residual after cancellation. "
        "Warm-up null (doubled by the balance z-stage); dense output, "
        "never zero-filled; pooled |Spearman| <= 0.85 dedup vs the two "
        "parents is structurally helped by the cancellation (balanced "
        "sum of rho=-0.83 components correlates ~0.29 with each) but "
        "remains the gate to clear."
    ),
    info_set=(
        "oir, ofi_15s, wdi, quoted_spread_ticks, total_bid_vol, "
        "total_ask_vol, bid1_qty, ask1_qty, depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R17D brief direction 3: negative-rho pair sum/product "
        "probe -- the odd_wdi agree_max x spreadz composite and "
        "div_z_x_spread_z at watchlist rho -0.833; two-sided "
        "combinations of negative-rho pairs may carry regime-switch "
        "information."
    ),
    compute=compute,
)
