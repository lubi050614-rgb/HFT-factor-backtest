"""Explore-lane prototype spec (iter-003 R17, family R17D).

odd_wdi_agree_max_spreadz_agree_gate_div_z_spread_z: SIGN-AGREEMENT probe of
the watchlist negative-rho pair (rho -0.833) -- the balanced sum of the two
components emitted ONLY on rows where their raw signs agree; null elsewhere.
The rare directional agreement of two usually-opposed regime signals.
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
    """On raw-sign agreement rows only: z_300(comp A) + z_300(comp B)."""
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
    # trailing-z balance both components before the gated sum
    za = _z(comp_a, W)
    zb = _z(comp_b, W)
    # agreement = both components active AND raw-sign aligned
    gate = (
        (comp_a.sign() == comp_b.sign())
        & (comp_a.sign() != 0.0)
        & (comp_b.sign() != 0.0)
    ).fill_null(False)
    return part.select(
        pl.when(gate)
        .then(za + zb)
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="odd_wdi_agree_max_spreadz_agree_gate_div_z_spread_z",
    mechanism=(
        "Sign-agreement probe of the watchlist negative-rho pair: the "
        "balanced trailing-z sum of the odd_wdi agree_max x spreadz "
        "belief composite (continuation signed by the odd depth layer) "
        "and div_z_x_spread_z (stress-gated book-structure mismatch, "
        "continuation signed by the divergence x spread product) "
        "emitted ONLY on rows where both components are active AND "
        "their raw signs AGREE; all other rows are null. At watchlist "
        "rho -0.833 the two usually fire in opposition, so raw-sign "
        "agreement is the RARE state: rows where the odd-man deep-"
        "dissent continuation vote and the stressed structural-"
        "mismatch continuation vote point the same way at once -- the "
        "strongest joint-confirmation continuation environment either "
        "factor can face alone, and a regime-switch signature the "
        "linear parents cannot express (the gated support is nearly "
        "disjoint from both parents' rank mass, keeping pooled "
        "|Spearman| structurally low). Predicted POSITIVE RankIC at "
        "15-900s in the common sign direction; warm-up null doubled by "
        "the balance z-stage, interior nulls outside agreement rows "
        "(never zero-filled); agreement-row sparsity under the "
        "|mean IC| >= 0.03 floor is the primary death channel."
    ),
    info_set=(
        "oir, ofi_15s, wdi, quoted_spread_ticks, total_bid_vol, "
        "total_ask_vol, bid1_qty, ask1_qty, depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R17D brief direction 3: negative-rho pair sum/product "
        "probe -- the rare-agreement face of the odd_wdi agree_max x "
        "spreadz composite and div_z_x_spread_z (watchlist rho -0.833)."
    ),
    compute=compute,
)
