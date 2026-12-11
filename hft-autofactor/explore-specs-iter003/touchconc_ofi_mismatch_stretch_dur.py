"""Explore-lane prototype spec (iter-003 R11, family R11B).

touchconc_ofi_mismatch_stretch_dur: touch-vs-flow mismatch duration softly
concentrated on stretched-premium regimes -- the ofi-vs-touch mismatch share
signed by the touch and weighted by |z_300(iopv_premium)|.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND mismatch share
LAG = 5  # 5 x 3s rows = 15s velocity lookback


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


def compute(part: pl.DataFrame) -> pl.Series:
    """touch-signed touch-vs-ofi mismatch share x |premium z| weight."""
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zf = _z(pl.col("ofi_15s"), W)
    mm = (vc.sign() != zf.sign()).cast(pl.Float64)
    share = mm.rolling_mean(window_size=W, min_samples=W)
    zp = _z(pl.col("iopv_premium"), W)
    return part.select((share * vc.sign() * zp.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_ofi_mismatch_stretch_dur",
    mechanism=(
        "Mismatch duration concentrated on stretched-premium regimes: the "
        "touch-signed trailing-300s share of rows where the touch-"
        "concentration z-velocity sign and the ofi_15s z-sign disagree (same "
        "construction as the admitted touchconc_ofi_mismatch_dur), softly "
        "weighted by |z_300(iopv_premium)|. The premium LEVEL is not a "
        "duration layer and never signs the output -- it only modulates "
        "magnitude, so the series is largest where a large AP gap coexists "
        "with a touch-vs-flow split. Those are exactly the rows where "
        "restoration economics are active: the direction the executable "
        "touch is migrating while live flow pushes the other way decides "
        "which side the gap resolution lands on. Soft |z| weighting keeps "
        "the form continuous (no threshold gate) and distinct from the "
        "hard-gated oir_ofi_mismatch_dur_x_premium_stretch (different pair, "
        "soft weight). Predicted positive RankIC at 15-300s where gap "
        "resolution bites; warm-up null, never zero-filled."
    ),
    info_set="ofi_15s, bid1_qty, ask1_qty, depth_bid5, depth_ask5, iopv_premium",
    inspiration=(
        "iter-003 R11B direction 4: regime concentration of the admitted "
        "round-10 touchconc_ofi_mismatch_dur via premium-stretch weighting "
        "(premium modulates magnitude only; touch keeps the sign)."
    ),
    compute=compute,
)
