"""Explore-lane prototype spec (iter-003 round 17, family R17C).

touchconc_zext_fade_minus_persist_dur_150s_x_volregime_abs: VOLATILITY-REGIME
lens on the negative-rho regime DIFFERENCE carrier -- trailing-150s
(fade_share - persist_share), state-signed, weighted by |z_300(rv_300s)|.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
W2 = 50     # 50 x 3s rows = 150s trailing peak AND share window
GATE = 1.5  # |z_300| extremity threshold (persist state; fade peak gate)
DROP = 1.0  # |z_300| decay below the 150s peak marking the fade state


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
    """(fade_share150 - persist_share150) x (-sign(z)) x |rv z|."""
    zc = _z(_touch_conc_asym(), W)
    mag = zc.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    extreme = (mag >= GATE).fill_null(False)
    fade_share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    persist_share = extreme.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    zv = _z(pl.col("rv_300s"), W)
    return part.select(
        ((fade_share - persist_share) * (-zc.sign()) * zv.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_fade_minus_persist_dur_150s_x_volregime_abs",
    mechanism=(
        "Volatility-regime lens on the regime-balance carrier: the "
        "admitted touchconc_zext_fade_minus_persist_dur_150s (-0.1654, "
        "t -14.90 -- trailing-150s share of fade-state rows MINUS "
        "trailing-150s share of persist-state rows, signed so fade "
        "dominance points OPPOSITE the current z-direction and persist "
        "dominance along it) weighted by |z_300(rv_300s)|. This is the "
        "R16 negative-rho regime discovery (the first verified "
        "negative-rho pair in project history) -- the DIFFERENCE "
        "between the two faces of extremity carries more information "
        "than either single side. R16D proved the volregime lens is "
        "the strongest fifth-layer weight on negative-sign dur "
        "carriers; realized variance is a pure magnitude axis "
        "near-ORTHOGONAL to the book construction of the regime "
        "balance. A window whose fade-vs-persist balance is tipping "
        "under stretched volatility is a commitment-to-exhaustion "
        "transition happening under turbulence -- the regime shift is "
        "most decisive there -- while under compressed vol it is quiet "
        "rotation; either non-routine vol state should concentrate the "
        "balance signal, while vol-neutral windows carry near-zero "
        "weight. Predicted sign follows the fade-dominance-reversal "
        "hypothesis; dedup rho against the unweighted regime-difference "
        "parent is the primary death channel. Warm-up null."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, rv_300s",
    inspiration=(
        "iter-003 R17C brief direction 1: volregime lens transplant to "
        "the negative-sign fade series -- the regime-difference carrier "
        "that was the R16C negative-rho discovery."
    ),
    compute=compute,
)
