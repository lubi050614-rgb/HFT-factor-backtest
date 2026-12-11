"""Explore-lane prototype spec (iter-003 round 16, family R16A).

touchconc_zext_fade_spell_150s_x_spreadz_abs: FADE-STATE spell age x
liquidity-state -- the live length of the current unbroken fade episode,
signed OPPOSITE the z-direction and weighted by
|z_300(quoted_spread_ticks)|.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100            # 100 x 3s rows = 300s trailing z window
W2 = 50            # 50 x 3s rows = 150s trailing peak window
GATE = 1.5         # |z_300| extremity the recent peak must have reached
DROP = 1.0         # |z_300| decay below that peak marking the fade state
MS_PER_ROW = 3000.0  # snapshots are 3s apart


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
    """(-sign(z)) x |spread z| x current unbroken fade spell length."""
    zc = _z(_touch_conc_asym(), W)
    mag = zc.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    g = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    ts = pl.col("ts_ms").cast(pl.Float64)
    # off rows (incl. warm-up nulls) mark the sentinel; ts > 0 always
    last_off_ts = pl.when(g).then(0.0).otherwise(ts).cum_max()
    spell = pl.when(g).then((ts - last_off_ts) / MS_PER_ROW).otherwise(0.0)
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select((spell * (-zc.sign()) * zsp.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_fade_spell_150s_x_spreadz_abs",
    mechanism=(
        "Fade-state spell age composed with the liquidity state: the "
        "number of consecutive 3s rows the touch-concentration fade "
        "state (trailing-150s peak of |z_300| reached >=1.5sigma and "
        "current magnitude still >=1.0sigma below it) has held WITHOUT "
        "INTERRUPTION right now, signed OPPOSITE the current "
        "z-direction and weighted by |z_300(quoted_spread_ticks)|; "
        "zero outside an active fade spell; warm-up null. Composes the "
        "two live axes of the contrarian lineage: fade duration (-"
        "0.1686@15s share form) and spread-z conditioning (admitted at "
        "-0.1295, t -12.70). A sustained withdrawal of a stretched "
        "executable wall under an UNUSUAL spread state is doubly "
        "charged: when wide, not re-extending is a deliberate costly "
        "decision; when tight, urgency makes the retirement revealing. "
        "Predicted NEGATIVE RankIC at 15-300s under the opposite-sign "
        "convention; dedup rho against the fade spell sibling and the "
        "spread-z fade parent is the death channel."
    ),
    info_set="ts_ms, bid1_qty, ask1_qty, depth_bid5, depth_ask5, quoted_spread_ticks",
    inspiration=(
        "iter-003 R16A brief direction 5: fade-state spell age "
        "composed with the live spread-z axis."
    ),
    compute=compute,
)
