"""Explore-lane prototype spec (iter-003 round 16, family R16A).

touchconc_zext_fade_spell_150s: FADE-STATE spell age -- the live length of
the CURRENT unbroken fade episode (a >=1.5sigma touch-conc extremity has
decayed by >=1.0sigma from its trailing-150s peak), signed OPPOSITE the
current z-direction; zero outside an active fade spell.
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
    """(-sign(z)) x current unbroken fade-state spell length (rows)."""
    zc = _z(_touch_conc_asym(), W)
    mag = zc.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    g = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    ts = pl.col("ts_ms").cast(pl.Float64)
    # off rows (incl. warm-up nulls) mark the sentinel; ts > 0 always
    last_off_ts = pl.when(g).then(0.0).otherwise(ts).cum_max()
    spell = pl.when(g).then((ts - last_off_ts) / MS_PER_ROW).otherwise(0.0)
    return part.select((spell * (-zc.sign())).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_fade_spell_150s",
    mechanism=(
        "Fade-state spell age on the touch-concentration base: the "
        "number of consecutive 3s rows the fade state -- the trailing-"
        "150s peak of |z_300(touch-conc asymmetry)| reached at least "
        "1.5sigma AND the current magnitude still sits at least 1.0sigma "
        "below that peak -- has held WITHOUT INTERRUPTION right now, "
        "signed OPPOSITE the current z-direction; zero outside an "
        "active fade spell; warm-up null. The extremity spell itself is "
        "already admitted (a lengthening stretch continues); the "
        "complementary FADE state is the contrarian lineage whose "
        "trailing-share form hit -0.1686@15s. The live spell age of the "
        "unwinding is the first-passage duration SINCE the stretched "
        "executable wall started retiring: each additional unbroken row "
        "is another refresh at which the quoter did NOT re-extend, so a "
        "lengthening fade spell is sustained withdrawal, not a "
        "one-tick dip. Predicted NEGATIVE RankIC at 15-300s under the "
        "opposite-sign convention; dedup rho against the share-form "
        "fade parent and the extremity spell is the death channel."
    ),
    info_set="ts_ms, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R16A brief direction 5: spell form on the touchconc "
        "zext lineage -- the extremity spell was admitted in R13, so "
        "the untested live-age cell is the FADE state behind "
        "touchconc_zext_fade_dur_150s (-0.1686@15s)."
    ),
    compute=compute,
)
