"""Explore-lane prototype spec (iter-003 round 15, family R15C).

touchconc_zext_fade_dur_150s: FADE duration substrate -- the trailing-150s
SHARE of rows in the fade state (a >=1.5sigma extremity has decayed by
>=1.0sigma from its trailing-150s peak), signed OPPOSITE the current
z-direction. The dur-ification of the contrarian fade signal.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
W2 = 50     # 50 x 3s rows = 150s trailing peak AND share window
GATE = 1.5  # |z_300| extremity the recent peak must have reached
DROP = 1.0  # |z_300| decay below that peak marking the fade state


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
    """(-sign(z)) x trailing-150s share of rows in the fade state."""
    zc = _z(_touch_conc_asym(), W)
    mag = zc.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    return part.select((share * (-zc.sign())).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_fade_dur_150s",
    mechanism=(
        "Duration-ification of the contrarian fade: the trailing-150s "
        "SHARE of rows in the fade state -- the recent 150s peak of "
        "|z_300(touch-concentration asymmetry)| reached at least 1.5sigma "
        "AND the current magnitude sits at least 1.0sigma below that "
        "peak -- signed OPPOSITE the current z-direction. The admitted "
        "fade family measures the point-in-time DROP magnitude; the share "
        "instead measures how much of the last two and a half minutes was "
        "SPENT unwinding a genuine extremity. A window dominated by the "
        "fade state is a sustained withdrawal REGIME -- a stretched "
        "executable wall being retired across the refresh cycle -- versus "
        "a single-point drop that may instantly re-extend. Time-spent-in-"
        "state is the duration analog the dur substrate has provided for "
        "every other live gate. Predicted NEGATIVE RankIC at 15-300s "
        "under the opposite-sign convention; the |mean IC| >= 0.03 floor "
        "on the binary-share carrier and rho against the admitted "
        "magnitude-fade parents are the main death channels. Warm-up "
        "null."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R15C brief direction (e): fade duration substrate -- "
        "trailing share of rows in the fade state on the touchconc base."
    ),
    compute=compute,
)
