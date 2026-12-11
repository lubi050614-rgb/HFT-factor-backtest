"""Explore-lane prototype spec (iter-003 round 16, family R16C).

touchconc_zext_fade_gate_nopersist_dur: PURE-FADE regime GATE (mirror) --
rows where the fade state is ACTIVE and the extremity has dropped BELOW
the persist threshold emit the fade carrier; all other rows emit exact
0.0. The unwinding aftermath with nothing left to hold.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
W2 = 50     # 50 x 3s rows = 150s trailing peak AND fade share window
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
    """(fading AND NOT persist-active) x fade_share150 x (-sign(z))."""
    zc = _z(_touch_conc_asym(), W)
    mag = zc.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    extreme = (mag >= GATE).fill_null(False)
    pure = (fading & ~extreme).fill_null(False)
    fade_share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    gated = pl.when(pure).then(fade_share).otherwise(pl.lit(0.0))
    return part.select((gated * (-zc.sign())).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_fade_gate_nopersist_dur",
    mechanism=(
        "Pure-fade regime gate (mirror of the pure-persist gate): the "
        "fade carrier (trailing-150s share of rows in the fade state, "
        "signed OPPOSITE the current z-direction) emitted ONLY on rows "
        "where the fade state is active right now AND the extremity has "
        "already fallen BELOW the 1.5sigma persist threshold -- nothing "
        "extreme is left to hold -- with all other rows emitting exact "
        "0.0. The negative-rho discovery (fade_dur x persist_dur = "
        "-0.822) makes the two gates complementary halves of one regime "
        "cycle. This half is the unwinding AFTERMATH: the stretched "
        "executable wall has both cracked and left extremity behind, so "
        "the withdrawal is no longer a topping-out wobble but a "
        "completed abandonment; price keeps drifting against the pile's "
        "sign while the decay is in progress. Rows where extremity and "
        "decay coexist are suppressed, as is intact extremity. Predicted "
        "NEGATIVE RankIC at 15-300s under the opposite-sign convention; "
        "rho against the admitted touchconc_zext_fade_dur_150s parent "
        "(this gate concentrates it) is the primary death channel, with "
        "the |mean IC| floor on the zero-inflated panel the second. "
        "Warm-up null."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R16C brief fade x persist direction 2: regime gate -- "
        "the mirror: fade-active AND persist-inactive rows emit the "
        "carrier, else 0."
    ),
    compute=compute,
)
