"""Explore-lane prototype spec (iter-003 R17, family R17D).

touchconc_zext_fade_minus_persist_dur_150s_ntrades_gate: the admitted
contrarian regime-DIFFERENCE carrier gated by the CURRENT trade-count tempo
regime -- emitted only while z_300(n_trades_60s) >= 1.0. Lens-as-gate on the
R16 champion fade-minus-persist carrier, NEW carrier x NEW lens pair.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
W2 = 50     # 50 x 3s rows = 150s trailing peak AND share window
GATE = 1.5  # |z_300| extremity threshold (persist state; fade peak gate)
DROP = 1.0  # |z_300| decay below the 150s peak marking the fade state
TGATE = 1.0  # one-sided z_300(n_trades_60s) tempo regime threshold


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
    """(fade_share - persist_share) x (-sign(z)) x 1[tempo z >= 1.0]."""
    zc = _z(_touch_conc_asym(), W)
    mag = zc.abs()
    peak = mag.rolling_max(window_size=W2, min_samples=W2)
    fading = ((peak >= GATE) & ((peak - mag) >= DROP)).fill_null(False)
    extreme = (mag >= GATE).fill_null(False)
    fade_share = fading.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    persist_share = extreme.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    zn = _z(pl.col("n_trades_60s"), W)
    busy_now = (zn >= TGATE).cast(pl.Float64)
    return part.select(
        ((fade_share - persist_share) * (-zc.sign()) * busy_now).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_fade_minus_persist_dur_150s_ntrades_gate",
    mechanism=(
        "Tempo-gated regime balance on the contrarian champion: the "
        "admitted touchconc_zext_fade_minus_persist_dur_150s (trailing-"
        "150s share of fade-state rows MINUS persist-state rows, signed "
        "so fade dominance points opposite the current z-direction -- "
        "the R16 regime-DIFFERENCE champion at -0.1654, t -14.90) "
        "emitted ONLY while z_300(n_trades_60s) >= 1.0 right now; rows "
        "outside the print-flurry regime are exactly zero. Form (b) "
        "lens-as-gate, NEW carrier x NEW lens pair (the R16B tempo gate "
        "was proved alive on the odd_wdi quartet at t 21.91, never "
        "touched this carrier). The regime-balance signal measures the "
        "commitment-to-exhaustion tipping point of an extremity; "
        "gating by elevated print counts asks WHEN the tip matters: a "
        "fade-dominant balance resolving during a trade flurry is "
        "exhaustion being EXECUTED -- prints consuming the stretched "
        "wall in real time, the reversal information expressed in the "
        "tape rather than latent in the book; the same balance on a "
        "dead tape is unwinding nobody has paid to confirm. The 1.0 "
        " sigma one-sided threshold keeps the joint state above the "
        "|mean IC| >= 0.03 floor. Predicted NEGATIVE RankIC at 15-300s "
        "under the fade-dominance-reversal convention; gate sparsity "
        "under the floor and pooled |Spearman| <= 0.85 dedup vs the "
        "ungated parent are the primary death channels. Warm-up null, "
        "exact zero outside flurry-regime rows."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, n_trades_60s",
    inspiration=(
        "iter-003 R17D brief direction 4: lens gate expansion -- tempo "
        "gate on the touchconc regime-difference champion (R16B gate "
        "recipe on a NEW carrier x NEW lens pair)."
    ),
    compute=compute,
)
