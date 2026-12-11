"""Explore-lane prototype spec (iter-003 round 18, family R18B).

touchconc_zext_extreme_minus_quiet_dur_150s: a NEW mechanism-level opposite
pair on the touch-concentration base -- trailing-150s share of rows where
|z_300(touch-conc)| >= 1.5 (EXTREMITY HELD) MINUS share of rows where
|z_300| < 0.25 (near-zero concentration = BALANCED TAPE), signed by the
current extremity direction. Concentrated-footprint persistence vs diffused-
tape calm is a decay-vs-sustain flavored opposition, NOT up-vs-down.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
W2 = 50      # 50 x 3s rows = 150s trailing share window
EXT = 1.5    # |z_300| extremity threshold (held-extremity state)
QUIET = 0.25  # |z_300| below this = near-zero concentration (balanced tape)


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
    """(extreme_share150 - quiet_share150) x sign(z); state-signed."""
    zc = _z(_touch_conc_asym(), W)
    mag = zc.abs()
    extreme = (mag >= EXT).fill_null(False)
    quiet = (mag < QUIET).fill_null(False)
    extreme_share = extreme.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    quiet_share = quiet.cast(pl.Float64).rolling_mean(window_size=W2, min_samples=W2)
    return part.select(
        ((extreme_share - quiet_share) * zc.sign()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_zext_extreme_minus_quiet_dur_150s",
    mechanism=(
        "NEW mechanism-level opposite pair on the touch-concentration "
        "base: the trailing-150s share of rows where |z_300("
        "touch-concentration)| >= 1.5sigma (the concentrated-footprint "
        "extremity HELD) MINUS the trailing-150s share of rows where "
        "|z_300| < 0.25sigma (near-zero top-of-book concentration "
        "asymmetry -- the BALANCED, diffused tape), signed by the "
        "current extremity direction: extremity dominance points ALONG "
        "the current z (the held footprint continues), calm dominance "
        "points AGAINST it (a balanced tape mean-reverts any residual "
        "tilt). The R17 difference-template boundary law says two "
        "states must be mechanism-level opposites (decay vs sustain) "
        "for the difference to leave residual content, and extremity-"
        "vs-calm is exactly the sustain-vs-diffuse flavor: a window "
        "that spent its time HOLDING a concentrated touch footprint is "
        "quoters repeatedly re-posting one dominant side -- deliberate "
        "inventory commitment -- while a window spent at near-zero "
        "asymmetry is the tape diffused across both sides with nobody "
        "committed; the two are not complements (a window can be rich "
        "in neither -- middling asymmetry -- or mixed), so the "
        "difference leaves a genuine balance rather than a linear "
        "rescaling. NOT the dead up-vs-down or spell-vs-meanrun forms. "
        "The gate accepts either sign of IC. Split: train 55d / OOS "
        "10d + 1d embargo, purged day-blocked walk-forward. Criteria: "
        "RankIC-primary: per horizon IS+OOS Newey-West |t|>=2.0, "
        "retention>=0.5 same sign, |IS mean IC|>=0.03 and |OOS mean "
        "IC|>=0.03; panel |Spearman|<=0.85; pooled dedup |Spearman|<="
        "0.85. Dedup walls: the touchconc fade/persist difference "
        "family and the touchconc extremity single legs. Warm-up null."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R18B brief lineage direction 10: new mechanism-level "
        "opposite pair search on the touchconc base -- held extremity "
        "share MINUS balanced-tape share, decay-vs-sustain flavored "
        "(concentrated footprint vs diffused tape), never up-vs-down."
    ),
    compute=compute,
)
