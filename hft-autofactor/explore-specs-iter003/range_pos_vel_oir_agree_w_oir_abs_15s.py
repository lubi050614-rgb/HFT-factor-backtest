"""Explore-lane prototype spec (iter-003 R12, family R12D).

range_pos_vel_oir_agree_w_oir_abs_15s: regime-confidence-weighted form of
the admitted round-8 champion range_pos_vel_oir_agree_15s -- the parent
value multiplied by |z_300(oir)|, merging the magnitude-weighting half of
the family onto the anchor-gate half.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing z window
LAG15 = 5    # 5 x 3s rows = 15s velocity
EPS = 1e-12  # below this day-range the position is undefined (flat day)


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _range_pos() -> pl.Expr:
    """Position of mid within the causal intraday high-low range, [0,1]."""
    mid = pl.col("mid_px")
    hi = mid.cum_max()
    lo = mid.cum_min()
    rng = hi - lo
    return (
        pl.when(rng.is_not_null() & (rng > EPS))
        .then((mid - lo) / rng)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """parent (v15 x |oir| x agree) x |z_300(oir)|; conflict rows 0."""
    pos = _range_pos()
    v15 = pos.diff(LAG15)
    oir = pl.col("oir")
    zo = _z(pl.col("oir"), W)
    agree = (v15.sign() == oir.sign()).cast(pl.Float64)
    return part.select((v15 * oir.abs() * zo.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="range_pos_vel_oir_agree_w_oir_abs_15s",
    mechanism=(
        "Regime-confidence-weighted champion: the admitted round-8 champion "
        "range_pos_vel_oir_agree_15s (15s range-position velocity gated on "
        "raw-oir agreement, weighted by |oir|) multiplied by |z_300(oir)|, "
        "porting the round-11 w_oir_abs recipe onto the anchor-gate half "
        "of the family. The economic claim is the parent's -- quote-led "
        "confirmation of envelope travel continues -- but rows confirmed "
        "inside an EXTREME quoting regime should dominate: instantaneous "
        "touch agreement while the book regime is stretched is repricing "
        "with commitment behind it, agreement in a neutral regime is "
        "routine. Conflict rows remain exactly zero as in the parent. "
        "Predicted positive RankIC at 15-300s; the stated falsifier is "
        "rho-clone degeneration against the parent (weighting by the same "
        "layer's slow magnitude), which would say the magnitude axis adds "
        "nothing on anchors."
    ),
    info_set="mid_px, oir",
    inspiration=(
        "iter-003 R12D brief direction 14: magnitude-weighted anchor gate -- "
        "merges the round-11 w_oir_abs weighting recipe with the admitted "
        "round-8 anchor agree-gate champion."
    ),
    compute=compute,
)
