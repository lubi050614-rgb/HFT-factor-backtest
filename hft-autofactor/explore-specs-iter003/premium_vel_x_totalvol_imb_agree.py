"""Explore-lane prototype spec (iter-003 R9, family R9B).

premium_vel_x_totalvol_imb_agree: premium velocity agree gate with the WHOLE
visible book imbalance (total_bid_vol vs total_ask_vol) as conditioner --
the broadest cross-level lens.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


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
    """zv * |z(full-book imbalance)| gated on shared sign; warm-up null."""
    zv = _z(pl.col("iopv_velocity"), W)
    zf = _z(_fullbook_imb(), W)
    agree = (zv.sign() == zf.sign()).cast(pl.Float64)
    return part.select((zv * zf.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_vel_x_totalvol_imb_agree",
    mechanism=(
        "Whole-book backing for the premium drift: z_300(iopv_velocity) "
        "scaled by |z_300(full visible-book imbalance)| -- total_bid_vol "
        "vs total_ask_vol across ALL displayed levels -- emitted ONLY when "
        "the two share sign. The round-8 agree champion conditioned on the "
        "top of book; this conditions on the entire visible reserve pool, "
        "the broadest cross-level lens available in the panel. A premium "
        "expanding while the aggregate displayed supply/demand skew of "
        "the whole book is bid-heavy means the displacement is consistent "
        "with the market's total resting interest -- not a top-level "
        "artifact or a thin-book wobble -- so creation/redemption "
        "restoration works against a book-wide gradient and the drift "
        "continues at 15-300s. Full-book imbalance is slower and noisier "
        "than oir, so this factor isolates the broad-regime-confirmed "
        "subset and is expected to decorrelate from the oir-conditioned "
        "champion (which reads the executable tip). Disagree rows are "
        "exactly zero."
    ),
    info_set="iopv_velocity, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R9B direction 11: premium velocity agree gate with the "
        "total visible-book imbalance as the cross-level conditioner."
    ),
    compute=compute,
)
