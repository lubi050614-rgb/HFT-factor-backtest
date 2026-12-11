"""Explore-lane prototype spec (iter-003 R8, family R8B).

premium_vel_x_oir_agree: premium velocity gated by book-state flow direction
-- z_300(iopv_velocity) weighted by |z_300(oir)|, emitted ONLY when the two
share sign (directional confirmation), exactly zero on disagreement.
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


def compute(part: pl.DataFrame) -> pl.Series:
    """zv * |z_oir| * (sign(zv) == sign(z_oir)); warm-up rows null."""
    zv = _z(pl.col("iopv_velocity"), W)
    zg = _z(pl.col("oir"), W)
    agree = (zv.sign() == zg.sign()).cast(pl.Float64)
    return part.select((zv * zg.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_vel_x_oir_agree",
    mechanism=(
        "Flow-backed premium displacement: z_300(iopv_velocity) scaled by "
        "|z_300(oir)| and emitted ONLY when the two share sign. The IOPV "
        "premium is the gap between the ETF's trade price and its "
        "authorized-participant (AP) fair value; creation/redemption "
        "arbitrage closes the gap, but the AP basket leg is slow to "
        "execute, so on seconds-to-a-minute horizons the ETF-side "
        "displacement dominates. A premium that is expanding while the "
        "top-of-book is bid-heavy is being pushed by genuine ETF demand -- "
        "the same demand that lifted the price is still stacked in the "
        "book -- so the displacement CONTINUES before AP creation supply "
        "can absorb it; the mirror statement holds for premium "
        "compression under ask-heavy books (redemption pressure with "
        "sell-side backing). Agreement marks demand-driven premium moves; "
        "the value carries the velocity sign, predicting short-horizon "
        "continuation of the ETF displacement that decays toward the 900s "
        "horizon as creation/redemption catches up. Disagreement rows are "
        "exactly zero (unbacked premium drift is the companion divergence "
        "spec's job). Distinct from the dead R2 product form "
        "iopv_vel_x_ofi_z (z of the raw velocity x flow product, which "
        "also scores disagreement episodes as negative products): the "
        "one-sided magnitude-weighted agreement gate isolates only the "
        "confirmed episodes."
    ),
    info_set="iopv_velocity, oir",
    inspiration=(
        "iter-003 R8-B family brief direction 1: premium velocity gated by "
        "order-flow directional confirmation (creation/redemption pressure "
        "with book-state backing)."
    ),
    compute=compute,
)
