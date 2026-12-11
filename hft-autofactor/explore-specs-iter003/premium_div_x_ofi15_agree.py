"""Explore-lane prototype spec (iter-003 R9, family R9A).

premium_div_x_ofi15_agree: premium-flow DIVERGENCE cell backed by FAST flow
opposing the premium -- z_300(iopv_velocity) weighted by |z_300(ofi_15s)|,
emitted ONLY when the signs DISAGREE. Zero on agreement.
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
    """zv * |z_ofi15| * (sign(zv) != sign(z_ofi15)); warm-up null."""
    zv = _z(pl.col("iopv_velocity"), W)
    zf = _z(pl.col("ofi_15s"), W)
    div = (zv.sign() != zf.sign()).cast(pl.Float64)
    return part.select((zv * zf.abs() * div).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="premium_div_x_ofi15_agree",
    mechanism=(
        "Unsupported premium drift with fast flow actively opposing it: "
        "z_300(iopv_velocity) scaled by |z_300(ofi_15s)|, emitted ONLY "
        "when the signs DISAGREE -- the premium drifting one way while "
        "fresh 15s book-delta flow pushes the other. This is the "
        "strongest reversion candidate in the premium-flow joint "
        "distribution: the displacement is not merely unbacked, fast "
        "order flow is transacting AGAINST it, so the AP restoration "
        "trade meets a reinforcing counter-flow and the gap snaps back "
        "harder than under passive divergence. Value carries the "
        "velocity sign, hence the prediction is a NEGATIVE RankIC "
        "(reversion) at 15-300s; agreement rows are exactly zero. "
        "Fast-flow sibling of the admitted premium_vel_x_oir_div "
        "(book-state divergence, IC -0.133): oir divergence marks a "
        "premium against the QUOTE state, this marks a premium against "
        "the FRESH FLOW itself."
    ),
    info_set="iopv_velocity, ofi_15s",
    inspiration=(
        "iter-003 R9A family brief direction 7: the divergence cell "
        "conditioned by fast opposing flow -- the unbacked-displacement "
        "tail under active counter-pressure."
    ),
    compute=compute,
)
