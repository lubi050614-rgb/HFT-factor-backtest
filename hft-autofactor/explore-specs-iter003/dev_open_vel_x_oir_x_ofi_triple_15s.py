"""Explore-lane prototype spec (iter-003 R10, family R10A).

dev_open_vel_x_oir_x_ofi_triple_15s: double-confirmed open-anchor stretch
velocity -- the 30s velocity of deviation-from-open (bps), gated on the slow
book regime z_300(oir) AND the fast book-delta flow z_300(ofi_15s) both
agreeing. Mirror of the admitted range_pos_vel_triple_agree_15s upgrade
recipe on the twin anchor.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

LAG30 = 10  # 10 x 3s rows = 30s velocity
W = 100     # 100 x 3s rows = 300s trailing z window


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """v30 * |z_oir| * |z_ofi15| gated on all three sharing sign; warm-up null."""
    dev = (pl.col("mid_px") - pl.col("open_px")) / pl.col("open_px") * 1e4
    v30 = dev.diff(LAG30)
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    agree = ((v30.sign() == zo.sign()) & (v30.sign() == zf.sign())).cast(pl.Float64)
    return part.select((v30 * zo.abs() * zf.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="dev_open_vel_x_oir_x_ofi_triple_15s",
    mechanism=(
        "Double-confirmed open-anchor stretch velocity: the 30s velocity of "
        "the deviation from the opening consensus (bps), emitted only when "
        "the slow book regime z_300(oir) AND the fast book-delta flow "
        "z_300(ofi_15s) both lean the same way as the stretch, weighted by "
        "both extremities. Round 9 admitted the single-gate parent "
        "dev_open_vel_x_oir_agree_15s (+0.1616 at 15s), and its twin-anchor "
        "mirror range_pos_vel_triple_agree_15s REPLACED its own parent at "
        "rho 0.981 with exactly this dual-flow recipe -- this applies the "
        "proven upgrade to the open anchor in the regime-z idiom the "
        "dev-from-open family has used since round 9. A stretch from the "
        "open still widening while the quoting regime AND the aggressor flow "
        "both refuel it is an anchored trend with fresh commitment on both "
        "channels (continuation); episodes where either leg disagrees are "
        "exactly zero. The value carries the stretch direction; predicted "
        "positive RankIC at 15-300s."
    ),
    info_set="mid_px, open_px, oir, ofi_15s",
    inspiration=(
        "iter-003 R10A family brief direction 2: dual-flow-gate upgrade of "
        "the admitted dev_open_vel_x_oir_agree_15s, mirroring the admitted "
        "range_pos_vel_triple_agree_15s recipe on the twin open anchor."
    ),
    compute=compute,
)
