"""Explore-lane prototype spec (iter-003 R11, family R11D).

dev_open_vel_x_oir_x_premium_div_15s: book-supported open-anchor stretch
velocity AGAINST the premium drift -- unsupported stretch; weighted by
|z_300(oir)| x |z_300(iopv_premium)|; zero when premium supports the stretch.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
LAG30 = 10  # 10 x 3s rows = 30s velocity lookback


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """v30 * |zo| * |zp| * 1[oir agrees] * 1[premium vel opposes]; null warm-up."""
    dev = (pl.col("mid_px") - pl.col("open_px")) / pl.col("open_px") * 1e4
    v30 = dev.diff(LAG30)
    zo = _z(pl.col("oir"), W)
    zv = _z(pl.col("iopv_velocity"), W)
    zp = _z(pl.col("iopv_premium"), W)
    oir_agree = (v30.sign() == zo.sign()).cast(pl.Float64)
    prem_div = (v30.sign() != zv.sign()).cast(pl.Float64)
    return part.select(
        (v30 * zo.abs() * zp.abs() * oir_agree * prem_div).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="dev_open_vel_x_oir_x_premium_div_15s",
    mechanism=(
        "Unsupported open-anchor stretch: the 30s velocity of deviation from "
        "the opening consensus (bps), weighted by |z_300(oir)| x "
        "|z_300(iopv_premium)|, emitted only when the slow book regime "
        "z_300(oir) leans WITH the stretch (primary regime leg) while "
        "z_300(iopv_velocity) drifts AGAINST it. Ports the round-10 "
        "contrarian recipe -- every admitted fbi_lead x premium cell was "
        "NEGATIVE -- onto the admitted open-anchor velocity lineage "
        "(dev_open_vel_x_oir_x_ofi_triple_15s +0.1496): a stretch still "
        "widening with book-side fuel while the premium flows the other way "
        "marks over-extension, AP restoration/creation flow is assembling "
        "against it, and continuation inverts. Value carries the stretch "
        "velocity sign; predicted NEGATIVE RankIC at 15-300s. "
        "Premium-supporting rows are exactly zero."
    ),
    info_set="mid_px, open_px, oir, iopv_velocity, iopv_premium",
    inspiration=(
        "iter-003 R11D family brief recipe 1: port of the round-10 negative "
        "fbi_lead x premium surface (fbi_lead_ts_agree_x_premium_div "
        "-0.1161 at 15s, four horizons) onto the dev-from-open anchor base."
    ),
    compute=compute,
)
