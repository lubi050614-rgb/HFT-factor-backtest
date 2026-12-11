"""Explore-lane prototype spec (iter-003 R11, family R11D).

dev_open_vel_x_oir_x_premium_zext_agree_15s: book-supported open-anchor
stretch velocity pushing FURTHER INTO a maximally stretched premium
(|z_300(iopv_premium)| >= 1.5, same sign) -- the most over-extended state.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing z window
LAG30 = 10  # 10 x 3s rows = 30s velocity lookback
EXT = 1.5   # sigma threshold for premium stretch (1.5 live, 3 dead)


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """v30 * |zo| * |zp| * 1[oir agrees, |zp|>=1.5, signs agree]; null warm-up."""
    dev = (pl.col("mid_px") - pl.col("open_px")) / pl.col("open_px") * 1e4
    v30 = dev.diff(LAG30)
    zo = _z(pl.col("oir"), W)
    zp = _z(pl.col("iopv_premium"), W)
    oir_agree = (v30.sign() == zo.sign()).cast(pl.Float64)
    gate = ((zp.abs() >= EXT) & (v30.sign() == zp.sign())).cast(pl.Float64)
    return part.select(
        (v30 * zo.abs() * zp.abs() * oir_agree * gate).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="dev_open_vel_x_oir_x_premium_zext_agree_15s",
    mechanism=(
        "The most over-extended open-anchor state: the 30s stretch velocity "
        "weighted by |z_300(oir)| x |z_300(iopv_premium)|, emitted only "
        "when the slow book regime supports the stretch, the premium LEVEL "
        "is stretched beyond 1.5 sigma, and the stretch still pushes "
        "FURTHER INTO the stretch (velocity sign == premium level sign). At "
        "maximal premium extension the AP creation/redemption economics "
        "bite hardest; a day-anchor still widening a gap the premium has "
        "already stretched to an extreme is the point where accompaniment "
        "flips to over-extension and restoration flow assembles against the "
        "move. Threshold follows the round-6/7 calibration (1.5-sigma live, "
        "3-sigma dead). Value carries the stretch velocity sign; predicted "
        "NEGATIVE RankIC at 15-300s (fade of the over-extension). All "
        "other rows are exactly zero."
    ),
    info_set="mid_px, open_px, oir, iopv_premium",
    inspiration=(
        "iter-003 R11D family brief recipe 3: premium-stretch extremity "
        "regime signed by anchor direction, porting the round-10 negative "
        "fbi_lead x premium surface onto the dev-from-open anchor."
    ),
    compute=compute,
)
