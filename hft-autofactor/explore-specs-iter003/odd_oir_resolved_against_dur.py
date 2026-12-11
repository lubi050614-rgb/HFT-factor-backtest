"""Explore-lane prototype spec (iter-003 R12, family R12A).

odd_oir_resolved_against_dur: share of rows now all-agree that were in the
odd-OIR regime within the prior 30s AND whose new consensus points AGAINST
the direction of the former odd layer, signed by the former odd direction.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 100 x 3s rows = 300s trailing window for z AND resolution share
LAG = 5   # 5 x 3s rows = 15s velocity lookback
K = 10    # 10 x 3s rows = 30s lookback for "recently odd-oir"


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
    """share of odd-oir resolutions running against the odd layer."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    so, sf, st = zo.sign(), zf.sign(), vc.sign()
    odd = ((sf == st) & (so != sf)).cast(pl.Float64)
    all_eq = (so == sf) & (so == st)
    recent_odd = odd.shift(1).rolling_max(window_size=K, min_samples=K)
    resolved = all_eq.cast(pl.Float64) * recent_odd
    # direction the odd oir layer was pointing (last odd episode, causal)
    odd_dir = (
        pl.when(odd == 1.0)
        .then(so)
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .forward_fill()
    )
    against_odd = resolved * (so != odd_dir).cast(pl.Float64)
    share = against_odd.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * odd_dir).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="odd_oir_resolved_against_dur",
    mechanism=(
        "Signed resolution of the odd-oir regime, AGAINST-odd branch: the "
        "trailing-300s share of rows where the three layer signs are "
        "aligned now while the oir-odd cell held somewhere in the prior "
        "30s, AND the new consensus formed AGAINST the direction the odd "
        "resting layer was pointing -- the value signed by the former odd "
        "(faded) direction. This is the dominant stale-quote fade of the "
        "admitted odd-oir cell realized as a duration: the resting book "
        "stood alone, flow and touch kept running the other way, and the "
        "quotes finally gave up and re-aligned with them. The direction the "
        "stale resting book had been pointing just lost, and post-fade "
        "inventory rebalancing keeps pressure on it. Predicted NEGATIVE "
        "RankIC when signed by the odd direction; warm-up null, never "
        "zero-filled."
    ),
    info_set="oir, ofi_15s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R12A direction 2: odd x resolution interaction -- "
        "splitting the admitted odd-oir regime by WHICH direction its "
        "resolution ran (against the former odd layer, here)."
    ),
    compute=compute,
)
