"""Explore-lane prototype spec (iter-003 R12, family R12A).

odd_oir_resolved_with_dur: share of rows now all-agree that were in the
odd-OIR regime within the prior 30s AND whose new consensus points in the
DIRECTION OF THE FORMER ODD layer (signed resolution of the odd regime).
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
    """share of odd-oir resolutions whose consensus joined the odd layer."""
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
    with_odd = resolved * (so == odd_dir).cast(pl.Float64)
    share = with_odd.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * odd_dir).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="odd_oir_resolved_with_dur",
    mechanism=(
        "Signed resolution of the odd-oir regime, WITH-odd branch: the "
        "trailing-300s share of rows where the three layer signs are "
        "aligned now while the oir-odd cell (resting book the single "
        "dissenter) held somewhere in the prior 30s, AND the new consensus "
        "points in the direction the odd resting layer was pointing -- "
        "signed by that (odd/consensus) direction. The admitted "
        "triple_odd_oir_dur treats lone resting dissent as stale quoting "
        "that gets faded, but in this minority branch the live flow and the "
        "executable touch swing around to JOIN the formerly lone resting "
        "book: the resting inventory was leading, not stale, and the other "
        "layers merely confirmed it late. Resolution onto the resting "
        "layer's direction is confirmed-leader information that continues. "
        "Predicted POSITIVE RankIC; warm-up null, never zero-filled."
    ),
    info_set="oir, ofi_15s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R12A direction 2: odd x resolution interaction -- "
        "splitting the admitted odd-oir regime by WHICH direction its "
        "resolution ran (with the former odd layer, here)."
    ),
    compute=compute,
)
