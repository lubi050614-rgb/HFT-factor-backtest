"""Explore-lane prototype spec (iter-003 R12, family R12A).

odd_touchconc_resolved_dur: net signed share of rows now all-agree that were
in the odd-TOUCH regime within the prior 30s, signed by the direction the
odd touch layer was pointing (resolution-flip duration of the odd-touch
cell).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 100 x 3s rows = 300s trailing window for z AND resolution share
LAG = 5   # 5 x 3s rows = 15s velocity lookback
K = 10    # 10 x 3s rows = 30s lookback for "recently odd-touch"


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
    """net signed share of just-resolved odd-touch episodes."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    so, sf, st = zo.sign(), zf.sign(), vc.sign()
    odd = ((so == sf) & (st != so)).cast(pl.Float64)
    all_eq = (so == sf) & (so == st)
    recent_odd = odd.shift(1).rolling_max(window_size=K, min_samples=K)
    resolved = all_eq.cast(pl.Float64) * recent_odd
    # direction the odd touch layer was pointing (last odd episode, causal)
    odd_dir = (
        pl.when(odd == 1.0)
        .then(st)
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .forward_fill()
    )
    row = resolved * odd_dir
    share = row.rolling_mean(window_size=W, min_samples=W)
    return part.select(share.alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="odd_touchconc_resolved_dur",
    mechanism=(
        "Resolution of the committed-dissent regime: the trailing-300s NET "
        "signed share of rows where the three layer signs are aligned now "
        "while the touchconc-odd cell (executable touch the single "
        "dissenter against agreeing resting book and live flow) held in the "
        "prior 30s, each resolution row weighted by the direction the odd "
        "touch layer was pointing -- resolutions that ran WITH the touch "
        "add +1, resolutions against it add -1. Round 11 established the "
        "executable touch as the cluster's resolution anchor: a lone touch "
        "migration is committed, informed posture, so its splits should "
        "resolve predominantly INTO the touch's own direction. A positive "
        "net share therefore marks windows where the market kept confirming "
        "committed executable dissent, and continuation in the touch "
        "direction follows: predicted POSITIVE RankIC. Warm-up null, never "
        "zero-filled."
    ),
    info_set="oir, ofi_15s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R12A direction 2: resolution-flip duration applied to "
        "the admitted odd-touch cell, in the idiom of the admitted "
        "triple_disagree_resolved_dur but signed by the FORMER odd layer."
    ),
    compute=compute,
)
