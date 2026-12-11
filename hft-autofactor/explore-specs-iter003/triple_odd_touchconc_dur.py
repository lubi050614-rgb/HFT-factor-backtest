"""Explore-lane prototype spec (iter-003 R11, family R11B).

triple_odd_touchconc_dur: trailing 300s SHARE of rows where the executable
touch-concentration layer is the SINGLE odd layer out against agreeing oir
and ofi layers, signed by the odd (touch) direction.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND odd-man share
LAG = 5  # 5 x 3s rows = 15s velocity lookback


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
    """sign(odd touch) x trailing share of rows where touch is the odd layer."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    so, sf, st = zo.sign(), zf.sign(), vc.sign()
    odd = ((so == sf) & (st != so)).cast(pl.Float64)
    share = odd.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * st).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="triple_odd_touchconc_dur",
    mechanism=(
        "Which layer's dissent carries the information -- executable-touch "
        "odd man: the trailing-300s SHARE of rows where the resting oir "
        "z-sign and the live ofi_15s z-sign AGREE with each other while the "
        "touch-concentration 15s z-velocity sign alone points the other way, "
        "signed by the odd (touch) direction. In the admitted aggregate "
        "triple_disagree_dur the touch sign is the resolution anchor exactly "
        "because the executable queue is the costliest layer to maintain; "
        "this cell tests that claim in its purest form -- the touch "
        "migrating AGAINST both the resting regime and the live stream for "
        "minutes is committed, expensive, and therefore informed posture, not "
        "noise. If the executable layer leads resolution even when it stands "
        "alone, the value carries POSITIVE RankIC; a negative IC here would "
        "falsify the touch-anchoring premise of the whole cluster. Warm-up "
        "null, never zero-filled."
    ),
    info_set="oir, ofi_15s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R11B direction 3: per-layer signed decomposition of the "
        "round-10 triple disagreement regime -- the touchconc-odd cell, "
        "signed by the dissenting executable layer itself."
    ),
    compute=compute,
)
