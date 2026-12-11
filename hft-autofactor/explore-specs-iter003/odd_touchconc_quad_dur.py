"""Explore-lane prototype spec (iter-003 R12, family R12A).

odd_touchconc_quad_dur: four-layer configuration where resting oir, live
ofi_15s and iopv_velocity z-sign all AGREE while the executable
touch-concentration z-velocity ALONE dissents, signed by the odd touch.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 100 x 3s rows = 300s trailing window for z AND odd-man share
LAG = 5   # 5 x 3s rows = 15s velocity lookback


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
    """sign(odd touch) x share of rows where touch alone dissents of four."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zp = _z(pl.col("iopv_velocity"), W)
    so, sf, st, sp = zo.sign(), zf.sign(), vc.sign(), zp.sign()
    odd = ((so == sf) & (so == sp) & (st != so)).cast(pl.Float64)
    share = odd.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * st).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="odd_touchconc_quad_dur",
    mechanism=(
        "Fourth-layer test of the committed-touch premise: the "
        "trailing-300s share of rows where the resting oir z-sign, the live "
        "ofi_15s z-sign AND the iopv_velocity z-sign all agree while the "
        "touch-concentration z-velocity sign ALONE dissents, signed by the "
        "odd touch direction. This is the strongest available loneliness "
        "test for the executable layer -- the touch migrates against a "
        "three-layer consensus that includes cross-market arbitrage flow, "
        "not just the local book and stream. The round-11 reading says the "
        "executable touch is the costliest posture to maintain and leads "
        "resolution; if that holds even against a three-layer consensus the "
        "cell carries POSITIVE RankIC, stronger than the three-layer "
        "parent; a negative IC would falsify the touch-anchoring premise. "
        "Warm-up null, never zero-filled."
    ),
    info_set="oir, ofi_15s, iopv_velocity, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R12A direction 3: upgrading the admitted three-layer "
        "odd-touch cell to a four-layer configuration by requiring the "
        "iopv_velocity z-sign to sit in the opposing consensus."
    ),
    compute=compute,
)
