"""Explore-lane prototype spec (iter-003 R13, family R13D).

touchconc_oir_ofi_agree_maxrun_300s: run-length substrate -- the LONGEST
consecutive run of three-layer full alignment (touch zvel / oir / ofi_15s
z-signs all sharing one direction) inside the trailing 300s window, signed
by the current touch direction. Episodes, not shares.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100          # 100 x 3s rows = 300s trailing window for z AND max run
LAG = 5          # 5 x 3s rows = 15s velocity lookback
MS_PER_ROW = 3000.0  # snapshots are 3s apart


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
    """sign(touch vel) x longest alignment run (rows) in trailing window."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    agree = (vc.sign() == zo.sign()) & (zo.sign() == zf.sign())
    ts = pl.col("ts_ms").cast(pl.Float64)
    # off rows (including warm-up nulls) mark the sentinel; ts > 0 always
    last_off_ts = pl.when(agree).then(0.0).otherwise(ts).cum_max()
    streak = (ts - last_off_ts) / MS_PER_ROW
    streak_on = pl.when(agree).then(streak).otherwise(0.0)
    maxrun = streak_on.rolling_max(window_size=W, min_samples=W)
    return part.select((maxrun * vc.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_oir_ofi_agree_maxrun_300s",
    mechanism=(
        "Unbroken alignment episodes, not scattered shares: the LONGEST "
        "consecutive run of rows inside the trailing 300s where the "
        "touch-concentration z-velocity sign, the oir z-sign and the "
        "ofi_15s z-sign all share one direction, in 3s rows, signed by "
        "the current touch direction. The admitted "
        "touchconc_oir_ofi_agree_dur measures the FREQUENCY share of "
        "aligned rows; the same share can come from many brief flickers "
        "or from one long unbroken episode, and only the latter is a "
        "true structural regime -- an alignment that survives hundreds "
        "of consecutive quote refreshes without a single break is "
        "actively defended resting interest. The max-run statistic is a "
        "new duration substrate orthogonal to the share construction. "
        "Predicted positive RankIC at 15-900s like the parent family; "
        "warm-up null, never zero-filled."
    ),
    info_set="ts_ms, oir, ofi_15s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R13D brief direction (b): new duration substrate -- "
        "consecutive-run-length of gate states (max run in the rolling "
        "window) on the admitted three-layer alignment gate."
    ),
    compute=compute,
)
