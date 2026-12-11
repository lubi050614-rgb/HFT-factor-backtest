"""Explore-lane prototype spec (iter-003 R11, family R11C).

touchconc_oir_ofi_agree_dur: trailing 300s SHARE of rows where the
touch-concentration z-velocity sign agrees with BOTH the oir z-sign and the
ofi_15s z-sign, signed by the touch direction -- sustained full alignment
on the champion's own layers (the agree-side counterpart of
triple_disagree_dur).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND agreement share
VEL = 5  # 5 x 3s rows = 15s velocity lookback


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
    """sign(touch vel) x share of rows all three layer signs agree."""
    zc = _z(_touch_conc_asym(), W)
    zv = zc - zc.shift(VEL)
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    agree = ((zv.sign() == zo.sign()) & (zv.sign() == zf.sign())).cast(pl.Float64)
    share = agree.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * zv.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_oir_ofi_agree_dur",
    mechanism=(
        "Sustained full alignment on the champion's layers: the "
        "trailing-300s share of rows where the touch-concentration 15s "
        "z-velocity sign agrees with BOTH the oir z-sign and the ofi_15s "
        "z-sign, signed by the touch direction. The project champion gates "
        "the instantaneous pulse on exactly these three layers; this is "
        "the regime-DURATION form -- minutes of coherent alignment rather "
        "than a single gated pulse, and the agree-side counterpart of "
        "triple_disagree_dur on a different layer set. When executable "
        "migration, quoting intent and aggressor flow have all pointed the "
        "same way for minutes, the alignment is structural, not a flicker: "
        "stacked interest keeps pushing the same direction. Share form: a "
        "momentary agreement is noise, a multi-minute one is a regime. "
        "Predicted positive RankIC at 15-900s; warm-up null, never "
        "zero-filled."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, oir, ofi_15s",
    inspiration=(
        "iter-003 R11C direction 6: the sustained-full-alignment duration "
        "counterpart of the champion triple's gate, signed by the "
        "executable touch layer."
    ),
    compute=compute,
)
