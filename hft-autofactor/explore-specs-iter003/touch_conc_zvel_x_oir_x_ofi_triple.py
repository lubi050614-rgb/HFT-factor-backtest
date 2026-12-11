"""Explore-lane prototype spec (iter-003 R10, family R10A).

touch_conc_zvel_x_oir_x_ofi_triple: triple-confirmed queue-piling at the
executable price -- the 15s z-velocity of the touch-concentration asymmetry,
weighted by |z_300(oir)| x |z_300(ofi_15s)|, emitted only when BOTH flow
lenses share the pulse's sign. Upgrade of the R8 touch-layer champion.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window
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
    """zvel * |z_oir| * |z_ofi15| gated on all three sharing sign; warm-up null."""
    zc = _z(_touch_conc_asym(), W)
    zv = zc - zc.shift(LAG)
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    agree = ((zv.sign() == zo.sign()) & (zv.sign() == zf.sign())).cast(pl.Float64)
    return part.select((zv * zo.abs() * zf.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touch_conc_zvel_x_oir_x_ofi_triple",
    mechanism=(
        "Triple-confirmed queue-piling at the executable price: the 15s "
        "z-velocity of the touch-concentration asymmetry "
        "(bid1/depth5_bid - ask1/depth5_ask), weighted by |z_300(oir)| x "
        "|z_300(ofi_15s)| and emitted ONLY when both flow lenses share the "
        "pulse's sign. Round 8 admitted the unconditioned touch-concentration "
        "z-velocity as the touch-layer champion (+0.1739 at 15s, four "
        "horizons); this adds the two independent flow confirmations whose "
        "recipe produced round-9's superseding upgrades on the premium and "
        "range-position champions. A fast bid-side concentration pulse with "
        "the quoting regime bid-heavy AND fresh book-delta flow arriving "
        "bid-side is urgent executable interest backed on every layer at "
        "once -- displayed commitment, quoting intent and aggressor flow all "
        "coherent -- so the impact it front-runs CONTINUES. Rows where either "
        "flow lens disagrees are exactly zero; the value carries the pulse "
        "sign and predicts same-sign continuation (positive RankIC)."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, oir, ofi_15s",
    inspiration=(
        "iter-003 R10A family brief direction 1: triple-confirmation upgrade "
        "of the R8 touch-layer champion touch_conc_asym_zvel_15s; round-9 "
        "recipe -- adding an independent confirmatory leg to an admitted "
        "gated champion produced strict superseding upgrades twice."
    ),
    compute=compute,
)
