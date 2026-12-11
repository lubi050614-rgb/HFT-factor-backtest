"""Explore-lane prototype spec (iter-003 R12, family R12D).

triple_odd_oir_dur_w_oir_abs: conviction-scaled form of the admitted
triple_odd_oir_dur -- the oir-odd-man dissent duration weighted continuously
by |z_300(oir)|, the magnitude of the odd resting dissent itself.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing window for z AND odd-man share
LAG = 5    # 5 x 3s rows = 15s velocity lookback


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
    """sign(odd oir) x |z_300(oir)| x odd-man share; warm-up null."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    so, sf, st = zo.sign(), zf.sign(), vc.sign()
    odd = ((sf == st) & (so != sf)).cast(pl.Float64)
    share = odd.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * so * zo.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="triple_odd_oir_dur_w_oir_abs",
    mechanism=(
        "Conviction-scaled resting dissent: the admitted triple_odd_oir_dur "
        "-- trailing-300s share of rows where oir alone dissents against "
        "agreeing ofi_15s and touch-concentration layers, signed by the odd "
        "oir -- multiplied by |z_300(oir)|. The parent's claim is that lone "
        "resting-book dissent against the two fastest, costliest-to-fake "
        "layers is stale quoting that gets run over; the scaling adds that "
        "an EXTREME resting tilt being overruled marks a larger unwinding "
        "of stale quotes than a mild tilt, so resolution against the odd "
        "layer strengthens with |z|. Algebraically the value is the odd "
        "share times the signed z_300(oir): the dissent's own magnitude "
        "carries the sign. Duration stays a plain frequency share (champion "
        "w_oir_abs recipe). Predicted NEGATIVE RankIC like the parent "
        "(odd-layer-signed resting dissent fades); if the magnitude axis "
        "rebuilds the parent at rho ~1 the weighting adds nothing -- the "
        "stated falsifier. Warm-up null, never zero-filled."
    ),
    info_set="oir, ofi_15s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R12D brief direction 3: port the round-11 w_oir_abs "
        "magnitude-weighting recipe onto the admitted triple_odd_oir_dur -- "
        "weighting by the conviction of the odd resting dissent itself."
    ),
    compute=compute,
)
