"""Explore-lane prototype spec (iter-003 R13, family R13C).

triple_odd_ofi_dur_w_agree_max_abs: conviction-concentrated odd-ofi duration
-- the admitted live-flow-odd-man dissent share weighted by the max |z_300|
of the two AGREEING book layers (resting oir + executable touch).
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
    """sign(odd ofi) x max |z| of agreeing book layers x odd-ofi share."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    so, sf, st = zo.sign(), zf.sign(), vc.sign()
    zvc = _z(vc, W)  # touch layer measured by extremeness of its migration
    odd = ((so == st) & (sf != so)).cast(pl.Float64)
    share = odd.rolling_mean(window_size=W, min_samples=W)
    agree_ext = pl.max_horizontal(zo.abs(), zvc.abs())
    return part.select((share * sf * agree_ext).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="triple_odd_ofi_dur_w_agree_max_abs",
    mechanism=(
        "Consensus-conviction-scaled flow dissent: the admitted "
        "triple_odd_ofi_dur (live ofi_15s z-sign alone dissents against "
        "agreeing resting-oir and executable-touch signs, signed by the odd "
        "flow) multiplied by the MAX of |z_300(oir)| and |z_300(touch-conc "
        "velocity)| over the two AGREEING book layers. This ports the "
        "round-12 champion recipe -- w_agree_max_abs, the round's top OOS "
        "IC on the odd-oir base -- onto the never-weighted odd-ofi base, "
        "staying clear of the odd-oir microprice_dev proxy wall. Dissent "
        "against a conviction-concentrated book consensus, with BOTH the "
        "resting regime and the executable queue stretched far in the same "
        "opposing direction, marks the strongest absorption environment for "
        "the lone stream; under the revealed odd-cell regularity the "
        "committed lone dissenter still continues in its OWN direction, "
        "and the opposing-conviction weight concentrates exactly the rows "
        "where that continuation is most decisive. Predicted POSITIVE "
        "RankIC signed by the odd flow. Warm-up null, never zero-filled."
    ),
    info_set="oir, ofi_15s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R13C direction (e): extreme-belief weighting of odd "
        "durations -- port the round-12 agree-conviction recipe off the "
        "odd-oir wall onto the odd-ofi base."
    ),
    compute=compute,
)
