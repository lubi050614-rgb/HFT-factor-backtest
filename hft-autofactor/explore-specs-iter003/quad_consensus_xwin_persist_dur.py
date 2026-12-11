"""Explore-lane prototype spec (iter-003 R13, family R13C).

quad_consensus_xwin_persist_dur: cross-window persistence of the four-layer
MAJORITY direction -- trailing share of rows where a >=3-of-4 consensus sign
exists under BOTH a fast 60s z-view and the slow 300s z-view and the two
majorities agree, signed by the common majority direction.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing window for slow z AND persist share
W_F = 20   # 20 x 3s rows = 60s trailing window for the fast z-view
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


def _majority(so: pl.Expr, sf: pl.Expr, st: pl.Expr, sp: pl.Expr) -> pl.Expr:
    """>=3-of-4 sign when all four layers are decisive and not split 2-vs-2.

    Rows without a clean majority (2-vs-2 splits, neutral layers, warm-up)
    map to 0.0 -- the neutral convention of the quad consensus parent.
    """
    ssum = so + sf + st + sp
    nz = (so.abs() + sf.abs() + st.abs() + sp.abs()) == 4.0
    return (
        pl.when(nz & (ssum != 0.0))
        .then(ssum.sign())
        .otherwise(pl.lit(0.0))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """common majority sign x share of agreeing-majority rows in BOTH windows."""
    ta = _touch_conc_asym()
    # slow 300s view
    zo, zf = _z(pl.col("oir"), W), _z(pl.col("ofi_15s"), W)
    zc = _z(ta, W)
    vc = zc - zc.shift(LAG)
    zp = _z(pl.col("iopv_velocity"), W)
    maj_s = _majority(zo.sign(), zf.sign(), vc.sign(), zp.sign())
    # fast 60s view
    zo_f, zf_f = _z(pl.col("oir"), W_F), _z(pl.col("ofi_15s"), W_F)
    zc_f = _z(ta, W_F)
    vc_f = zc_f - zc_f.shift(LAG)
    zp_f = _z(pl.col("iopv_velocity"), W_F)
    maj_f = _majority(zo_f.sign(), zf_f.sign(), vc_f.sign(), zp_f.sign())
    persist = (
        (maj_s != 0.0) & (maj_f != 0.0) & (maj_s == maj_f)
    ).cast(pl.Float64)
    share = persist.rolling_mean(window_size=W, min_samples=W)
    return part.select((share * maj_s).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="quad_consensus_xwin_persist_dur",
    mechanism=(
        "Cross-window persistent majority: the trailing-300s share of rows "
        "where a at-least-three-of-four majority sign exists across "
        "{resting oir, live ofi_15s, executable touch-concentration "
        "z-velocity, iopv_velocity z} under BOTH a fast 60s z-view and the "
        "slow 300s z-view, AND the two majorities point the same way, "
        "signed by the common majority direction. The admitted "
        "quad_one_odd_consensus_dur counts clean 1-vs-3 states on a single "
        "window; this aggregate asks instead whether the majority DIRECTION "
        "itself is stable across time scales. A consensus direction that "
        "looks the same from a 60s and a 300s perspective is durable "
        "commitment -- slow re-quoting and fast flow both leaning one way "
        "-- while a direction that flips between scales is churn. Durable "
        "majority states should continue in the majority direction: "
        "POSITIVE RankIC. Warm-up null, never zero-filled."
    ),
    info_set="oir, ofi_15s, iopv_velocity, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R13C direction (c): cross-window consensus -- majority "
        "direction agreement between a 60s and a 300s z-view (persistent vs "
        "flipping dissent at the aggregate level)."
    ),
    compute=compute,
)
