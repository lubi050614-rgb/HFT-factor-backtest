"""Explore-lane prototype spec (iter-003 R14, family R14C).

five_one_minus_allfive_contrast_dur: signed contrast of the two
supermajority cells -- trailing signed share of exact 4-vs-1 one-odd rows
MINUS trailing signed share of 5-vs-0 unanimous rows. Isolates active
one-front resistance from pure unanimity.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 100 x 3s rows = 300s trailing window for z AND both shares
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
    """signed 4-vs-1 share minus signed 5-vs-0 share (both over 300s)."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zp = _z(pl.col("iopv_velocity"), W)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sp, sw = zo.sign(), zf.sign(), vc.sign(), zp.sign(), zw.sign()
    oir_odd = ((sf == st) & (sf == sp) & (sf == sw) & (so != sf))
    ofi_odd = ((so == st) & (so == sp) & (so == sw) & (sf != so))
    tou_odd = ((so == sf) & (so == sp) & (so == sw) & (st != so))
    iop_odd = ((so == sf) & (so == st) & (so == sw) & (sp != so))
    wdi_odd = ((so == sf) & (so == st) & (so == sp) & (sw != so))
    one_odd = (oir_odd | ofi_odd | tou_odd | iop_odd | wdi_odd).cast(pl.Float64)
    consensus = (
        pl.when(oir_odd).then(sf)
        .when(ofi_odd).then(so)
        .when(tou_odd).then(so)
        .when(iop_odd).then(so)
        .when(wdi_odd).then(so)
        .otherwise(pl.lit(0.0))
    )
    allfive = (
        (so == sf) & (so == st) & (so == sp) & (so == sw) & (so != 0.0)
    ).cast(pl.Float64)
    unan = pl.when(allfive == 1.0).then(so).otherwise(pl.lit(0.0))
    signed_one_share = (one_odd * consensus).rolling_mean(window_size=W, min_samples=W)
    signed_unan_share = (allfive * unan).rolling_mean(window_size=W, min_samples=W)
    return part.select((signed_one_share - signed_unan_share).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="five_one_minus_allfive_contrast_dur",
    mechanism=(
        "Signed contrast of supermajority cells: the trailing-300s SIGNED "
        "share of exact 4-vs-1 one-odd rows (signed by the four-layer "
        "consensus) MINUS the signed share of 5-vs-0 unanimous rows (over "
        "resting oir, live ofi_15s, executable touch-conc z-velocity, "
        "iopv_velocity z and deep wdi z). The difference isolates the "
        "active-one-front-resistance cell: supermajority with EXACTLY one "
        "contested front, net of the pure-unanimity backdrop. If the "
        "marginal information of the consensus aggregate lies in the "
        "presence of the last opposing front -- the queue everyone is "
        "watching to concede -- this contrast out-carries both raw cells "
        "and sits far from each in rank space; if unanimity is the purer "
        "state, the sign flips. Predicted POSITIVE RankIC at 15-300s "
        "under the active-resistance hypothesis; warm-up null, never "
        "zero-filled (continuous difference of two signed shares)."
    ),
    info_set="oir, ofi_15s, iopv_velocity, wdi, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R14C brief direction (c): unanimity contrast -- the "
        "DIFFERENCE five_one signed share minus allfive signed share "
        "(supermajority that is NOT unanimity = active one-front "
        "resistance)."
    ),
    compute=compute,
)
