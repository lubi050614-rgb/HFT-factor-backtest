"""Explore-lane prototype spec (iter-003 round 18, family R18A).

five_one_odd_consensus_dur_premiumlevel_w_agree_max_abs_x_volregime_abs:
DOUBLE weighting on the premiumlevel fifth-vote carrier -- the admitted
agree_max belief weight (+0.1709) composed with the king volregime magnitude
axis |z_300(rv_300s)|; belief and regime-stretch magnitudes are orthogonal
coordinates on the same concession episodes.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100   # 100 x 3s rows = 300s trailing window for z AND one-odd share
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
    """sign(consensus) x agree_max x one-odd share x |rv z|."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zvc = _z(vc, W)  # touch layer measured by extremeness of its migration
    zg = _z(pl.col("iopv_premium"), W)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sg, sw = zo.sign(), zf.sign(), vc.sign(), zg.sign(), zw.sign()
    oir_odd = ((sf == st) & (sf == sg) & (sf == sw) & (so != sf))
    ofi_odd = ((so == st) & (so == sg) & (so == sw) & (sf != so))
    tou_odd = ((so == sf) & (so == sg) & (so == sw) & (st != so))
    gap_odd = ((so == sf) & (so == st) & (so == sw) & (sg != so))
    wdi_odd = ((so == sf) & (so == st) & (so == sg) & (sw != so))
    one_odd = (oir_odd | ofi_odd | tou_odd | gap_odd | wdi_odd).cast(pl.Float64)
    consensus = (
        pl.when(oir_odd).then(sf)
        .when(ofi_odd).then(so)
        .when(tou_odd).then(so)
        .when(gap_odd).then(so)
        .when(wdi_odd).then(so)
        .otherwise(pl.lit(0.0))
    )
    share = one_odd.rolling_mean(window_size=W, min_samples=W)
    agree_max = (
        pl.when(oir_odd).then(pl.max_horizontal(zf.abs(), zvc.abs(), zg.abs(), zw.abs()))
        .when(ofi_odd).then(pl.max_horizontal(zo.abs(), zvc.abs(), zg.abs(), zw.abs()))
        .when(tou_odd).then(pl.max_horizontal(zo.abs(), zf.abs(), zg.abs(), zw.abs()))
        .when(gap_odd).then(pl.max_horizontal(zo.abs(), zf.abs(), zvc.abs(), zw.abs()))
        .when(wdi_odd).then(pl.max_horizontal(zo.abs(), zf.abs(), zvc.abs(), zg.abs()))
        .otherwise(pl.lit(0.0))
    )
    zv = _z(pl.col("rv_300s"), W)
    return part.select(
        (share * consensus * agree_max * zv.abs()).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="five_one_odd_consensus_dur_premiumlevel_w_agree_max_abs_x_volregime_abs",
    mechanism=(
        "Double weighting on the premiumlevel fifth-vote carrier: the "
        "admitted five_one_odd_consensus_dur_premiumlevel_w_agree_max_"
        "abs (+0.1709, R16D -- exact one-of-five dissent share with "
        "z_300(iopv_premium) as fifth lens, signed by the consensus "
        "and weighted by the MAX conviction magnitude among the four "
        "agreeing layers) additionally multiplied by |z_300(rv_300s)|. "
        "Composes the carrier's live belief weight with the R17 king "
        "axis: agree_max measures how stretched the quartet's DOMINANT "
        "conviction layer is (an inside-the-configuration coordinate), "
        "while volregime measures how far the market's realized-"
        "variance state sits from norm (an outside-the-configuration, "
        "near-orthogonal coordinate). A concession episode unfolding "
        "while the agreeing bloc's dominant axis is stretched AND the "
        "volatility regime itself is non-routine is commitment "
        "maintained at double cost -- the lone dissenter's concession "
        "should resolve most decisively there. Gate (runner-baked): "
        "split = \"train 55d / OOS 10d + 1d embargo, purged day-"
        "blocked walk-forward\"; criteria = \"RankIC-primary: per "
        "horizon IS+OOS Newey-West |t|>=2.0, retention>=0.5 same "
        "sign, |IS mean IC|>=0.03 and |OOS mean IC|>=0.03; panel "
        "|Spearman|<=0.85; pooled dedup |Spearman|<=0.85.\" Predicted "
        "POSITIVE RankIC at 15-300s; double-product sparsity under "
        "the IC floor and dedup rho against the agree_max parent and "
        "the single-volregime sibling are the death channels. Warm-up "
        "null, exact zero outside one-odd rows."
    ),
    info_set=(
        "oir, ofi_15s, wdi, iopv_premium, rv_300s, bid1_qty, ask1_qty, "
        "depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R18A brief direction 6: agree_max x volregime "
        "double weighting on the premiumlevel fifth-vote carrier -- "
        "belief magnitude composed with regime-stretch magnitude."
    ),
    compute=compute,
)
