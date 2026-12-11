"""Explore-lane prototype spec (iter-003 R18, family R18D).

five_one_odd_consensus_dur_volregime_w_agree_max_abs: agree_max belief
weighting ported onto the volatility-regime fifth-vote carrier (the R15B
rv_300s fifth-lens swap, admitted at +0.1631) -- the belief functional on
the ONE non-trade-behavior fifth-vote carrier.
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
    """sign(consensus) x max |z| of agreeing quartet x one-odd share."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zvc = _z(vc, W)  # touch layer measured by extremeness of its migration
    zv = _z(pl.col("rv_300s"), W)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sv, sw = zo.sign(), zf.sign(), vc.sign(), zv.sign(), zw.sign()
    oir_odd = ((sf == st) & (sf == sv) & (sf == sw) & (so != sf))
    ofi_odd = ((so == st) & (so == sv) & (so == sw) & (sf != so))
    tou_odd = ((so == sf) & (so == sv) & (so == sw) & (st != so))
    vol_odd = ((so == sf) & (so == st) & (so == sw) & (sv != so))
    wdi_odd = ((so == sf) & (so == st) & (so == sv) & (sw != so))
    one_odd = (oir_odd | ofi_odd | tou_odd | vol_odd | wdi_odd).cast(pl.Float64)
    consensus = (
        pl.when(oir_odd).then(sf)
        .when(ofi_odd).then(so)
        .when(tou_odd).then(so)
        .when(vol_odd).then(so)
        .when(wdi_odd).then(so)
        .otherwise(pl.lit(0.0))
    )
    share = one_odd.rolling_mean(window_size=W, min_samples=W)
    agree_max = (
        pl.when(oir_odd).then(pl.max_horizontal(zf.abs(), zvc.abs(), zv.abs(), zw.abs()))
        .when(ofi_odd).then(pl.max_horizontal(zo.abs(), zvc.abs(), zv.abs(), zw.abs()))
        .when(tou_odd).then(pl.max_horizontal(zo.abs(), zf.abs(), zv.abs(), zw.abs()))
        .when(vol_odd).then(pl.max_horizontal(zo.abs(), zf.abs(), zvc.abs(), zw.abs()))
        .when(wdi_odd).then(pl.max_horizontal(zo.abs(), zf.abs(), zvc.abs(), zv.abs()))
        .otherwise(pl.lit(0.0))
    )
    return part.select((share * consensus * agree_max).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="five_one_odd_consensus_dur_volregime_w_agree_max_abs",
    mechanism=(
        "Belief-weighting law port onto the volatility-regime fifth-"
        "vote carrier: the admitted five_one_odd_consensus_dur_volregime "
        "(R15B fifth-lens swap, z_300(rv_300s) replacing the iopv "
        "velocity vote, admitted at +0.1631) weighted by the MAX "
        "conviction magnitude among the four AGREEING layers -- the "
        "agree_max_abs functional that R17D proved patricides its "
        "unweighted lens parent at rho ~0.989 on ALL THREE trade-"
        "behavior fifth-vote carriers (ltshare/ntrades/tradegap, IC "
        "+0.167 to +0.178). This is the ONE non-trade-behavior member "
        "of the fifth-vote universe: rv_300s is a pure magnitude/regime "
        "axis whose z-SIGN votes stretched-vs-compressed volatility, "
        "near-orthogonal to the book/flow/touch construction by "
        "design. The round-2 law says belief functional dominates the "
        "lens on one-odd consensus carriers because the lens increment "
        "lives in the fifth-VOTE slot, not the weighting slot; the "
        "open question is whether that law extends to a REGIME lens "
        "whose vote carries no directional trade information at all -- "
        "a 4-vs-1 resolved while the agreeing quartet's dominant "
        "conviction axis is stretched AND the volatility state itself "
        "dissents (or anchors) is concession under a fully articulated "
        "risk backdrop. Split: train 55d / OOS 10d + 1d embargo, purged "
        "day-blocked walk-forward. Criteria: RankIC-primary: per "
        "horizon IS+OOS Newey-West |t|>=2.0, retention>=0.5 same sign, "
        "|IS mean IC|>=0.03 and |OOS mean IC|>=0.03; panel |Spearman|"
        "<=0.85; pooled dedup |Spearman|<=0.85. Predicted POSITIVE "
        "RankIC at 15-300s in the consensus direction; exact zero "
        "outside one-odd rows; dedup vs the unweighted volregime "
        "parent (patricide channel, rho ~0.989 per the round-2 law) "
        "and the five_one_odd agree_max lineage holder is the primary "
        "death channel. Warm-up null."
    ),
    info_set=(
        "oir, ofi_15s, wdi, rv_300s, bid1_qty, ask1_qty, depth_bid5, "
        "depth_ask5"
    ),
    inspiration=(
        "iter-003 R18D brief directions 1-3: agree_max deepening on the "
        "surviving lens carriers -- the volregime fifth-vote carrier "
        "gets the belief functional, completing the fifth-vote "
        "universe."
    ),
    compute=compute,
)
