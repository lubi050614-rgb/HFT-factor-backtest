"""Explore-lane prototype spec (iter-003 round 16, family R16A).

quad_wdi_one_odd_consensus_spell_w_agree_max_abs: SPELL AGE form of the
deep-book quartet one-odd dissent gate -- the live length of the CURRENT
unbroken exact one-of-four dissent episode, signed by the three-layer
consensus and weighted by the MAX |z_300| of the agreeing trio.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100            # 100 x 3s rows = 300s trailing z window
LAG = 5            # 5 x 3s rows = 15s velocity lookback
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
    """sign(consensus) x max |z| of agreeing trio x live one-odd spell."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zvc = _z(vc, W)  # touch layer belief = extremeness of its migration
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sw = zo.sign(), zf.sign(), vc.sign(), zw.sign()
    oir_odd = ((sf == st) & (sf == sw) & (so != sf))
    ofi_odd = ((so == st) & (so == sw) & (sf != so))
    tou_odd = ((so == sf) & (so == sw) & (st != so))
    wdi_odd = ((so == sf) & (so == st) & (sw != so))
    on = (oir_odd | ofi_odd | tou_odd | wdi_odd).fill_null(False)
    consensus = (
        pl.when(oir_odd).then(sf)
        .when(ofi_odd).then(so)
        .when(tou_odd).then(so)
        .when(wdi_odd).then(so)
        .otherwise(pl.lit(0.0))
    )
    agree_max = (
        pl.when(oir_odd).then(pl.max_horizontal(zf.abs(), zvc.abs(), zw.abs()))
        .when(ofi_odd).then(pl.max_horizontal(zo.abs(), zvc.abs(), zw.abs()))
        .when(tou_odd).then(pl.max_horizontal(zo.abs(), zf.abs(), zw.abs()))
        .when(wdi_odd).then(pl.max_horizontal(zo.abs(), zf.abs(), zvc.abs()))
        .otherwise(pl.lit(0.0))
    )
    ts = pl.col("ts_ms").cast(pl.Float64)
    # off rows (incl. warm-up nulls) mark the sentinel; ts > 0 always
    last_off_ts = pl.when(on).then(0.0).otherwise(ts).cum_max()
    spell = pl.when(on).then((ts - last_off_ts) / MS_PER_ROW).otherwise(0.0)
    valid = (
        zo.is_not_null() & zf.is_not_null() & vc.is_not_null()
        & zvc.is_not_null() & zw.is_not_null()
    )
    return part.select(
        pl.when(valid)
        .then(spell * consensus * agree_max)
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="quad_wdi_one_odd_consensus_spell_w_agree_max_abs",
    mechanism=(
        "Spell-age form of the deep-book quartet dissent gate: the "
        "number of consecutive 3s rows the exact one-of-four dissent "
        "configuration {resting oir, live ofi_15s, executable touch-"
        "conc z-velocity, deep wdi z} has held WITHOUT INTERRUPTION "
        "right now, signed by the current three-layer consensus and "
        "weighted by the MAX |z_300| of the agreeing trio (touch "
        "measured by migration extremeness, z-of-z-velocity); zero "
        "outside an active episode; warm-up null. The admitted share-"
        "form parent averages one-odd rows over the trailing 300s; the "
        "live spell age is the first-passage duration SINCE the lone "
        "dissenter last went alone -- each unbroken row is another "
        "quote refresh at which the dissenter stayed isolated and the "
        "trio stayed committed, i.e. resistance failing in real time. "
        "agree_max is the winning belief functional on every carrier "
        "with an explicit dissent structure. Predicted POSITIVE RankIC "
        "at 15-900s; dedup rho against the share-form parent and the "
        "five-layer spell family is the primary death channel."
    ),
    info_set=(
        "ts_ms, oir, ofi_15s, wdi, bid1_qty, ask1_qty, depth_bid5, "
        "depth_ask5"
    ),
    inspiration=(
        "iter-003 R16A brief direction 4: spell form of the odd_wdi "
        "quad one_odd dissent gate, with the winning agree_max_abs "
        "belief weight (never consensus_mean on dissent carriers)."
    ),
    compute=compute,
)
