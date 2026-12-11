"""Explore-lane prototype spec (iter-003 R15, family R15B).

five_one_odd_consensus_spell_dur: spell form of the five-layer carrier --
the LIVE length of the current unbroken one-odd supermajority episode (rows
since the configuration last broke), signed by the consensus direction.
Constructed to differ from the chain-died meanrun_300s (trailing mean of
completed-episode lengths): this is first-passage spell AGE, not a window
average.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100          # 100 x 3s rows = 300s trailing window for lens z-states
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
    """sign(current consensus) x live one-odd spell age (rows)."""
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
    on = oir_odd | ofi_odd | tou_odd | iop_odd | wdi_odd
    consensus = (
        pl.when(oir_odd).then(sf)
        .when(ofi_odd).then(so)
        .when(tou_odd).then(so)
        .when(iop_odd).then(so)
        .when(wdi_odd).then(so)
        .otherwise(pl.lit(0.0))
    )
    ts = pl.col("ts_ms").cast(pl.Float64)
    # off rows (incl. warm-up nulls) mark the sentinel; ts > 0 always
    last_off_ts = pl.when(on).then(0.0).otherwise(ts).cum_max()
    spell = pl.when(on).then((ts - last_off_ts) / MS_PER_ROW).otherwise(0.0)
    valid = (
        zo.is_not_null() & zf.is_not_null() & vc.is_not_null()
        & zp.is_not_null() & zw.is_not_null()
    )
    return part.select(
        pl.when(valid)
        .then(spell * consensus)
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="five_one_odd_consensus_spell_dur",
    mechanism=(
        "Live spell age of the five-layer supermajority: the number of "
        "consecutive 3s rows the exact one-of-five dissent configuration "
        "{resting oir, live ofi_15s, executable touch-conc z-velocity, "
        "iopv_velocity z, deep wdi z} has held WITHOUT INTERRUPTION, "
        "signed by the current consensus direction; zero outside an "
        "active episode; warm-up null. Deliberately NOT the chain-died "
        "five_one_odd_consensus_meanrun_300s: the meanrun averaged the "
        "lengths of ALL episodes (including broken ones) inside a "
        "trailing window, while this is the first-passage AGE of the "
        "LIVE episode -- each additional unbroken row is another quote "
        "refresh at which the lone dissenter stayed alone and the four-"
        "view consensus stayed committed, so a lengthening spell is "
        "resistance failing in real time. Newly broken episodes reset "
        "to zero exactly when the structure breaks, which the window "
        "average cannot do. Predicted POSITIVE RankIC at 15-900s; "
        "dedup vs the admitted share-form parent is the primary death "
        "channel."
    ),
    info_set="ts_ms, oir, ofi_15s, iopv_velocity, wdi, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R15B brief direction (d): FIVE_ONE duration window/"
        "form scan -- spell form (live unbroken supermajority-episode "
        "age), constructed to differ from the chain-died meanrun."
    ),
    compute=compute,
)
