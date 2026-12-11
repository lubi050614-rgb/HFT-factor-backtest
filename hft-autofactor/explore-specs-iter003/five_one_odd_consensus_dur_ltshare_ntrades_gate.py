"""Explore-lane prototype spec (iter-003 R18, family R18C).

five_one_odd_consensus_dur_ltshare_ntrades_gate: the R16B large-trade-
participation fifth-lens carrier (R17 agree_max-patricided) gated by the
CURRENT trade-count tempo regime -- emitted only while
|z_300(n_trades_60s)| >= 1.0. A carrier whose fifth vote is participation,
gated on a DIFFERENT trade-behavior axis.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing window for z AND one-odd share
LAG = 5      # 5 x 3s rows = 15s velocity lookback
TGATE = 1.0  # two-sided |z_300(n_trades_60s)| tempo regime threshold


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
    """sign(4-layer consensus) x one-odd share x 1[|tempo z| >= 1.0 now]."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zl = _z(pl.col("large_trade_share_60s"), W)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sl, sw = zo.sign(), zf.sign(), vc.sign(), zl.sign(), zw.sign()
    oir_odd = ((sf == st) & (sf == sl) & (sf == sw) & (so != sf))
    ofi_odd = ((so == st) & (so == sl) & (so == sw) & (sf != so))
    tou_odd = ((so == sf) & (so == sl) & (so == sw) & (st != so))
    lts_odd = ((so == sf) & (so == st) & (so == sw) & (sl != so))
    wdi_odd = ((so == sf) & (so == st) & (so == sl) & (sw != so))
    one_odd = (oir_odd | ofi_odd | tou_odd | lts_odd | wdi_odd).cast(pl.Float64)
    consensus = (
        pl.when(oir_odd).then(sf)
        .when(ofi_odd).then(so)
        .when(tou_odd).then(so)
        .when(lts_odd).then(so)
        .when(wdi_odd).then(so)
        .otherwise(pl.lit(0.0))
    )
    share = one_odd.rolling_mean(window_size=W, min_samples=W)
    zn = _z(pl.col("n_trades_60s"), W)
    tempo_now = (zn.abs() >= TGATE).cast(pl.Float64)
    return part.select((share * consensus * tempo_now).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="five_one_odd_consensus_dur_ltshare_ntrades_gate",
    mechanism=(
        "Participation-lens dissent read through the print-tempo regime: "
        "the admitted five_one_odd_consensus_dur_ltshare (R16B -- exact "
        "one-of-five-dissent share with z_300(large_trade_share_60s) as "
        "the fifth lens replacing iopv_velocity, signed by the "
        "four-layer consensus direction; R17 agree_max-patricided) "
        "emitted ONLY while |z_300(n_trades_60s)| >= 1.0 right now -- "
        "the print count stretched OR compressed at least 1sigma vs its "
        "own trailing norm; rows inside routine tempo are exactly zero. "
        "Lens-as-GATE where the carrier's fifth vote is ITSELF a "
        "participation lens and the gate is a DIFFERENT trade-behavior "
        "axis (tempo, not share): the R16 law says the four trade-"
        "behavior lenses carry distinct information, so gating a "
        "participation-vote consensus on print tempo tests whether the "
        "tempo arena adds resolution the share vote alone cannot. A "
        "participation-regime dissent holding during a print flurry is "
        "the quiet-vs-block rotation being tested in real time; the "
        "two-sided gate also admits tempo-void rows where the "
        "participation vote is unchallenged. Direction belongs to the "
        "consensus sign; the two-sided magnitude keeps the gate "
        "direction-free. Gate: train 55d / OOS 10d + 1d embargo, purged "
        "day-blocked walk-forward. RankIC-primary: per horizon IS+OOS "
        "Newey-West |t|>=2.0, retention>=0.5 same sign, |IS mean "
        "IC|>=0.03 and |OOS mean IC|>=0.03; panel |Spearman|<=0.85; "
        "pooled dedup |Spearman|<=0.85. Predicted POSITIVE RankIC at "
        "15-300s; gate sparsity under the floor and dedup vs the "
        "ltshare parent and the agree_max successor are the death "
        "channels. Warm-up null, exact zero outside tempo-regime rows."
    ),
    info_set="oir, ofi_15s, large_trade_share_60s, wdi, n_trades_60s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R18C brief direction 12: lens-gate form expansion -- "
        "ntrades tempo gate on the ltshare fifth-lens carrier, a "
        "different trade-behavior axis than the carrier's own vote."
    ),
    compute=compute,
)
