"""Explore-lane prototype spec (iter-003 R17, family R17D).

five_one_odd_consensus_dur_tradegap_gate: the admitted five-layer one-odd
consensus duration gated by the CURRENT trade-silence regime -- emitted only
while z_300(trade_gap_ms) >= 1.0. Lens-as-gate on a NEW carrier x lens pair.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing window for z AND one-odd share
LAG = 5     # 5 x 3s rows = 15s velocity lookback
GATE = 1.0  # one-sided z_300(trade_gap_ms) regime threshold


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
    """sign(4-layer consensus) x one-odd share x 1[trade-gap z >= 1.0]."""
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
    share = one_odd.rolling_mean(window_size=W, min_samples=W)
    zg = _z(pl.col("trade_gap_ms"), W)
    silent_now = (zg >= GATE).cast(pl.Float64)
    return part.select((share * consensus * silent_now).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="five_one_odd_consensus_dur_tradegap_gate",
    mechanism=(
        "Supermajority concession read through a silent tape: the "
        "five_one_odd_consensus_dur lineage (trailing-300s share of "
        "rows where EXACTLY ONE of five layer signs dissents, signed by "
        "the four-layer consensus) emitted ONLY while z_300(trade_gap_"
        "ms) >= 1.0 right now -- the time since the last print is "
        "stretched at least 1 sigma beyond its own trailing-300s norm; "
        "rows outside the trade-silence regime are exactly zero. Form "
        "(b) lens-as-gate, NEW carrier x NEW lens pair: R16B proved the "
        "trade-silence gate alive on the xwin-persist carrier and the "
        "tempo gate alive on the odd_wdi quartet (t 21.91), but the "
        "one-odd supermajority carrier itself was never gated. A 4-vs-1 "
        "consensus that persists while the tape goes QUIET is "
        "commitment expressed in resting quotes and not yet consumed by "
        "prints -- the lone dissenter's concession unfolding in the "
        "unexecuted-interest state where the consensus still holds its "
        "full information edge; when prints flow freely the same "
        "resolution is being arbitraged away in real time. The 1.0sigma "
        "one-sided threshold keeps the joint state above the |mean IC| "
        ">= 0.03 floor on the already-sparse one-odd carrier. Predicted "
        "POSITIVE RankIC at 15-300s in the consensus direction; gate "
        "sparsity under the floor is the primary death channel. Warm-up "
        "null, exact zero outside silence-regime rows."
    ),
    info_set=(
        "oir, ofi_15s, iopv_velocity, wdi, trade_gap_ms, bid1_qty, "
        "ask1_qty, depth_bid5, depth_ask5"
    ),
    inspiration=(
        "iter-003 R17D brief direction 4: lens gate expansion -- "
        "tradegap gate on the five_one_odd carrier (R16B gate recipe on "
        "a NEW carrier x NEW lens pair)."
    ),
    compute=compute,
)
