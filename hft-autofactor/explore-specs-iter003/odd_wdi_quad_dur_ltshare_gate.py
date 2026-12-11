"""Explore-lane prototype spec (iter-003 R18, family R18C).

odd_wdi_quad_dur_ltshare_gate: the admitted deep-book odd-wdi quartet duration
gated by the CURRENT large-trade participation regime -- emitted only while
|z_300(large_trade_share_60s)| >= 1.0. Lens-as-gate, unsigned participation
lens on the odd-wdi carrier.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100      # 100 x 3s rows = 300s trailing window for z AND odd-man share
LAG = 5      # 5 x 3s rows = 15s velocity lookback
LGATE = 1.0  # two-sided |z_300(large_trade_share_60s)| regime threshold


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
    """sign(odd wdi) x odd-man share x 1[|ltshare z| >= 1.0 right now]."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sw = zo.sign(), zf.sign(), vc.sign(), zw.sign()
    odd = ((so == sf) & (so == st) & (sw != so)).cast(pl.Float64)
    share = odd.rolling_mean(window_size=W, min_samples=W)
    zl = _z(pl.col("large_trade_share_60s"), W)
    bigpart_now = (zl.abs() >= LGATE).cast(pl.Float64)
    return part.select((share * sw * bigpart_now).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="odd_wdi_quad_dur_ltshare_gate",
    mechanism=(
        "Deep-dissent conviction under institutional PRESENCE: the admitted "
        "odd_wdi_quad_dur (trailing-300s share of rows where resting oir, "
        "live ofi_15s and touch-conc z-velocity all agree while the deep "
        "5-level wdi ALONE dissents, signed by the odd depth direction) "
        "emitted ONLY while |z_300(large_trade_share_60s)| >= 1.0 right "
        "now -- the fraction of volume consumed by large prints stretched "
        "OR compressed at least 1sigma vs its own trailing norm; rows "
        "outside the participation regime are exactly zero. Lens-as-GATE "
        "(the form R16B proved alive at t 21.91 on this carrier's ntrades "
        "variant) with the UNSIGNED participation lens: unlike the ltns "
        "gate (block-flow net lean, either direction), this gate isolates "
        "the regime where large prints DOMINATE-or-abandon volume "
        "regardless of directional lean -- the two-sided magnitude keeps "
        "the gate direction-free (direction belongs to the odd depth "
        "sign). Deep dissent while large-print participation is stretched "
        "is the lone queue absorbing institutional consumption and "
        "holding; the same structure when participation is unusually "
        "compressed is dissent waiting for the arena to return. Gate: "
        "train 55d / OOS 10d + 1d embargo, purged day-blocked "
        "walk-forward. RankIC-primary: per horizon IS+OOS Newey-West "
        "|t|>=2.0, retention>=0.5 same sign, |IS mean IC|>=0.03 and |OOS "
        "mean IC|>=0.03; panel |Spearman|<=0.85; pooled dedup "
        "|Spearman|<=0.85. Predicted POSITIVE RankIC at 15-900s signed by "
        "the odd depth layer; gate sparsity under the floor and dedup vs "
        "the ntrades/ltns-gate siblings are the death channels. Warm-up "
        "null, exact zero outside participation-regime rows."
    ),
    info_set="oir, ofi_15s, wdi, large_trade_share_60s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R18C brief direction 1-3: lens-gate form expansion -- "
        "ltshare regime gate on the admitted odd_wdi quartet carrier, a "
        "never-gated carrier x lens pair."
    ),
    compute=compute,
)
