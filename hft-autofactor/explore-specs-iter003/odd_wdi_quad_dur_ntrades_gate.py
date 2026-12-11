"""Explore-lane prototype spec (iter-003 R16, family R16B).

odd_wdi_quad_dur_ntrades_gate: the admitted deep-book odd-wdi quartet
duration gated by the CURRENT trade-count tempo regime -- emitted only while
z_300(n_trades_60s) >= 1.0. NEW carrier x NEW lens pair.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100     # 100 x 3s rows = 300s trailing window for z AND odd-man share
LAG = 5     # 5 x 3s rows = 15s velocity lookback
GATE = 1.0  # one-sided z_300(n_trades_60s) regime threshold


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
    """sign(odd wdi) x odd-man share x 1[trade-count z >= 1.0 right now]."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zw = _z(pl.col("wdi"), W)
    so, sf, st, sw = zo.sign(), zf.sign(), vc.sign(), zw.sign()
    odd = ((so == sf) & (so == st) & (sw != so)).cast(pl.Float64)
    share = odd.rolling_mean(window_size=W, min_samples=W)
    zn = _z(pl.col("n_trades_60s"), W)
    busy_now = (zn >= GATE).cast(pl.Float64)
    return part.select((share * sw * busy_now).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="odd_wdi_quad_dur_ntrades_gate",
    mechanism=(
        "Depth odd-man read during a print flurry: the admitted "
        "odd_wdi_quad_dur (trailing-300s share of rows where resting "
        "oir, live ofi_15s and touch-conc z-velocity all agree while the "
        "deep 5-level wdi ALONE dissents, signed by the odd depth "
        "direction) emitted ONLY while z_300(n_trades_60s) >= 1.0 right "
        "now; rows outside the activity-tempo regime are exactly zero. "
        "Form (b) lens-as-gate, NEW carrier x NEW lens pair no prior "
        "round touched. The odd-wdi dissent is the iceberg hypothesis: "
        "quiet informed placement below the visible consensus. Gating it "
        "by ELEVATED print counts separates the two microstructure "
        "stories: deep dissent during a trade flurry is the lone queue "
        "absorbing active consumption and holding -- informed interest "
        "being paid to wait -- while deep dissent on a dead tape may be "
        "a stale wall nobody has tested. The 1.0sigma one-sided "
        "threshold keeps the joint state above the |mean IC| >= 0.03 "
        "floor on the already-sparse odd-man carrier. Predicted POSITIVE "
        "RankIC at 15-900s signed by the odd depth layer; gate sparsity "
        "under the floor is the primary death channel. Warm-up null, "
        "exact zero outside flurry-regime rows."
    ),
    info_set="oir, ofi_15s, wdi, n_trades_60s, bid1_qty, ask1_qty, depth_bid5, depth_ask5",
    inspiration=(
        "iter-003 R16B brief direction 2(b)/4: lens as GATE -- a NEW "
        "trade-behavior column (n_trades_60s tempo regime) gating a "
        "proven carrier, NEW carrier x NEW lens combination (odd_wdi "
        "quartet x trade-count)."
    ),
    compute=compute,
)
