"""Explore-lane prototype spec (iter-003 round 14, family R14D).

quad_one_odd_consensus_meanrun_300s: meanrun regime PORT -- the MEAN length
of clean one-against-three episodes (exactly one of oir / ofi_15s /
touchconc zvel / iopv_velocity z dissenting) inside the trailing 300s,
signed by the three-layer consensus direction. Episode quality of the
single-dissent consensus gate.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing window for z AND mean run
LAG = 5  # 5 x 3s rows = 15s velocity lookback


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
    """sign(consensus) x mean one-odd episode length (rows) in window."""
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    zc = _z(_touch_conc_asym(), W)
    vc = zc - zc.shift(LAG)
    zp = _z(pl.col("iopv_velocity"), W)
    so, sf, st, sp = zo.sign(), zf.sign(), vc.sign(), zp.sign()
    oir_odd = (sf == st) & (sf == sp) & (so != sf)
    ofi_odd = (so == st) & (so == sp) & (sf != so)
    tou_odd = (so == sf) & (so == sp) & (st != so)
    iop_odd = (so == sf) & (so == st) & (sp != so)
    consensus = (
        pl.when(oir_odd).then(sf)
        .when(ofi_odd).then(so)
        .when(tou_odd).then(so)
        .when(iop_odd).then(so)
        .otherwise(pl.lit(0.0))
    )
    g = (oir_odd | ofi_odd | tou_odd | iop_odd).fill_null(False).cast(pl.Float64)
    starts = ((g == 1.0) & (g.shift(1, fill_value=0.0) == 0.0)).cast(pl.Float64)
    num = g.rolling_sum(window_size=W, min_samples=W)
    den = starts.rolling_sum(window_size=W, min_samples=W)
    mean_run = (
        pl.when(den > 0.0)
        .then(num / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )
    return part.select((mean_run * consensus).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="quad_one_odd_consensus_meanrun_300s",
    mechanism=(
        "Episode quality of single-dissent consensus: the MEAN length of "
        "episodes inside the trailing 300s where EXACTLY ONE of the four "
        "layer signs -- resting oir, live ofi_15s, executable "
        "touch-concentration z-velocity and arbitrage-side "
        "iopv_velocity z -- dissents from the other three, as one-odd "
        "row count divided by episode-start count, signed by the "
        "three-layer consensus direction. The admitted "
        "quad_one_odd_consensus_dur measures the trailing SHARE of "
        "one-odd rows; the same share made of brief scattered flickers "
        "is indecision churn, while long unbroken one-against-three "
        "episodes are a sustained supermajority in which the lone "
        "dissenting queue keeps failing to flip the majority -- "
        "concession pressure builds with episode age. Mean run length "
        "is the live run-length substrate (admitted on oir/fbi "
        "coherence, maxrun dead at rho 0.86); this port tests whether "
        "episode quality upgrades the odd-consensus gate the same way. "
        "Predicted positive RankIC at 15-300s in the consensus "
        "direction; warm-up null; zero where no consensus side exists."
    ),
    info_set=(
        "oir, ofi_15s, iopv_velocity, bid1_qty, ask1_qty, depth_bid5, "
        "depth_ask5"
    ),
    inspiration=(
        "iter-003 R14D brief direction (a): meanrun regime port -- "
        "replicate the admitted oir_fbi_zvel_agree_meanrun_300s "
        "episode-quality construction on the quad_one_odd consensus "
        "rows."
    ),
    compute=compute,
)
