"""Explore-lane prototype spec (iter-003 round 14, family R14D).

touchconc_oir_ofi_agree_meanrun_300s: meanrun regime PORT -- the MEAN length
of three-layer full-alignment episodes (touch zvel / oir z / ofi_15s z signs
sharing one direction) inside the trailing 300s (agree rows / episode
starts), signed by the touch z-velocity. Episode quality of the champion
triple gate.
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
    """sign(touch vel) x mean alignment-episode length (rows) in window."""
    zc = _z(_touch_conc_asym(), W)
    zv = zc - zc.shift(LAG)
    zo = _z(pl.col("oir"), W)
    zf = _z(pl.col("ofi_15s"), W)
    g = (
        (zv.sign() == zo.sign()) & (zv.sign() == zf.sign())
    ).fill_null(False).cast(pl.Float64)
    starts = ((g == 1.0) & (g.shift(1, fill_value=0.0) == 0.0)).cast(pl.Float64)
    num = g.rolling_sum(window_size=W, min_samples=W)
    den = starts.rolling_sum(window_size=W, min_samples=W)
    mean_run = (
        pl.when(den > 0.0)
        .then(num / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )
    return part.select((mean_run * zv.sign()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="touchconc_oir_ofi_agree_meanrun_300s",
    mechanism=(
        "Episode quality on the champion triple gate: the MEAN length of "
        "full-alignment episodes -- rows where the touch-concentration "
        "z-velocity sign, the oir z-sign and the ofi_15s z-sign all "
        "share one direction -- inside the trailing 300s, as agree-row "
        "count divided by episode-start count, signed by the touch "
        "z-velocity. The admitted touchconc_oir_ofi_agree_dur measures "
        "the FREQUENCY share of aligned rows; the same share made of "
        "many two-row flickers is chop, while a share made of episodes "
        "averaging tens of rows each is a structural regime in which "
        "executable migration, quoting intent and aggressor flow keep "
        "agreeing across hundreds of consecutive quote refreshes. Mean "
        "run length is the live run-length substrate: it was admitted on "
        "oir/fbi coherence (+0.0846 at 30s) while the MAX-run sibling "
        "died at rho 0.86 on the same base, so the average episode, not "
        "the single longest one, carries the information. This port "
        "tests whether episode quality upgrades the champion triple gate "
        "the way it upgraded two-layer coherence. Predicted positive "
        "RankIC at 15-900s; warm-up null, never zero-filled."
    ),
    info_set="bid1_qty, ask1_qty, depth_bid5, depth_ask5, oir, ofi_15s",
    inspiration=(
        "iter-003 R14D brief direction (a): meanrun regime port -- "
        "replicate the admitted oir_fbi_zvel_agree_meanrun_300s "
        "episode-quality construction on the admitted "
        "touchconc_oir_ofi_agree all-align gate."
    ),
    compute=compute,
)
