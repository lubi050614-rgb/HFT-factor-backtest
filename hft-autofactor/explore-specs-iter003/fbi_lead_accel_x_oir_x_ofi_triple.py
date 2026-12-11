"""Explore-lane prototype spec (iter-003 R11, family R11A).

fbi_lead_accel_x_oir_x_ofi_triple: triple-confirmation upgrade of the
admitted fbi_lead_accel_x_oir_agree (+0.1035) -- the building-lead
acceleration gated on BOTH the slow oir regime and z_300(ofi_15s) sharing
the acceleration sign.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
VEL = 5    # 5 x 3s rows = 15s velocity lookback / accel differencing
LEAD = 5   # 5 x 3s rows = 15s lead/lag


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _fullbook_imb() -> pl.Expr:
    """(total_bid - total_ask)/(total_bid + total_ask); null on empty book."""
    tb = pl.col("total_bid_vol").cast(pl.Float64)
    ta = pl.col("total_ask_vol").cast(pl.Float64)
    den = tb + ta
    return (
        pl.when(den > 0.0)
        .then((tb - ta) / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """accel * |zo| * |zof| gated on regime AND flow sharing accel sign."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    acc = _z(lead15.diff(VEL), W)              # 15s acceleration of the lead
    agree = (
        (acc.sign() == zo.sign()) & (acc.sign() == zof.sign())
    ).cast(pl.Float64)
    return part.select((acc * zo.abs() * zof.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_accel_x_oir_x_ofi_triple",
    mechanism=(
        "Flow-confirmed building lead: the admitted building-lead cell "
        "(15s acceleration of the deep-lead gap, weighted by "
        "|z_300(oir)|, gated on the oir regime sharing the acceleration "
        "sign) gains an independent third leg -- z_300(ofi_15s) must "
        "also share the acceleration's sign. An accelerating lead means "
        "the deep book's edge over the touch is widening right now: "
        "fresh reserve commitment arriving faster than the executable "
        "layer can respond. When that build is simultaneously backed by "
        "the quoting regime AND by executed aggressor urgency, all three "
        "layers point the same way at the moment the program is "
        "youngest, the configuration most likely to propagate; predicted "
        "positive RankIC at 15-60s, preserving the parent's direction."
    ),
    info_set="oir, ofi_15s, total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R11A brief direction 4: ofi_15s third leg on the "
        "admitted fbi_lead_accel_x_oir_agree (+0.1035)."
    ),
    compute=compute,
)
