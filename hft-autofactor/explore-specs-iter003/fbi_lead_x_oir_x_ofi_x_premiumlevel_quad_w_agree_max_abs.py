"""Explore-lane prototype spec (iter-003 R16, family R16D).

fbi_lead_x_oir_x_ofi_x_premiumlevel_quad_w_agree_max_abs: max-functional
belief swap on the premiumlevel quad -- the product of the three gate-layer
magnitudes REPLACED by the MAX among the agreeing gate layers on agreement
rows (agree_max port of the R15 law onto the gate-quads).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100    # 100 x 3s rows = 300s trailing z window
VEL = 5    # 5 x 3s rows = 15s velocity lookback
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
    """lead15 x max(|zo|, |zof|, |zp|) on quad-agree rows, else 0."""
    zo = _z(pl.col("oir"), W)
    zf = _z(_fullbook_imb(), W)
    zof = _z(pl.col("ofi_15s"), W)
    zp = _z(pl.col("iopv_premium"), W)
    vo = zo - zo.shift(VEL)                    # touch z-velocity now
    vf_lag = (zf - zf.shift(VEL)).shift(LEAD)  # deep z-velocity 15s ago
    lead15 = _z(vf_lag - vo, W)
    agree = (
        (lead15.sign() == zo.sign())
        & (lead15.sign() == zof.sign())
        & (lead15.sign() == zp.sign())
    ).cast(pl.Float64)
    agree_max = pl.max_horizontal(zo.abs(), zof.abs(), zp.abs())
    return part.select(
        (lead15 * agree_max * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_x_ofi_x_premiumlevel_quad_w_agree_max_abs",
    mechanism=(
        "Max-functional belief swap on the premiumlevel quad: the "
        "backed-extension quad (15s deep-lead gap gated on oir, ofi_15s "
        "and z_300(iopv_premium) all sharing the lead sign, admitted in "
        "the R13 quad lineage and product-weighted by the three gate "
        "magnitudes) with the PRODUCT weight REPLACED by the MAX among "
        "the agreeing gate layers {z_300(oir), z_300(ofi_15s), "
        "z_300(iopv_premium)} on agreement rows. The R15 law "
        "established agree_max as the winning belief functional on "
        "dissent carriers; this ports it onto the gate quads, where the "
        "functionals isolate different commitment structures: the "
        "product rewards BREADTH of joint conviction (all three legs "
        "large together), the max rewards episodes dominated by a "
        "SINGLE stretched conviction axis -- reserves leading while one "
        "of regime, flow or the gap itself sits far out on its tail "
        "with the other two merely tagging along. Predicted positive "
        "RankIC at 15-900s in the lead direction; conflict rows "
        "exactly zero; dedup rho against the product-weighted parent "
        "is the primary death channel."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_premium"
    ),
    inspiration=(
        "iter-003 R16D brief direction (4.1): agree_max_abs ports to "
        "the remaining carriers -- the premiumlevel quad's agreeing "
        "layers under the max-functional belief weight."
    ),
    compute=compute,
)
