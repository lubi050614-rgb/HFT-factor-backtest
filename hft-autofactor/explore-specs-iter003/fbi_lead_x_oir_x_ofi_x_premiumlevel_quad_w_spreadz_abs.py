"""Explore-lane prototype spec (iter-003 R14, family R14B).

fbi_lead_x_oir_x_ofi_x_premiumlevel_quad_w_spreadz_abs: conviction-weighting
port -- the admitted premiumlevel quad further weighted by
|z_300(quoted_spread_ticks)|: stretched-gap backing conditioned on the
quoting-state rarity.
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
    """premiumlevel quad further scaled by |z_300(quoted_spread_ticks)|."""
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
    quad = lead15 * zo.abs() * zof.abs() * zp.abs() * agree
    zsp = _z(pl.col("quoted_spread_ticks"), W)
    return part.select((quad * zsp.abs()).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="fbi_lead_x_oir_x_ofi_x_premiumlevel_quad_w_spreadz_abs",
    mechanism=(
        "Liquidity-state conviction on the premiumlevel quad: the "
        "admitted four-layer premium-LEVEL agreement (lead15 ratified by "
        "oir, ofi_15s and z_300(iopv_premium), R13 t 14.4) multiplied "
        "once more by |z_300(quoted_spread_ticks)|. A stretched gap "
        "backed by reserves, regime and aggressor flow under an UNUSUAL "
        "spread state is a non-routine displacement: wide quotes mark "
        "stressed quoting where holding the backed extension is "
        "adverse-selection-expensive, tight quotes mark urgency to "
        "trade through the gap -- either way the AP absorption path is "
        "conditioned on a rare liquidity backdrop, while "
        "constant-spread windows map to neutral zero. Spread-z is the "
        "ONLY live conviction weight (all other quad-base weights died "
        "rho >= 0.9995 clones); this ports the R13 accel-quad winner "
        "recipe to the slow level leg, which should burn longer than "
        "the velocity-base port. Predicted positive RankIC at 15-900s "
        "in the lead direction; conflict rows exactly zero; sparsity "
        "under the |mean IC| >= 0.03 floor is the main death channel."
    ),
    info_set=(
        "oir, ofi_15s, total_bid_vol, total_ask_vol, iopv_premium, "
        "quoted_spread_ticks"
    ),
    inspiration=(
        "iter-003 R14B brief direction (b): spread-z conviction-weighting "
        "port onto the admitted premium quads -- premiumlevel quad x "
        "spread-z magnitude weight."
    ),
    compute=compute,
)
