"""Explore-lane prototype spec (iter-003 R7D, family R7D).

fullbook_imb_zaccel_ts_agree_decay_15s: RECENCY-DECAY weighted
timescale-confirmation acceleration on the full-book imbalance. Fast 15s and
slow 60s z-acceleration of fullbook_imb must agree in sign; the product
weighted by a linearly-decayed |z| (20-row WMA).
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100
LAG15 = 5  # 15s
LAG60 = 20  # 60s
DECAY = 20  # 20-row (60s) linear decay kernel for |z|


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def _wma(x: pl.Expr, d: int) -> pl.Expr:
    """Causal linearly-weighted moving average (recent-heavy) over d rows.

    weight[k] = (d - k) for shift k = 0..d-1 (current row gets weight d,
    oldest gets 1). Built arithmetically from shifts -- no ewm_mean
    (polars 1.43 ewm_mean NaN-poisons after leading nulls).
    """
    wt = d * (d + 1) // 2
    terms = [(d - k) * x.shift(k) for k in range(d)]
    num = terms[0]
    for t in terms[1:]:
        num = num + t
    return num / wt


def _fullbook_imb() -> pl.Expr:
    """(total_bid_vol - total_ask_vol) / (sum); null when denominator is 0."""
    tb = pl.col("total_bid_vol").cast(pl.Float64)
    ta = pl.col("total_ask_vol").cast(pl.Float64)
    den = tb + ta
    return (
        pl.when(den > 0.0)
        .then((tb - ta) / den)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def compute(part: pl.DataFrame) -> pl.Series:
    """d2z15 * |d2z60| * decayed_|z| * sign-agree on fullbook_imb; warm-up null."""
    z = _z(_fullbook_imb(), W)
    dz15 = z - z.shift(LAG15)
    dz60 = z - z.shift(LAG60)
    d2z15 = dz15 - dz15.shift(LAG15)
    d2z60 = dz60 - dz60.shift(LAG60)
    agree = (d2z15.sign() == d2z60.sign()).cast(pl.Float64)
    decayed_absz = _wma(z.abs(), DECAY)
    return part.select(
        (d2z15 * d2z60.abs() * decayed_absz * agree).alias("value")
    )["value"]


PROTOTYPE = explore_prototype(
    name="fullbook_imb_zaccel_ts_agree_decay_15s",
    mechanism=(
        "Recency-decayed timescale-confirmation acceleration on the "
        "full-book depth imbalance: fast 15s and slow 60s z-acceleration "
        "of z_300(fullbook_imb) must confirm in sign, the product weighted "
        "by a recently-decayed extremeness (20-row linear WMA of |z|). The "
        "full-book imbalance reads depth commitment across ALL levels; "
        "multi-timescale acceleration confirmation here marks a mature "
        "intensification of the whole liquidity book's tilt -- passive "
        "providers adding or withdrawing depth at increasing speed over "
        "both 15s and 60s. The decay filter ensures this confirmation "
        "fires most strongly when the depth regime has been sustained-"
        "recently extreme (committed depth positioning), not when it is a "
        "single-snapshot spike. Distinct from the oir variant: full-book "
        "confirmation reflects deeper, slower-moving institutional "
        "positioning rather than flicker-prone touch management, so the "
        "decay-filtered multi-horizon acceleration reads a different "
        "economic layer."
    ),
    info_set="total_bid_vol, total_ask_vol",
    inspiration=(
        "iter-003 R7D family brief: decay-weighting applied to the "
        "ts_agree gate on fullbook_imb."
    ),
    compute=compute,
)
