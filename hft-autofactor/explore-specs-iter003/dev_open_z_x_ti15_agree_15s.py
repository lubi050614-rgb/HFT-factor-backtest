"""Explore-lane prototype spec (iter-003 R9, family R9D).

dev_open_z_x_ti15_agree_15s: level-z agree gate with the TRADE conditioner:
z_300(deviation-from-open bps) emitted only when the 15s trade imbalance
points the same way, amplified by |trade_imbalance_15s|. The admitted
dev_open_z_ofi_agree_15s pattern with the conditioner swapped to trades.
"""
import polars as pl

from hft_autofactor.explore import explore_prototype

W = 100  # 100 x 3s rows = 300s trailing z window


def _z(x: pl.Expr, w: int) -> pl.Expr:
    """Trailing causal z-score; constant windows map to 0.0 (neutral)."""
    m = x.rolling_mean(window_size=w, min_samples=w)
    s = x.rolling_std(window_size=w, min_samples=w)
    z = (x - m) / s
    return pl.when(s.is_not_null() & (s == 0.0)).then(pl.lit(0.0)).otherwise(z)


def compute(part: pl.DataFrame) -> pl.Series:
    """z_dev * |ti15| when sign(z_dev)==sign(ti15), else 0; warm-up null."""
    dev = (pl.col("mid_px") - pl.col("open_px")) / pl.col("open_px") * 1e4
    z = _z(dev, W)
    flow = pl.col("trade_imbalance_15s")
    agree = (z.sign() == flow.sign()).cast(pl.Float64)
    return part.select((z * flow.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="dev_open_z_x_ti15_agree_15s",
    mechanism=(
        "Trade-flow-confirmed anchor-stretch regime: the trailing-300s z of "
        "the open deviation says how UNUSUAL the current stretch from the "
        "opening consensus is; the 15s trade imbalance says which way "
        "AGGRESSORS are trading right now. Round 8 admitted this exact gate "
        "shape with the book-delta conditioner (dev_open_z_ofi_agree_15s, "
        "weakly); the swap to the executed-trade channel tests whether "
        "confirmation by marketable orders is the sharper leg. An unusually "
        "positive stretch WITH net aggressor buying is an anchored up-trend "
        "still being paid for by real buy-side orders (continuation); "
        "stretch rows where aggressors trade the other way are exactly zero "
        "-- those are the fade/absorption episodes. The hard agreement gate "
        "keeps this clear of the round-3-dead plain z-x-z products; the "
        "conditioner swap is the only change versus the admitted parent, "
        "isolating the channel question."
    ),
    info_set="mid_px, open_px, trade_imbalance_15s",
    inspiration=(
        "iter-003 R9D family brief direction 11: level-z agree gate with "
        "the ti conditioner; round-8 admission of dev_open_z_ofi_agree_15s "
        "motivates the conditioner-channel swap."
    ),
    compute=compute,
)
