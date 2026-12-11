"""Explore-lane prototype spec (iter-003 R8, family R8C).

dev_open_z_ofi_agree_15s: open-anchor stretch regime CONFIRMED by fast
order flow: z_300(dev-from-open bps) emitted only when the 15s order-flow
imbalance (ofi_15s) points the same way, amplified by |ofi_15s|. Anchored
trend with contemporaneous book-flow corroboration.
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
    """z_dev * |ofi_15s| when sign(z_dev)==sign(ofi_15s), else 0.

    Warm-up rows null (300s z window).
    """
    dev = (pl.col("mid_px") - pl.col("open_px")) / pl.col("open_px") * 1e4
    z = _z(dev, W)
    flow = pl.col("ofi_15s")
    agree = (z.sign() == flow.sign()).cast(pl.Float64)
    return part.select((z * flow.abs() * agree).alias("value"))["value"]


PROTOTYPE = explore_prototype(
    name="dev_open_z_ofi_agree_15s",
    mechanism=(
        "Flow-confirmed anchor-stretch regime: the trailing-300s z of the "
        "open deviation says how UNUSUAL the current stretch from the "
        "opening consensus is versus the recent session regime; the 15s "
        "order-flow imbalance says which way the book is being rebuilt "
        "RIGHT NOW. The strict sign-agreement gate isolates the two "
        "economically coherent cells: (a) an unusually positive stretch "
        "WITH net bid-side book rebuild -- the anchored up-trend is being "
        "actively supplied with fresh passive demand (continuation "
        "candidate, information still working); (b) an unusually negative "
        "stretch WITH offer-side rebuild -- anchored down-trend likewise "
        "confirmed. Conflict cells (stretched but flow rebuilding against "
        "the stretch) are exactly zero: those are the absorption/reversal "
        "rows where the anchored trend is being FADED, a different regime "
        "the gate removes rather than averaging in. This differs from the "
        "round-3-dead open_dev_z_x_ofi_z (plain z-x-z product, IS-dead) "
        "by the hard agreement gate and by using raw ofi magnitude as the "
        "weight, and from admitted dev_open_x_spread_z (spread-state "
        "leg): the confirming leg here is directional order flow, not "
        "liquidity stress."
    ),
    info_set="mid_px, open_px, ofi_15s",
    inspiration=(
        "iter-003 R8C family brief direction 3 (open-anchored trend "
        "confirmed by flow: dev-from-open z x short-window order-flow "
        "agreement); round-3 death map steered away from plain z products "
        "toward agreement gating; round-3 admitted dev_open_x_spread_z "
        "shows open-anchor interactions can live with the right second "
        "leg."
    ),
    compute=compute,
)
