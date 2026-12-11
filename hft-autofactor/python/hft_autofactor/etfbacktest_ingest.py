"""Convert local ETFbacktest L2 parquet days into factor panel partitions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from .ingest import BASE_COLUMNS, DEFAULT_FACTORS, convert_meta_path
from .pipeline.cli import expand_date_spec


HORIZONS = (15, 30, 60, 300, 900)
SYNTHETIC_COLUMNS = ("syn_iopv_px", "basket_ret_60s", "basket_ret_300s",
                     "iopv_lead_60s", "iopv_lead_300s")
SSE_PREFIXES = ("50", "51", "52", "56", "58")
T0_PREFIXES = ("513", "518", "15950", "15951", "15952", "15957", "15960", "15961",
               "15963", "15965", "15974", "15975", "15979", "15989", "159920", "159934",
               "159937", "159941", "159980", "159981", "159985")
AM_START, AM_END = 34_200_000, 41_400_000
PM_START, SSE_END, SZSE_END = 46_800_000, 54_000_000, 53_820_000


def is_t0_etf(code: str) -> bool:
    return len(code) == 6 and code.isascii() and code.isdigit() and code.startswith(T0_PREFIXES)


def _select_universe(codes, universe):
    if universe == "all":
        return list(codes)
    if universe not in ("t0", "t1"):
        raise ValueError("universe must be all, t0, or t1")
    return [code for code in codes if is_t0_etf(code) == (universe == "t0")]


def discover_liquid_etfs(day_dir: Path, *, top_n: int = 15, min_rows: int = 4000,
                         universe: str = "all") -> list[str]:
    ranked = (pl.scan_parquet(day_dir / "quote.parquet")
            .with_columns(pl.col("wind_code").str.slice(0, 6).alias("instrument"))
            .filter(pl.col("instrument").str.contains(r"^(51[0235678]|56|58|159)"))
            .group_by("instrument").agg(pl.len().alias("rows"), pl.col("acc_amount").max())
            .filter(pl.col("rows") >= min_rows)
            .sort(["acc_amount", "instrument"], descending=[True, False], nulls_last=True)
            .select("instrument").collect()["instrument"])
    return _select_universe(ranked, universe)[:top_n]


def _load(day, table, codes, columns, *, optional=(), session_end=None):
    symbols = [code + suffix for code in codes for suffix in (".SZ", ".SH")]
    ts = pl.col("ts")
    # Removing the timezone preserves the local wall clock before subtracting midnight.
    local = ts.dt.replace_time_zone(None)
    ms = (local - local.dt.truncate("1d")).dt.total_milliseconds()
    scan = pl.scan_parquet(day / f"{table}.parquet")
    if optional:
        names = scan.collect_schema().names()
        columns = [*columns, *(c for c in optional if c in names)]
    frame = (scan
             .filter(pl.col("wind_code").is_in(symbols))
             .select(pl.col("wind_code").str.slice(0, 6).alias("instrument"),
                     ms.alias("ts_ms"), *columns))
    end = session_end if session_end is not None else (
        pl.when(pl.col("instrument").str.contains(r"^(50|51|52|56|58)")).then(SSE_END).otherwise(SZSE_END))
    t = pl.col("ts_ms")
    return (frame.filter(t.is_between(AM_START, AM_END) | t.is_between(PM_START, end))
            .sort(["instrument", "ts_ms"], maintain_order=True).collect())


def _ratio(num, den):
    return np.divide(num, den, out=np.full(np.shape(den), np.nan), where=den > 0)


def _price(raw):
    return np.where(raw > 0, raw / 10000., np.nan)


def _discover_source_days(src_root: Path) -> dict[str, Path]:
    root = Path(src_root).resolve()
    return {
        p.parent.name: p.parent
        for pattern in ("????????/quote.parquet", "??????/????????/quote.parquet")
        for p in root.glob(pattern)
        if p.parent.name.isdigit()
    }


def find_previous_day_dir(src_root: Path, target_date: str) -> Path | None:
    """Return the latest available trading day directory strictly before ``target_date``."""
    days = _discover_source_days(src_root)
    earlier = [d for d in sorted(days) if d < str(target_date)]
    return days[earlier[-1]] if earlier else None


def discover_liquid_etfs_ex_ante(
    src_root: Path,
    target_date: str,
    *,
    top_n: int = 15,
    min_rows: int = 4000,
    universe: str = "all",
) -> tuple[str, list[str]]:
    """Select liquid ETFs for ``target_date`` strictly from the prior day (T-1) turnover."""
    prev_dir = find_previous_day_dir(src_root, target_date)
    if prev_dir is None:
        raise ValueError(
            f"no strictly earlier trading day (< {target_date}) found under {src_root} "
            "for ex-ante T-1 ETF universe discovery"
        )
    return prev_dir.name, discover_liquid_etfs(
        prev_dir, top_n=top_n, min_rows=min_rows, universe=universe
    )


def load_etf_weights_for_date(date, instruments, index_weight_csv, instrument_etf_csv):
    """Return ETF-to-index mappings and normalized constituent weights strictly prior to date (T-1)."""
    date_iso = f"{date[:4]}-{date[4:6]}-{date[6:]}"
    mapping = dict(pl.scan_csv(instrument_etf_csv, infer_schema_length=0)
                   .filter(pl.col("trading_code").is_in(instruments))
                   .select("trading_code", pl.col("underlying_order_book_id").str.slice(0, 6))
                   .drop_nulls().collect().iter_rows())
    weights = (pl.scan_csv(index_weight_csv, infer_schema_length=0)
               .filter(pl.col("index_code").is_in(list(set(mapping.values()))),
                       pl.col("trade_date") < date_iso)
               .filter(pl.col("trade_date") == pl.col("trade_date").max().over("index_code"))
               .select("index_code", "security_code", pl.col("weight").cast(pl.Float64))
               .drop_nulls().filter(pl.col("weight").is_finite(), pl.col("weight") > 0)
               .group_by("index_code", "security_code").agg(pl.col("weight").sum())
               .with_columns(pl.col("weight") / pl.col("weight").sum().over("index_code"))
               .collect())
    baskets = {}
    for index, stock, weight in weights.iter_rows():
        baskets.setdefault(index, {})[stock] = weight
    return mapping, baskets


def _latest_pcf(path, date, instruments):
    date_iso = f"{date[:4]}-{date[4:6]}-{date[6:]}"
    return (pl.scan_parquet(path)
            .with_columns(pl.col("order_book_id").str.slice(0, 6).alias("instrument"))
            .filter(pl.col("instrument").is_in(instruments),
                    pl.col("trade_date").cast(pl.String).str.slice(0, 10) <= date_iso)
            .filter(pl.col("trade_date") == pl.col("trade_date").max().over("instrument")))


def _pcf_members(path, date, instruments):
    stock = pl.col("stock6")
    return (_latest_pcf(path, date, instruments)
            .with_columns(pl.col("stock_code").str.slice(0, 6).alias("stock6"))
            .filter(stock != "159900", stock.str.contains(r"^(00|30|60|68)[0-9]{4}$"),
                    pl.col("stock_amount").is_finite(), pl.col("stock_amount") > 0,
                    pl.col("cash_substitute").fill_null("") != "必须")
            .group_by("instrument", "stock6").agg(pl.col("stock_amount").sum())
            .sort("instrument", "stock6").collect())


def _load_pre_close_map(day_dir, stock_codes):
    symbols = [code + suffix for code in stock_codes for suffix in (".SZ", ".SH")]
    closes = (pl.scan_parquet(day_dir / "quote.parquet").filter(pl.col("wind_code").is_in(symbols))
              .group_by("wind_code").agg(pl.col("pre_close").sort_by("ts").first())
              .select(pl.col("wind_code").str.slice(0, 6), "pre_close").collect())
    return dict(zip(closes["wind_code"], _price(closes["pre_close"].to_numpy())))


def _pcf_baskets(members, cash_path, date, instruments, pre_close_map, min_live_share=0.5):
    cash = (_latest_pcf(cash_path, date, instruments)
            .select("instrument", "nav_per_basket", "unit_subscribe_redeem").collect())
    terms = {inst: (nav, units) for inst, nav, units in cash.iter_rows()}
    values = {}
    for inst, stock, amount in members.iter_rows():
        close = pre_close_map.get(stock)
        if close is not None and np.isfinite(close) and close > 0:
            values.setdefault(inst, {})[stock] = amount * close
    baskets, anchors = {}, {}
    for inst, stocks in values.items():
        total = sum(stocks.values())
        if not np.isfinite(total) or total <= 0:
            continue
        nav, units = terms.get(inst, (None, None))
        if nav is not None and np.isfinite(nav) and nav > 0:
            if total / nav < min_live_share:
                continue
            if units is not None and np.isfinite(units) and units > 0:
                anchors[inst] = nav / units
        baskets[inst] = {stock: value / total for stock, value in stocks.items()}
    return {inst: inst for inst in baskets}, baskets, anchors


def load_pcf_baskets_for_date(date, instruments, pcf_components_parquet, pcf_cash_parquet,
                              pre_close_map, *, min_live_share=0.5):
    members = _pcf_members(pcf_components_parquet, date, instruments)
    return _pcf_baskets(members, pcf_cash_parquet, date, instruments, pre_close_map, min_live_share)


def _compute_synthetic_iopv(day_dir, frames, mapping, baskets, *, nav_anchors=None):
    if not baskets:
        return [frame.with_columns(pl.lit(float("nan")).alias(c) for c in SYNTHETIC_COLUMNS)
                for frame in frames]

    stocks = sorted(set().union(*baskets.values()))
    stock_col = {stock: i for i, stock in enumerate(stocks)}
    index_col = {index: j for j, index in enumerate(sorted(baskets))}
    weights = np.zeros((len(stocks), len(baskets)))
    for index, members in baskets.items():
        for stock, weight in members.items():
            weights[stock_col[stock], index_col[index]] = weight

    quotes = _load(day_dir, "quote", stocks, ["price", "pre_close", "bid_price_1", "ask_price_1"],
                   session_end=SSE_END)
    times = [frame["ts_ms"].to_numpy() for frame in frames]
    outputs = [{c: np.full(frame.height, np.nan) for c in SYNTHETIC_COLUMNS} for frame in frames]
    for frame, out in zip(frames, outputs):
        out["iopv_velocity"] = frame["iopv_velocity"].to_numpy().copy()
    for start, end in ((AM_START, AM_END), (PM_START, SSE_END)):
        halves = [slice(t.searchsorted(start), t.searchsorted(end, side="right")) for t in times]
        grid = np.unique(np.concatenate([t[h] for t, h in zip(times, halves)]))
        if not len(grid):
            continue
        returns = np.zeros((len(grid), len(stocks)))
        coverage = np.zeros_like(returns)
        for q in quotes.filter(pl.col("ts_ms").is_between(start, end)).partition_by("instrument"):
            bid, ask, last, close = (_price(q[c].to_numpy()) for c in
                                     ("bid_price_1", "ask_price_1", "price", "pre_close"))
            mid = (bid + ask) / 2
            mid = np.where(np.isfinite(mid), mid, last)
            ret = (mid - close) / close
            latest = q["ts_ms"].to_numpy().searchsorted(grid, side="right") - 1
            aligned = ret[latest]
            valid = (latest >= 0) & (np.abs(aligned) < .35)
            col = stock_col[q["instrument"][0]]
            returns[:, col] = np.where(valid, aligned, 0.)
            coverage[:, col] = valid
        num = returns @ weights
        den = coverage @ weights
        basket = np.divide(num, den, out=np.full_like(num, np.nan), where=den >= .5)
        for frame, t, h, out in zip(frames, times, halves, outputs):
            index = mapping.get(frame["instrument"][0])
            if index not in index_col:
                continue
            t = t[h]
            series = basket[:, index_col[index]]
            current = series[grid.searchsorted(t)]
            mid = frame["mid_px"].to_numpy()[h]
            base = frame["pre_close_px"].to_numpy()[h]
            nav = (nav_anchors or {}).get(frame["instrument"][0])
            if nav is not None and np.isfinite(nav) and nav > 0:
                closes = frame["pre_close_px"].to_numpy()
                valid = closes[np.isfinite(closes) & (closes > 0)]
                if valid.size and abs(nav / np.median(valid) - 1) < .05:
                    base = nav
            out["syn_iopv_px"][h] = base * (1 + current)
            for window in (60, 300):
                cutoff = t - window * 1000
                anchor = grid.searchsorted(cutoff, side="right") - 1
                prev = np.where(anchor >= 0, series[anchor], np.nan)
                etf_anchor = t.searchsorted(cutoff, side="right") - 1
                etf_prev = np.where(etf_anchor >= 0, mid[etf_anchor], np.nan)
                change = np.log((1 + current) / (1 + prev))
                out[f"basket_ret_{window}s"][h] = change
                out[f"iopv_lead_{window}s"][h] = (change - np.log(mid / etf_prev)) * 1e4
                if window == 60:
                    velocity = out["iopv_velocity"][h]
                    missing = ~np.isfinite(velocity)
                    velocity[missing] = (current[missing] - prev[missing]) / 60 * 1e4
    result = []
    for frame, out in zip(frames, outputs):
        syn = out["syn_iopv_px"]
        mid = frame["mid_px"].to_numpy()
        valid = np.isfinite(syn)
        premium = frame["iopv_premium"].to_numpy().copy()
        priced = valid & np.isfinite(mid)
        premium[priced] = (mid[priced] - syn[priced]) / syn[priced] * 1e4
        flags = frame["flags"].to_numpy().copy()
        flags[valid] &= ~np.uint32(4)
        result.append(frame.with_columns(pl.Series(c, a) for c, a in
                                         dict(out, flags=flags, iopv_premium=premium).items()))
    return result


def _sum(values, left, right):
    prefix = np.r_[0., np.cumsum(values, dtype=float)]
    return prefix[right] - prefix[left]


def _slope(px, qty, mid, direction):
    valid = np.logical_and.accumulate(np.isfinite(px) & (qty > 0), axis=1)
    valid &= np.isfinite(mid[:, None])
    dist = np.where(valid, direction * (px - mid[:, None]) / mid[:, None] * 1e4, 0)
    log_depth = np.where(valid, np.log(np.maximum(1, qty.cumsum(axis=1))), 0)
    n = valid.sum(axis=1)
    # Center first to keep the OLS stable on shallow, tight books.
    dx = np.where(valid, dist - (dist.sum(axis=1) / np.maximum(n, 1))[:, None], 0)
    return _ratio((dx * log_depth).sum(axis=1), (dx ** 2).sum(axis=1))


def _snapshot_factors(q, sse):
    t = q["ts_ms"].to_numpy()
    prices, sizes = {}, {}
    for side in ("bid", "ask"):
        prices[side] = _price(q.select([f"{side}_price_{k}" for k in range(1, 6)]).to_numpy())
        sizes[side] = q.select([f"{side}_volume_{k}" for k in range(1, 6)]).to_numpy().astype(np.int64)
    bp, ap = prices["bid"][:, 0], prices["ask"][:, 0]
    bids, asks = sizes["bid"], sizes["ask"]
    bq, aq = bids[:, 0], asks[:, 0]
    mid = (bp + ap) / 2
    valid = np.isfinite(mid)
    last, iopv = (_price(q[key].to_numpy()) for key in ("price", "iopv"))
    anchor = t.searchsorted(t - 60_000, side="right") - 1
    prior = np.maximum(anchor, 0)
    usable = ((anchor >= 0) & (t > t[prior]) & ((t < PM_START) == (t[prior] < PM_START))
              & np.isfinite(iopv) & np.isfinite(iopv[prior]))
    velocity = np.full(len(t), np.nan)
    j = prior[usable]
    velocity[usable] = (iopv[usable] / iopv[j] - 1) * 1e4 / ((t[usable] - t[j]) / 1000)
    book_imb = np.full(len(t), np.nan)
    if {"avg_bid_price", "avg_ask_price"} <= set(q.columns):
        avg_bid, avg_ask = (_price(q[c].to_numpy()) for c in ("avg_bid_price", "avg_ask_price"))
        priced = valid & np.isfinite(avg_bid) & np.isfinite(avg_ask)
        book_imb[priced] = ((avg_bid[priced] + avg_ask[priced]) / 2 - mid[priced]) / mid[priced] * 1e4
    end = SSE_END if sse else SZSE_END
    progress = np.where(t <= AM_END, .5 * (t - AM_START) / (AM_END - AM_START),
                        .5 + .5 * (t - PM_START) / (end - PM_START))
    weight = np.exp(-np.arange(5) / 2)
    wb = np.where(np.isfinite(prices["bid"]), bids, 0) @ weight
    wa = np.where(np.isfinite(prices["ask"]), asks, 0) @ weight
    depth = bq + aq
    out = dict(ts_ms=t, snap_seq=np.arange(len(t), dtype=np.int64),
               iopv_velocity=velocity, book_avg_px_imb=book_imb, session_progress=progress.clip(0, 1),
               flags=(4 * ~np.isfinite(iopv) + 8 * ~valid).astype(np.uint32),
               mid_px=mid, last_px=last, bid1_px=bp, ask1_px=ap,
               bid1_qty=bq, ask1_qty=aq, depth_bid5=bids.sum(axis=1), depth_ask5=asks.sum(axis=1),
               quoted_spread_ticks=(ap - bp) / .001,
               microprice_dev=(_ratio(ap * bq + bp * aq, depth) - mid) / mid * 1e4,
               oir=np.where(valid, _ratio(bq - aq, depth), np.nan),
               wdi=np.where(valid, _ratio(wb - wa, wb + wa), np.nan),
               book_slope=(_slope(prices["bid"], bids, mid, -1)
                           + _slope(prices["ask"], asks, mid, 1)) / 2,
               iopv_premium=np.where(valid, (last - iopv) / iopv * 1e4, np.nan))
    adjacent = valid[1:] & valid[:-1] & ((t[1:] < PM_START) == (t[:-1] < PM_START))
    e = ((bp[1:] >= bp[:-1]) * bq[1:] - (bp[1:] <= bp[:-1]) * bq[:-1]
         - (ap[1:] <= ap[:-1]) * aq[1:] + (ap[1:] >= ap[:-1]) * aq[:-1])
    change = np.r_[0, np.where(adjacent, e, 0)]
    returns2 = np.r_[0., np.where(adjacent, np.diff(np.log(mid)) ** 2, 0)]
    right = np.arange(1, len(t) + 1)
    for w in (15, 30, 60, 300):
        left = t.searchsorted(t - 1000 * w)
        if w in (60, 300):
            count = _sum(np.r_[False, adjacent], left, right)
            out[f"rv_{w}s"] = np.where(count > 0, np.sqrt(np.maximum(0, _sum(returns2, left, right))), np.nan)
        if w != 300:
            mean_depth = _ratio(_sum(np.where(valid, depth, 0), left, right), _sum(valid, left, right))
            out[f"ofi_{w}s"] = _ratio(_sum(change, left, right), mean_depth)
    for name, raw in (("cum_trade_vol", "acc_volume"), ("total_bid_vol", "total_bid_volume"),
                      ("total_ask_vol", "total_ask_volume")):
        out[name] = q[raw].to_numpy().astype(float)
    for name in ("open", "high", "low", "pre_close"):
        out[name + "_px"] = _price(q[name].to_numpy())
    return out


def _large_shares(t, ts, volume, sign):
    left, right = ts.searchsorted(t - 60_000), ts.searchsorted(t, side="right")
    total = _sum(volume, left, right)
    top = np.full(len(t), np.nan)
    net = np.full(len(t), np.nan)
    for i in np.flatnonzero(right > left):
        lo, hi = left[i], right[i]
        v = volume[lo:hi]
        k = (len(v) + 9) // 10
        cutoff = np.partition(v, len(v) - k)[-k]
        large = v > cutoff
        ties = np.flatnonzero(v == cutoff)[:k - large.sum()]
        top[i] = (v[large].sum() + cutoff * len(ties)) / total[i]
        side = sign[lo:hi]
        net[i] = (v[large] @ side[large] + cutoff * side[ties].sum()) / total[i]
    return top, net


def _flow_factors(t, orders, trades, sse, mid):
    ot = orders["ts_ms"].to_numpy()
    types, sides = (orders[c].to_numpy() for c in ("order_type", "order_code"))
    add = np.isin(types, ["A"] if sse else ["0", "1", "U"])
    lo_ord, hi_ord = ot.searchsorted(t - 60_000), ot.searchsorted(t, side="right")
    nb, ns = (_sum(add & (sides == side), lo_ord, hi_ord) for side in ("B", "S"))
    order_imb = large_order_net = np.full(len(t), np.nan)
    if "volume" in orders.columns:
        ovol = orders["volume"].to_numpy().astype(float)
        positive = add & np.isfinite(ovol) & (ovol > 0)
        vb, vs = (_sum(np.where(positive & (sides == side), ovol, 0), lo_ord, hi_ord)
                  for side in ("B", "S"))
        order_imb = _ratio(vb - vs, vb + vs)
        known = positive & np.isin(sides, ["B", "S"])
        _, large_order_net = _large_shares(t, ot[known], ovol[known], np.where(sides[known] == "B", 1, -1))
    if sse:
        deleted = types == "D"
        cancels = _sum(deleted, lo_ord, hi_ord)
        bid_cancel, ask_cancel = (_sum(deleted & (sides == side), lo_ord, hi_ord) for side in ("B", "S"))
    else:
        deleted = trades.filter(pl.col("trade_code") == "C")
        ct = deleted["ts_ms"].to_numpy()
        lo, hi = ct.searchsorted(t - 60_000), ct.searchsorted(t, side="right")
        cancels = hi - lo
        bid, ask = (deleted[c].to_numpy() for c in ("bid_order_id", "ask_order_id"))
        bid_cancel = _sum((bid > 0) & (ask == 0), lo, hi)
        ask_cancel = _sum((ask > 0) & (bid == 0), lo, hi)
    prints = trades.filter((pl.col("trade_code") != "C") & (pl.col("price") > 0)
                           & (pl.col("volume") > 0))
    ts = prints["ts_ms"].to_numpy()
    volume = prints["volume"].to_numpy().astype(float)
    side = prints["bs_flag"].to_numpy()
    sign = (side == "B").astype(int) - (side == "S").astype(int)
    hi = ts.searchsorted(t, side="right")
    out = {}
    for w in (15, 30, 60):
        lo = ts.searchsorted(t - w * 1000)
        buy, sell = (_sum(np.where(sign == s, volume, 0), lo, hi) for s in (1, -1))
        out[f"trade_imbalance_{w}s"] = _ratio(buy - sell, buy + sell)
    count = hi - lo
    total_volume = _sum(volume, lo, hi)
    px = prints["price"].to_numpy().astype(float) / 10000
    vwap = _ratio(_sum(px * volume, lo, hi), total_volume)
    out["vwap_dev_60s"] = np.where(np.isfinite(vwap) & np.isfinite(mid) & (mid > 0),
                                   (vwap - mid) / mid * 1e4, np.nan)
    out["order_vol_imbalance_60s"] = order_imb
    out["large_order_net_share_60s"] = large_order_net
    sweep_volume = np.zeros_like(volume)
    if len(ts):
        # Prints are timestamp-sorted within this instrument. All rows in a burst
        # are sweeps exactly when its minimum and maximum prices differ.
        starts = np.r_[0, np.flatnonzero(ts[1:] != ts[:-1]) + 1]
        price = prints["price"].to_numpy()
        swept = np.minimum.reduceat(price, starts) != np.maximum.reduceat(price, starts)
        sweep_volume = volume * np.repeat(swept, np.diff(np.r_[starts, len(ts)]))
    gap = np.full(len(t), np.nan)
    seen = hi > 0
    gap[seen] = t[seen] - ts[hi[seen] - 1]
    large, net = _large_shares(t, ts, volume, sign)
    if np.any(sign == 0):
        known = sign != 0
        _, net = _large_shares(t, ts[known], volume[known], sign[known])
    out.update(order_arrival_60s=_ratio(nb - ns, nb + ns),
               cancel_ratio_60s=_ratio(cancels, cancels + nb + ns),
               signed_cancel_imb_60s=_ratio(bid_cancel - ask_cancel, bid_cancel + ask_cancel),
               sweep_vol_ratio_60s=_ratio(_sum(sweep_volume, lo, hi), total_volume),
               signed_sweep_imb_60s=_ratio(_sum(sweep_volume * sign, lo, hi), total_volume),
               avg_trade_size_60s=_ratio(total_volume, count),
               n_trades_60s=count.astype(float), trade_gap_ms=gap,
               large_trade_share_60s=large, large_trade_net_share_60s=net,
               buy_vol_60s=buy, sell_vol_60s=sell,
               book_event_intensity_60s=(count + nb + ns + cancels) / 60)
    return out


def _cross_etf_factors(frames):
    """Attach peer benchmarks to timestamp-sorted, deduplicated instrument frames."""
    market = ("mkt_ret_60s", "mkt_ret_300s", "mkt_ofi_60s")
    relative = ("rel_ret_60s", "rel_ret_300s")
    outputs = [{name: np.full(frame.height, np.nan) for name in (*market, *relative)}
               for frame in frames]
    if len(frames) > 1:
        times = [frame["ts_ms"].to_numpy() for frame in frames]
        splits = [t.searchsorted(PM_START) for t in times]
        for afternoon in (False, True):
            halves = [slice(split, None) if afternoon else slice(None, split) for split in splits]
            grid = np.unique(np.concatenate([t[h] for t, h in zip(times, halves)]))
            totals = np.zeros((3, len(grid)))
            counts = np.zeros(totals.shape, dtype=np.int32)
            peers = []
            for frame, t, h, output in zip(frames, times, halves, outputs):
                t = t[h]
                if not len(t):
                    continue
                mid = frame["mid_px"].to_numpy()[h]
                values = np.full((3, len(t) + 1), np.nan)
                for i, window in enumerate((60_000, 300_000)):
                    prev = t.searchsorted(t - window, side="right") - 1
                    valid = prev >= 0
                    values[i, :-1][valid] = np.log(mid[valid] / mid[prev[valid]])
                values[2, :-1] = frame["ofi_60s"].to_numpy()[h]
                rows = grid.searchsorted(t)
                # -1 selects the trailing NaN until this peer's first observation.
                latest = np.full(len(grid), -1, dtype=np.intp)
                latest[rows] = np.arange(len(t))
                aligned = values[:, np.maximum.accumulate(latest)]
                finite = np.isfinite(aligned)
                totals += np.where(finite, aligned, 0)
                counts += finite
                peers.append((output, h, rows, values[:, :-1]))
            for output, h, rows, own in peers:
                finite = np.isfinite(own)
                means = _ratio(totals[:, rows] - np.where(finite, own, 0), counts[:, rows] - finite)
                for name, mean in zip(market, means):
                    output[name][h] = mean
                for i, name in enumerate(relative):
                    output[name][h] = own[i] - means[i]
    return [frame.with_columns(pl.Series(name, a) for name, a in output.items())
            for frame, output in zip(frames, outputs)]


def _labels(out, horizons):
    t = out["ts_ms"]
    for h in horizons:
        target = t.searchsorted(t + h * 1000)
        idx = np.minimum(target, len(t) - 1)
        valid = (target < len(t)) & ((t < PM_START) == (t[idx] < PM_START))
        for key in ("mid", "last"):
            px = out[key + "_px"]
            out[f"fwd_{key}_ret_{h}s"] = np.where(valid, px[idx] / px - 1, np.nan)


def build_day_parquet(day_dir: Path, out_root: Path, *, instruments=None, top_n=15,
                      min_rows: int = 4000,
                      horizons=HORIZONS, overwrite=False, universe: str = "all",
                      index_weight_csv: Path | None = None, instrument_etf_csv: Path | None = None,
                      pcf_components_parquet: Path | None = None, pcf_cash_parquet: Path | None = None,
                      reference_day_dir: Path | None = None,
                      allow_same_day_discovery: bool = False) -> Path:
    day_dir, out_root = Path(day_dir).resolve(), Path(out_root).resolve()
    date = day_dir.name
    output = out_root / "parquet" / f"dt={date}" / "factors.parquet"
    source_root = day_dir.parent.parent if day_dir.parent.name == date[:6] else day_dir.parent
    if output.resolve().is_relative_to(source_root):
        raise ValueError("output overlaps the read-only source tree")
    meta_path = convert_meta_path(output)
    sources = None
    has_csv = index_weight_csv is not None and instrument_etf_csv is not None
    if has_csv:
        sources = [[str(p.resolve()), p.stat().st_mtime_ns]
                   for p in map(Path, (index_weight_csv, instrument_etf_csv))]
    if (pcf_components_parquet is None) != (pcf_cash_parquet is None):
        raise ValueError("both PCF parquet paths are required")
    if pcf_components_parquet is not None:
        sources = {"index_csv": sources, "pcf": [[str(p.resolve()), p.stat().st_mtime_ns]
                   for p in map(Path, (pcf_components_parquet, pcf_cash_parquet))]}

    def reusable():
        if overwrite or not output.is_file() or not meta_path.is_file():
            return False
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return (meta.get("schema_version") == 2 and meta.get("universe") == universe
                and meta.get("synthetic_sources") == sources)

    if reusable():
        return output
    horizons = tuple(horizons)
    if not horizons or any(h <= 0 for h in horizons):
        raise ValueError("horizons must be positive seconds")
    universe_selection_mode = "explicit_instruments"
    universe_reference_date = None
    if instruments is None:
        ref_dir = Path(reference_day_dir).resolve() if reference_day_dir is not None else find_previous_day_dir(source_root, date)
        if ref_dir is not None:
            if ref_dir.name >= date:
                raise ValueError(f"reference_day_dir ({ref_dir.name}) must be strictly earlier than target date ({date})")
            codes = discover_liquid_etfs(ref_dir, top_n=top_n, min_rows=min_rows, universe=universe)
            universe_selection_mode = "ex_ante_prev_day"
            universe_reference_date = ref_dir.name
        elif allow_same_day_discovery:
            codes = discover_liquid_etfs(day_dir, top_n=top_n, min_rows=min_rows, universe=universe)
            universe_selection_mode = "same_day_fallback"
            universe_reference_date = date
        else:
            raise ValueError(
                f"automatic ETF discovery for {date} requires a strictly earlier T-1 day "
                "(pass instruments=, reference_day_dir=, or allow_same_day_discovery=True)"
            )
    else:
        codes = _select_universe(instruments, universe)
    columns = ["price", "iopv", "acc_volume", "total_bid_volume", "total_ask_volume",
               "open", "high", "low", "pre_close"]
    columns += [f"{side}_{field}_{k}" for side in ("bid", "ask")
                for field in ("price", "volume") for k in range(1, 6)]
    quotes = _load(day_dir, "quote", codes, columns, optional=("avg_bid_price", "avg_ask_price"))
    if quotes.is_empty():
        raise ValueError(f"no selected continuous-session quotes for {date}")
    orders = _load(day_dir, "order", codes, ["order_type", "order_code"], optional=("volume",))
    trades = _load(day_dir, "trade", codes, ["trade_code", "bs_flag", "price", "volume",
                                             "bid_order_id", "ask_order_id"])
    frames = []
    for q in quotes.partition_by("instrument"):
        code = q["instrument"][0]
        sse = code.startswith(SSE_PREFIXES)
        q = q.unique("ts_ms", keep="last", maintain_order=True)
        out = _snapshot_factors(q, sse)
        match = pl.col("instrument") == code
        out.update(_flow_factors(out["ts_ms"], orders.filter(match), trades.filter(match), sse, out["mid_px"]))
        _labels(out, horizons)
        frames.append(pl.DataFrame(out).with_columns(pl.lit(date).alias("date"),
                      pl.lit("sse" if sse else "szse").alias("exchange"),
                      pl.lit(code).alias("instrument"), pl.lit(0, dtype=pl.Int32).alias("channel")))
    mapping, baskets, nav_anchors = {}, {}, {}
    if pcf_components_parquet is not None:
        members = _pcf_members(pcf_components_parquet, date, codes)
        closes = _load_pre_close_map(day_dir, members["stock6"].unique())
        mapping, baskets, nav_anchors = _pcf_baskets(members, pcf_cash_parquet, date, codes, closes)
    uncovered = [code for code in codes if code not in mapping]
    if has_csv and uncovered:
        indices, weights = load_etf_weights_for_date(date, uncovered, index_weight_csv, instrument_etf_csv)
        mapping.update({inst: f"index:{index}" for inst, index in indices.items()})
        baskets.update({f"index:{index}": stocks for index, stocks in weights.items()})
    frames = _compute_synthetic_iopv(day_dir, frames, mapping, baskets, nav_anchors=nav_anchors)
    panel = pl.concat(_cross_etf_factors(frames)).select(*BASE_COLUMNS, *DEFAULT_FACTORS,
                                      pl.exclude(*BASE_COLUMNS, *DEFAULT_FACTORS))
    output.parent.mkdir(parents=True, exist_ok=True)
    present = sorted(panel["instrument"].unique())
    meta = dict(schema_version=2, date=date, source="etfbacktest_parquet", n_rows=panel.height,
                instruments=present, horizons=horizons, universe=universe,
                universe_selection_mode=universe_selection_mode,
                universe_reference_date=universe_reference_date,
                t0_instruments=[code for code in present if is_t0_etf(code)])
    if sources is not None:
        meta["synthetic_sources"] = sources
    # Stage both files on the destination volume. Serialize publication across writers.
    with TemporaryDirectory(dir=output.parent) as tmp:
        parquet = Path(tmp) / "factors.parquet.tmp"
        sidecar = Path(tmp) / "meta.json"
        panel.write_parquet(parquet)
        sidecar.write_text(json.dumps(meta), encoding="utf-8")
        lock = output.with_suffix(".lock")
        publication_lock = lock.open("x")
        try:
            with publication_lock:
                if not reusable():
                    meta_path.unlink(missing_ok=True)
                    parquet.replace(output)
                    sidecar.replace(meta_path)
        finally:
            lock.unlink()
    return output


ingest_day = build_day_parquet


def ingest_range(src_root: Path, out_root: Path, *, dates=None, index_weight_csv: Path | None = None,
                 instrument_etf_csv: Path | None = None, pcf_components_parquet: Path | None = None,
                 pcf_cash_parquet: Path | None = None, **day_options) -> list[Path]:
    root = Path(src_root).resolve()
    if Path(out_root).resolve().is_relative_to(root):
        raise ValueError("out-root must be outside the read-only source tree")
    days = _discover_source_days(root)
    ordered_all = sorted(days)
    requested = expand_date_spec(dates) if isinstance(dates, str) else dates
    targets = [d for d in (ordered_all if requested is None else requested) if d in days]
    paths = []
    for d in targets:
        opts = dict(day_options)
        if opts.get("instruments") is None and opts.get("reference_day_dir") is None:
            earlier = [x for x in ordered_all if x < d]
            if earlier:
                opts["reference_day_dir"] = days[earlier[-1]]
        paths.append(ingest_day(days[d], out_root, index_weight_csv=index_weight_csv,
                                instrument_etf_csv=instrument_etf_csv, pcf_components_parquet=pcf_components_parquet,
                                pcf_cash_parquet=pcf_cash_parquet, **opts))
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--dates", help="YYYYMMDD[,YYYYMMDD|A..B]")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--instruments")
    group.add_argument("--top-n", type=int, default=15)
    parser.add_argument("--universe", choices=("all", "t0", "t1"), default="all")
    parser.add_argument("--horizons", default="15,30,60,300,900")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--index-weight-csv", type=Path)
    parser.add_argument("--instrument-etf-csv", type=Path)
    parser.add_argument("--pcf-components-parquet", type=Path)
    parser.add_argument("--pcf-cash-parquet", type=Path)
    args = parser.parse_args(argv)
    root = args.src_root.resolve()
    if args.out_root.resolve().is_relative_to(root):
        parser.error("out-root must be outside the read-only source tree")
    paths = ingest_range(root, args.out_root, dates=args.dates,
                         instruments=args.instruments.split(",") if args.instruments else None,
                         top_n=args.top_n, horizons=tuple(map(int, args.horizons.split(","))),
                         overwrite=args.overwrite, universe=args.universe,
                         index_weight_csv=args.index_weight_csv, instrument_etf_csv=args.instrument_etf_csv,
                         pcf_components_parquet=args.pcf_components_parquet, pcf_cash_parquet=args.pcf_cash_parquet)
    if not paths:
        parser.error("no source days match the selection")
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
