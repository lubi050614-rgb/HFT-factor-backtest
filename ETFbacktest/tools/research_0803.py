"""Capped, single-day 512200 pilot on the SSD. No search or OOS reads."""

from datetime import datetime
from decimal import Decimal as D
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from hft_platform.arb.pcf import PCFSnapshot, PCFComponent, SubstituteFlag, symbol_exchange, to_wind_code
from hft_platform.arb.research import LIMITS, CST, GRID, trailing_dc
from prepare_arb_basket import _extract
from prepare_research_day import fit_lag

NAS = Path("/mnt/nas/bdeng/hft")
SOURCE = NAS / "experiments/20261218_implied_dc/out"
RAW = Path("/mnt/nas/tickparquet2/2026/20260803")
ETF = "512200.SH"
INDEX = "931775.INDX"
DAY = "2026-08-03"
ROOT = Path("data/arb_baskets") / ETF
FOLDER = ROOT / "20260803"


def dump(path, obj):
    path.write_text(json.dumps(obj, default=str, allow_nan=False), encoding="utf8")


def release(day):
    stamp = day.replace("-", "")
    if not "20260701" <= stamp <= "20260805":
        raise ValueError(day)
    folder = NAS / "data/etf_pcf/releases" / stamp
    def read(kind):
        return pq.read_table(folder / f"{stamp}_{kind}.parquet",
                             filters=[("fund_code", "=", ETF), ("trade_date", "=", int(stamp))]).to_pylist()
    info, = read("INFO")
    rows = read("COMPONENT")
    if len(rows) != info["component_quantity"] or any(r["cash_substitution_flag"] not in (1, 2) for r in rows):
        raise ValueError(f"Review {day} PCF flags")
    components = tuple(PCFComponent(
        r["security_code"], symbol_exchange(r["security_code"]), int(r["quantity"]),
        SubstituteFlag.ALLOW if r["cash_substitution_flag"] == 1 else SubstituteFlag.MUST,
        r["underlying_security_market"] == "102",
        D(str(r["creation_premium_rate"] or 0)),
        *([D(str(r["substitution_cash_amount"]))] * 2 if r["cash_substitution_flag"] == 2 else [D(0)] * 2),
        limit_ratio=D(".20") if r["security_code"].startswith(
            ("300", "301", "688")) else D(".10")) for r in rows)
    if any(c.is_cross_market != (c.exchange == "SZSE") for c in components):
        raise ValueError("PCF market conflict")
    pcf = PCFSnapshot(ETF, "SSE", day, int(info["creation_redemption_unit"]),
                      D(str(info["estimated_cash_component"])), D(str(info["previous_cash_component"])),
                      D(str(info["max_cash_ratio"])), D(str(info["previous_nav_per_creation_redemption_unit"])),
                      components, pre_date=str(info["previous_trade_date"]))
    return pcf, info


def extract():
    FOLDER.mkdir(parents=True, exist_ok=True)
    pcf, _ = release(DAY)
    for name in ("quote", "order", "trade"):
        for group, symbols in ([("basket_quotes", set(pcf.all_symbols()))] if name == "quote" else
                               [(f"etf_{name}", {ETF}), (f"stock_{name}", set(pcf.component_map()))]):
            count, seen = _extract(RAW / f"{name}.parquet", FOLDER / f"{group}.parquet", symbols)
            print(group, count, len(seen), flush=True)
            if symbols != seen:
                raise ValueError(symbols - seen)


def buybacks(pcf):
    """T+1 marks, exposed only to the T+2 opening settlement callback."""
    local = {c.symbol for c in pcf.components if not c.is_cross_market}
    cache = NAS / "experiments/20261215_pcf_cash/out/cache/prices_rq.parquet"
    px = pq.read_table(cache, filters=[("date", "=", 20260804), ("code", "in", sorted(local))])
    div = {r["code"]: D(str(r["prevday_close"])) - D(str(r["prev_close"])) for r in px.to_pylist()}
    if {s: v for s, v in div.items() if v} != {"600675.SH": D(".01")}:
        raise ValueError("Review ex-date adjustment")
    records = []
    source = Path("/mnt/nas/data/riceQuant/whole_history/stock_bar_1d/2026.csv")
    with source.open("rb") as f:
        names = next(csv.reader([f.readline().decode("utf-8-sig")]))
        while prefix := f.read(10):
            if prefix > b"2026-08-04":
                break
            tail = f.readline()
            if prefix != b"2026-08-04":
                continue
            row = dict(zip(names, next(csv.reader([(prefix + tail).decode()]))))
            symbol = to_wind_code(row["order_book_id"])
            if symbol not in local:
                continue
            volume = int(D(row["volume"]))
            if volume <= 0:
                raise ValueError("Review suspension " + symbol)
            records.append(dict(symbol=symbol, trade_date="2026-08-04", close=row["close"],
                                volume=volume, suspended=False, dividend_per_share=div[symbol],
                                vwap=D(row["total_turnover"]) / volume))
    if len(records) != len(local) or {r["symbol"] for r in records} != local:
        raise ValueError("Missing or duplicate local bars")
    dump(ROOT / "20260805/buyback.json", records)


def prepare():
    prices = {}
    for month in ("202607", "202608"):
        table = pq.read_table(SOURCE / "idx1m" / f"{month}.parquet",
                              filters=[("order_book_id", "=", INDEX), ("trade_date", "<=", DAY)])
        for row in sorted(table.to_pylist(), key=lambda r: r["datetime"]):
            prices.setdefault(row["trade_date"], []).append(row)
    days = sorted(prices)
    if days[-1] != DAY or len(days) != 24:
        raise ValueError("Unexpected index calendar")
    history, paths, published = [], [], {}
    for day in days:
        pcf, info = release(day)
        published[day] = pcf
        if day == days[0]:
            continue
        prev = published[pcf.pre_date]
        if prev.unit_shares == pcf.unit_shares:
            dc = (pcf.actual_cash_component - prev.est_cash_component) * 10000 / prev.nav_per_basket
            history.append(dict(trade_date=pcf.pre_date, published=day, dc_bp=str(dc)))
        minutes = prices[day]
        if len(minutes) != 240 or prices[pcf.pre_date][-1]["datetime"][11:] != "15:00:00":
            raise ValueError(day)
        returns = np.array([r["close"] for r in minutes]) / prices[pcf.pre_date][-1]["close"] - 1
        if day == DAY:
            break
        # Recreate lag paths from July minute marks and same-day PCF quantities.
        # Never use the old globally filtered "implied" panel or its fitted lag.
        stamp = day.replace("-", "")
        with np.load(SOURCE / "px1m_lag" / f"day_{stamp}.npz", allow_pickle=False) as z:
            positions = {s: i for i, s in enumerate(z["codes"])}
            variable = [c for c in pcf.components if c.substitute_flag == SubstituteFlag.ALLOW]
            ids = [positions[c.symbol] for c in variable]
            px = z["px"][:, ids, 1:241].astype(float)
            basket = np.einsum("ijk,j->ik", px, [c.shares for c in variable])
            basket += float(sum(c.fixed_create_cash for c in pcf.components))
            bp = (1 + returns - (basket + float(pcf.est_cash_component)) / float(pcf.nav_per_basket)) * 10000
            paths.append(dict(trade_date=day, etf_symbol=ETF, index=INDEX,
                              implied_bp_by_lag_ns={str(int(s)*10**9): [x if np.isfinite(x) else None for x in v]
                                                   for s, v in zip(z["lags"], bp)}))
    lag, cutoff, scores = fit_lag(paths, INDEX, DAY)
    div, = pq.read_table(NAS / "experiments/20261218_nav_index/out/dividend.parquet",
                         filters=[("T", "=", 20260803), ("fund_code", "=", ETF)]).to_pylist()
    if div["underlying_order_book_id"] != INDEX or div["div_bk"] != 0 or div["n_bonus"] or div["n_div"]:
        raise ValueError("Review index/dividend assumptions")
    bars = []
    for row, ret in zip(minutes, returns):
        when = datetime.fromisoformat(row["datetime"]).replace(tzinfo=CST)
        if when.strftime("%H:%M") > "14:57":
            continue
        end = int(when.timestamp()) * 10**9
        bars.append(dict(end_ns=end, visible_ns=end + GRID, index_return=ret, dividend_bp=0))
    limits = {k: info[k] for k in ("allow_creation", "allow_redemption")}
    for k in LIMITS:
        for key in (k, k + "_per_account"):
            v = info[key]
            if v is not None and v != int(v):
                raise ValueError(key)
            limits[key] = None if v is None else int(v)
    history = history[-20:]
    data = dict(trade_date=DAY, etf_symbol=ETF, history=history, pcf_limits=limits, bars=bars,
                lag_ns=lag, fit_through=cutoff, index=INDEX, lag_mse=scores)
    print("lag_ns", lag, "scores", scores, "trail", trailing_dc(history, DAY), flush=True)
    FOLDER.mkdir(parents=True, exist_ok=True)
    dump(FOLDER / "research.json", data)
    dump(FOLDER / "pcf.json", pcf.to_dict())
    clearing = ["2026-08-04", "2026-08-05"]
    for day in clearing:
        folder = ROOT / day.replace("-", "")
        folder.mkdir(exist_ok=True)
        later, _ = release(day)
        dump(folder / "pcf.json", later.to_dict())
    pq.write_table(pa.table({"trade_date": [DAY, *clearing]}), ROOT / "calendar.parquet")
    buybacks(pcf)
    cfg = yaml.safe_load(Path("configs/research_cells.yaml").read_text())
    cfg["data"].update(trading_calendar_path=f"../{ROOT}/calendar.parquet", settlement_dates=clearing)
    cfg["strategy"]["params"]["settlement_mode"] = "scenario"
    cfg["output"]["check_iopv"] = False
    Path("configs/rv_hybrid.yaml").write_text(yaml.safe_dump(cfg))
    cfg["data"]["stream_all_l3"] = True
    cfg["run_name"] = "research_cells_net20_full_l3"
    Path("configs/rv_full.yaml").write_text(yaml.safe_dump(cfg))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true")
    if parser.parse_args().extract:
        extract()
    prepare()
