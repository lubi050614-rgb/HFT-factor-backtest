"""Stream an ETF's daily quote and L3 subset into OUT/ETF/YYYYMMDD."""

import argparse
from bisect import bisect_left
from datetime import date
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from hft_platform.arb import load_pcf
from hft_platform.exchanges import SSE_ETF_PREFIXES


def _extract(source: Path, target: Path, symbols: set[str]) -> tuple[int, set[str]]:
    aliases = {s[:-2] + "SZ": s for s in symbols
               if s.endswith(".SH") and s.startswith(SSE_ETF_PREFIXES) and s[:-2] + "SZ" not in symbols}
    codes = sorted(symbols | aliases.keys())
    found = set()
    count = 0
    with pq.ParquetFile(source) as reader:
        schema = reader.schema_arrow
        index = reader.schema.names.index("wind_code")
        dtype = schema.field("wind_code").type
        values = pa.array(codes, type=dtype.value_type if pa.types.is_dictionary(dtype) else dtype)
        with pq.ParquetWriter(target, schema, compression="zstd") as writer:
            for group in range(reader.num_row_groups):
                stats = reader.metadata.row_group(group).column(index).statistics
                if stats and stats.has_min_max:
                    first = bisect_left(codes, stats.min)
                    if first == len(codes) or codes[first] > stats.max:
                        continue
                # A single raw row group can contain a million wide snapshots.
                for batch in reader.iter_batches(batch_size=32768, row_groups=[group], use_threads=False):
                    mask = pc.is_in(batch.column("wind_code"), value_set=values)
                    selected = batch.filter(mask)
                    if selected.num_rows:
                        writer.write_batch(selected)
                        count += selected.num_rows
                        found.update(pc.unique(selected.column("wind_code")).to_pylist())
    if any(alias in found and canonical in found for alias, canonical in aliases.items()):
        raise ValueError("Ambiguous SSE ETF aliases in one raw tape")
    return count, {aliases.get(s, s) for s in found}


def _top_stocks(pcf, quotes, n):
    if not n:
        return []
    shares = {c.symbol: c.shares for c in pcf.components if c.shares and c.symbol != "159900"}
    closes = {}
    with pq.ParquetFile(quotes) as reader:
        if "pre_close" in reader.schema_arrow.names:
            for batch in reader.iter_batches(columns=["wind_code", "pre_close"]):
                for symbol, price in zip(*[column.to_pylist() for column in batch.columns]):
                    if symbol in shares and price and price > 0:
                        closes.setdefault(symbol, price)
                if len(closes) == len(shares):
                    break
    # Keep weights comparable when some components have no reference price.
    if len(closes) != len(shares):
        closes.clear()
    return sorted(shares, key=lambda s: (-shares[s] * closes.get(s, 1), s))[:n]


def prepare_basket_day(etf: str, trade_date: str, raw_root: Path | str,
                       pcf_dir: Path | str = "data/pcf", meta_dir: Path | str | None = "data/meta",
                       out_dir: Path | str = "data/arb_baskets", include_l3_etf: bool = True,
                       include_l3_stocks: bool = False, l3_top_n: int = 0) -> dict:
    """Return the manifest. The result directory is out_dir / Wind code / YYYYMMDD."""
    if l3_top_n < 0:
        raise ValueError("Expected nonnegative l3_top_n")
    day = date.fromisoformat(trade_date)
    compact = day.strftime("%Y%m%d")
    pcf_dir = Path(pcf_dir)
    meta = Path(meta_dir) / f"instrument_stock_{day.year}.parquet" if meta_dir else None
    pcf = load_pcf(
        etf, day.isoformat(), pcf_dir / f"etf_cash_components_{day.year}.parquet",
        pcf_dir / f"etf_components_{day.year}.parquet", meta if meta and meta.exists() else None,
    )
    symbols = set(pcf.all_symbols())
    stocks = symbols - {pcf.etf_symbol}
    raw = Path(raw_root) / compact
    output = Path(out_dir) / pcf.etf_symbol / compact
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        quote_rows, found = _extract(raw / "quote.parquet", stage / "basket_quotes.parquet", symbols)
        counts = {"quote": quote_rows}
        selected = _top_stocks(pcf, stage / "basket_quotes.parquet", l3_top_n)
        if include_l3_etf or include_l3_stocks:
            l3 = symbols if include_l3_stocks else {pcf.etf_symbol}
            for kind in ("order", "trade"):
                counts[kind], _ = _extract(raw / f"{kind}.parquet", stage / f"etf_{kind}.parquet", l3)
        if selected:
            for kind in ("order", "trade"):
                counts[f"stock_{kind}"], _ = _extract(
                    raw / f"{kind}.parquet", stage / f"stock_{kind}.parquet", set(selected),
                )
        missing = sorted(stocks - found)
        manifest = {
            "trade_date": pcf.trade_date, "etf_symbol": pcf.etf_symbol,
            "component_count": len(stocks), "covered_components": len(stocks & found),
            "component_coverage": len(stocks & found) / len(stocks) if stocks else 1.0,
            "missing_quote_symbols": missing, "etf_quote_present": pcf.etf_symbol in found,
            "row_counts": counts, "include_l3_etf": include_l3_etf or include_l3_stocks,
            "include_l3_stocks": include_l3_stocks or bool(selected),
            "l3_stock_symbols": selected or (sorted(stocks) if include_l3_stocks else []),
        }
        for name, data in (("pcf", pcf.to_dict()), ("manifest", manifest)):
            (stage / f"{name}.json").write_text(
                json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8",
            )
        for file in stage.glob("*.parquet"):
            file.replace(output / file.name)
        # A quotes-only rerun must not advertise old L3 data through stale files.
        if (output / "manifest.json").is_file():
            for key, prefix in (("order", "etf"), ("stock_order", "stock")):
                if key not in counts:
                    for kind in ("order", "trade"):
                        (output / f"{prefix}_{kind}.parquet").unlink(missing_ok=True)
        (stage / "pcf.json").replace(output / "pcf.json")
        (stage / "manifest.json").replace(output / "manifest.json")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--etf", required=True)
    parser.add_argument("--dates", nargs="+", required=True)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--pcf-dir", type=Path, default=Path("data/pcf"))
    parser.add_argument("--meta-dir", type=Path, default=Path("data/meta"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/arb_baskets"))
    parser.add_argument("--include-l3-etf", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-l3-stocks", action="store_true")
    parser.add_argument("--l3-top-n", type=int, default=0,
                        help="Extract separate order/trade files for the N largest PCF stocks")
    args = parser.parse_args()
    for day in args.dates:
        manifest = prepare_basket_day(
            args.etf, day, args.raw_root, args.pcf_dir, args.meta_dir, args.out_dir,
            args.include_l3_etf, args.include_l3_stocks, args.l3_top_n,
        )
        print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
