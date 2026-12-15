"""Read one published ETF basket, retaining its amounts in Decimal."""

from dataclasses import asdict, dataclass
from datetime import date, datetime
from decimal import Decimal, ROUND_HALF_UP
from enum import Enum
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from hft_platform.ledger import dec


def _convert(code: str, suffixes: dict[str, str]) -> str:
    code = code.strip().upper()
    base, dot, suffix = code.rpartition(".")
    return base + dot + suffixes.get(suffix, suffix) if dot else code


def to_wind_code(code: str) -> str:
    return _convert(code, {"XSHE": "SZ", "XSHG": "SH"})


def to_rq_code(code: str) -> str:
    return _convert(code, {"SZ": "XSHE", "SH": "XSHG"})


def symbol_exchange(code: str) -> str:
    suffix = to_wind_code(code).partition(".")[2]
    return {"SZ": "SZSE", "SH": "SSE"}.get(suffix, "")


def infer_price_limit_ratio(symbol: str, board_type: str = "", special_type: str = "",
                            trade_date: date | None = None) -> Decimal:
    board = (board_type or "").upper()
    symbol = symbol.upper()
    if (special_type or "").upper() in {"ST", "*ST", "STARST", "SST", "S*ST"}:
        if symbol_exchange(symbol) == "SZSE" and trade_date:
            if symbol.startswith(("300", "301")) and trade_date >= date(2020,8,24):
                return Decimal(".20")
            if trade_date >= date(2026,7,6):
                return Decimal(".10")
        return Decimal("0.05")
    if symbol.startswith(("300", "301", "688", "689")) or any(
        s in board for s in ("CHINEXT", "GEM", "STAR", "KSH", "创业", "科创")
    ):
        return Decimal("0.20")
    if (symbol.endswith((".BJ", ".BJSE", ".XBSE")) or symbol.startswith(("4", "8", "920"))
            or any(s in board for s in ("BJS", "BSE", "BEIJING", "北交"))):
        return Decimal("0.30")
    return Decimal("0.10")


def calc_price_limits(pre_close: Decimal, limit_ratio: Decimal,
                      tick: Decimal = Decimal("0.01")) -> tuple[Decimal, Decimal]:
    def rounded(ratio):
        return (pre_close * ratio / tick).to_integral_value(rounding=ROUND_HALF_UP) * tick

    return rounded(1 - limit_ratio), rounded(1 + limit_ratio)


class SubstituteFlag(str, Enum):
    ALLOW = "ALLOW"
    MUST = "MUST"
    FORBID = "FORBID"


def _flag(value: str) -> SubstituteFlag:
    name = value.strip().upper().replace("-", "_").replace(" ", "_")
    if "退补" in name or name in {
        "允许", "允许现金替代", "ALLOW", "ALLOWED", "OPTIONAL", "REFUND",
        "REFUNDABLE", "REFUND_AND_SUPPLEMENT", "SZ_REFUND", "SH_REFUND",
    }:
        return SubstituteFlag.ALLOW
    if name in {"必须", "必须现金替代", "MUST", "MANDATORY", "REQUIRED", "COMPULSORY"}:
        return SubstituteFlag.MUST
    if name in {"禁止", "禁止现金替代", "FORBID", "FORBIDDEN", "PROHIBITED", "NOT_ALLOWED"}:
        return SubstituteFlag.FORBID
    raise ValueError(f"Unknown cash_substitute {value!r}")


def _amount(value) -> Decimal:
    number = dec(value) if value is not None else Decimal(0)
    return Decimal(0) if number.is_nan() else number


@dataclass(frozen=True)
class PCFComponent:
    symbol: str
    exchange: str
    shares: int
    substitute_flag: SubstituteFlag
    is_cross_market: bool
    premium_ratio: Decimal = Decimal(0)
    fixed_create_cash: Decimal = Decimal(0)
    fixed_redeem_cash: Decimal = Decimal(0)
    limit_ratio: Decimal = Decimal("0.10")

    def __post_init__(self):
        if self.shares < 0:
            raise ValueError("Negative component shares")

    def to_dict(self) -> dict:
        data = asdict(self)
        data["substitute_flag"] = self.substitute_flag.value
        return {k: str(v) if isinstance(v, Decimal) else v for k, v in data.items()}

    @classmethod
    def from_dict(cls, data: dict) -> "PCFComponent":
        fields = dict(data)
        fields["substitute_flag"] = SubstituteFlag(fields["substitute_flag"])
        for key in ("premium_ratio", "fixed_create_cash", "fixed_redeem_cash", "limit_ratio"):
            if key in fields:
                fields[key] = dec(fields[key])
        return cls(**fields)


_SUMMARY_AMOUNTS = ("cash_substitute_proportion", "fixed_cash_substitute", "redeem_cash_substitute")


@dataclass(frozen=True)
class PCFSnapshot:
    """One published PCF. Actual cash and NAV refer to pre_date, never trade_date."""

    etf_symbol: str
    etf_exchange: str
    trade_date: str
    unit_shares: int
    est_cash_component: Decimal
    actual_cash_component: Decimal | None
    max_cash_ratio: Decimal
    nav_per_basket: Decimal
    components: tuple[PCFComponent, ...]
    summary_cash_row: dict | None = None
    pre_date: str | None = None
    channel: str = "exchange"

    def __post_init__(self):
        if self.unit_shares <= 0 or len(self.component_map()) != len(self.components):
            raise ValueError("Invalid basket unit or duplicate PCF component")
        object.__setattr__(self, "trade_date", date.fromisoformat(self.trade_date).isoformat())
        if not self.channel or not self.est_cash_component.is_finite():
            raise ValueError("Missing channel or cash estimate")
        if self.pre_date is not None:
            previous = date.fromisoformat(self.pre_date)
            if previous >= date.fromisoformat(self.trade_date):
                raise ValueError("PCF pre_date must precede its publication")
            object.__setattr__(self, "pre_date", previous.isoformat())
        if self.actual_cash_component is not None and not self.actual_cash_component.is_finite():
            raise ValueError("Invalid published cash component")

    def component_map(self) -> dict[str, PCFComponent]:
        return {c.symbol: c for c in self.components}

    def all_symbols(self) -> list[str]:
        return [self.etf_symbol, *(c.symbol for c in self.components if c.symbol != "159900")]

    def is_cross_market_etf(self) -> bool:
        return any(c.is_cross_market for c in self.components)

    def to_dict(self) -> dict:
        data = vars(self).copy()
        data["components"] = [c.to_dict() for c in self.components]
        if self.summary_cash_row is not None:
            data["summary_cash_row"] = {
                k: str(v) if isinstance(v, Decimal) else v for k, v in self.summary_cash_row.items()
            }
        return {k: str(v) if isinstance(v, Decimal) else v for k, v in data.items()}

    @classmethod
    def from_dict(cls, data: dict) -> "PCFSnapshot":
        fields = dict(data)
        fields["components"] = tuple(PCFComponent.from_dict(c) for c in data["components"])
        for key in ("est_cash_component", "max_cash_ratio", "nav_per_basket"):
            fields[key] = dec(fields[key])
        actual = fields.get("actual_cash_component")
        fields["actual_cash_component"] = dec(actual) if actual is not None else None
        if fields.get("summary_cash_row") is not None:
            fields["summary_cash_row"] = {
                k: dec(v) if k in _SUMMARY_AMOUNTS and v is not None else v
                for k, v in fields["summary_cash_row"].items()
            }
        return cls(**fields)


def _read_day(path, rq_code, day, columns):
    dtype = pq.read_schema(path).field("trade_date").type
    key = day if pa.types.is_date(dtype) else day.isoformat()
    if pa.types.is_timestamp(dtype):
        key = datetime.combine(day, datetime.min.time())
    return pq.read_table(
        path, columns=columns, filters=[("trade_date", "=", key), ("order_book_id", "=", rq_code)],
        pre_buffer=False,
    ).to_pylist()


def load_pcf(etf_symbol: str, trade_date: str, cash_path: Path | str, comp_path: Path | str,
             stock_meta_path: Path | str | None = None) -> PCFSnapshot:
    day = date.fromisoformat(trade_date)
    rq = to_rq_code(etf_symbol)
    exchange = symbol_exchange(rq)
    columns = [
        "unit_subscribe_redeem", "est_cash_component", "cash_component", "max_cash_ratio",
        "nav_per_basket",
    ]
    schema = pq.read_schema(cash_path)
    columns.extend(k for k in ("date", "pre_date") if k in schema.names)
    cash = _read_day(cash_path, rq, day, columns)
    if len(cash) != 1:
        raise ValueError(f"Expected one cash row for {rq} on {day}, found {len(cash)}")
    rows = _read_day(comp_path, rq, day, [
        "stock_code", "stock_amount", "cash_substitute", *_SUMMARY_AMOUNTS,
    ])
    if not rows:
        raise ValueError(f"No components for {rq} on {day}")

    summary = None
    stocks = []
    for row in rows:
        if row["stock_code"] == "159900":
            if summary is not None:
                raise ValueError("Duplicate PCF summary row")
            summary = row.copy()
            for key in _SUMMARY_AMOUNTS:
                raw = row[key]
                summary[key] = dec(raw) if raw is not None and dec(raw).is_finite() else None
        else:
            stocks.append(row)
    # The Shenzhen aggregate replaces details only in a summary-only file.
    if not stocks:
        if any(summary[k] is None for k in ("fixed_cash_substitute","redeem_cash_substitute")):
            raise ValueError("Incomplete summary-only cash amounts")
        stocks.append(summary)

    meta = {}
    if stock_meta_path is not None:
        codes = [to_rq_code(r["stock_code"]) for r in stocks]
        table = pq.read_table(stock_meta_path, columns=["order_book_id", "board_type", "special_type"],
                              filters=[("order_book_id", "in", codes)])
        meta = {r["order_book_id"]: r for r in table.to_pylist()}

    components = []
    for row in stocks:
        symbol = to_wind_code(row["stock_code"])
        market = symbol_exchange(symbol)
        info = meta.get(to_rq_code(symbol), {})
        components.append(PCFComponent(
            symbol, market, int(row["stock_amount"]), _flag(row["cash_substitute"]),
            bool(market and market != exchange),
            *(_amount(row[k]) for k in _SUMMARY_AMOUNTS),
            infer_price_limit_ratio(symbol, info.get("board_type"), info.get("special_type"), day),
        ))
    header = cash[0]
    if "date" in header and date.fromisoformat(str(header["date"])[:10]) != day:
        raise ValueError("PCF publication date mismatch")
    previous = header.get("pre_date")
    actual = header["cash_component"]
    if actual is not None:
        actual = dec(actual)
        if actual.is_nan():
            actual = None
    if header["est_cash_component"] is None:
        raise ValueError("Missing cash estimate")
    return PCFSnapshot(
        to_wind_code(rq), exchange, day.isoformat(), int(header["unit_subscribe_redeem"]),
        dec(header["est_cash_component"]), actual,
        _amount(header["max_cash_ratio"]), _amount(header["nav_per_basket"]),
        tuple(components), summary, str(previous)[:10] if previous else None,
    )
