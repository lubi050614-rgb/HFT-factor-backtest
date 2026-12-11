from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Data(Settings):
    price_special_orders: bool = False
    quote_source: Literal["snapshot", "l3_book"] = "snapshot"
    adapter: str = "nas_tick_parquet_v1"
    instrument: str
    exchange: str
    instrument_type: Literal["etf","future"] | None = None
    dates: list[date] = Field(min_length=1)
    raw_path_template: str
    same_ms_order: Literal["natural", "order_first", "trade_first"] = "natural"
    fifo_align_min_ratio: float = Field(default=0.99, gt=0, le=1)
    cache_dir: str | None = None
    feed_latency_ns: NonNegativeInt | None = None


class Strategy(Settings):
    entry_point: str
    mode: Literal["python"] = "python"
    params: dict = Field(default_factory=dict)


class Guard(Settings):
    config_path: str
    enabled: Literal[True] = True


class Execution(Settings):
    rules_path: str
    queue_models: list[Literal["conservative","power_prob_3","historical_fifo"]] = Field(min_length=1)
    initial_cash: PositiveFloat = 1000000
    entry_latency_ns: NonNegativeInt
    resp_latency_ns: NonNegativeInt
    latency_path: str | None = None
    allow_partial_fill: Literal[True] = True
    equity_grid_ns: PositiveInt = 1000000000


class Output(Settings):
    dir: str
    save_orders: bool = True
    save_trades: bool = True
    save_equity_curve: bool = True


class RunConfig(Settings):
    run_name: str | None = None
    seed: int = Field(default=42,ge=0,le=2**32-1)
    data: Data
    strategy: Strategy
    risk_guard: Guard
    execution: Execution
    output: Output


class RiskConfig(Settings):
    spread_warn_ticks: PositiveInt
    spread_burst_ticks: PositiveInt
    depth_crit_ratio: float = Field(gt=0,le=1)
    max_position: PositiveInt
    stale_ns: PositiveInt
    cooldown_ns: NonNegativeInt
    reference_window: int = Field(default=32,ge=2)
    reference_z: PositiveFloat = 5
    volatility_window: int = Field(default=32,ge=2)
    volatility_warn_ticks: PositiveFloat | None = None
    depth_baseline_alpha: float = Field(default=0.02,gt=0,le=1)
    max_msgs_per_sec: PositiveInt | None = None
    max_daily_msgs: PositiveInt | None = None
    max_cancel_ratio: float | None = Field(default=None, gt=0, le=1)
    min_orders_for_cancel_ratio: PositiveInt = 200
    msg_fee: NonNegativeFloat = 0.0
