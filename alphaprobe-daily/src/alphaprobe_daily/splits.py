"""Fixed research calendar. Discovery may filter locked dates, access may not."""
from dataclasses import dataclass
from datetime import date

TRAIN_START, TRAIN_END = "2020-01-02", "2023-12-31"
VAL_START, VAL_END = "2024-01-01", "2024-12-31"
HOLDOUT_START, HOLDOUT_END = "2025-01-01", "2026-12-31"
UNLOCK_TOKEN = "UNLOCK_LOCKED_HOLDOUT_2025_2026"


class HoldoutLockError(PermissionError):
    pass


def iso(value):
    return date.fromisoformat(str(value)[:10]).isoformat()


def assert_not_holdout(dates, *, allow_holdout=False, holdout_unlock_token=None):
    if isinstance(dates, (str, date)):
        dates = (dates,)
    if not (allow_holdout and holdout_unlock_token == UNLOCK_TOKEN):
        if any(iso(d) >= HOLDOUT_START for d in dates):
            raise HoldoutLockError("Explicit holdout permission and token required")


@dataclass(frozen=True)
class DailySplit:
    train_dates: tuple[str, ...]
    val_dates: tuple[str, ...]
    holdout_dates: tuple[str, ...]


def split_daily_dates(dates, *, train_end=TRAIN_END, val_end=VAL_END,
                      allow_holdout=False, holdout_unlock_token=None):
    train_end, val_end = iso(train_end), iso(val_end)
    assert_not_holdout((train_end, val_end))
    if not TRAIN_START <= train_end < val_end:
        raise ValueError("Invalid split boundaries")
    if allow_holdout:
        assert_not_holdout([HOLDOUT_START], allow_holdout=True,
                           holdout_unlock_token=holdout_unlock_token)
    days = sorted(set(map(iso, dates)))
    return DailySplit(tuple(d for d in days if TRAIN_START <= d <= train_end),
                      tuple(d for d in days if train_end < d <= val_end),
                      tuple(d for d in days if allow_holdout and HOLDOUT_START <= d <= HOLDOUT_END))
