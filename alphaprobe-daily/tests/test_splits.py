import polars as pl
import pytest

from alphaprobe_daily.panel import DailyPanel
from alphaprobe_daily.splits import (HoldoutLockError, UNLOCK_TOKEN, assert_not_holdout,
                                     split_daily_dates)


def test_hard_lock_and_discovery():
    dates = ["2024-01-02", "2020-01-01", "2020-01-02", "2025-01-01", "2026-12-31"]
    split = split_daily_dates(dates)
    assert split.train_dates == ("2020-01-02",)
    assert split.val_dates == ("2024-01-02",)
    assert split.holdout_dates == ()
    for d in ("2025-01-01", "20270101"):
        for kwargs in ({}, dict(allow_holdout=True), dict(holdout_unlock_token=UNLOCK_TOKEN)):
            with pytest.raises(HoldoutLockError):
                assert_not_holdout([d], **kwargs)
    with pytest.raises(HoldoutLockError):
        split_daily_dates(dates, val_end="2025-01-01")
    with pytest.raises(HoldoutLockError):
        split_daily_dates(dates, allow_holdout=True, holdout_unlock_token="bad")
    unlocked = split_daily_dates(dates, allow_holdout=True, holdout_unlock_token=UNLOCK_TOKEN)
    assert unlocked.holdout_dates == tuple(dates[-2:])


def test_year_loader_does_not_open_holdout(tmp_path, monkeypatch):
    for year in (2023, 2024):
        pl.DataFrame({"trade_date": [f"{year}-01-0{i}" for i in range(2, 6)],
                      "order_book_id": ["A"]*4, "is_tradable": [True]*4,
                      "can_buy_t1_open": [True]*4, "fwd_open_ret_1d": [.1]*4}
                     ).write_parquet(tmp_path / f"panel_{year}.parquet")
    for y in (2025, 2026):
        (tmp_path / f"panel_{y}.parquet").write_bytes(b"locked")
    original = pl.scan_parquet
    def monitor(path, *args, **kwargs):
        assert path.stem in ("panel_2023", "panel_2024")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(pl, "scan_parquet", monitor)
    train = DailyPanel.load_dir(tmp_path)
    assert train.dates[-1] == "2023-01-05"
    assert pl.Series(train.data["fwd_open_ret_1d"][:, 0]).is_nan().sum() == 2
    val = DailyPanel.load_dir(tmp_path, split="val", warmup_days=2)
    assert val.eval_row_mask.tolist() == [False]*2 + [True]*4
    with pytest.raises(HoldoutLockError):
        DailyPanel.load_dir(tmp_path, split="holdout")
