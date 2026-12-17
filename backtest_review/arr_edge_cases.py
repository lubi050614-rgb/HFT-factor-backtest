"""Synthetic only. No calendar, market data, production cache or locked sample is read."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from test_arr_mc import synthetic
from hft_platform.arr_mc import estimate_day_arr
from hft_platform.arr_screen import common_dates
from compare_arr_vs_robust import discover, split_dates


def check():
    events, history = synthetic()
    data = {}
    for offsets in [(0,), (0,0)]:
        try:
            row = estimate_day_arr(events, history, offsets=offsets, qty=1000)["offsets"][0]["B"]
        except ValueError as exc:
            if offsets != (0,0) or "unique" not in str(exc):
                raise
            data[str(offsets)] = "rejected"
            continue
        data[str(offsets)] = dict(volume=row["filled_qty_sum"], rate=row["quantity_fill_rate"])
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for d in ("20260803","20260901","20261012"):
            dest = root/"159915.SZ"/d
            dest.mkdir(parents=True)
            (dest/"manifest.json").write_text(json.dumps(
                dict(status="ok",reconciliation=dict(verified=True))),encoding="utf8")
        data["comparison"] = split_dates(discover(root)[1],1)
        data["screen"] = common_dates(root)
    return data


if __name__=="__main__":
    print(json.dumps(check(),indent=2))

