"""Build one research.json from dated training paths, visible PCF terms and index bars."""

import argparse
from collections import defaultdict
from datetime import date
from decimal import Decimal as D
from hashlib import sha256
from pathlib import Path
import json

from hft_platform.arb.research import GRID, caps, check_dates, trailing_dc


def fit_lag(paths, index, day):
    """Compare the same ETF-days and minute transitions for every candidate lag."""
    scores = defaultdict(list)
    seen, candidates = set(), None
    for path in paths:
        train = path["trade_date"]
        check_dates([train], "train")
        if date.fromisoformat(train) >= date.fromisoformat(day) or index != path["index"]:
            raise ValueError("Wrong index or non-prior calibration day")
        key = (train, path["etf_symbol"])
        if key in seen:
            raise ValueError("Duplicate ETF-day")
        seen.add(key)
        grid = path["implied_bp_by_lag_ns"]
        if candidates is not None and candidates != set(grid):
            raise ValueError("Inconsistent lag candidates")
        candidates = set(grid)
        if not grid or any(len(v) != 240 for v in grid.values()):
            raise ValueError("Expected 240 minute slots, null for missing values")
        # Research bars 2..239. Require matched transitions and skip the lunch break.
        pairs = [i for i in range(2, 239) if i != 120 and
                 all(v[i] is not None and v[i-1] is not None for v in grid.values())]
        if not pairs:
            raise ValueError("No paired minute transitions")
        for raw, values in grid.items():
            lag = int(raw)
            if str(lag) != raw or lag < 0 or lag % GRID:
                raise ValueError("Lag must be a nonnegative grid multiple")
            mse = sum((D(str(values[i])) - D(str(values[i-1]))) ** 2 for i in pairs) / len(pairs)
            if not mse.is_finite():
                raise ValueError("Nonfinite calibration data")
            scores[lag].append(mse)
    if not seen:
        raise ValueError("No prior calibration days")
    means = {lag: sum(v) / len(v) for lag, v in scores.items()}
    return min(means, key=lambda lag: (means[lag], lag)), max(t for t, _ in seen), means


def prepare(folder, admission, market, calibration, stage):
    def read(path):
        return json.loads(path.read_text(encoding="utf-8-sig"))

    pcf = read(folder / "pcf.json")
    day, symbol = pcf["trade_date"], pcf["etf_symbol"]
    check_dates([day], stage)
    report, inputs = read(admission), read(market)
    if report["day"] != day or (inputs["trade_date"], inputs["etf_symbol"]) != (day, symbol):
        raise ValueError("Input keys do not match PCF")
    audit = report["pcf"][symbol]
    if audit["unit"] != pcf["unit_shares"] or D(str(audit["nav"])) != D(str(pcf["nav_per_basket"])):
        raise ValueError("Mismatched PCF unit or NAV")
    trailing_dc(audit["history"], day)
    caps(inputs["pcf_limits"], audit["unit"])
    lag, cutoff, scores = fit_lag(read(calibration), inputs["index"], day)
    result = {k: inputs[k] for k in ("trade_date", "etf_symbol", "index", "pcf_limits", "bars")}
    result.update(lag_ns=lag, fit_through=cutoff, history=audit["history"], lag_mse=scores,
                  source_sha256={key: sha256(p.read_bytes()).hexdigest() for key, p in
                                 (("admission", admission), ("market", market), ("calibration", calibration))})
    with (folder / "research.json").open("x", encoding="utf8") as stream:
        json.dump(result, stream, default=str, allow_nan=False, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "admission", "market", "calibration"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--stage", choices=("train", "benchmark"), default="train")
    prepare(**vars(parser.parse_args()))
