"""Revalidate the July–August recovery archive on the capped server, before any scoring."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

from arbbench.protocol import BT, ROOT, RESULT, PANEL, guard, record, sha, validate
from backtest_review import crossday, nas_check

DAYS = tuple(d for d in PANEL if "20260701" <= d < "20260901")
ARCHIVE = "arb_recover_1215"
MANIFEST = Path(__file__).parent / ARCHIVE / "recover/summary.json"
FILES = {"basket_quotes.parquet", "etf_order.parquet", "etf_trade.parquet", "pcf.json", "manifest.json"}


def recovery():
    guard("panel", DAYS)
    data = json.loads(MANIFEST.read_text(encoding="utf8"))
    known = {r["day"]:r for r in data["days"]}
    failed = set(data["failures"])
    if (len(known) != len(data["days"]) or set(known) & failed or set(known) | failed != set(DAYS)
            or len(DAYS) != 44 or len(failed) != 8 or sum(bool(r["halted"]) for r in known.values()) != 4):
        raise ValueError("Unexpected training calendar")
    return known, data["failures"]


def pack(path):
    recovery()
    crossday.pack(path)
    with ZipFile(path, "a", compression=ZIP_DEFLATED) as z:
        for file in (Path(__file__), MANIFEST):
            z.write(file, file.relative_to(ROOT).as_posix())


def start(tag, prefix, workspace):
    base = Path.home()/"projects/ETFbacktest/.tmp_disk"
    if (not re.fullmatch(prefix+r"_[0-9a-f]{12}", tag) or ROOT != base/tag
            or not os.path.ismount("/mnt/nas") or workspace != Path("/mnt/nas")/Path.home().name/"etf_workspace"):
        raise ValueError("Expected isolated dispatch")
    locks = crossday.merge_locks(base)
    record(prefix, "panel", DAYS, run_id=tag, lock_files=locks, archive=ARCHIVE)
    dest = workspace/"outputs"/tag
    dest.mkdir(exist_ok=False)
    (dest/"access.jsonl").write_bytes((RESULT/"access.jsonl").read_bytes())
    return base, dest


def metadata(base):
    from arbbench.panel import PCF, META, CAL
    hashes = {}
    for path in (CAL, META/"instrument_stock_2026.parquet", PCF/"etf_cash_components_2026.parquet",
                 PCF/"etf_components_2026.parquet"):
        hashes[path.name] = crossday.copy_input(base/ARCHIVE, path)
    return hashes


def copy_day(base, day, expected):
    from arbbench.panel import STORE, ETF
    guard("panel", [day])
    if (day not in DAYS or expected["day"] != day or expected["halted"]
            or expected["coverage"] != 1 or set(expected["sha256"]) != FILES):
        raise ValueError("Not a full-basket training day")
    dest = STORE/ETF/day
    for name,digest in expected["sha256"].items():
        crossday.copy_input(base/ARCHIVE, dest/name, digest)
    return dest


def check_day(base, day, expected):
    from hft_platform.arb.feed import _l3_histories
    from hft_platform.arb.pcf import PCFSnapshot
    from backtest_review.verify_cash import read_pcf
    from arbbench.panel import ETF
    root = copy_day(base, day, expected)
    info = validate(ETF, day, panel=True)
    if (info["hashes"] != expected["sha256"] or info["row_counts"] != expected["rows"]
            or info["unit_shares"] != 1_000_000 or not info["include_l3_etf"]):
        raise ValueError("Different basket")
    pcf = PCFSnapshot.from_dict(json.loads((root/"pcf.json").read_text()))
    if not pcf.pre_date or pcf != read_pcf(day):
        raise ValueError("Different PCF")
    _l3_histories(root, ETF, {ETF}, day)
    with TemporaryDirectory(dir=BT/".tmp_disk") as tmp:
        for table,name in (("quote","basket_quotes"), ("trade","etf_trade")):
            (Path(tmp)/(table+".parquet")).symlink_to(root/(name+".parquet"))
        cmd = [sys.executable, "-B", str(BT/"replay_etf.py"), tmp, "--date", day, "--symbol", ETF]
        output = subprocess.run(cmd, capture_output=True, text=True)
        if output.returncode:
            raise ValueError((output.stdout+output.stderr)[-650:])
        replay = json.loads(output.stdout)
    if not (replay["bbo_checked"] == replay["bbo_matched"] > 0 and
            replay["trades"] == replay["engine_trades"] > 0 and
            replay["source_volume"] == replay["engine_volume"] > 0):
        raise ValueError(replay)
    return dict(status="verified", replay=replay, sha256=info["hashes"], rows=info["row_counts"])


def publish(dest, result):
    from collections import Counter
    counts = Counter(r["status"] for r in result["days"].values())
    result["counts"] = dict(counts)
    for name,content in [("summary.json",json.dumps(result, indent=2)),
                         ("report.md", "# Training input gate\n\n"+json.dumps(counts)+"\n")]:
        tmp = dest/(name+".part")
        tmp.write_text(content, encoding="utf8")
        tmp.replace(dest/name)


def remote(tag, workspace):
    base,dest = start(tag, "admit", workspace)
    known, failed = recovery()
    result = dict(run_id=tag, metadata=metadata(base), archive_sha=sha(MANIFEST), days={})
    for day in DAYS:
        if day in failed:
            row = dict(status="unresolved", reason=failed[day])
        elif known[day]["halted"]:
            row = dict(status="halted", symbols=known[day]["halted"])
        else:
            try:
                row = check_day(base, day, known[day])
            except Exception as exc:
                row = dict(status="blocked", reason=repr(exc))
        result["days"][day] = row
        print(day, row["status"], row.get("reason","")[:280], flush=True)
        publish(dest, result)
        if sum(r["status"] == "blocked" for r in result["days"].values()) == 3 and len(result["days"]) < 6:
            raise RuntimeError("Systematic admission failure")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote", help=argparse.SUPPRESS)
    parser.add_argument("--workspace", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.remote:
        remote(args.remote, args.workspace)
    else:
        folder, tag = nas_check.dispatch_job("etf-srv", None, "admit", "train_gate", pack)
        data = json.loads((folder/"summary.json").read_text())
        if data["run_id"] != tag or set(data["days"]) != set(DAYS):
            raise ValueError("Unexpected result")
        print(data["counts"])
