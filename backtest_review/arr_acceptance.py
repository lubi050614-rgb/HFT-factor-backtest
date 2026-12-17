"""Capped ARR regression on the single dated NAS reference, plus synthetic tests."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

from backtest_review import nas_check as nas
from arbbench.protocol import BT, ROOT, RESULT, record, sha


def pack(path):
    nas.pack(path)
    with ZipFile(path, "a", compression=ZIP_DEFLATED) as z:
        for module in ("crossday", "arr_acceptance", "arr_review"):
            name = f"backtest_review/{module}.py"
            z.write(ROOT / name, name)


def remote(tag, workspace):
    from backtest_review.crossday import merge_locks
    base = Path.home() / "projects/ETFbacktest/.tmp_disk"
    if (not re.fullmatch(r"arr_[0-9a-f]{12}", tag) or ROOT != base / tag
            or not os.path.ismount("/mnt/nas") or workspace != Path("/mnt/nas") / Path.home().name / "etf_workspace"):
        raise ValueError("Expected isolated dispatch and NAS mount")
    merge_locks(base)
    nas.check_date()
    out = workspace / "outputs" / tag
    out.mkdir(exist_ok=False)
    record("arr_regression", "basket", [nas.DAY], symbol=nas.SYMBOL, run_id=tag)
    (out / "access.jsonl").write_bytes((RESULT / "access.jsonl").read_bytes())
    os.environ["PYTHONPATH"] = os.pathsep.join(map(str, [BT/"src", BT/"tests", BT/"tools",
                                                         os.environ["PYTHONPATH"]]))
    with tempfile.TemporaryDirectory(dir=BT/".tmp_disk") as scratch:
        info = nas.verify_day(Path("/mnt/nas/tickparquet2/2026")/nas.DAY, Path(scratch))
        if any(info["replay"].get(k) != v for k, v in nas.BASELINE.items()):
            raise ValueError("Reference replay drift")
        src = Path(scratch)/"selected"/nas.DAY
        (src/"manifest.json").write_text(json.dumps(info["audit"]))
        link = BT/"data/etf_split"/nas.SYMBOL/nas.DAY
        link.parent.mkdir(parents=True)
        link.symlink_to(src, target_is_directory=True)
        try:
            tests = ["test_arr_mc", "test_arr_screen", "test_arr_vs_robust", "test_arr_causality",
                     "test_fast_arr", "test_fast_engine"]
            suite = subprocess.run([sys.executable, "-B", "-m", "unittest", "-v", *tests],
                                   text=True, stderr=subprocess.PIPE)
            print(suite.stderr, flush=True)
            suite.check_returncode()
            if "test_real_day (test_fast_arr.FastARR.test_real_day) ... ok" not in suite.stderr:
                raise ValueError("Missing real-day regression")
            details = json.loads(subprocess.check_output(
                [sys.executable, "-B", "-m", "backtest_review.arr_review"], text=True))
        finally:
            link.unlink()
    info.update(details, run_id=tag, tests=suite.stderr, sources={
        str(p.relative_to(BT)):sha(p) for p in (BT/"src/hft_platform").glob("*.py")})
    (out/"summary.json").write_text(json.dumps(info, indent=2))
    (out/"report.md").write_text(f"# ARR {nas.SYMBOL} {nas.DAY}\n\n" + suite.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote", help=argparse.SUPPRESS)
    parser.add_argument("--workspace", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.remote:
        remote(args.remote, args.workspace)
    else:
        folder, run_id = nas.dispatch_job("etf-srv", None, "arr", "arr_acceptance", pack)
        report = json.loads((folder/"summary.json").read_text())
        if report["run_id"] != run_id or report["sample"]["date"] != nas.DAY:
            raise ValueError("Unexpected regression output")
        print(report["sample"]["clock_comparison"]["benchmark"])
