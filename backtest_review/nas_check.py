"""Check one archived development reference via the project's capped SSH runner."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import uuid
from zipfile import ZIP_DEFLATED, ZipFile

from arbbench.protocol import REF, ROOT, AF, BT, guard, locks, record

DAY, SYMBOL = "20260901", "159915.SZ"
BASELINE = dict(bbo_checked=2400, bbo_matched=2400, trades=73566, engine_trades=73566,
                source_volume=754597692, engine_volume=754597692)


def check_date():
    with (ROOT / "arbbench/results/dates.csv").open(encoding="utf-8-sig", newline="") as stream:
        states = [r["state"] for r in csv.DictReader(stream) if r["date"] == DAY]
    if DAY != REF or states != ["reference"]:
        raise ValueError("Unexpected reference calendar")
    guard("basket", [DAY])


def pack(path):
    check_date()
    with ZipFile(path, "x", compression=ZIP_DEFLATED) as z:
        for name in ("arbbench/__init__.py", "arbbench/protocol.py", "arbbench/results/dates.csv",
                     "microbench/__init__.py", "microbench/protocol.py", "backtest_review/nas_check.py"):
            z.write(ROOT / name, name)
        for src in sorted((AF / "python/hft_autofactor").rglob("*.py")):
            z.write(src, src.relative_to(AF / "python").as_posix())
        z.writestr("hft-autofactor/.local_out/explore/holdout_locks.jsonl",
                   json.dumps({"holdout_dates": sorted(locks())}) + "\n")


def verify_day(source, work):
    """Both consumers use the same single-symbol stream, retaining all quote fields."""
    import polars as pl
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from ETFbacktest.tools.prepare_arb_basket import _extract
    from hft_platform.etl import _manifest
    from hft_autofactor.etfbacktest_ingest import build_day_parquet

    if source.name != DAY:
        raise ValueError("Expected reference day")
    subset = work / "selected" / DAY
    subset.mkdir(parents=True)
    for kind in ("quote", "order", "trade"):
        src = source / (kind + ".parquet")
        part = subset / (kind + ".parquet.part")
        rows, found = _extract(src, part, {SYMBOL})
        if not rows or found != {SYMBOL}:
            raise ValueError(f"Missing {kind} for {SYMBOL}")
        with pq.ParquetFile(part) as pf:
            if getattr(pf.schema_arrow.field("ts").type, "tz", None) != "Asia/Shanghai":
                raise ValueError(f"Unexpected timezone in {kind}")
            for batch in pf.iter_batches(columns=["ts"]):
                ts = batch.column(0)
                if ts.null_count or any(t.strftime("%Y%m%d") != DAY for t in pc.min_max(ts).as_py().values()):
                    raise ValueError(f"Wrong date in {kind}")
    audit = _manifest(subset, SYMBOL, DAY, verify=True)
    for part in subset.glob("*.parquet.part"):
        part.rename(part.with_suffix(""))
    result = subprocess.check_output([sys.executable, "-B", str(BT / "replay_etf.py"),
                                      str(subset), "--date", DAY, "--symbol", SYMBOL], text=True)
    replay = json.loads(result)
    panel = build_day_parquet(subset, work / "features", instruments=[SYMBOL[:6]])
    frame = pl.read_parquet(panel, columns=["date", "instrument", "ts_ms", "mid_px", "oir"])
    if (not frame.height or set(frame["date"]) != {DAY} or set(frame["instrument"]) != {SYMBOL[:6]}
            or frame["ts_ms"].n_unique() != frame.height or not frame["mid_px"].is_finite().any()
            or not frame["oir"].is_finite().any()):
        raise ValueError("Invalid factor panel")
    return dict(day=DAY, symbol=SYMBOL, audit=audit, replay=replay, panel_rows=frame.height)


def remote_check(workspace, tag):
    if not re.fullmatch(r"nas_[0-9a-f]{12}", tag) or not os.path.ismount("/mnt/nas"):
        raise ValueError("Invalid run ID or missing NAS mount")
    check_date()
    # Also honor the server's original lock logs outside this isolated run.
    for root in [Path.home() / "projects/hft-autofactor", Path.home() / "projects/ETF/hft-autofactor"]:
        for path in root.glob(".local_out*/explore/holdout_locks.jsonl"):
            if "daily" in path.parent.parent.name:
                continue
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                if line.strip() and DAY in {str(d).replace("-", "") for d in json.loads(line)["holdout_dates"]}:
                    raise ValueError("Reference date locked on server")
    out = workspace / "outputs" / tag
    out.mkdir(exist_ok=False)
    record("nas_check", "basket", [DAY], symbol=SYMBOL, run_id=tag)
    (out / "access.jsonl").write_bytes((ROOT / "arbbench/results/access.jsonl").read_bytes())
    with tempfile.TemporaryDirectory(dir=BT / ".tmp_disk") as tmp:
        result = verify_day(Path("/mnt/nas/tickparquet2/2026") / DAY, Path(tmp))
    result.update(run_id=tag, baseline_match=all(result["replay"].get(k) == v for k, v in BASELINE.items()))
    (out / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    (out / "report.md").write_text(
        f"# {SYMBOL} {DAY}\n\nPanel rows {result['panel_rows']}\n\n"
        f"Morning replay matches HANDOFF baseline {result['baseline_match']}\n", encoding="utf8")


def dispatch(host, workspace):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", host):
        raise ValueError("Expected SSH alias")
    check_date()
    dest, tag = dispatch_job(host, workspace, "nas", "nas_check", pack)
    result = json.loads((dest / "summary.json").read_text(encoding="utf8"))
    if result["run_id"] != tag or not result["baseline_match"]:
        raise ValueError(f"Investigate baseline difference in {dest}")
    print("Verified", dest, result["replay"], "panel rows", result["panel_rows"])


def dispatch_job(host, workspace, prefix, module, bundle_writer):
    """Use a new SSD directory and capped foreground unit for each review."""
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", host):
        raise ValueError("Expected SSH alias")
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=10"]
    config = subprocess.check_output(ssh + ["-G", host], text=True)
    address = next(s.split()[1] for s in config.splitlines() if s.startswith("hostname "))
    if address.startswith("192.0.2.") or address == "etf-srv":
        raise ValueError("Configure a real HostName for etf-srv in ~/.ssh/config first")
    home = subprocess.check_output(ssh + [host, 'echo "$HOME"'], text=True).strip()
    if not re.fullmatch("/home/[a-zA-Z0-9_-]+", home):
        raise ValueError("Expected an unprivileged /home account")
    workspace = workspace or "/mnt/nas/" + home.split("/")[-1] + "/etf_workspace"
    if not re.fullmatch("/mnt/nas/[a-zA-Z0-9_-]+/etf_workspace", workspace):
        raise ValueError("Expected /mnt/nas/<account>/etf_workspace")
    tag = prefix + "_" + uuid.uuid4().hex[:12]
    base = home + "/projects/ETFbacktest"
    repo = base + "/.tmp_disk/" + tag + "/ETFbacktest"
    venv = base + "/.venv/bin/python"
    subprocess.run(ssh + [host, f"set -ex; mountpoint -q /mnt/nas; test -x {venv}; "
                         f"test -w {workspace}/outputs; test -w {workspace}/logs; "
                         "test -x /mnt/nas/data/riceQuant; systemctl --user is-system-running "
                         "| grep -Eq '^(running|degraded)$'"],
                   check=True)
    def control(action, *args):
        subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                        str(BT / "tools/remote_run.ps1"), "-Action", action, "-SshHost", host,
                        "-RemoteRepo", repo, "-NasWorkspace", workspace, *args], check=True)

    print("Isolated run", tag, flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp) / "probe.zip"
        bundle_writer(bundle)
        control("sync")
        subprocess.run(["scp", "-q", *ssh[1:], str(bundle), f"{host}:{repo}/.tmp_disk/probe.zip"], check=True)
    cmd = (f"export PYTHONPATH=$PWD/..:$PYTHONPATH POLARS_MAX_THREADS=1 NUMBA_NUM_THREADS=1 "
           f"TZ=Asia/Shanghai PYTHONDONTWRITEBYTECODE=1; "
           f"{venv} -m zipfile -e .tmp_disk/probe.zip ..; "
           f"{venv} -u -m backtest_review.{module} --remote {tag} --workspace {workspace}")
    control("run", "-JobName", tag, "-Cmd", cmd)
    dest = ROOT / "outputs" / tag
    control("pull-report", "-RemotePath", f"{workspace}/outputs/{tag}", "-LocalDest", str(dest))
    return dest, tag


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="etf-srv")
    parser.add_argument("--workspace")
    parser.add_argument("--remote", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.remote:
            remote_check(Path(args.workspace), args.remote)
        else:
            dispatch(args.host, args.workspace)
    except (ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
