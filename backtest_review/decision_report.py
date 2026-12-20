"""Offline 159915 decision inputs, outcome availability and paired replay checks."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from decimal import Decimal as D
from pathlib import Path

from backtest_review import opportunity_report as op, trace_verify
from backtest_review.opportunity_report import check, digest, read, TRACE

HERE = Path(__file__).resolve().parent
OUT = HERE / "decision_1219"
KEY = ("start", "arm", "day", "arb_id")


def key(r):
    return r["start"], r["arm"], r.get("opened", r["day"]), r["arb_id"]


def index(rows):
    by_key = {key(r): r for r in rows}
    check(len(by_key) == len(rows), "duplicate account round")
    return by_key


def risk_features(t):
    basket = D(t["basket"])
    check(basket > 0 and bool(int(t["old_unpriced"])) == (not t["old_sub"]), "risk coverage")
    # Preserve missing marks. Existing exposure is net and signed. A risk
    # limit on gross exposure must use the live snapshot instead.
    result = {k:t[k] for k in ("ts","direction","episode","basket","edge","old_sub",
                               "old_unpriced","new_sub","deposit","short_qty","sub_qty","power")}
    result.update(edge_bp=D(t["edge"])*10000/basket,
                  old_net_ratio=D(t["old_sub"])/basket if t["old_sub"] else "",
                  new_sub_ratio=D(t["new_sub"])/basket,
                  residual_ratio=(D(t["edge"])-D(t["immediate"]))/basket)
    return result


def outcome(r, o, items):
    check(all(i["cr_id"]==r["cr_id"] and i["day"]==r["day"] for i in items), "wrong source")
    sub = [i for i in items if i["kind"].endswith("_CASH_SUB")]
    pending = sum(i["status"]!="settled" for i in items)
    inventory = bool(json.loads(r["lots"]))
    closed = not pending and not inventory
    check(pending==int(r["pending"]) and closed==bool(r["closed_pnl"]), "false closure")
    accepted = bool(r["cr_id"])
    check(accepted==(o["accepted"]=="True") and (accepted or not items), "acceptance")
    check(all((i["status"]=="estimated")==bool(not i["visible"]) for i in items), "missing notice")
    state = ("unaccepted" if not accepted else "closed" if closed else
             "pending_inventory" if pending and inventory else "pending" if pending else "inventory")
    return dict(observed_through=r["day"], state=state, accepted=o["accepted"], pending=pending,
                inventory=inventory, sub_items=len(sub),
                sub_estimates=sum(i["status"]=="estimated" for i in sub),
                cash_estimates=sum(i["kind"]=="CASH_COMPONENT_DIFF" and i["status"]=="estimated" for i in items),
                confirmed_due=sum(i["status"]=="confirmed_due" for i in items),
                actual_sub_qty=o["actual_sub_qty"], actual_sub_ref=o["actual_sub_ref"],
                actual_deposit=o["actual_deposit"], marked_pnl=r["marked_pnl"],
                simulated_closed_pnl=r["closed_pnl"])


def build():
    trace_verify.verify()
    op.verify(op.OUT)
    triggers = index(read(op.OUT, "triggers"))
    rounds = index(read(TRACE, "rounds"))
    outcomes = index(read(op.OUT, "outcomes"))
    check(triggers.keys()==rounds.keys()==outcomes.keys() and len(rounds)==543, "round keys")
    items = defaultdict(list)
    for item in read(TRACE, "settlements"):
        check(key(item) in rounds, "orphan item")
        items[key(item)].append(item)
    features, labels = [], []
    groups = defaultdict(Counter)
    dates = defaultdict(set)
    for k,t in sorted(triggers.items()):
        r,o = rounds[k],outcomes[k]
        check(t["direction"]==r["direction"] and t["ts"]==r["start_ns"] and
              t["seq"]==o["seq"] and "20260701"<=t["day"]<=r["day"]<"20260901","clock")
        link = dict(zip(KEY,k),seq=t["seq"])
        x,y = risk_features(t),outcome(r,o,items[k])
        features.append(dict(**link,**x))
        labels.append(dict(**link,**y))
        g = ("dynamic" if t["arm"]=="dynamic" else "original",t["day"][:6],t["direction"])
        closed = bool(y["simulated_closed_pnl"])
        new = D(x["new_sub"])>0
        if closed:
            dates[g].add(t["day"])
        groups[g].update(rounds=1,closed=int(closed),new_sub=int(new),new_sub_closed=int(new and closed),
                         old_positive=int(bool(x["old_sub"]) and D(x["old_sub"])>0),
                         old_missing=int(bool(int(x["old_unpriced"]))),short=int(int(x["short_qty"])>0),
                         sub_estimates=y["sub_estimates"],cash_estimates=y["cash_estimates"],
                         confirmed_due=y["confirmed_due"],unaccepted=int(y["state"]=="unaccepted"))
    coverage = [dict(policy=g[0],month=g[1],direction=g[2],closed_days=len(dates[g]),**c)
                for g,c in sorted(groups.items())]
    return dict(features=features, labels=labels, coverage=coverage)


def check_replay(data):
    prior = json.loads((op.OUT/"manifest.json").read_text(encoding="utf8"))
    check(data["source"]=="opps_dee32a0b7a67" and prior["sources"][data["source"]]==data["digest"]
          and data["trace"]==prior["trace"] and data["archive_confirmation_files"]==0, "replay provenance")
    for module in ("phase_policy","phase_stream","opportunity","opportunity_run","decision_run"):
        check(data["code"][f"backtest_review/{module}.py"]==digest(HERE/(module+".py")),module)
    runner = Path("ETFbacktest/src/hft_platform/arb/runner.py")
    source = (HERE.parent/runner).read_bytes().replace(b"\r\n",b"\n")
    check(data["code"][runner.as_posix()] in
          {hashlib.sha256(s).hexdigest() for s in (source,source.replace(b"\n",b"\r\n"))}, "runner")
    days = data["days"]
    files = read(op.OUT,"files")
    check({r["day"] for r in files}==set(days), "replay dates")
    for f in files:
        d = days[f["day"]]
        metric = "callbacks" if f["kind"]=="market" else "decisions"
        check(d["hashes"][f["kind"]]==f["sha"] and d[metric]==int(f["rows"]), "tape mismatch")
    accounts = read(op.OUT,"accounts")
    check(sum(len(d["accounts"]) for d in days.values())==len(accounts), "account count")
    for row in accounts:
        arm = "base" if row["arm"]=="residual" else row["arm"]
        replay = days[row["day"]]["accounts"][arm]
        check(replay==dict(events=int(row["events"]),opens=int(row["rounds"]),fills=int(row["fills"]),
                           orders_sha=row["orders_sha"],fills_sha=row["fills_sha"]), "account mismatch")
    return data["run_id"]


def save(folder, replay=None):
    tables = build()
    sources = [TRACE/"manifest.json",op.OUT/"manifest.json"]
    check(replay is not None or not (folder/"replay.json").exists(), "refusing to detach replay")
    if replay is not None:
        check_replay(json.loads(replay.read_text(encoding="utf8")))
    folder.mkdir(exist_ok=True,parents=True)
    paths = []
    for name,rows in tables.items():
        p = folder/(name+".csv")
        with p.open("w",encoding="utf8",newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        paths.append(p)
    if replay is not None:
        p = folder/"replay.json"
        p.write_bytes(replay.read_bytes())
        paths.append(p)
    info = dict(scope="simulated_training_coverage_only", sources={p.parent.name:digest(p) for p in sources},
                replay_checked=replay is not None, tables={p.name:digest(p) for p in paths})
    (folder/"manifest.json").write_text(json.dumps(info,indent=2,sort_keys=True)+"\n",encoding="utf8",newline="\n")


def verify(folder=OUT):
    info = json.loads((folder/"manifest.json").read_text(encoding="utf8"))
    for source in [TRACE,op.OUT]:
        check(info["sources"][source.name]==digest(source/"manifest.json"), "source drift")
    tables = build()
    for name,rows in tables.items():
        check(read(folder,name)==[{k:str(v) for k,v in r.items()} for r in rows],name)
    replay = None
    path = folder/"replay.json"
    check(info["replay_checked"]==path.exists(), "replay status")
    if path.exists():
        check(info["tables"]["replay.json"]==digest(path), "replay receipt")
        replay = check_replay(json.loads(path.read_text(encoding="utf8")))
    return dict(rounds=len(tables["features"]),replay=replay,groups=len(tables["coverage"]))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay",type=Path)
    mode.add_argument("--build",action="store_true",help="Build only the offline tables")
    parser.add_argument("--out",type=Path,default=OUT)
    args = parser.parse_args()
    if args.replay or args.build:
        save(args.out,args.replay)
    print(verify(args.out))
