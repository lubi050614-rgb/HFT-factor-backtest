"""Reconcile existing training reports. No market files, model fits or account replays."""
import csv
import hashlib
import json
from collections import Counter
from decimal import Decimal as D
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REVIEW = ROOT / "backtest_review"
PARTS = ("new_rounds", "inventory", "announced", "substitutions")


def check(ok, what):
    if not ok:
        raise ValueError(what)


def read_csv(path, expected=None):
    if expected:
        check(hashlib.sha256(path.read_bytes()).hexdigest() == expected, str(path))
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load(folder, names):
    path = REVIEW / folder
    m = json.loads((path / "manifest.json").read_text(encoding="utf8"))
    hashes = m.get("tables", m.get("files"))
    return {k: read_csv(path / (k+".csv"), hashes[k+".csv"]) for k in names.split()}


def accounts(tables, arm):
    pilot = arm == "residual"
    windows = [r for r in tables["windows"] if r["arm"] == arm]
    rounds = [r for r in tables["rounds"] if r["arm"] == arm]
    keys = {(r["day"], r["arb_id"]) for r in rounds}
    check(len(keys) == len(rounds), "duplicate round")
    count = Counter((r["day"],r["direction"]) for r in rounds)
    daily = {}
    for raw in tables["daily"]:
        if not pilot and raw["arm"] != arm:
            continue
        r = {k.removeprefix("residual_"):v for k,v in raw.items()} if pilot else raw
        d = r["day"]
        block, = [w for w in windows if w["start"]<=d<=w["end"]]
        check(d not in daily and d[:6] in ("202607","202608"), d)
        n = int(r["rounds"])
        p, q = count[d,"PREMIUM"], count[d,"DISCOUNT"]
        check(p+q==n and sum(D(r[k]) for k in PARTS)==D(r["pnl"]), "rounds or P&L "+d)
        daily[d] = dict(arm=arm, start=block["start"], rounds=n, premium=p, discount=q,
                        cr=int(r["cr"]), pnl=D(r["pnl"]), **{k:D(r[k]) for k in PARTS})
    for w in windows:
        rows = [r for r in daily.values() if r["start"]==w["start"]]
        for k in ("rounds","cr","pnl",*PARTS):
            check(sum(r[k] for r in rows)==D(w[k]), "window "+w["start"]+" "+k)
    check(sum(r["rounds"] for r in daily.values())==len(keys), "unassigned rounds")
    return daily


def main():
    budget = load("budget_1217","daily rounds windows calendar")
    phase = load("phase_1217","daily rounds windows paired cost")
    price = json.loads((REVIEW/"premium_verified.json").read_text(encoding="utf8"))
    calendar = budget["calendar"]
    check(len(calendar)==len({v["day"] for v in calendar})==44,"calendar")
    a,b,c = accounts(budget,"residual"),accounts(phase,"base"),accounts(phase,"dynamic")
    check(not set(a)&set(b) and set(b)==set(c),"overlap or missing arm")
    base = {**a,**b}
    check(set(base)==set(price["coverage"])=={r["day"] for r in calendar if r["status"]=="verified"},
          "different partitions")
    rows = []
    for v in calendar:
        d = v["day"]
        check(d[:6] in ("202607","202608"),d)
        row = dict(day=d,status=v["status"])
        if d in base:
            r=base[d]
            cov=price["coverage"][d]
            check(cov["components"]==100 and cov["off_10ms"]==0 and
                  int(v["trades"])==cov["morning_trades"],"coverage "+d)
            row.update(**r,grid=cov["grid"],visible=cov["visible"],
                       scored60=price["primary"]["counts"].get(d,{}).get("60",""))
        rows.append(row)
    fields = list(next(r for r in rows if "arm" in r))
    factor = read_csv(HERE/"factor-pool.csv")
    registry = read_csv(ROOT/"arbbench/results/factor_registry.csv")
    check({(r["factor_id"],r["version"]) for r in factor} ==
          {(r["factor_id"],r["version"]) for r in registry}, "factor versions")
    check(len({r["factor_id"] for r in factor})==len(factor) and
          all(r["status"]=="historical_only" for r in factor),"historical pool")
    def paired(name):
        row, = [r for r in phase[name] if r["arm"]=="dynamic" and r["vs"]=="base"]
        return row
    delta = {k:sum(c[d][k]-b[d][k] for d in b) for k in ("pnl",*PARTS)}
    check(all(v==D(paired("paired")[k]) for k,v in delta.items()),"account difference")
    delta.update({m:sum(c[d]["pnl"]-b[d]["pnl"] for d in b if d.startswith(m))
                  for m in ("202607","202608")})
    delta.update(without_best=D(paired("paired")["without_best"]),one_bp=D(paired("cost")["one_bp"]))
    counts = Counter({d:v["rounds"] for d,v in base.items()})
    totals = {}
    for label,data in (("budget_residual",a),("phase_base",b),("both_counts_only",base),("phase_dynamic",c)):
        totals[label]=dict(days=len(data),blocks=len({r["start"] for r in data.values()}),
                           active=sum(r["rounds"]>0 for r in data.values()),
                           **{k:sum(r[k] for r in data.values()) for k in ("rounds","premium","discount","cr")})
        if label!="both_counts_only":
            totals[label]["marked_pnl"]=sum(r["pnl"] for r in data.values())
            totals[label]["no_open_marked_pnl"]=sum(r["pnl"] for r in data.values() if not r["rounds"])
    summary = dict(calendar=Counter(r["status"] for r in rows),account=totals,top_days=counts.most_common(2),
                   phase_dynamic_minus_base_cny=delta,history=Counter(r["origin"] for r in factor),
                   event_count=sum(r["events"] for r in price["coverage"].values()),
                   scored60=sum(int(r.get("scored60") or 0) for r in rows))
    with (HERE/"coverage.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (HERE/"reconciled.json").write_text(json.dumps(summary,default=str,indent=2)+"\n",encoding="utf8")
    print("Reconciled 44 calendar rows and",len(base),"baseline dates")


if __name__=="__main__":
    main()
