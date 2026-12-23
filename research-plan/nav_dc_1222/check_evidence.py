"""Reconcile local July-August summaries only. No raw data or experiment runs."""
import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "backtest_review"


def load(folder):
    return json.loads((ROOT / folder / "summary.json").read_text(encoding="utf8"))


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def check(a, b, tol=1e-8):
    if not isclose(a, b, abs_tol=tol, rel_tol=0):
        raise ValueError(f"{a} differs from {b}")


def audit():
    beta = load("nav_beta_1222")["main"]
    event = load("implied_dc_0810")
    sparse = load("sparse_jbl")
    tape = rows("implied_dc_intraday/159915_intraday.csv")
    daily = rows("sparse_jbl/daily.csv")
    assert all(20260701 <= int(r["date"]) <= 20260831 for r in tape + daily)
    assert len(daily) == len(sparse["daily"]) == 34
    assert len(set(r["date"] for r in daily)) == len(daily)
    data = sparse["daily"]
    for r, d in zip(daily, data, strict=True):
        assert int(r["date"]) == d["date"] > d["end"] == int(r["last_nav_date"])
        assert r["leader"] == d["lead"] and int(r["trigger"]) == d["signal"]
        check(float(r["confirmed_1456"]), d["base1456"] + d["gate1456"])
        check(float(r["guarded_1456"]), d["base1456"] + d["gate1456"] * (d["mass"] <= .5))
        check(float(r["actual_dc"]), d["dC"])
    t = event["valuation_day"]
    p = event["pcf"]
    check((p["act_file"] - p["estimated_cash_component"]) * 1e4 /
          p["previous_nav_per_creation_redemption_unit"], p["dC_bp"])
    obs = next(r for r in data if r["date"] == t)
    check(obs["dC"], p["dC_bp"])
    check(obs["y"], p["dC_bp"] - p["pred"])
    f = next(x for x in event["funds"] if x["fund_code"] == sparse["fund"])
    check(f["valuation"] + f["lag"] + f["rest"], obs["y"])
    result = {}
    for label, frame in (("market", beta), ("low_dc", beta["low_dc"])):
        scores = frame["scores"]
        result[label] = dict(funds=frame["funds"], days=frame["dates"],
                             improvement=1-scores["huber_beta_only"]["mae"]/scores["fixed"]["mae"])
    result["intraday"] = {}
    for time in ("09:31", "10:00", "11:00", "14:00", "14:56"):
        sample = [r for r in tape if r["time"] == time]
        assert len(sample) == len(set(r["date"] for r in sample)) == 36
        errors = [abs(float(r["implied_minus_actual_bp"])) for r in sample]
        result["intraday"][time] = dict(n=len(sample), mae=mean(errors), median=median(errors))
    by_date = {int(r["date"]): r for r in tape if r["time"] == "14:56"}
    shared = [r for r in data if r["date"] in by_date]
    for r in shared:
        check(r["base1456"], float(by_date[r["date"]]["implied_dC_bp"]), .000051)
        check(r["dC"], float(by_date[r["date"]]["actual_dC_bp"]), .000006)
    result["shared_dates"] = len(shared)
    pre = [r for r in data if r["date"] < t]
    result["pre_lead"] = sum(r["lead"] == "301308.SZ" and r["coef"] < 0 for r in pre)
    result["first_signal"] = next(r["date"] for r in pre if r["signal"] and r["lead"] == "301308.SZ")
    result["groups"] = {}
    for key, group in [("pre", pre), ("event", [obs]), ("after", [r for r in data if r["date"] > t]), ("all", data)]:
        stats = sparse["scores"][key]
        errors = [r["dC"] - r["base1456"] for r in group]
        check(mean(map(abs, errors)), stats["raw1456"])
        for pred, metric in [("adj1456", "lasso1456"), ("gate1456", "gated1456"), ("protected", "guarded1456")]:
            adj = [r[pred] if pred != "protected" else r["gate1456"] * (r["mass"] <= .5) for r in group]
            check(mean(abs(e-a) for e, a in zip(errors, adj)), stats[metric])
        gain = sorted([(abs(e)-abs(e-r["gate1456"]), r["date"]) for e, r in zip(errors, group)], reverse=True)
        result["groups"][key] = dict(n=len(group), better=sum(v > 0 for v, _ in gain),
            worse=sum(v < 0 for v, _ in gain), sum_improvement_bp=sum(v for v, _ in gain),
            top_two=gain[:2], mae_gain_ex_top_two=mean(v for v, _ in gain[2:]) if len(gain)>2 else None)
    g = result["groups"]["pre"]
    result["top_two_share_of_net_gain"] = sum(v for v, _ in g["top_two"])/g["sum_improvement_bp"]
    result["protection_sensitivity"] = {}
    for threshold in (.4, .5, .6, .7, .8, .9, 1.):
        active = [r for r in data if r["signal"] and r["mass"] <= threshold]
        result["protection_sensitivity"][str(threshold)] = dict(active=len(active),
            after=sum(r["date"] > t for r in active),
            mae=mean(abs(r["dC"]-r["base1456"]-r["gate1456"]*(r["mass"]<=threshold)) for r in data))
    return result


if __name__ == "__main__":
    dest = HERE / "evidence.json"
    dest.write_text(json.dumps(audit(), indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(dest)
