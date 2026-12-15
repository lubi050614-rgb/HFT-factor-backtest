"""Verify the lightweight result files, including independent daily accounts and paired deltas."""
import argparse
from decimal import Decimal as D
import json
from pathlib import Path

ROOT = Path(__file__).parent
WINDOWS = {"june":["20260615","20260616","20260617"],
           "september":["20260909","20260910","20260911","20260914"]}
NAMES = dict(original="原估值",strict="严格全量",residual="残量折价",factor="残量折价＋执行因子")


def check(path,days):
    result = json.loads((path/"summary.json").read_text(encoding="utf8"))
    inputs = json.loads((path/"inputs.json").read_text(encoding="utf8"))
    assert set(result)==set(NAMES) and set(inputs)==set(days)|{"calendar","strategy"}
    for d in days:
        assert set(inputs[d])=={"pcf.json","basket_quotes.parquet","etf_order.parquet","etf_trade.parquet"}
        assert all(len(bytes.fromhex(v))==32 for v in inputs[d].values())
    lines = []
    for key,name in NAMES.items():
        row = result[key]
        data = row["daily"]
        assert [r["day"] for r in data]==days
        assert D(row["reconciliation_diff"])==0
        balance = D(10**7)
        for r,base,paired in zip(data,result["original"]["daily"],row["paired_daily"],strict=True):
            assert not r["stale_marks"] and D(r["shortfall"])==0
            assert D(r["pnl"])-D(base["pnl"])==D(paired)
            balance += D(r["pnl"])
            assert balance==D(r["equity"])
            assert D(r["available"])>=D(r["buying_power"])>=0
            assert r["holdings"]==len(r["inventory"])
            assert r["pending"]>=r["unannounced"]>=0
            assert r["rounds"]>=r["cr"]>=0
            if key=="strict":
                assert r["exit_short"]==0
        pnl = balance-10**7
        assert pnl==D(row["whole_account_pnl"])
        assert row["rounds"]==sum(r["rounds"] for r in data)
        assert row["pending"]==data[-1]["pending"]
        assert D(row["delta"])==sum(map(D,row["paired_daily"]))
        assert D(row["worst_day"])==min(D(r["pnl"]) for r in data)
        assert D(row["peak"])==max(D(r["cash_peak"]) for r in data)
        lines.append(f'| {days[0][4:6]} 月 | {name} | {row["rounds"]} | {pnl:,.2f} | '
            f'{D(row["delta"]):,.2f} | {D(row["worst_day"]):,.2f} | {D(row["peak"]):,.2f} | '
            f'{row["pending"]} | {data[-1]["holdings"]} |')
    return lines,inputs,result


def day_rows(result):
    """Keep no-entry days. The factor's incremental baseline is the residual policy."""
    for day in zip(*(result[k]["daily"] for k in NAMES),strict=True):
        pnl = [D(x["pnl"]) for x in day]
        values = " | ".join(f"{v:,.2f}" for v in pnl)
        rounds = " / ".join(str(x["rounds"]) for x in day)
        yield f'| {day[0]["day"]} | {values} | {pnl[-1]-pnl[-2]:,.2f} | {rounds} |'


def main():
    from arbbench.protocol import PANEL, record
    if not __debug__:
        raise RuntimeError("Verification requires assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--june",default="arb_june_1215")
    parser.add_argument("--september",default="arb_sep_1215")
    parser.add_argument("--recover",default="arb_recover_1215")
    args = parser.parse_args()
    recovery = {d for d in PANEL if d[4:6] in ("07","08")}
    record("verify_windows","panel",sum(WINDOWS.values(),[])+sorted(recovery),**vars(args))
    dates = json.loads((ROOT/args.recover/"recover"/"summary.json").read_text(encoding="utf8"))
    archived = {r["day"] for r in dates["days"]}
    assert len(archived)==len(dates["days"])==dates["valid"]+dates["halted"]
    assert sum(bool(r["halted"]) for r in dates["days"])==dates["halted"]
    assert archived==recovery-set(dates["failures"]) and set(dates["failures"])<=recovery
    checks = dates.get("quarantine_check",{})
    assert all(r["matching_order_ids"] and r["missing_ids"]==r["missing_in_both"]>0
               for r in checks.values())
    assert set(checks)==set(dates["failures"])
    lines = ["| 窗口 | 方案 | 回合 | 账户净增量 | 相对原估值 | 最差日 | 资金峰值 | 未结笔数 | 期末持仓标的数 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    june,inputs,results = check(ROOT/args.june/"june",WINDOWS["june"])
    _,reference,baseline = check(ROOT/"arb_1215_1706"/"june",WINDOWS["june"])
    assert inputs==reference and results==baseline, "June replay changed"
    september,other,sep_rows = check(ROOT/args.september/"september",WINDOWS["september"])
    assert all(inputs[k]==other[k] for k in ("calendar","strategy"))
    matched = json.loads((ROOT/"arb_sep_1215"/"parity"/"summary.json").read_text(encoding="utf8"))["matched"]
    assert set(matched)==set(WINDOWS["september"][:3])
    for name,row in sep_rows.items():
        for item in row["daily"][:3]:
            prior = matched[item["day"]][name]
            assert prior["count"]==item["rounds"] and D(prior["pnl"])==D(item["pnl"])
    lines += june + september
    lines += ["","| 交易日 | 原估值 | 严格全量 | 残量折价 | 加执行因子 | 因子相对残量 | 对应四组开仓回合数 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    lines.extend(day_rows(results))
    lines.extend(day_rows(sep_rows))
    print("\n".join(lines))


if __name__=="__main__":
    main()
