"""Keep end-of-timestamp and arrival book diagnostics strictly post-trade."""
import argparse
from decimal import Decimal as D
import json
from pathlib import Path
from backtest_review.direction_report import HERE, OUT, dec, digest, read, check, encode


def paired(clock,stock):
    prior = json.loads((dec.OUT/"replay.json").read_text(encoding="utf8"))
    check(clock["digest"]==prior["digest"] and clock["source"]==prior["source"],"wrong tape")
    check(clock["days"].keys()==stock["days"].keys()==prior["days"].keys(),"calendar")
    check(clock["code"]==digest(HERE/"direction_clock.py") and
          stock["code"]==digest(HERE/"direction_gap.py"),"code version")
    events = [(d,arm,r) for d,v in clock["days"].items() for arm,rr in v.items() for r in rr]
    tape = {(d,arm,r["arb_id"]):r for d,arm,r in events}
    stocks = {(d,r["arm"],r["arb_id"]):r for d,rr in stock["days"].items() for r in rr}
    check(len(events)==len(tape)==543 and len(stocks)==sum(map(len,stock["days"].values()))==129,"coverage")
    labels = dec.index(read(dec.OUT,"labels"))
    entries,legs = [],[]
    for x in read(dec.OUT,"features"):
        y = labels[dec.key(x)]
        k = x["day"],"base" if x["arm"]=="residual" else x["arm"],x["arb_id"]
        z = tape.pop(k)
        check(int(x["ts"])==z["ts"] and int(x["seq"])==z["seq"] and x["direction"]==z["side"],"trigger")
        check(z["after"]>=z["stocks"]>=0 and z["grid"]==((z["ts"]-1000000)%3000000000==0),"clock")
        if z["side"]!="PREMIUM":
            continue
        item = stocks.pop(k)
        check(item["expected"]==int(x["sub_qty"])==z["initial"] and
              item["observed"]==int(y["actual_sub_qty"]) and D(item["deposit"])==D(x["deposit"]),"substitution")
        ident = dict(day=k[0],arm=x["arm"],arb_id=k[2])
        diff = item["observed"]-item["expected"]
        moves = item["changes"]
        check(sum(c["actual"]-c["forecast"] for c in moves)==diff and
              sum(c["gap"] for c in moves)==item["mechanical"]-item["observed"],"stock rollup")
        for c in moves:
            check(c["planned"]-c["visible_qty"]+c["forecast"]==c["actual"]+c["gap"] and
                  c["old_ts"]+1000000<=z["ts"] and c["new_ts"]<=z["ts"]+2000000,"leg")
            legs.append(dict(**ident,**c,ask_above_limit=int(D(c["new_ask"])>D(c["limit"]))))
        entries.append(dict(**ident,seq=z["seq"],ts=z["ts"],source=z["source"],
            grid=z["grid"],later_stock_updates=z["stocks"],age_ns=z["basket_age"],
            end_age_ns=z["last_age"],end_band=z["last_band"],end_forecast=z["last"],
            forecast=item["expected"],at_limit=item["mechanical"],actual=item["observed"],
            extra_qty=diff,extra_deposit=D(y["actual_deposit"])-D(x["deposit"]),
            changed_legs=len(moves),mismatches=sum(c["gap"]!=0 for c in moves)))
    check(not tape and not stocks,"extra keys")
    return entries,legs


def process(root,folder=None):
    sources = {"clock":"dirclock_bd777754f50b","stock":"dirgap_1c7df4b10c4b"}
    paths = {k:folder/v/"summary.json" if folder else root/(k+".json") for k,v in sources.items()}
    clock,stock = [json.loads(path.read_text(encoding="utf8")) for path in paths.values()]
    check(stock["clock"]==digest(paths["clock"]) and
          (clock["run_id"],stock["run_id"])==tuple(sources.values()),"detached clock")
    entries,legs = paired(clock,stock)
    files = {"entries.csv":encode(entries),"legs.csv":encode(legs)}
    files.update({k+".json":path.read_bytes() for k,path in paths.items()})
    if folder:
        root.mkdir(parents=True,exist_ok=True)
    meta = dict(role="posthoc_only",runs=sources,files={})
    for name,content in files.items():
        p = root/name
        if folder:
            p.write_bytes(content)
        check(p.read_bytes()==content,name)
        meta["files"][name] = digest(p)
    expected = (json.dumps(meta,sort_keys=True,indent=2)+"\n").encode()
    p = root/"manifest.json"
    if folder:
        p.write_bytes(expected)
    check(p.read_bytes()==expected,"manifest")
    return len(entries),len(legs)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources",type=Path)
    parser.add_argument("--out",type=Path,default=OUT/"timing")
    args = parser.parse_args()
    if args.sources:
        process(args.out,args.sources)
    print(process(args.out))
