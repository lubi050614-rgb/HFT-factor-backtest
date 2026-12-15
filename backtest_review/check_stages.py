"""Independent fiscal controls. No inputs from the sealed sample."""
from collections import Counter
import csv
from dataclasses import replace
from decimal import Decimal as D
from pathlib import Path
import polars as pl

from arbbench.grid import write
from arbbench.panel import BT, TABLES, inspect, PCF, META
from arbbench.protocol import PANEL, REF, record, sample, guard
from backtest_review.verify_cash import verify
from hft_platform.arb import CreationRedemptionEngine, MultiAssetPortfolio, FeeSchedule, load_pcf

HERE = Path(__file__).parent


def cross():
    code = "159919.SZ"
    record("stage_cash_terms","basket",[REF],symbol=code)
    pcf = load_pcf(code,REF,PCF/"etf_cash_components_2026.parquet",PCF/"etf_components_2026.parquet",
                   META/"instrument_stock_2026.parquet")
    q = pl.read_parquet(sample(code)/"basket_quotes.parquet",columns=["wind_code","pre_close"])
    prices = {}
    for symbol, value in q.unique().iter_rows():
        if value and value>0:
            assert symbol not in prices
            prices[symbol] = D(value)/10000

    def execute(direction, pc=pcf, **terms):
        p = MultiAssetPortfolio(10000000)
        if direction=="create":
            for c in pc.components:
                if not c.is_cross_market:
                    p.seed_position(c.symbol,c.shares)
        else:
            p.seed_position(code,pc.unit_shares)
        event = getattr(CreationRedemptionEngine(**terms),direction)(p,pc,1,prices,0,FeeSchedule())
        p.check_invariants()
        if event.status=="REJECTED":
            assert p.cr_count==0 and not p.pending_settlements and p.cash_available==10000000
        return event

    report = {}
    for direction in ("create","redeem"):
        default = execute(direction)
        opts = dict(redeem_discount=D(".3"), enforce_redeem_ratio=True)
        enforced = execute(direction,**opts)
        local = execute(direction,ratio_scope="local",**opts)
        assert enforced.reason=="max_cash_ratio_exceeded" and local.status=="ACCEPTED"
        assert enforced.terms_status==local.terms_status=="SUMMARY_MATCH"
        expected = "fixed_cash_substitute" if direction=="create" else "redeem_cash_substitute"
        assert enforced.remote_preliminary==pcf.summary_cash_row[expected]
        numerator = enforced.cash_ratio_amount
        tests = {}
        for delta in (-1,0,1):
            pc = replace(pcf,nav_per_basket=(numerator+delta)/pcf.max_cash_ratio)
            test = execute(direction,pc,**opts)
            assert (test.status=="ACCEPTED")== (delta>=0)
            tests[str(delta)] = test.status
        report[direction] = dict(default_status=default.status, default_terms=default.terms_status,
            default_reason=default.reason, local_scope=local.status, numerator=numerator,
            cap=pcf.nav_per_basket*pcf.max_cash_ratio, cap_minus_numerator=tests,
            remote_summary=pcf.summary_cash_row[expected], calculated=enforced.remote_preliminary,
            sensitivity="redemption discount .30, both directions capped")
    return report


def gap():
    record("stage_gap","panel",["20260615"])
    with (HERE.parent/"arbbench/cash-results/trace.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    guard("panel",[r["day"] for r in rows])
    target, = [r for r in rows if r["day"]=="20260615" and r["arb_id"]=="ARB-0015"]
    def num(key):
        return D(target[key])
    original = num("requested_deposit")+num("estimated_cash")+num("mandatory")-num("pre_cr_cash")
    repriced = num("prior_deposit")+num("estimated_cash")+num("mandatory")-num("fixed_path_cash")
    assert num("gap")==original and num("fixed_path_gap")==repriced and repriced>0
    return dict(old_decision_buffer=num("opening_buffer"),old_shortfall=original,
                preclose_shortfall=repriced,delta=repriced-original,mode="fixed historical path")


if __name__=="__main__":
    record("stage_inventory","panel",PANEL)
    statuses = Counter(tuple(inspect(BT/d[:6]/d/(k+".parquet")) for k in TABLES) for d in PANEL)
    data = dict(inventory={",".join(k):v for k,v in statuses.items()},gap=gap(),cross=cross(),cash=verify())
    print(data)
    write(HERE/"controls.json",data)
