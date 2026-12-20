"""Deterministic synthetic tests for the two directional diagnostics."""
from decimal import Decimal as D
from unittest import TestCase

from backtest_review.direction_run import SEC, sales
from backtest_review.direction_report import (
    avg, classify, dec, diagnostic, discount, effect, match, premium, read, thresholds,
)


def sale(age, symbol="A", qty=100, start=34200*SEC-28800*SEC):
    return dict(ts=start+age,symbol=symbol,qty=qty,side="SELL")


def sample(k,band,day="20260701",arm="base",edge="2",power="8000000",old="0.10",event=0):
    return dict(start="20260701",arm=arm,day=day,arb_id=k,direction="DISCOUNT",month=day[:6],
                policy="original",edge_bp=D(edge),power=D(power),old_net_ratio=D(old),band=band,
                event=event,factor=D("0.01"),power_band="low",old_band="low")


class SaleTests(TestCase):
    def replay(self,fills,start=5400*SEC,end=None):
        return sales(start,end or start+301*SEC,dict(A=100,B=100),dict(A=D(8),B=D(12)),fills)

    def test_partial_and_exact_boundary(self):
        r = self.replay([sale(SEC),sale(5*SEC,"B",70),sale(5*SEC+1,"B",30)])
        self.assertEqual(r["1"],dict(qty=100,value=1200))
        self.assertEqual(r["5"],dict(qty=30,value=360))
        self.assertEqual(r["30"],dict(qty=0,value=0))
        self.assertEqual(r["completed_ns"],5*SEC+1)
        self.assertEqual(r["lots"],{})

    def test_lunch_and_close_truncated(self):
        for s in [41400,53820]:
            start = (s-28800-3)*SEC
            r = self.replay([],start)
            self.assertIsNone(r["5"])
            self.assertIsNone(r["completed_ns"])
            self.assertEqual(r["1"]["value"],2000)
            self.assertEqual(r["end"]["qty"],200)
        r = self.replay([],end=5404*SEC)
        self.assertIsNone(r["5"])

    def test_wrong_round_or_time(self):
        for f in ([sale(-1)],[sale(1,"Z")],[sale(1,"A",101)],[sale(1),sale(2)],
                  [sale(2),sale(1,"B")],[dict(sale(1),side="BUY")],[sale(302*SEC)]):
            with self.assertRaises((ValueError,ArithmeticError)):
                self.replay(f)

    def test_completion_checks_quantities(self):
        r = self.replay([sale(5*SEC),sale(5*SEC,"B")])
        r.update(raw_gap="10",stress="1",receipt=5400*SEC)
        x = dict(basket="100",residual_ratio="0.09")
        self.assertEqual(discount(x,r)["event"],0)
        r["completed_ns"] += 1
        with self.assertRaisesRegex(ValueError,"completion"):
            discount(x,r)

    def test_premium_timing_and_units(self):
        t = dict(forecast_qty=50,forecast_ref="500",excess=30,reduced=10,deposit="800")
        x = dict(sub_qty="50",deposit="550",basket="5000")
        y = dict(actual_sub_qty="70",actual_sub_ref="710",actual_deposit="800")
        mark = dict(shares="70",close_value="750")
        r = premium(x,y,t,mark)
        self.assertEqual((r["event"],r["ref_error"],r["extra_deposit"],r["cost_move"]),(1,210,250,40))
        with self.assertRaises(ValueError):
            premium(x,y,t,dict(mark,shares=71))


class PairTests(TestCase):
    def test_july_original_only(self):
        x = read(dec.OUT,"features")
        cuts = thresholds(x)
        keep = [r for r in x if r["day"][:6]=="202607" and r["arm"]!="dynamic"]
        self.assertEqual(cuts,thresholds(keep))
        self.assertEqual(round(cuts["DISCOUNT"]["residual_ratio"],5),D("0.06117"))
        self.assertEqual(round(cuts["PREMIUM"]["new_sub_ratio"],5),D("0.09183"))
        example = dict(keep[0])
        signal = "new_sub_ratio" if example["direction"]=="PREMIUM" else "residual_ratio"
        example[signal] = str(cuts[example["direction"]][signal])
        self.assertEqual(classify(example,cuts)["band"],"high")

    def test_match_limits(self):
        h = sample("h","high")
        l = sample("l","low",edge="3",power="9000000",old="0.35")
        self.assertEqual(list(match([h,l])),[(h,l,3)])
        for field,bad in (("power",D(9000001)),("edge_bp",D("3.01")),("old_net_ratio",D("0.351")),
                          ("arm","dynamic"),("day","20260702"),("direction","PREMIUM")):
            self.assertEqual(list(match([h,dict(l,**{field:bad})])),[])

    def test_outcomes_cannot_change_assignment(self):
        x = [sample("h","high"),sample("b","low"),sample("a","low",event=1)]
        self.assertEqual([l["arb_id"] for h,l,d in match(x)],["a"])
        for r in x:
            r["event"]=1-r["event"]
        self.assertEqual([l["arb_id"] for h,l,d in match(list(reversed(x)))],["a"])

    def test_day_weighting_and_missing_values(self):
        pairs = [dict(day=d,high_event=h,low_event=l,gap=h-l)
                 for d,h,l in (("a",1,0),("a",1,0),("b",0,1))]
        self.assertEqual(effect(pairs)["equal_day"],0)
        self.assertEqual(effect(pairs)["pooled"],D(1)/3)
        self.assertIsNone(avg([None]))
        self.assertEqual(avg([0,None,1]),D("0.5"))

    def test_leave_day(self):
        summary,pairs,drops = [],[],[]
        rows = [sample("h","high",event=1),sample("l","low"),
                sample("h","high","20260702"),sample("l","low","20260702",event=1)]
        diagnostic("DISCOUNT",rows,summary,pairs,drops,[])
        self.assertEqual(summary[0]["min_leave_day"],-1)
        self.assertEqual(len(pairs),2)
        self.assertEqual(len(drops),2)

class BatchTests(TestCase):
    def test_last_quote_not_used_to_set_order_limit(self):
        from backtest_review import direction_gap as gap
        from backtest_review.test_phase import PCF, STOCK, START, MS
        def quote(ts,ask,qty):
            q = dict.fromkeys(gap.stream.DEPTH,0)
            q.update(ts=ts,wind_code=STOCK,pre_close=100000,last_price=100000,
                     ask_price_1=ask,ask_volume_1=qty)
            return q
        local = START+3*SEC+MS
        tape = [quote(START,100000,100),quote(START+3*SEC,101000,100)]
        late = gap.changed_legs(tape,local,"159915.SZ",PCF.component_map(),{STOCK:100})
        self.assertEqual(late["mechanical"],100)
        self.assertEqual(late["changes"][0]["limit"],D("10.02"))
        self.assertTrue(late["changes"][0]["same_batch"])
        current = gap.changed_legs(tape,local,STOCK,PCF.component_map(),{})
        self.assertEqual(current["mechanical"],0)
        self.assertFalse(current["changes"])
        tape[1] = quote(START+3*SEC,100100,40)
        partial = gap.changed_legs(tape,local,"159915.SZ",PCF.component_map(),{STOCK:60})
        self.assertEqual(partial["changes"][0]["visible_qty"],40)

    def test_updated_after_arrival_does_not_participate(self):
        import polars as pl
        from backtest_review.direction_clock import inspect
        t = pl.DataFrame(dict(seq=[1,2,3],ts=[1,1,2],source=["A","B","C"],
                basket_age=[4,1,2],p_band=["above","below","above"],
                p_sub_qty=[7,11,33],p_deposit=[10,20,30]))
        z = inspect(t,dict(seq=1,ts=1,direction="PREMIUM",sub_qty=7,arb_id="test"))
        self.assertEqual((z["initial"],z["last"],z["stocks"],z["last_band"]),(7,11,1,"below"))

    def test_archived_mechanism(self):
        from backtest_review.direction_timing import process, OUT
        self.assertEqual(process(OUT/"timing"),(129,222))

class ArchiveTests(TestCase):
    def test_archive_gate_and_direction(self):
        from backtest_review import direction_report as dr
        stats = dr.process(dr.OUT)
        rows = {r["direction"]:r for r in stats if r["policy"]=="original" and r["month"]=="202608"}
        self.assertEqual(rows["DISCOUNT"]["result"],"candidate")
        self.assertEqual(rows["DISCOUNT"]["pairs"],26)
        self.assertEqual(rows["DISCOUNT"]["high_events"],3)
        self.assertEqual(rows["DISCOUNT"]["low_events"],0)
        self.assertEqual(rows["PREMIUM"]["result"],"not_validated")
        self.assertEqual(rows["PREMIUM"]["pairs"],4)

    def test_changed_execution_is_rejected(self):
        import json
        from backtest_review import direction_report as dr
        data = json.loads((dr.OUT/"replay.json").read_text(encoding="utf8"))
        data["days"]["20260716"]["base"]["fills"] = "changed"
        with self.assertRaisesRegex(ValueError,"events"):
            dr.validated_days(data)
