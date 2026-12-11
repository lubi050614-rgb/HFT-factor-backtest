import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import pyarrow.parquet as pq
import yaml

from sample_day import generate
from hft_platform.data import Market
from hft_platform.engine import Session
from hft_platform.ledger import Portfolio,dec
from hft_platform.native import NativeBook
from hft_platform.runner import run, read
from hft_platform.strategy import BaseStrategy,OrderIntent,Cancel

ROOT = Path(__file__).resolve().parents[1]
RULE = read(ROOT/"configs/rules/instruments.yaml")[0]
RISK = read(ROOT/"configs/risk/default.yaml")


class Script(BaseStrategy):
    def __init__(self,actions):
        self.actions = actions
        self.seen = []
    def on_market(self,ctx,depth,trades):
        self.seen.append((ctx.now,depth,trades))
        return self.actions.pop(ctx.now,())


def quote(t,q=30,spread=1,local=None):
    return Market(t,t if local is None else local,"quote",(((1.,q),),((1.+spread/1000,q),)))


def scenario(events,actions,model="conservative",latency=3):
    strategy = Script(actions)
    session = Session(events,Portfolio(10000),strategy,dict(RULE,lot=1),
        dict(model=model,entry_latency_ns=latency,resp_latency_ns=3,equity_grid_ns=10),
        dict(RISK,cooldown_ns=3))
    session.native = NativeBook(events,RULE["tick"],model,session.end+100)
    try:
        return session.run(),strategy
    finally:
        session.native.bot.close()


class Tests(unittest.TestCase):
    def test_cancel_fixture(self):
        fixture = json.loads((ROOT/"tests/fixtures/cancel_in_flight.json").read_text(encoding="utf8"))
        data = fixture["inputs"]
        events = [quote(0),quote(8),Market(9,9,"trade",("S",1.,40)),quote(20)]
        s,_ = scenario(events,{0:[OrderIntent("BUY",1.,data["order_qty"])],8:[Cancel(1)]})
        self.assertEqual([(r["ts"],r["qty"]) for r in s.history if r["status"] in ("ACCEPTED","PENDING_CANCEL","PARTIAL_FILL","CANCELLED")],
                         [(r["ms"],r["qty"]) for r in fixture["expected_local_events"]])
        self.assertEqual(s.orders[1].reported,0)
        self.assertEqual(s.p.position,10)

    def test_shared_liquidity(self):
        for px,expected in [(1.001,30),(1.,10)]:
            s,_ = scenario([quote(0),Market(5,5,"trade",("S",1.,40)),quote(10)],
                           {0:[OrderIntent("BUY",px,20)]*2})
            self.assertEqual(sum(t["qty"] for t in s.trades),expected)

    def test_queue_sensitivity(self):
        ev = [quote(0),quote(4,60),quote(5,30),Market(8,8,"trade",("S",1.,25)),quote(20)]
        results = [scenario(ev,{0:[OrderIntent("BUY",1.,20)]},m)[0].p.position
                   for m in ("conservative","power_prob_3")]
        self.assertEqual(results,[0,10])

    def test_guard_latency_and_clocks(self):
        ev = [quote(0,local=2),quote(3,spread=9,local=5),quote(9,local=10),quote(20)]
        s,strategy = scenario(ev,{2:[OrderIntent("BUY",1.,20)]})
        self.assertIn("PENDING_CANCEL",[r["status"] for r in s.history])
        self.assertEqual([r[0] for r in strategy.seen],[2,10,20])
        for anomaly in [quote(4,q=1),Market(4,4,"invalid",(),True)]:
            s,_ = scenario([quote(0),anomaly,quote(10)],{0:[OrderIntent("BUY",1.,20)]})
            self.assertEqual(s.history[-1]["status"],"CANCELLED")
        ev = [quote(0),Market(2,2,"trade",("S",1.,40)),quote(20)]
        self.assertEqual([scenario(ev,{0:[OrderIntent("BUY",1.,10)]},latency=l)[0].p.position for l in [1,3]],[10,0])

    def test_fees(self):
        rule = read(ROOT/"configs/rules/instruments.yaml")[2]
        p = Portfolio(1000000)
        for offset,expected in [("OPEN","2.3"),("CLOSE_YD","2.3"),("CLOSE_TODAY","23")]:
            i = OrderIntent("BUY",100,1,offset=offset)
            self.assertEqual(p.fee(rule,i,dec(100000),0)[1],dec(expected))

    def test_real_entrypoint_and_reproduction(self):
        with TemporaryDirectory() as temp:
            base = Path(temp)
            generate(base/"data")
            cfg = read(ROOT/"configs/runs/example.yaml")
            cfg["risk_guard"]["config_path"] = str(ROOT/"configs/risk/default.yaml")
            cfg["execution"]["rules_path"] = str(ROOT/"configs/rules/instruments.yaml")
            cfg["data"]["raw_path_template"] = "data"
            cfg["output"]["dir"] = "out"
            path = base/"run.yaml"
            cfg["data"]["cache_dir"] = "cache"
            for name in ["Smoke","Passive"]:
                cfg["strategy"]["entry_point"] = "hft_platform.strategy:"+name
                path.write_text(yaml.safe_dump(cfg))
                one,two = run(path),run(path)
                self.assertTrue(pq.read_table(one/"trades.parquet").equals(pq.read_table(two/"trades.parquet")))
                self.assertEqual(pq.read_table(one/"trades.parquet").num_rows,2)
                self.assertEqual(read(one/"summary.json")["models"],read(two/"summary.json")["models"])
