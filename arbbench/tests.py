"""Synthetic tasks use no historical market data."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from decimal import Decimal as D
from dataclasses import replace
from hft_platform.arb import (ArbRiskConfig,ArbRiskGuard,ArbSession,CreationRedemptionEngine,
    FeeSchedule,InstantArbStrategy,MarketEvent,MultiAssetPortfolio,PCFComponent,
    PCFSnapshot,QuoteBook,SubstituteFlag,analyze_round_trips)
from .parallel import ParallelArbStrategy
from .audit import reconcile
from .monitor import ObservedArb
from .protocol import REF,RESULT,guard,output,sample,dump

ETF='159915.SZ'
STOCK='300001.SZ'
REMOTE='600001.SH'
LOCAL=PCFComponent(STOCK,'SZSE',100,SubstituteFlag.FORBID,False)
PCF=PCFSnapshot(ETF,'SZSE','2026-09-01',1000,D(2),D(3),D('.8'),D(1000),(LOCAL,))
CROSS=PCFComponent(REMOTE,'SSE',100,SubstituteFlag.ALLOW,True,D('.1'))

def quote(s,bid,ask,t=100,n=1000):
    b=QuoteBook(s,t,t,((D(bid),n),),((D(ask),n),),D(bid),D(bid))
    return MarketEvent(t,t,s,'quote',b)

class Reject(CreationRedemptionEngine):
    def create(self,portfolio,pcf,baskets,ref_prices,ts,*args,**kwargs):
        return self._event(pcf,baskets,ts,'CREATE').reject('injected_failure')

def simulate(mode,extra=(),pcf=PCF,seed=None,engine=None,shift=False,observed=False,
             cash=10000,fee_schedule=None):
    prem=mode in ('A','C')
    default={ETF:1000} if prem else {STOCK:100}
    seed=default if seed is None else seed
    portfolio=MultiAssetPortfolio(cash)
    for s,n in seed.items(): portfolio.seed_position(s,n)
    etf=quote(ETF,'1.10','1.11') if prem else quote(ETF,'.89','.9')
    stock=quote(STOCK,'9.99','10')
    events=[stock,etf,*extra,replace(etf,exch_ts=200,local_ts=200,payload=replace(etf.payload,
            exch_ts=200,local_ts=200))]
    if shift:
        # Same shock and opening inventory for serial vs parallel.
        events.append(quote(ETF,'1.09','1.10',112) if prem else quote(STOCK,'9.98','9.99',112))
    opts=dict(max_daily_rounds=1,enable_premium=prem,enable_discount=not prem,exit_mode='legacy')
    if observed: strategy=ObservedArb('.',**opts)
    elif mode in ('A','B'): strategy=InstantArbStrategy(**opts)
    else: strategy=ParallelArbStrategy(**opts)
    instance=ArbSession(events,pcf,portfolio,engine or CreationRedemptionEngine(single_market_settlement_days=0),
        strategy,fee_schedule or FeeSchedule(cr_fixed_fee='.1'),ArbRiskGuard(ArbRiskConfig(msg_fee=D('.01')),seed),
        entry_latency_ns=5,resp_latency_ns=5,cr_latency_ns=5,equity_grid_ns=10).run()
    rows=analyze_round_trips(instance)
    for r in rows: reconcile(r)
    base=sum(n*instance.market.get(s).mark_price for s,n in seed.items())
    diff=instance.equity_curve[-1]['equity']-cash-base-sum(r['net_pnl'] for r in rows)
    if diff: raise AssertionError(f'{mode} accounting mismatch {diff}')
    return instance

class Acceptance(unittest.TestCase):
    def test_guards(self):
        for d in ['20260915','20261020','20260601','20260908','2026-09-01']:
            with self.assertRaises(ValueError): guard('basket',[d])
        with patch('arbbench.protocol.locks',return_value={REF}):
            for f in (lambda:sample(ETF),lambda:output(ETF,'original')):
                with self.assertRaises(ValueError): f()

    def test_four(self):
        for mode in 'ABCD':
            s=simulate(mode)
            self.assertEqual(len(s.cr_events_log),1)
            self.assertEqual(s.cr_events_log[0].status,'ACCEPTED')
            self.assertEqual(len(s.trades_log),2)
            if mode in 'CD':
                self.assertEqual(s.strategy.outcome,'restored')
                self.assertFalse(s.strategy.residual)
                self.assertEqual(len(set(t['exchange_ts'] for t in s.trades_log)),1)

    def test_shock(self):
        for ref,new in [('A','C'),('B','D')]:
            self.assertGreater(analyze_round_trips(simulate(new,shift=True))[0]['net_pnl'],
                               analyze_round_trips(simulate(ref,shift=True))[0]['net_pnl'])

    def test_seed(self):
        for mode in 'CD':
            s=simulate(mode,seed={})
            self.assertFalse(s.orders_log)
            self.assertGreater(s.strategy.skips['seed_shortfall'],0)

    def test_failed_stock_buy(self):
        s=simulate('C',[quote(STOCK,'10.1','10.2',102)])
        self.assertFalse(s.cr_events_log)
        self.assertEqual(s.strategy.cr_status,'opening_shortfall')
        self.assertEqual(s.strategy.outcome,'failed_flat')

    def test_partial_sell(self):
        s=simulate('C',[quote(ETF,'1.10','1.11',102,400)])
        self.assertEqual(s.strategy.cr_status,'ACCEPTED')
        self.assertTrue(any(t['tag'].endswith(':CHASE') for t in s.orders_log))
        self.assertEqual(s.strategy.residual.get(ETF),600)

    def test_partial_etf(self):
        s=simulate('D',[quote(ETF,'.89','.9',102,500)])
        self.assertFalse(s.cr_events_log)
        self.assertEqual(s.strategy.outcome,'failed_residual')
        self.assertEqual(s.strategy.residual,{ETF:500})

    def test_reject(self):
        s=simulate('C',engine=Reject())
        self.assertEqual(s.strategy.cr_status,'REJECTED')
        self.assertEqual(s.strategy.residual,{STOCK:100})
        self.assertEqual(s.strategy.outcome,'failed_residual')

    def test_cross_market_delivery(self):
        pcf=replace(PCF,components=(LOCAL,CROSS))
        s=simulate('D',[quote(REMOTE,'4','4.01')],pcf)
        self.assertNotIn(REMOTE,[t['symbol'] for t in s.trades_log])
        self.assertIn(REMOTE,s.cr_events_log[0].cash_substitutions)
        self.assertEqual(s.strategy.outcome,'restored')

    def test_monitor_nonzero(self):
        for mode in 'AB':
            ref=simulate(mode)
            obs=simulate(mode,observed=True)
            self.assertEqual(ref.orders_log,obs.orders_log)
            self.assertEqual(analyze_round_trips(obs),analyze_round_trips(ref))
            self.assertEqual(len(obs.strategy.triggers),1)

    def test_unquoted_exit(self):
        s=simulate('B',extra=[quote(STOCK,'9.99','10',102,10)],observed=True)
        gaps=[r for r in s.strategy.rows if r['band']=='unquoted_exit']
        self.assertTrue(gaps)
        self.assertTrue(all(r['edge_yuan'] is None for r in gaps))

    def test_repeated_terminal_event(self):
        s=simulate('C')
        history=s.strategy.history.copy()
        event=SimpleNamespace(symbol=ETF,status='FILLED',tag='ARB-0001:ETF_SELL')
        self.assertIsNone(s.strategy.on_order_event(None,event))
        self.assertIsNone(s.strategy.on_cr_event(None,s.cr_events_log[0]))
        self.assertEqual(s.strategy.history,history)

    def test_reservation(self):
        p=MultiAssetPortfolio(12000)
        p.seed_position(ETF,1000)
        self.assertTrue(p.reserve_order(1,ETF,True,'SELL',D('1.10'),1000,FeeSchedule(),1))
        self.assertFalse(p.reserve_order(2,ETF,True,'SELL',D('1.10'),1000,FeeSchedule(),1))
        self.assertFalse(sum(p.delivery_plan(ETF,True,1000).values()))
        p.release_order(1)
        self.assertEqual(p.get_bucket(ETF).sellable(True),1000)

    def test_cash_cap(self):
        pcf=replace(PCF,components=(LOCAL,CROSS),max_cash_ratio=D('.1'))
        s=simulate('C',[quote(REMOTE,'4','4.01')],pcf)
        self.assertFalse(s.orders_log)

    def test_delayed_match(self):
        s=simulate('D',engine=CreationRedemptionEngine(single_market_settlement_days=1))
        self.assertTrue(any(not x.settled for x in s.portfolio.pending_settlements))
        self.assertEqual(s.strategy.outcome,'restored')

    def test_mixed_cash_inventory(self):
        s=simulate('C',cash=10)
        self.assertFalse(s.orders_log)

    def test_bad_audit(self):
        r=analyze_round_trips(simulate('A'))[0]
        r['net_pnl']+=1
        with self.assertRaises(ArithmeticError): reconcile(r)

    def test_grid_matches_original_with_cooldown_and_cash_check(self):
        from .grid import Scan, Screened, Replay, runner
        for premium in (True,False):
            prices = ('1.10','1.11') if premium else ('.89','.90')
            events = sorted([quote(STOCK,'9.99','10',100),quote(ETF,*prices,100),
                             quote(ETF,*prices,140),quote(ETF,*prices,230)],
                            key=lambda e:(e.exch_ts,e.symbol))
            signals,n = Scan(min_premium_bps=1,min_discount_bps=1).scan(
                events,PCF,runner.ArbExecution())
            self.assertEqual(n,4)
            self.assertEqual(len(signals),3)
            for cash in (100,10000):
                def execute(session,strategy):
                    st=strategy(min_premium_bps=3,min_discount_bps=5,cooldown_ns=100)
                    st.candidates=signals
                    return session(events,PCF,MultiAssetPortfolio(cash),CreationRedemptionEngine(),
                                   st,FeeSchedule(),ArbRiskGuard(ArbRiskConfig(),{}),
                                   entry_latency_ns=5,resp_latency_ns=5,cr_latency_ns=5,
                                   equity_grid_ns=10).run()
                ref=execute(ArbSession,InstantArbStrategy)
                test=execute(Replay,Screened)
                self.assertEqual(len(ref.strategy.round_triggers),2 if cash>100 else 0)
                self.assertEqual(test.strategy.round_triggers,ref.strategy.round_triggers)
                self.assertEqual(test.orders_log,ref.orders_log)
                self.assertEqual(test.equity_curve,ref.equity_curve)

    def test_grid_threshold_boundary(self):
        from .grid import Signal
        quote0=Signal(123,True,D('300'),D('100'),{}, {})
        self.assertTrue(quote0.clears(3,5))
        self.assertFalse(replace(quote0,premium=False).clears(3,5))
        self.assertFalse(replace(quote0,numerator=D('299.999')).clears(3,1))

def run():
    x=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Acceptance))
    if not x.wasSuccessful(): raise SystemExit(1)
    examples=[]
    for mode in 'ABCD':
        s=simulate(mode,shift=True)
        examples.append(dict(mode=mode,rounds=analyze_round_trips(s),trades=s.trades_log))
    import json
    dump(RESULT/'synthetic.json',json.loads(json.dumps(examples,default=str)))

if __name__=='__main__': run()
