"""Synthetic regression for calendar, causal action selection and paired attribution."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from types import SimpleNamespace as Obj
from decimal import Decimal as D
import pyarrow as pa
import pyarrow.parquet as pq
from taskbench.tests import T
from taskbench.split_tests import late_ask
from .tests import quote
from .panel import inspect,ETF
from .panel_flow import signal,frozen
from .panel_report import bridge,summarize,align,paired
from .panel_cash import links
from .protocol import PANEL,guard


def baseline(day,pnl):
    return dict(day=day,policy='control',rounds=int(pnl!=0),creates=0,redeems=0,rejects=0,
                orders=0,pending=0,pnl=D(pnl),pcf_diff=0,at_est=D(pnl),premium=0,
                discount=D(pnl),split=None,passive=None,unfinished=None,left=None,positions=0)


def trade(t,pnl,side='PREMIUM'):
    return dict(start_ts=t,direction=side,net_pnl=D(pnl))


class Panel(unittest.TestCase):
    def test_dates(self):
        self.assertEqual(len(PANEL),75)
        self.assertEqual(sorted(set(PANEL)),list(PANEL))
        with patch('arbbench.protocol.locks',return_value={PANEL[0]}):
            with self.assertRaises(ValueError): guard('panel',[PANEL[0]])
            with self.assertRaises(ValueError): guard('panel',['20260915'])
            with self.assertRaises(ValueError): guard('basket',[PANEL[1]])
            self.assertTrue(guard('panel',[PANEL[1]]))

    def test_refuse_model_on_train_or_gap(self):
        for d in ['20260601','20260901','20260907','20260908','20260915']:
            with self.assertRaises(ValueError): frozen(d)

    def test_footer(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/'a.parquet'
            pq.write_table(pa.table(dict(wind_code=[ETF],ts=[123])),path)
            self.assertEqual(inspect(path),'ok')
            path.write_bytes(path.read_bytes()[:-10])
            self.assertEqual(inspect(path),'footer_invalid')

    def test_no_report_tie_lookahead(self):
        book = quote(ETF,'1.0','1.001',t=T-2000000000,n=300).payload
        ctx = Obj(now=T,market={ETF:book})
        y = {k:[0.,0.] for k in ('cover_1s','miss_1s','retry_miss_6s','miss_6s')}
        model = dict(levels=dict(cover_1s=.5,miss_1s=.5),models=dict(flow=dict(
            weights=y,names=['trade_net_100ms'],scale=dict(median=[0.],scale=[1.]))))
        from dataclasses import replace
        ctx.market[ETF] = replace(book,asks=((D('1.001'),100),))
        a = signal(late_ask(50,40),ctx,model,'synthetic')
        b = signal(late_ask(1000,40),ctx,model,'synthetic')
        self.assertEqual(a,b)
        self.assertEqual(a['cutoff'],T-1000001)
        ctx.market[ETF] = replace(ctx.market[ETF],local_ts=T)
        with self.assertRaises(ValueError): signal(late_ask(50,40),ctx,model,'synthetic')

    def test_match_by_time_and_direction(self):
        b = [trade(1,10),trade(2,11),trade(4,-3)]
        a = [trade(1,12),trade(2,17,'DISCOUNT'),trade(5,6)]
        paired = bridge(a,b)
        self.assertEqual(paired,dict(matched=1,new=2,lost=2,matched_pnl_change=2,unmatched_pnl_change=15))

    def test_pcf_post_trade_only(self):
        link = dict(est=D('40'),same_row=D('10'),aligned=D('43'),identity_error=D('0'))
        for direction,sign in [('PREMIUM',-1),('DISCOUNT',1)]:
            row = dict(creates=int(sign<0),redeems=int(sign>0),at_est=100,pnl=100-30*sign)
            trades = [dict(direction=direction,cr_status=status,baskets=1,at_est=pnl)
                      for status,pnl in [('ACCEPTED',90),('REJECTED',10)]]
            align(row,trades,link)
            self.assertEqual(row['aligned_pnl'],100+3*sign)
            self.assertEqual(trades[1]['aligned_pnl'],10)
            current = dict(row, pnl=100, cash_component_basis='estimate_until_publication')
            align(current,trades,link)
            self.assertEqual(current['aligned_pnl'],row['aligned_pnl'])
            align(row,trades,dict(link,aligned=None))
            self.assertIsNone(row['aligned_pnl'])
            with self.assertRaises(ArithmeticError):
                align(row,trades,dict(link,identity_error=D('.01')))

    def test_partial_and_displaced_round(self):
        def outcome(t,pnl,q):
            return dict(start_ts=t,direction='PREMIUM',cr_status='ACCEPTED',etf_shares=100,
                        etf_filled=q,at_est=D(pnl),aligned_pnl=D(pnl)+3)
        a = [outcome(1,30,100),outcome(2,-18,50)]
        b = [outcome(1,25,100),outcome(2,9,100),outcome(3,50,100)]
        result = paired('sample','candidate','base',a,b)
        self.assertEqual(result['aligned_completed'],5)
        self.assertEqual(result['aligned_partial'],-27)
        self.assertEqual(result['aligned_unmatched'],-53)
        self.assertEqual(result['aligned_total'],-75)

    def test_join_by_previous_date(self):
        day = dict(trade_date='2026-06-08',date='2026-06-08',pre_date='2026-06-05',
                   unit_subscribe_redeem=1000000)
        current,after = links([day])
        self.assertEqual(after['20260605'],current['20260608'])
        self.assertNotIn('20260608',after)
        with self.assertRaises(ValueError): links([day,day])

    def test_zero_days_and_pairing(self):
        a = [baseline(d,0) for d in range(10)]
        b = [baseline(d,100 if d==0 else 0) for d in range(10)]
        stats = summarize('example',b,a)
        self.assertEqual((stats['zero_days'],stats['mean_delta'],stats['equal']),(9,10,9))
        self.assertEqual(stats['drop_best_total'],0)
        with self.assertRaises(ValueError): summarize('example',b,a[::-1])
        self.assertIsNone(summarize('short',b[:4],a[:4])['ci_low'])
