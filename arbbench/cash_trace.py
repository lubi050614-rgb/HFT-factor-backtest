"""One instrumented 159915 replay. No strategy or ledger changes."""
import csv
from decimal import Decimal as D
import json
from unittest.mock import patch
from . import panel_run as panel
from .protocol import record,sha

OUT = panel.OUT.parent/'cash-results'
DAY = '20260615'


def write(name,rows):
    OUT.mkdir(exist_ok=True)
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


class Observe(panel.Routed):
    def _open(self,ctx,book,premium,threshold):
        intent=super()._open(ctx,book,premium,threshold)
        if intent is None or not premium:
            return intent
        if ctx.fee_schedule.create_fee_rate or ctx.fee_schedule.cr_fixed_fee:
            raise ValueError('check CR fees before using this trace')
        legs=self._legs[True]
        stock=sum(leg.qty*leg.limit+ctx.portfolio.calc_trade_fee(
            symbol,False,'BUY',leg.qty*leg.limit,ctx.fee_schedule)['total'] for symbol,leg in legs.items())
        sub=sum(leg.deposit or leg.cash for leg in legs.values())
        need=stock+sub+max(0,ctx.pcf.est_cash_component*self.baskets)
        if need>ctx.portfolio.cash_available: raise ArithmeticError('admission failed')
        self.trace=dict(day=DAY,arb_id=self.arb_id,decision_ns=ctx.now,
            opening_cash=ctx.portfolio.cash_available,previous_frozen=ctx.portfolio.cash_frozen_sub_deposit,
            stock_ceiling=stock,planned_sub=sub,estimated_cash=ctx.pcf.est_cash_component*self.baskets,
            required=need,opening_buffer=ctx.portfolio.cash_available-need)
        return intent


class Trace(panel.PanelReplay):
    rows=[]
    def _cr_arrival(self,intent):
        cash=self.portfolio.cash_available
        super()._cr_arrival(intent)
        event=self.cr_events_log[-1]
        if event.direction!='CREATE': return
        info=self.strategy.trace
        if not event.tag.startswith(info['arb_id']+':'): raise ValueError('mismatched event')
        must=sum(v['amount'] for v in event.cash_substitutions.values() if v['flag']=='MUST')
        need=max(0,event.est_cash_component_total)+must+event.sub_deposit_frozen+event.cr_fee
        # Price-basis sensitivity only. Do not feed the alternative back to the strategy.
        components=self.pcf.component_map()
        prior=reference=D(0)
        for code,sub in event.cash_substitutions.items():
            if sub['flag']=='MUST': continue
            close=self.market.get(code).pre_close
            if close<=0: raise ValueError('missing adjusted reference')
            reference+=sub['reference_amount']
            prior+=sub['shares']*close*(1+components[code].premium_ratio)
        reprice=prior-event.sub_deposit_frozen
        available=cash-sum(r['reprice'] for r in self.rows if r['status']=='ACCEPTED')
        if event.status=='ACCEPTED':
            if cash-need!=self.portfolio.cash_available: raise ArithmeticError('creation ledger')
        elif event.reason!='insufficient_cash' or cash>=need or cash!=self.portfolio.cash_available:
            raise ValueError('unexplained rejection')
        self.rows.append(dict(**info,cr_ns=self.now,stock_paid=info['opening_cash']-cash,
             pre_cr_cash=cash,requested_deposit=event.sub_deposit_frozen,mandatory=must,cr_need=need,
             gap=max(0,need-cash),status=event.status,post_cr_cash=self.portfolio.cash_available,
             post_cr_frozen=self.portfolio.cash_frozen_sub_deposit,reference=reference,
             prior_deposit=prior,reprice=reprice,fixed_path_cash=available,
             fixed_path_gap=max(0,need+reprice-available)))


def run():
    record('cash_trace','panel',[DAY],policy='original')
    folder=panel.STORE/'cash_trace'
    Trace.rows=[]
    with patch.object(panel,'RUN',folder),patch.object(panel,'PanelReplay',Trace),patch.object(panel,'Routed',Observe):
        panel.simulate(DAY,['original'])
    name='original.json'
    control=folder/'control'
    with patch.object(panel,'RUN',control):
        panel.simulate(DAY,['original'])
    if sha(folder/DAY/name)!=sha(control/DAY/name):
        raise ArithmeticError('observed account differs')
    data=json.loads((folder/DAY/name).read_text())
    if len(Trace.rows)!=data['summary']['creates']+data['summary']['cr_rejected']:
        raise ValueError('missing event')
    write('trace.csv',Trace.rows)
    print('verified',len(Trace.rows),'creation requests and identical account')


if __name__=='__main__':run()
