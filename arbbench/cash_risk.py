"""Ex-post cash diagnostics on the verified daily account panel. No new trading rules."""
import csv
import json
from decimal import Decimal as D
from statistics import median
import numpy as np
import polars as pl
from .panel import OUT as SOURCE,STORE,ETF,ready
from .protocol import record,PANEL,guard,sha,dump
from .cash_trace import write,OUT,DAY


def rows(name):
    path=SOURCE/(name+'.csv')
    checks=json.loads((SOURCE/'checks.json').read_text())
    if sha(path)!=checks['files'][path.name]: raise ValueError('changed panel input')
    with path.open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))


def pcf_check(d):
    guard('panel',[d])
    folder=STORE/ETF/d
    pcf=json.loads((folder/'pcf.json').read_text())
    q=pl.read_parquet(folder/'basket_quotes.parquet',columns=['wind_code','pre_close']).unique()
    if q['wind_code'].n_unique()!=len(q): raise ValueError('ambiguous adjusted close')
    price=dict(q.iter_rows())
    must=physical=D(0)
    for item in pcf['components']:
        if item['substitute_flag']=='MUST':
            must+=D(item['fixed_create_cash'])
        elif item['shares']:
            physical+=item['shares']*D(price[item['symbol']])/10000
    if must+physical+D(pcf['est_cash_component'])!=D(pcf['nav_per_basket']):
        raise ArithmeticError('prior price basis')
    return must,D(pcf['nav_per_basket'])


def day_stats(group):
    x=np.array([r['net_redeem'] for r in group],float)
    y=np.array([r['error'] for r in group],float)
    change=x*y
    # Descriptive month-centered decomposition, not an out-of-sample forecast.
    base=sum(x[ix].sum()*y[ix].mean() for ix in (
        [i for i,r in enumerate(group) if r['day'][:6]==m] for m in sorted({r['day'][:6] for r in group})))
    return dict(n=len(x),adverse=int((change<0).sum()),favorable=int((change>0).sum()),
                corr=float(np.corrcoef(x,y)[0,1]) if np.ptp(x) and np.ptp(y) else None,
                cash_effect=float(change.sum()),
                month_mean_component=float(base),within_month_component=float(change.sum()-base),
                omit_worst=float(change.sum()-change.min()))


def run():
    record('cash_risk','panel',PANEL,scope='independent resets, ex-post PCF only')
    c={r['day']:r for r in rows('cash_alignment')}
    checks={d:pcf_check(d) for d in ready()}
    with (OUT/'trace.csv').open(encoding='utf-8-sig') as f:
        trace={r['arb_id']:r for r in csv.DictReader(f)}
    rr=rows('rounds')
    daily,failed,detail=[],[],[]
    for a in rows('accounts'):
        d,k=a['day'],a['policy']
        if a['aligned_pnl'] in (None,'') or k not in ('original','original10'):continue
        guard('panel',[d])
        est=D(c[d]['est'])
        estimated = a.get('cash_component_basis') == 'estimate_until_publication'
        e=D(c[d]['aligned'])-est
        must,nav=checks[d]
        net=int(a['redeems'])-int(a['creates'])
        cash=D('10000000')
        reserve=D(0)
        previous=0
        block=sorted((r for r in rr if r['day']==d and r['policy']==k),key=lambda r:int(r['start_ts']))
        for r in block:
            if int(r['start_ts'])<previous or D(r['message_fee']) or D(r['settlement_cash_flow']):
                raise ValueError('flow reconstruction requires serial independent sessions')
            previous=int(r['end_ts'])
            create=r['direction']=='PREMIUM'
            accepted=r['cr_status']=='ACCEPTED'
            effect=(1-2*int(create))*e if accepted else D(0)
            if D(r['at_est'])+effect!=D(r['aligned_pnl']):raise ArithmeticError('outcome')
            if k=='original':
                detail.append(dict(day=d,arb_id=r['arb_id'],direction=r['direction'],status=r['cr_status'],
                    trigger=r['est_net'],pcf_effect=effect,adjusted_edge=D(r['est_net'])+effect,
                    at_est=r['at_est'],aligned=r['aligned_pnl'],residual=D(r['residual_mark_value'])-D(r['pending_value'])))
            if create and accepted: reserve+=D(r['sub_frozen'])
            if d==DAY and k=='original':
                t=trace[r['arb_id']]
                if cash!=D(t['opening_cash']) or reserve!=D(t['post_cr_frozen']):
                    raise ArithmeticError('observed balance mismatch')
            if r['cr_status']=='REJECTED':
                if not create or D(r['etf_cash_flow']) or D(r['cr_cash_flow']):raise ArithmeticError('nonstandard unwind')
                after=cash+D(r['stock_cash_flow'])-D(r['fees_and_tax'])
                short=None
                if r['cr_reason']=='insufficient_cash':
                    short=D(r['sub_frozen'])+(max(0,est) if estimated else est)+must-after
                    if short<=0 or (d==DAY and k=='original' and short!=D(t['gap'])):
                        raise ArithmeticError('unexplained rejection')
                failed.append(dict(day=d,policy=k,arb_id=r['arb_id'],reason=r['cr_reason'],available_before=cash,
                    stock_net_cost=cash-after,available_after=after,prior_deposit=reserve,requested_deposit=r['sub_frozen'],
                    mandatory=must,est=est,shortage=short,marked_inventory=r['residual_mark_value'],marked_pnl=r['aligned_pnl']))
            cash+=sum(D(r[col]) for col in ('stock_cash_flow','etf_cash_flow','cr_cash_flow'))-D(r['fees_and_tax'])
        component = net*est if estimated else D(a['pcf_diff'])
        frozen = (int(a['creates'])*max(0,est)+int(a['redeems'])*max(0,-est)) if estimated else D(0)
        marked=component-D(a['marked_pending'])
        pnl=D(a['aligned_pnl'])
        if (pnl!=D(a['at_est'])+net*e or
            pnl!=cash+reserve+frozen+D(a['marked_pending'])+net*e-D(a['pcf_diff'])
                 +D(a['holdings_mark'])-D('10000000')):
            raise ArithmeticError(('cash bridge',d,k))
        daily.append(dict(day=d,policy=k,est=est,actual=c[d]['aligned'],error=e,unit_error_bp=e*10000/nav,
            creates=a['creates'],redeems=a['redeems'],net_redeem=net,pcf_effect=net*e,at_est=a['at_est'],aligned=pnl,
            deposits=reserve,component_frozen=frozen,sub_cost_mark=marked,net_sub_receivable=reserve-marked,available_eod=cash,
            holdings=a['holdings_mark'],rejects=a['rejects']))
    write('daily.csv',daily)
    write('rejected.csv',failed)
    write('rounds.csv',detail)
    stats={k:day_stats([r for r in daily if r['policy']==k]) for k in ('original','original10')}
    gaps=[r['shortage'] for r in failed if r['policy']=='original' and r['shortage']]
    stats.update(median_shortage=float(median(gaps)),max_shortage=float(max(gaps)),prior_price_checks=len(checks))
    dump(OUT/'checks.json',stats)
    print(stats)


if __name__=='__main__':run()
