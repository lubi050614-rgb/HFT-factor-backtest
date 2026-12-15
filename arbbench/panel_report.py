"""Paired daily attribution with zero days retained and explicit PCF marking sensitivity."""
import json
from decimal import Decimal as D
from datetime import date
from pathlib import Path
import numpy as np
from .panel_run import RUN,RULES,TEST
from .panel import STORE,ETF,OUT,CAL,ready,verified,write
from .protocol import PANEL,CONFIGS,guard,record,sha,dump
from .audit import reconcile
from .panel_cash import audit as cash_audit
from .panel_view import render

ZERO = D(0)
NUMERIC = ('theoretical_edge','etf_slippage','basket_slippage','cash_sub_pnl','legging_pnl',
           'fees_and_tax','net_pnl','etf_cash_flow','stock_cash_flow','cr_cash_flow',
           'settlement_cash_flow','residual_mark_value','pending_value','est_net')


def key(r):
    return r['start_ts'],r['direction']


def align(row,rounds,link):
    """Revalue accepted CR obligations only, after the last decision of the session."""
    aligned = link['aligned']
    if aligned is not None and link['identity_error']!=ZERO:
        raise ArithmeticError('published NAV does not reconcile to closing basket')
    for r in rounds:
        signed = (-1 if r['direction']=='PREMIUM' else 1)*r['baskets'] if r['cr_status']=='ACCEPTED' else 0
        r['aligned_pnl'] = r['at_est']+signed*(aligned-link['est']) if aligned is not None else None
    row['aligned_pnl'] = row['aligned_premium'] = row['aligned_discount'] = None
    if aligned is None: return
    row['aligned_pnl'] = row['at_est']+(row['redeems']-row['creates'])*(aligned-link['est'])
    for side in ('premium','discount'):
        row['aligned_'+side] = sum((r['aligned_pnl'] for r in rounds if r['direction']==side.upper()),ZERO)
    basis = link['est'] if row.get('cash_component_basis') == 'estimate_until_publication' else link['same_row']
    if (row['aligned_premium']+row['aligned_discount']!=row['aligned_pnl']
            or row['aligned_pnl']!=row['pnl']+(row['redeems']-row['creates'])*(aligned-basis)):
        raise ArithmeticError('cash alignment bridge')


def account(data,d,name,pcf,meta):
    s = data['summary']
    if (data['day']!=d or data['policy']!=name or data['source']!=meta['hashes']
            or data['raw_config']!=sha(CONFIGS/'arb_159915.yaml') or data['calendar']!=sha(CAL)
            or s['daily'][0]['trade_date']!=date.fromisoformat(d).isoformat()
            or not s['reconciliation_passed'] or D(s['reconciliation_diff'])
            or D(s['initial_equity'])!=10000000 or s['etf_symbol']!=ETF):
        raise ValueError(('account inputs',d,name))
    rows = []
    basis = s.get('cash_component_basis', 'legacy_same_row')
    if basis == 'estimate_until_publication':
        if s['unannounced_components'] != s['cr_count']:
            raise ValueError('daily reset account contains prior-day adjustments')
        cash = ZERO
    elif basis == 'legacy_same_row':
        cash = D(pcf['actual_cash_component'])-D(pcf['est_cash_component'])
    else:
        raise ValueError('unknown cash component basis')
    for raw in data['rounds']:
        r = dict(raw,**{k:D(raw[k]) for k in NUMERIC})
        reconcile(r)
        if r['trade_date']!=s['daily'][0]['trade_date'] or r['etf_shares']!=1000000:
            raise ValueError('wrong day or quantity')
        sign = -1 if r['direction']=='PREMIUM' else 1
        diff = sign*cash*r['baskets'] if r['cr_status']=='ACCEPTED' else ZERO
        rows.append(dict(day=d,policy=name,**r,pcf_diff=diff,at_est=r['net_pnl']-diff))
    pnl = D(s['net_pnl'])
    if (len(set(map(key,rows)))!=len(rows) or len(rows)!=s['rounds']
        or sum(r['net_pnl'] for r in rows)!=pnl or D(s['final_equity'])-D(s['initial_equity'])!=pnl
        or sum(r['pcf_diff'] for r in rows)!=cash*(s['redeems']-s['creates'])
        or sum(r['pending_count'] for r in rows)!=s['pending_settlements']):
        raise ArithmeticError(('day totals',d,name))
    if name=='flow':
        if d not in TEST or len(data['route'])!=s['creates']: raise ValueError('forward scope')
        for q in data['route']:
            t = data['sales'][q['key']]
            if (q['book_ts']>q['cutoff'] or q['cutoff']>=q['decision'] or t['start']!=q['decision']
                    or t['post']!=q['switch'] or t['first']!=(500000 if q['switch'] else 1000000)):
                raise ValueError('routing')
    routed = name not in ('original10','original')
    sales = list(data['sales'].values())
    if routed and len(sales)!=s['creates']: raise ValueError('missing sales')
    diff = cash*(s['redeems']-s['creates'])
    return dict(day=d,policy=name,threshold=10 if name=='original10' else 1,
                rounds=len(rows),creates=s['creates'],redeems=s['redeems'],rejects=s['cr_rejected'],
                pending=s['pending_settlements'],positions=len(s['residual_positions']),
                orders=s['orders'],marked_pending=s['pending_net_value'],fees=s['fees_and_tax'],
                holdings_mark=sum((r['residual_mark_value']-r['pending_value'] for r in rows),ZERO),
                etf_residual=s['residual_positions'].get(ETF,0),
                pnl=pnl,pcf_diff=diff,at_est=pnl-diff,cash_component_basis=basis,
                premium=sum(r['net_pnl'] for r in rows if r['direction']=='PREMIUM'),
                discount=sum(r['net_pnl'] for r in rows if r['direction']=='DISCOUNT'),
                unfinished=sum(t['deadline_left']>0 for t in sales) if routed else None,
                left=sum(t['deadline_left'] for t in sales) if routed else None,
                split=sum(t['post'] for t in sales) if routed else None,
                passive=sum(t['children'].get('post',{}).get('filled',0) for t in sales) if routed else None),rows


def bridge(rows,base):
    a,b = ({key(r):r for r in block} for block in (rows,base))
    common = a.keys()&b.keys()
    new,lost = a.keys()-b.keys(),b.keys()-a.keys()
    same = sum((a[k]['net_pnl']-b[k]['net_pnl'] for k in common),ZERO)
    extra = sum((a[k]['net_pnl'] for k in new),ZERO)-sum((b[k]['net_pnl'] for k in lost),ZERO)
    return dict(matched=len(common),new=len(new),lost=len(lost),matched_pnl_change=same,
                unmatched_pnl_change=extra)


def paired(d,policy,ref,paths,base):
    """Decompose a paired change without dropping missed trades or blocked accounts."""
    a,b = ({key(r):r for r in group} for group in (paths,base))
    common = a.keys()&b.keys()
    clean = {k for k in common if k[1]=='PREMIUM' and all(
        r['cr_status']=='ACCEPTED' and r['etf_filled']==r['etf_shares'] for r in (a[k],b[k]))}
    incomplete = {k for k in common-clean if k[1]=='PREMIUM' and any(
        r['cr_status']=='ACCEPTED' and r['etf_filled']<r['etf_shares'] for r in (a[k],b[k]))}
    result = dict(day=d,policy=policy,vs=ref,completed=len(clean),partial=len(incomplete),
                  matched=len(common),new=len(a)-len(common),lost=len(b)-len(common))
    for label,field in [('estimate','at_est'),('aligned','aligned_pnl')]:
        if any(r[field] is None for r in paths+base):
            for name in ('completed','partial','other','unmatched','total'):
                result[label+'_'+name] = None
            continue
        def gain(keys):
            return sum((a[k][field]-b[k][field] for k in keys),ZERO)
        diff = sum((r[field] for r in paths),ZERO)-sum((r[field] for r in base),ZERO)
        result.update({label+'_completed':gain(clean),label+'_partial':gain(incomplete),
                       label+'_other':gain(common-clean-incomplete),
                       label+'_unmatched':diff-gain(common),label+'_total':diff})
    return result


def summarize(period,group,ref):
    deltas = np.array([float(x['pnl']-y['pnl']) for x,y in zip(group,ref,strict=True)])
    if not len(group) or [x['day'] for x in group]!=[x['day'] for x in ref]:
        raise ValueError('unpaired days')
    days = len(group)
    rng = np.random.default_rng(159915)
    ci = np.quantile(rng.choice(deltas,(10000,days)).mean(1),[.025,.975]) if days>=10 else (None,None)
    def total(k):
        return sum(x[k] for x in group) if group[0][k] is not None else None
    n = max(1,int(np.ceil(days*.1)))
    return dict(period=period,policy=group[0]['policy'],vs=ref[0]['policy'],days=days,
                zero_days=sum(x['rounds']==0 for x in group),win_days=sum(x['pnl']>0 for x in group),
                **{k:total(k) for k in ('rounds','creates','redeems','rejects','orders','pending',
                    'pnl','at_est','pcf_diff','premium','discount','split','passive','unfinished','left')},
                residual_days=sum(x['positions']>0 for x in group),
                days_left=sum((x.get('left') or 0)>0 for x in group) if group[0]['left'] is not None else None,
                worst_day=min(x['pnl'] for x in group),mean_pnl=total('pnl')/days,
                delta=total('pnl')-sum(x['pnl'] for x in ref),
                delta_at_est=total('at_est')-sum(x['at_est'] for x in ref),
                better=int((deltas>0).sum()),equal=int((deltas==0).sum()),worse=int((deltas<0).sum()),
                mean_delta=deltas.mean(),median_delta=np.median(deltas),ci_low=ci[0],ci_high=ci[1],
                worst_delta=deltas.min(),tail10_delta=np.sort(deltas)[:n].mean(),
                drop_best_total=deltas.sum()-deltas.max())


def run():
    record('panel_report','panel',PANEL)
    days = ready()
    excluded = json.loads((OUT/'excluded.json').read_text(encoding='utf8'))
    omitted = {x['day'] for x in excluded}
    if not omitted<=set(days): raise ValueError('exclusions')
    days = [d for d in days if d not in omitted]
    links = cash_audit(days)
    daily,rounds,summary,sources,routes,hashes,sales = [],[],[],[],[],{},[]
    attribution = []
    for d in days:
        guard('panel',[d])
        meta = verified(d)
        pcf = json.loads((STORE/ETF/d/'pcf.json').read_text(encoding='utf8'))
        sources.append(dict(day=d,components=meta['component_count'],covered=meta['covered_components'],
                          **meta['row_counts'],est=pcf['est_cash_component'],actual=pcf['actual_cash_component']))
        batch = {}
        for name in RULES+(('flow',) if d in TEST else ()):
            p = RUN/d/(name+'.json')
            data = json.loads(p.read_text(encoding='utf8'))
            hashes[d+'/'+p.name] = sha(p)
            routes.extend(dict(day=d,**r) for r in data['route'])
            batch[name] = account(data,d,name,pcf,meta)
            align(*batch[name],links[d])
            for key_id,t in data['sales'].items():
                r = next(r for r in data['rounds'] if r['arb_id']==key_id)
                filled = {k:t['children'].get(k,{}).get('filled',0) for k in ('first','post','mid','last')}
                if sum(filled.values())+t['left']!=1000000 or t['left']!=t['deadline_left']:
                    raise ValueError('unreconciled inventory')
                sales.append(dict(day=d,policy=name,arb_id=key_id,trigger=r['start_ts'],
                    decision=t['start'],floor=t['limit'],target=t['first'],**filled,
                    unsold=t['deadline_left'],end=t.get('end'),round_pnl=r['net_pnl']))
        for name,(row,rr) in batch.items():
            base = 'original10' if name=='original10' else 'original'
            delta = row['pnl']-batch[base][0]['pnl']
            audit = bridge(rr,batch[base][1])
            if delta!=audit['matched_pnl_change']+audit['unmatched_pnl_change']:
                raise ArithmeticError('unexplained daily gain')
            aligned = row['aligned_pnl'] is not None
            correction = row['aligned_pnl']-batch[base][0]['aligned_pnl'] if aligned else None
            daily.append(dict(**row,reference=base,delta=delta,aligned_delta=correction,**audit))
            rounds.extend(rr)
            if name in ('retry','half_post','gated_post','flow'):
                for ref in (['original'] if name=='retry' else ['original','retry']):
                    pair = paired(d,name,ref,rr,batch[ref][1])
                    if row['aligned_pnl'] is None:
                        for field in pair:
                            if field.startswith('aligned_'): pair[field]=None
                    attribution.append(pair)
    marked = [dict(r,pnl=r['aligned_pnl'],pcf_diff=r['aligned_pnl']-r['at_est'],
                   premium=r['aligned_premium'],discount=r['aligned_discount'])
              for r in daily if r['aligned_pnl'] is not None]
    estimated = []
    for r in daily:
        link = links[r['day']]
        diff = link['same_row']-link['est'] if r['cash_component_basis']=='legacy_same_row' else ZERO
        estimated.append(dict(r,pnl=r['at_est'],pcf_diff=ZERO,
                              premium=r['premium']+r['creates']*diff,
                              discount=r['discount']-r['redeems']*diff))
    for item in daily+marked+estimated:
        if item['pnl']!=item['at_est']+item['pcf_diff'] or item['premium']+item['discount']!=item['pnl']:
            raise ArithmeticError('daily cash breakdown')
    aligned_summary,estimated_summary = [],[]
    for label,dates in [('all',days),('june',[d for d in days if d.startswith('202606')]),
                        ('september',[d for d in days if d.startswith('202609')]),
                        ('flow_dates',[d for d in days if d in TEST])]:
        if not dates: continue
        rules = RULES+(('flow',) if label=='flow_dates' else ())
        for name in rules:
            pick = lambda k,src:[r for r in src if r['day'] in dates and r['policy']==k]
            refs = ['original10'] if name=='original10' else ['original']
            if name in ('half_post','gated_post','flow'): refs.append('retry')
            if name=='flow': refs.append('gated_post')
            for ref in refs:
                summary.append(summarize(label,pick(name,daily),pick(ref,daily)))
                estimated_summary.append(summarize(label,pick(name,estimated),pick(ref,estimated)))
                if pick(name,marked):
                    aligned_summary.append(summarize(label,pick(name,marked),pick(ref,marked)))
    write('coverage.csv',sources)
    write('accounts.csv',daily)
    write('attribution.csv',attribution)
    write('summary.csv',summary)
    write('estimated_summary.csv',estimated_summary)
    if aligned_summary: write('aligned_summary.csv',aligned_summary)
    if rounds: write('rounds.csv',rounds)
    if routes: write('flow.csv',routes)
    if sales: write('sales.csv',sales)
    render(daily)
    code = Path(__file__).resolve().parent
    files = [*OUT.glob('*.csv'),OUT/'index.html',OUT/'excluded.json',*code.glob('panel*.py'),code/'protocol.py',
             code/'sell.py',code/'grid.py',code.parent/'taskbench/recovery-results/model.json']
    if (OUT/'callback_check.json').exists():
        files.append(OUT/'callback_check.json')
    dump(OUT/'checks.json',dict(days=days,accounts=len(daily),rounds=len(rounds),flow_decisions=len(routes),
        source=hashes,files={p.name:sha(p) for p in files}))
    print('verified',len(days),'dates',len(daily),'accounts',len(rounds),'rounds',len(routes),'forecast decisions')


if __name__=='__main__':
    run()
