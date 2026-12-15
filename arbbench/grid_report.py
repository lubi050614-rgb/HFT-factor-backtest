"""Build auditable per-round cash bridges and check all grid cells against their raw logs."""
import csv
import json
from decimal import Decimal as D
from datetime import datetime, timezone, timedelta
from statistics import median
from .grid import PAIRS, OUT, WORK, RESULT, REF, SYMBOL, record, sha, write
from .audit import reconcile
from .protocol import sample, validate
from hft_platform.arb.feed import _rows, _continuous, _price, DEPTH

CASES = ('base','depth','jitter','stress')
CN = timezone(timedelta(hours=8))


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def save(name, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def closing_marks():
    if validate(SYMBOL) != read(RESULT / f'{SYMBOL}_original_inputs.json')['data']:
        raise ValueError('grid inputs changed')
    last = {}
    for ts, q in _rows(sample(SYMBOL) / 'basket_quotes.parquet', ('price','last_price','pre_close',*DEPTH)):
        sym = q['wind_code']
        if _continuous(ts) and ts >= last.get(sym, (0,))[0]:
            last[sym] = (ts,q)
    marks = {}
    for sym, (ts,q) in last.items():
        def best(i):
            return next((_price(q[p]) for p,n in zip(DEPTH[i:i+10],DEPTH[i+10:i+20])
                         if (q[p] or 0)>0 and (q[n] or 0)>0), D(0))
        bid,ask = best(0),best(20)
        mid = (bid+ask)/2 if bid and ask else D(0)
        marks[sym] = ts, mid or _price(q.get('last_price',q.get('price'))) or _price(q['pre_close'])
    return marks


def enrich(raw, logs, marks, exposures, meta):
    r = {k: D(v) if isinstance(v,str) and k not in ('arb_id','direction','trade_date','cr_status','cr_reason')
         else v for k,v in raw.items()}
    reconcile(r)
    prefix = r['arb_id'] + ':'
    orders, fills, cr = [[e for e in logs[k] if e['tag'].startswith(prefix)]
                         for k in ('orders','trades','cr_events')]
    # Incident-specific check: this bridge assumes successful CR and only unsettled create obligations.
    if len(cr)!=1 or cr[0]['status']!='ACCEPTED':
        raise ValueError('unexpected CR path')
    event = cr[0]
    components = [s for s in event['settlements'] if s['kind']=='CASH_COMPONENT_DIFF']
    if any(s['settled'] or s.get('announced_amount') is not None for s in components):
        raise ValueError('unexpected announcement in a single session')
    reserved = sum((D(s['frozen_amount']) for s in components), D(0))
    pending = [s for s in event['settlements'] if s['kind']!='CASH_COMPONENT_DIFF']
    if any(s['kind']!='CREATE_CASH_SUB' or s['settled'] for s in pending):
        raise ValueError('unexpected obligation type')
    ref = sum((D(s['reference_amount']) for s in pending), D(0))
    frozen = sum((D(s['frozen_amount']) for s in pending), D(0))
    if frozen != r['sub_frozen'] or r['residual_mark_value'] != r['pending_value']:
        raise ArithmeticError('unexpected frozen amount or inventory')
    receipt = reserved + sum((D(s['reference_amount']) for s in components), D(0))
    mark = frozen - (r['pending_value'] - receipt)
    # Positive means the marked replacement cost fell after the creation request.
    repricing = ref - mark
    independent = D(0)
    for item in pending:
        ts, price = marks[item['symbol']]
        cost = price * item['shares']
        independent += cost
        value = D(item['reference_amount'])
        exposures.append(dict(**meta, arb_id=r['arb_id'],symbol=item['symbol'],shares=item['shares'],
                              reference=value,frozen=item['frozen_amount'],ts=ts,mark=price,
                              cost=cost,mark_pnl=value-cost,settle_date=item['settle_date']))
    if independent != mark:
        raise ArithmeticError('unexplained pending valuation')
    gross = sum((D(t['value']) * (1 if t['side']=='SELL' else -1) for t in fills), D(0))
    fees = sum((D(t['fee']) for t in fills), D(event['cr_fee'])) + r['message_fee']
    sign = -1 if event['direction']=='CREATE' else 1
    must = sum(D(v['amount']) for v in event['cash_substitutions'].values() if v['flag']=='MUST')
    cr_flow = sign * (D(event['est_cash_component_total']) + must) - frozen - receipt
    if (gross + cr_flow + r['pending_value'] - fees != r['net_pnl']
            or fees != r['fees_and_tax'] or cr_flow != r['cr_cash_flow']):
        raise ArithmeticError('raw cash bridge mismatch')
    requested = {o['order_id']: o['qty'] for o in orders if o['status']=='PENDING_NEW'
                 and o['tag'].endswith((':BASKET_BUY',':ETF_BUY'))}
    if (sum(requested.values()) != r['first_requested'] or
        sum(t['qty'] for t in fills if t['order_id'] in requested) != r['first_filled']):
        raise ArithmeticError('entry size mismatch')
    duration = r['end_ts'] - r['start_ts']
    return dict(**r, start_cn=datetime.fromtimestamp(r['start_ts']//10**9, CN).strftime('%H:%M:%S')
                         + f".{r['start_ts']%10**9:09d}",
                duration_ms=D(duration)/10**6, cr_reference=ref, replacement_mark=mark,
                mark_pnl=repricing, pnl_at_cr_reference=r['net_pnl']-repricing,
                other_cash_sub_pnl=r['cash_sub_pnl']-repricing, fill_cash_flow=gross,
                fees_delta=r['fees_and_tax']-r['estimated_fees'],
                first_fill_ratio=D(r['first_filled'])/r['first_requested'],
                chase_orders=sum(o['status']=='PENDING_NEW' and o['tag'].endswith(':CHASE') for o in orders))


def aggregate(rows):
    def total(k):
        return sum((D(r[k]) for r in rows),D(0))
    keys = ('est_net','net_pnl','decay','etf_slippage','basket_slippage','fees_and_tax',
            'fees_delta','cash_sub_pnl','legging_pnl','mark_pnl','pnl_at_cr_reference',
            'other_cash_sub_pnl','sub_frozen','cr_reference','replacement_mark','pending_count',
            'cancelled','rejected','chase_orders')
    pnl = [r['net_pnl'] for r in rows]
    return dict(rounds=len(rows), premium=sum(r['direction']=='PREMIUM' for r in rows),
                discount=sum(r['direction']=='DISCOUNT' for r in rows),
                short_exit_rounds=sum(r['short_exit_qty']>0 for r in rows),
                wins=sum(x>0 for x in pnl), worst=min(pnl,default=None),
                median=median(pnl) if pnl else None, best=max(pnl,default=None),
                max_duration_ms=max((r['duration_ms'] for r in rows),default=None),
                **{k:total(k) for k in keys})


def run():
    record('threshold_grid_report','basket',[REF],symbol=SYMBOL)
    summary, detail, sides, exposures = [], [], [], []
    marks = closing_marks()
    for case in CASES:
        grid = case in ('base','stress')
        if grid:
            index = read(OUT / f'{case}_index.json')
            parity = read(OUT / f'{case}_parity.json')
            if (parity['cell_sha256'] != sha(OUT / f'{case}_p1_d1.json') or
                    parity['inputs_sha256'] != sha(RESULT / f'{SYMBOL}_original_inputs.json')):
                raise ValueError('recheck direct parity')
        for p,d in PAIRS if grid else [(1,1)]:
            slot = index[f'{p}_{d}'] if grid else dict(run='p1_d1',premium=None,discount=None)
            name = slot['run']
            cell = read(OUT / f'{case}_{name}.json')
            logs = read(WORK / 'grid' / case / f'{name}.json')
            account = cell['summary']
            meta = dict(case=case,premium_bp=p,discount_bp=d,run=name)
            rows = [enrich(r,logs,marks,exposures,meta) for r in cell['rounds']]
            a = aggregate(rows)
            component = sum((D(i['reference_amount']) for e in logs['cr_events']
                             for i in e['settlements'] if i['kind']=='CASH_COMPONENT_DIFF'),D(0))
            if (not account['reconciliation_passed'] or account['residual_positions']
                or D(account['net_pnl']) != a['net_pnl']
                or D(account['pending_net_value']) != component-a['replacement_mark']
                or account['cr_count'] != len(rows) or account['pending_settlements'] != a['pending_count']
                or D(account['fees_and_tax']) != a['fees_and_tax']
                or any(r['net_bp'] < (p if r['direction']=='PREMIUM' else d) for r in rows)):
                raise ArithmeticError((case,p,d))
            if p==10 and (rows or slot['premium'] or slot['discount']):
                raise ValueError('unexpected control signal')
            detail.extend(dict(**meta,**row) for row in rows)
            summary.append(dict(**meta, premium_updates=slot['premium'],discount_updates=slot['discount'],
                                orders=account['orders'],fills=account['trades'],**a))
            for direction in ('PREMIUM','DISCOUNT'):
                group = [r for r in rows if r['direction']==direction]
                fill = (D(sum(r['first_filled'] for r in group))/sum(r['first_requested'] for r in group)
                        if group else None)
                sides.append(dict(**meta,direction=direction,entry_share_fill=fill,**aggregate(group)))
    save('summary.csv',summary)
    save('rounds.csv',detail)
    save('sides.csv',sides)
    save('pending.csv',exposures)
    write(OUT / 'checks.json',dict(cells=len(summary), round_rows=len(detail),
        hashes={p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.csv','.json') and p.name!='checks.json'}))
    print(len(summary),'cells;',len(detail),'round rows reconciled, including overlapping scenarios')


if __name__ == '__main__':
    run()
