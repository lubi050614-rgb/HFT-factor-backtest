"""Bridge ETF sell leg changes to the round and account, including pending obligations."""
from decimal import Decimal as D
import json
import csv
from .sell import OUT,WORK,RESULT,POLICIES,record,REF,SIZE
from .protocol import sha,dump


def write_csv(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as file:
        writer = csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def sell_flow(tape,key):
    fills = [t for t in tape['trades'] if t['tag'].startswith(key+':') and t['symbol']=='159915.SZ'
             and t['side']=='SELL']
    return (sum(t['qty'] for t in fills),sum(D(t['value']) for t in fills),
            sum(D(t['fee']) for t in fills),sum(t['qty'] for t in fills if t['liquidity']=='MAKER'))


def check_children(task,tape,key):
    end = task['start']
    left = SIZE
    for stage,child in task['children'].items():
        fills = [t for t in tape['trades'] if t['tag']==key+':ETF_SELL_'+stage]
        if (child['send']<end or child['qty']>left or child['filled']>child['qty'] or
            sum(t['qty'] for t in fills)!=child['filled'] or child['status'] not in
            ('FILLED','CANCELLED','REJECTED') or any(D(t['price'])<D(task['limit']) for t in fills)):
            raise ArithmeticError('child ledger mismatch')
        left -= child['filled']
        end = child['terminal']
    if left!=task['left'] or task['deadline_left'] is None:
        raise ArithmeticError('unpriced completion')


def run():
    record('sell_account_check','basket',[REF])
    small = RESULT.parent.parent/'taskbench/split-results/creations.csv'
    with small.open(encoding='utf-8-sig') as f:
        probe = {(r['policy'],r['task_id']):r for r in csv.DictReader(f)}
    summary,rows,raw = [],[],{}
    for case in ('base','depth'):
        for name in POLICIES:
            ledger = WORK/'sale'/case/(name+'.json')
            raw[f'{case}_{name}'] = sha(ledger)
            tape = read(ledger)
            data = read(OUT/f'{case}_{name}.json')
            account = data['summary']
            keymap = {(r['start_ts'],r['direction']):r for r in data['rounds']}
            if len(keymap)!=account['rounds'] or D(account['reconciliation_diff']):
                raise ArithmeticError('account')
            if name=='original':
                ref,prior,old = account,keymap,tape
            shared = set(keymap)&set(prior)
            income = extra_fee = extra_other = D(0)
            count = seconds = outstanding = passive = 0
            for event in sorted(shared):
                a,b = keymap[event],prior[event]
                pnl = D(a['net_pnl'])-D(b['net_pnl'])
                if event[1]!='PREMIUM':
                    extra_other += pnl
                    continue
                key = a['arb_id']
                cr = next(r for r in tape['cr_events'] if r['tag']==key+':CREATE')
                qty,value,fee,maker = sell_flow(tape,key)
                _,v0,f0,_ = sell_flow(old,b['arb_id'])
                task = data['sales'].get(key)
                if task:
                    check_children(task,tape,key)
                    outstanding += task['deadline_left']
                income += value-v0
                extra_fee += fee-f0
                extra_other += pnl-(value-v0)+(fee-f0)
                count += 1
                passive += maker
                ms = D(a['end_ts']-cr['ts'])/10**6
                seconds += ms
                arm = probe[('once' if name=='original' else name,key)]
                if (int(arm['decision_ns'])!=cr['ts'] or int(arm['value_raw'])!=value*10000
                        or int(arm['post_qty'])!=maker or int(arm['left'])!=SIZE-qty):
                    raise ArithmeticError(('sell vs task replay',case,name,key,value,maker))
                rows.append(dict(case=case,policy=name,arb_id=key,trigger_ns=event[0],creation_ns=cr['ts'],
                         sold=qty,passive=maker,sale_ms=ms,net_sale=value-fee,
                         sale_gain=value-fee-v0+f0,round_gain=pnl,round_net=a['net_pnl'],
                         pending_items=a['pending_count'],pending_value=a['pending_value']))
            additions = sum(D(r['net_pnl']) for k,r in keymap.items() if k not in shared)
            lost = sum(D(r['net_pnl']) for k,r in prior.items() if k not in shared)
            change = D(account['net_pnl'])-D(ref['net_pnl'])
            if income-extra_fee+extra_other+additions-lost!=change:
                raise ArithmeticError('unexplained account change')
            summary.append(dict(case=case,policy=name,rounds=account['rounds'],creates=count,
                       matched=len(shared),new=len(keymap)-len(shared),lost=len(prior)-len(shared),
                       pending=account['pending_settlements'],pending_mark=account['pending_net_value'],
                       unfinished_qty=outstanding,positions=len(account['residual_positions']),
                       mean_sale_ms=seconds/count,maker_qty=passive,orders=account['orders'],
                       net_pnl=account['net_pnl'],gain=change,sale_gain=income-extra_fee,
                       other_gain=extra_other,opportunity_gain=additions-lost))
    write_csv('accounts.csv',summary)
    write_csv('sales.csv',rows)
    dump(OUT/'checks.json',dict(accounts=len(summary),sales=len(rows),raw=raw,
        hashes={p.name:sha(p) for p in [small,*OUT.parent.glob('sell*.py'),*OUT.iterdir()]
                if p.name!='checks.json'}))
    print('verified',len(summary),'accounts and',len(rows),'matched creations')


if __name__=='__main__':
    run()
