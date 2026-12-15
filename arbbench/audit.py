"""Compare reference/observed runs, render reason counts and retain the lot-level audit trail."""
from decimal import Decimal as D
from pathlib import Path
import json
import polars as pl
from .protocol import output,record,REF,SYMBOLS,RESULT,dump,sha

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def tables(folder):
    base=folder/read(folder/'latest.json')['run']
    if not base.resolve().is_relative_to(folder.resolve()): raise ValueError('path outside run')
    return base,{k:pl.read_parquet(base/f'{k}.parquet') for k in
                 ('orders','trades','cr_events','round_trips','equity_curve')}

def reconcile(r):
    left=r['theoretical_edge']-r['etf_slippage']-r['basket_slippage']+r['cash_sub_pnl']+r['legging_pnl']-r['fees_and_tax']
    right=sum(r[k] for k in ['etf_cash_flow','stock_cash_flow','cr_cash_flow','settlement_cash_flow',
                             'residual_mark_value'])-r['fees_and_tax']
    if left!=r['net_pnl'] or right!=r['net_pnl']: raise ArithmeticError(r['arb_id'])

def check(symbol):
    ref,obs=[output(symbol,k) for k in ('original','monitor')]
    a,t=tables(ref)
    b,u=tables(obs)
    s,v=[read(p/'summary.json') for p in (a,b)]
    for p in (s,v):
        if not p['reconciliation_passed'] or p['reconciliation_diff']!=0: raise ArithmeticError(symbol)
        p.pop('config_hash')
    if s!=v: raise ArithmeticError('observed account differs')
    manifests=[read(RESULT/f'{symbol}_{kind}_inputs.json') for kind in ('original','monitor')]
    for key in ['reference_yaml','calendar','fees','data']:
        if manifests[0][key]!=manifests[1][key]: raise ValueError('input mismatch '+key)
    for k in t:
        # Ignore UUIDs assigned during replay. Compare the financial content of settlements.
        def canonical(df):
            if 'cr_id' not in df.columns: return df
            def canonical_json(s):
                return json.dumps([{k:v for k,v in item.items() if k not in ('cr_id','settlement_id')}
                                   for item in json.loads(s)],sort_keys=True)
            return df.drop('cr_id').with_columns(pl.col('settlements').map_elements(
                      canonical_json,return_dtype=pl.String))
        if not canonical(t[k]).equals(canonical(u[k])): raise ArithmeticError('different '+k)
    events=pl.read_parquet(obs/'events.parquet')
    triggers=read(obs/'triggers.json')
    coverage=read(obs/'coverage.json')
    if events['event_id'].n_unique()!=len(events) or not events['ts'].is_sorted():
        raise ValueError('event ordering')
    if events.filter((pl.col('short_exit_qty')>0)&pl.col('edge_nav_bp').is_not_null()).height:
        raise ValueError('marked exit included in full depth edge')
    sent=events.filter(pl.col('reason')=='sent')
    if (len(sent)!=len(triggers) or set(sent['arb_id'])!=set(triggers)
        or set(u['round_trips']['arb_id'])!=set(triggers)): raise ValueError('lost trigger')
    details=[]
    for r in u['round_trips'].iter_rows(named=True):
        reconcile(r)
        key=r['arb_id']
        info=triggers[key]
        if info['direction']!=r['direction']: raise ValueError(key)
        net0=D(info['theoretical_edge'])-D(info['estimated_fees'])
        if net0!=r['theoretical_edge']-D(info['estimated_fees']):
            raise ArithmeticError('trigger amount mismatch')
        details.append(dict(event_id=info['event_id'],arb_id=key,direction=r['direction'],
            estimated_net=net0,actual_or_marked=r['net_pnl'],loss=net0-r['net_pnl'],
            status='marked' if r['residual_mark_value'] or r['pending_value'] else 'check_settlements'))
    dump(RESULT/f'{symbol}_traces.json',[{k:str(v) for k,v in d.items()} for d in details])
    events.write_csv(RESULT/f'{symbol}_events.csv')
    counts=[]
    for side,values in coverage['counts'].items():
        if sum(values.values())!=coverage['callbacks']: raise ValueError('lost decisions')
        for key,n in values.items():
            band,reason=key.split('|')
            counts.append(dict(symbol=symbol,direction='PREMIUM' if side=='True' else 'DISCOUNT',
                          band=band,reason=reason,callbacks=n,share=n/coverage['callbacks']))
    return dict(symbol=symbol,identical=list(t),rounds=s['rounds'],net_pnl=s['net_pnl'],
        coverage=coverage,account_diff=s['reconciliation_diff'],
        trace_sha256=sha(obs/'events.parquet'),runs=[a.name,b.name]),counts

def audit():
    record('comparison','basket',[REF])
    checks,counts=zip(*(check(s) for s in SYMBOLS))
    dump(RESULT/'comparison.json',checks)
    pl.DataFrame([row for g in counts for row in g]).write_csv(RESULT/'counts.csv')
    for c in checks: print(c['symbol'],c['rounds'],c['net_pnl'],c['coverage']['callbacks'])

def verify_all():
    from .protocol import DAYS,guard,sample
    guard('legacy',DAYS)
    audit()
    cols=['factor_id','version','name','origin']
    reg=pl.read_parquet(RESULT/'factor_registry.parquet')
    if reg.height!=479 or reg['factor_id'].n_unique()!=479: raise ValueError('registry')
    for route in ('predictive','taker','maker'):
        df=pl.read_csv(RESULT/f'{route}_scores.csv')
        if not reg.select(cols).equals(df.select(cols)): raise ValueError(route)
    parity=pl.read_csv(RESULT/'candidate_parity.csv')
    if parity.height!=15 or parity['mismatch'].sum()!=0: raise ValueError('candidate parity')
    counts=pl.read_csv(RESULT/'counts.csv')
    rows=[]
    for symbol in SYMBOLS:
        terms=read(RESULT/f'{symbol}_terms.json')
        if not terms['pcf_equal'] or len(terms['uncalibrated'])!=3: raise ValueError(symbol)
        for side,z in terms['stats'].items():
            q=counts.filter((pl.col('symbol')==symbol)&(pl.col('direction')==side.upper())&
                            (pl.col('reason')!='cutoff'))
            n=q.filter(pl.col('band').is_in(['negative','below','above','cash_limit']))['callbacks'].sum()
            if n!=z.get('full_depth_updates',0): raise ValueError('independent quote audit mismatch')
            for name in ('original','local_only_sensitivity'):
                if not z.get(name+'_eligible') and name!='original': continue
                rows.append(dict(symbol=symbol,direction=side,cap=name,full_depth=n,
                    eligible=z.get(name+'_eligible',0),base_peak_bp=z.get(name+'_base_max_bp'),
                    sample_peak_bp=z.get(name+'_sample_max_bp'),base_hits=z.get(name+'_base_above',0),
                    sample_hits=z.get(name+'_sample_above',0)))
    pl.DataFrame(rows).write_csv(RESULT/'price_sensitivity.csv')
    dump(RESULT/'checks.json',dict(registry=reg.height,views=3,
         orders=parity.select('planned','submitted','filled','mismatch').sum().to_dicts()[0],
         outputs={p.name:sha(p) for p in RESULT.iterdir() if p.is_file()
                  and p.name not in ('checks.json','access.jsonl')}))

if __name__=='__main__': audit()
