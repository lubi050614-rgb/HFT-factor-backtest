"""Read-only ingestion of existing prototypes, frozen scores and evaluation provenance."""
import json
import hashlib
from collections import defaultdict,Counter
import polars as pl
from hft_autofactor.explore.registry import load_prototype_spec
from microbench.factors import specs
from .protocol import AF,OUT,RESULT,ROOT,DAYS,REF,BT,record,guard,sha,dump,locks

VAL=ROOT/'validation'/'results'
RESTORED={'rv_asym_300s':'mid_px','wdi_mom_90s':'wdi','dd_flow_300s':'mid_px, trade_imbalance_60s'}

def timeline():
    registered=defaultdict(Counter)
    seen=set()
    for f in [*AF.glob('.local_out*/explore/dev_test_audit.jsonl'),
              OUT/'dev_test_audit.jsonl',VAL/'audit.jsonl']:
        if 'daily' in str(f) or not f.is_file(): continue
        for line in f.read_text(encoding='utf-8-sig').splitlines():
            if not line: continue
            entry=json.loads(line)
            for d in entry.get('val_dates',[]):
                registered[str(d).replace('-','')][str(f.relative_to(ROOT))]+=1
    blocked=locks()
    for month in BT.glob('2026??'):
        for path in month.iterdir():
            if path.name.isdigit() and len(path.name)==8:
                seen.add(path.name)
    rows=[]
    for d in sorted(set(registered)|blocked|seen):
        state=('locked' if d in blocked else 'reference' if d==REF else 'legacy' if d in DAYS
               else 'unassigned')
        row=dict(date=d,state=state,prior_validation_entries=sum(registered[d].values()),
                 logs=json.dumps(registered[d],sort_keys=True),transfer='not_inspected')
        if d in seen and d not in blocked:
            folder=BT/d[:6]/d
            missing=[k for k in ('order','quote','trade') if not (folder/(k+'.parquet')).is_file()]
            row['transfer']='partial' if missing or list(folder.glob('*.part')) else 'names_present_only'
        rows.append(row)
    pl.DataFrame(rows).write_csv(RESULT/'dates.csv')

def load():
    record('registry','legacy',DAYS,kind='historical_score_import')
    timeline()
    meta=json.loads((OUT/'manifest.json').read_text(encoding='utf8'))
    meta.update(json.loads((OUT/'supplement.json').read_text(encoding='utf8'))['factors'])
    _,fresh=specs()
    if any(meta[k]!=v for k,v in fresh.items()): raise ValueError('prototype drift')
    rows=[]
    for name,m in sorted(meta.items()):
        src=(ROOT if m['origin']=='reconstructed' else AF)/m['source']
        version=sha(src)
        if name in RESTORED:
            fields,mechanism=RESTORED[name],'Historical reconstruction'
        else:
            if version!=m['sha256']: raise ValueError(name)
            spec=load_prototype_spec(src)
            if spec.name!=name: raise ValueError(name)
            fields,mechanism=spec.info_set,spec.mechanism
        rows.append(dict(factor_id=hashlib.sha256(('etf:'+name).encode()).hexdigest()[:24],
            name=name,version=version,origin=m['origin'],source=src.relative_to(ROOT).as_posix(),
            declared_inputs=fields,mechanism=mechanism,clock='local_snapshot',
            warmup='formula_defined',reference=m['origin']=='v3'))
    reg=pl.DataFrame(rows)
    if reg['factor_id'].n_unique()!=479 or reg.filter(~pl.col('reference')).height!=469:
        raise ValueError('unexpected registry')
    reg.write_parquet(RESULT/'factor_registry.parquet')
    reg.write_csv(RESULT/'factor_registry.csv')
    raw=pl.read_csv(OUT/'review.csv')
    extra=pl.concat([pl.read_csv(OUT/(kind+'_test.csv')).filter(
        (pl.col('h')==60)&(pl.col('delay')==50)&(pl.col('size')==1000)
        ).select('name','taker_gain','taker_control') for kind in ('sz','iopv')])
    raw=raw.join(extra,on='name',validate='1:1')
    att=pl.read_csv(OUT/'maker_attribution.csv')
    groups=pl.read_csv(VAL/'groups.csv')
    if set(raw['name'])!=set(meta) or set(att['name'])!=set(meta): raise ValueError('score coverage')
    if set(groups['name'])!=set(att.filter(pl.col('quality_watch')&(pl.col('origin')!='v3'))['name']):
        raise ValueError('watch list drift')
    joined=reg.select('factor_id','name','version','origin').join(
        raw,on=['name','origin'],validate='1:1').sort('name')
    if len(joined)!=len(reg): raise ValueError('origin mismatch')
    base=['factor_id','name','version','origin','cohort','n','days','symbols','direction']
    scores={
        'predictive':joined.select(*base,'train_rank_ic','test_rank_ic','mid','legacy_best','legacy_combined'),
        'taker':joined.select(*base,'train_taker','taker','snap','taker_gain','taker_control','unpriced'),
        'maker':joined.select(*base,'review','train_maker','maker','maker_gain','maker_control',
            'fill','qty','move5','mark5','positive_gain_days').join(
            att.select('name','conditional_next','quality_next','frequency_next','quality_watch'),
            on='name',validate='1:1').join(groups.select('name','representative','keep'),on='name',how='left')
    }
    for label,t in scores.items():
        t.with_columns(run=pl.lit('legacy_202609_h60_50ms_1000'),status=pl.lit('historical_only')).sort(
            'name').write_csv(RESULT/(label+'_scores.csv'))
    dump(RESULT/'registry_sources.json',{str(p.relative_to(ROOT)):sha(p) for p in [
        OUT/'review.csv',OUT/'manifest.json',OUT/'supplement.json',OUT/'maker_attribution.csv',
        VAL/'groups.csv',OUT/'sz_test.csv',OUT/'iopv_test.csv',AF/'library/candidates.json']})
    print('registry',reg.group_by('origin').len().rows())

if __name__=='__main__': load()
