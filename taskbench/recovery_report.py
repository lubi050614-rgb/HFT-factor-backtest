"""Daily paired costs and held-forward probability scoring. No outcome-dependent routing."""
import json
import numpy as np
import polars as pl
from .recovery import OUT,STORE,TRAIN,TEST,TARGETS,guard,record,sha,dump,source,compare,verify,predict,gate
from .split import POLICIES,SIZE
from .recovery import fit as fit_logit, BASIC


def scores(date,obs,pred,model,conditional=None):
    rows = []
    for key in TARGETS:
        y = obs[key].to_numpy().astype(float)
        baselines = {'prior': model['levels'][key]}
        if conditional is not None and key=='cover_1s':
            baselines['conditional_prior'] = conditional
        for kind in (*baselines,'book','flow'):
            p = np.repeat(baselines[kind],len(y)) if kind in baselines else pred[kind+'_'+key].to_numpy()
            if not np.all(np.isfinite(p)&(p>=0)&(p<=1)):
                raise ValueError('invalid probability')
            m = max(1,len(p)//10)
            order = np.argsort(p,kind='stable')
            rows.append(dict(date=date,target=key,model=kind,n=len(y),realized=y.mean(),predicted=p.mean(),
                             brier=np.mean((p-y)**2),highest_decile=y[order[-m:]].mean() if kind not in baselines else None,
                             lowest_decile=y[order[:m]].mean() if kind not in baselines else None))
    return rows


def run():
    record('recovery_verify','legacy',TRAIN+TEST)
    model = json.loads((OUT/'model.json').read_text())
    if tuple(model['train'])!=TRAIN:
        raise ValueError('fit scope')
    allp,obs,pred,stats,detail,pre = [],[],[],[],[],[]
    train,train_x = [],[]
    for d in TRAIN:
        guard('legacy',[d])
        a,b = [pl.read_parquet(STORE/f'{d}_{key}.parquet') for key in ('pre','labels')]
        if not a['task_id'].equals(b['task_id']):
            raise ValueError('train keys')
        train.append(b.with_columns(a['bid_cover']))
        train_x.append(a)
    train = pl.concat(train)
    train_x = pl.concat(train_x)
    visible = train_x['bid_cover']<1
    specialists = {}
    for key,names in [('book',BASIC),('flow',[n for n in train_x.columns if n!='task_id'])]:
        # Check both feature membership and training-only weights before scoring.
        check = fit_logit(train_x,train,names)
        fitted = model['models'][key]
        if check['names']!=fitted['names']:
            raise ValueError('unexpected features')
        for section in ('weights','scale'):
            for name,value in check[section].items():
                np.testing.assert_allclose(value,fitted[section][name],rtol=1e-10,atol=1e-12)
        specialists[key] = fit_logit(train_x.filter(visible),train.filter(visible),names)
    dump(OUT/'visible_short.json',dict(train=TRAIN,count=int(visible.sum()),models=specialists))
    for target in TARGETS:
        np.testing.assert_allclose(train[target].mean(),model['levels'][target],rtol=0,atol=1e-12)
    for d in TEST:
        guard('legacy',[d])
        x,y,p = [pl.read_parquet(STORE/f'{d}_{key}.parquet') for key in ('pre','labels','predictions')]
        if not x['task_id'].equals(y['task_id']) or not y['task_id'].equals(p['task_id']):
            raise ValueError('prediction keys')
        for name,fit in model['models'].items():
            reconstructed = predict(x,fit)
            for k,v in reconstructed.items():
                np.testing.assert_allclose(p[name+'_'+k].to_numpy(),v,atol=1e-12,rtol=0)
            np.testing.assert_equal(gate(reconstructed,model['levels']),p[name+'_switch'].to_numpy())
        stats.extend(scores(d,y,p,model))
        obs.append(y)
        pred.append(p)
        pre.append(x)
        for scope,step in [('dense',1),('sparse',8)]:
            a = [source(d,scope)]
            for name in ('book','flow'):
                r = pl.read_parquet(STORE/f'{d}_{scope}_{name}.parquet')
                np.testing.assert_equal(r['first_target'].to_numpy(),
                    np.where(p[name+'_switch'].to_numpy()[::step],SIZE//2,SIZE))
                a.append(r)
            both = verify(pl.concat(a),POLICIES+('book','flow'))
            detail.extend(compare(both,scope,d))
            allp.append(both)
    pl.DataFrame(detail).write_csv(OUT/'daily.csv')
    rows = []
    for (scope,),g in pl.concat(allp).partition_by('scope',as_dict=True).items():
        rows.extend(compare(g,scope,'comparison'))
    pl.DataFrame(rows).write_csv(OUT/'policies.csv')
    targets = pl.concat(obs)
    pr = pl.concat(pred)
    stats.extend(scores('all',targets,pr,model))
    gaps = targets.filter(pl.col('initial_gap')>0)
    # First-arrival shortage is retrospective only. Bid cover is decision-visible.
    inputs = pl.concat(pre)
    for title,subset,train_mask in (
            ('initially_short',targets['initial_gap']>0,train['initial_gap']>0),
            ('visible_short',inputs['bid_cover']<1,visible)):
        prior = train.filter(train_mask)['cover_1s'].mean()
        stats.extend(r for r in scores(title,targets.filter(subset),pr.filter(subset),model,prior)
                     if r['target']=='cover_1s')
    # Diagnostic refit only. Never route a child from this score.
    for d,x,y in [('visible_short',inputs,targets),*zip(TEST,pre,obs)]:
        mask = x['bid_cover']<1
        forecasts = {name+'_'+k:v for name,m in specialists.items()
                     for k,v in predict(x.filter(mask),m).items()}
        total = d=='visible_short'
        title = d if total else 'visible_short_'+d
        for row in scores(title,y.filter(mask),pl.DataFrame(forecasts),model,
                          train.filter(visible)['cover_1s'].mean()):
            if row['target']!='cover_1s':
                continue
            if row['model'] in specialists:
                stats.append(dict(row,model='refit_'+row['model']))
            elif not total and row['model']=='conditional_prior':
                stats.append(row)
    pl.DataFrame(stats).write_csv(OUT/'forecast.csv')
    recovery = []
    for t in (100,500,1004):
        r = gaps.filter(pl.col(f'gap_{t}')==0)
        if np.any(r[f'new_{t}'].to_numpy()<r['initial_gap'].to_numpy()):
            raise ArithmeticError('recovered without replenishment')
        recovery.append(dict(ms_after_first_arrival=t,initially_short=len(gaps),covered=len(r),
            recovery_rate=len(r)/len(gaps),mean_gap=gaps[f'gap_{t}'].mean()))
    pl.DataFrame(recovery).write_csv(OUT/'replenishment.csv')
    allowed = [STORE/f'{d}_{k}.parquet' for d in TRAIN+TEST for k in ('pre','labels')]
    allowed.extend(STORE/f'{d}_{k}.parquet' for d in TEST for k in
                   ('predictions','dense_book','dense_flow','sparse_book','sparse_flow'))
    dump(OUT/'checks.json',dict(matched=len(targets),initially_short=len(gaps),
         snapshots=3,switches={k:int(pr[k+'_switch'].sum()) for k in ('book','flow')},
         hashes={p.name:sha(p) for p in [*allowed,*OUT.glob('*.csv'),
                      OUT/'model.json',OUT/'visible_short.json',*OUT.parent.glob('recovery*.py')]}))
    print('verified',len(targets),'dense forecasts and both replay frequencies')


if __name__=='__main__':
    run()
