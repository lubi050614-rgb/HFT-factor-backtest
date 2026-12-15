"""Load only trusted repository prototypes. No execution outcomes enter this module."""
import json
import numpy as np
import polars as pl
from hft_autofactor.explore.registry import load_prototype_spec
from .protocol import AF, CACHE, DAYS, OUT, guard, digest, dump

EXTRA = ['arrival_minus_cancel_300s','deep_reserve_ratio_asym_300s',
         'mid_dev_600s_x_rv300','mkt_ret_300s_persist']


def reconstructed():
    mid = pl.col('mid_px')
    ret = mid.log().diff()
    signed = (ret.sign()*ret.pow(2)).rolling_sum(100)
    total = ret.pow(2).rolling_sum(100)
    return {
        'wdi_mom_90s': pl.col('wdi').diff(30),
        'rv_asym_300s': pl.when(total>0).then(signed/total),
        'dd_flow_300s': (1-mid/mid.cum_max())*pl.col('trade_imbalance_60s').rolling_mean(100),
    }


def specs():
    lib = json.loads((AF/'library/candidates.json').read_text(encoding='utf8'))
    names = list(lib['eval_v2_rescreen_2026_08_05']['summary']['passed_prototypes'])
    for i in range(1,19):
        names.extend(r['name'] for r in lib[f'iter003_round{i}']['admitted'])
    if len(set(names)) != 469 or len(names) != 469:
        raise ValueError('review version of historical library')
    expressions = reconstructed()
    funcs, manifest = {}, {}
    roots = ['explore-specs-iter003','explore-specs-iter001','prototypes_etf_iter001',
             'explore-specs-v3-r2','explore-specs-v3-r3']
    for name in names+EXTRA:
        if name in expressions:
            funcs[name] = lambda x,e=expressions[name]: x.select(e.alias('v'))['v']
            manifest[name] = dict(origin='reconstructed',source='microbench/factors.py')
        else:
            path = next(AF/d/(name+'.py') for d in roots if (AF/d/(name+'.py')).is_file())
            spec = load_prototype_spec(path)
            if spec.name != name:
                raise ValueError(f'wrong prototype {path}')
            funcs[name] = spec.compute
            manifest[name] = dict(origin='v3' if name in EXTRA else 'library',
                                  source=path.relative_to(AF).as_posix(),sha256=digest(path))
    return funcs, manifest


def features(date, code=None):
    guard(date)
    path = CACHE/'features'/'parquet'/('dt='+date)/'factors.parquet'
    df = pl.read_parquet(path)
    if code is not None:
        return df.filter(pl.col('instrument')==code).sort('ts_ms')
    return df.sort('instrument','ts_ms')


def build():
    funcs, manifest = specs()
    root = CACHE/'scores'
    root.mkdir(parents=True,exist_ok=True)
    for date in DAYS:
        for part in features(date).partition_by('instrument'):
            code = part['instrument'][0]
            inputs = part.select(pl.exclude('^fwd_.*$'))
            cols = {}
            for name, func in funcs.items():
                series = func(inputs).cast(pl.Float64)
                if len(series) != inputs.height:
                    raise ValueError(name)
                if date == DAYS[0] and code in ('159915','588000'):
                    k = inputs.height//3
                    prefix = func(inputs.head(k)).cast(pl.Float64)
                    if not np.allclose(prefix.to_numpy(),series.head(k).to_numpy(),
                                       equal_nan=True, rtol=1e-7,atol=1e-10):
                        raise ValueError(f'prefix mismatch {name}')
                cols[name] = series
            pl.DataFrame(dict(ts_ms=inputs['ts_ms'],**cols)).write_parquet(root/f'{date}_{code}.parquet')
        print('scores',date,len(funcs),flush=True)
    dump(OUT/'manifest.json',manifest)


if __name__ == '__main__':
    build()
