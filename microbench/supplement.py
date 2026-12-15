"""Separate 159845 replication with the archived synthetic IOPV inputs."""
import numpy as np
import polars as pl
from hft_autofactor.explore.registry import load_prototype_spec
from .protocol import AF, CACHE, DAYS, OUT, digest, dump, guard
from .factors import specs, features


def build():
    funcs, meta = specs()
    # Some formulas turn missing premiums into a spurious constant or binary gate.
    use = [n for n,r in meta.items() if r['origin']=='library' and
           'iopv_' in (AF/r['source']).read_text(encoding='utf8').lower()]
    for path in sorted((AF/'explore-specs-v3-r4').glob('*.py')):
        p = load_prototype_spec(path)
        funcs[p.name] = p.compute
        meta[p.name] = dict(origin='v3',source=path.relative_to(AF).as_posix(),sha256=digest(path))
        use.append(p.name)
    root = CACHE/'supplement'
    root.mkdir(exist_ok=True,parents=True)
    sources = {}
    for date in DAYS:
        guard(date)
        df = features(date,'159845').select(pl.exclude('^fwd_.*$'))
        path = AF/'.local_out_iopv_74d'/'parquet'/('dt='+date)/'factors.parquet'
        sources[date] = digest(path)
        fields = ['iopv_premium','iopv_velocity','iopv_lead_60s','iopv_lead_300s']
        old = pl.read_parquet(path,columns=['instrument','ts_ms','mid_px',*fields]).filter(
            pl.col('instrument')=='159845').sort('ts_ms')
        if not old['ts_ms'].equals(df['ts_ms']) or not old['mid_px'].equals(df['mid_px']):
            raise ValueError(f'panel misalignment {date}')
        df = df.with_columns(old.select(fields).get_columns())
        cols = {}
        for name in use:
            s = funcs[name](df).cast(pl.Float64)
            if date==DAYS[0]:
                k = len(s)//3
                if not np.allclose(s.head(k).to_numpy(),funcs[name](df.head(k)).to_numpy(),
                                   rtol=1e-7,atol=1e-10,equal_nan=True):
                    raise ValueError(name)
            cols[name] = s
        pl.DataFrame(dict(ts_ms=df['ts_ms'],**cols)).write_parquet(root/f'{date}_159845.parquet')
        print(date,len(cols),flush=True)
    dump(OUT/'supplement.json',dict(inputs=sources,factors={n:meta[n] for n in use}))


if __name__ == '__main__':
    build()
