"""Build fixed-universe inputs from source Parquets. Keep raw data outside the repositories."""
import polars as pl
from hft_autofactor import etfbacktest_ingest as ing
from .protocol import BT, CACHE, CODES, DAYS, REF, SZ, guard, dump, OUT, digest


def prepare():
    guard(REF)
    base = BT/'202609'
    ranked = ing.discover_liquid_etfs(base/REF, top_n=100)
    assert tuple(s for s in ranked if s.startswith('159'))[:5] == SZ
    # The vendor also tags 588000 as .SZ. Exchange routing uses the code.
    symbols = [c+s for c in CODES for s in ('.SZ','.SH')]
    meta = {}
    for date in DAYS:
        guard(date)
        folder = CACHE/'selected'/date
        folder.mkdir(exist_ok=True,parents=True)
        stat = {}
        for table in ['order','trade','quote']:
            src = base/date/(table+'.parquet')
            target = folder/src.name
            stat[table] = [src.stat().st_size,src.stat().st_mtime_ns]
            if not target.exists() or src.stat().st_mtime_ns > target.stat().st_mtime_ns:
                part = target.with_suffix('.part')
                pl.scan_parquet(src).filter(pl.col('wind_code').is_in(symbols)).collect().write_parquet(part)
                part.replace(target)
        path = ing.build_day_parquet(folder, CACHE/'features', instruments=CODES, overwrite=True)
        df = pl.read_parquet(path,columns=['date','instrument','ts_ms'])
        if set(df['instrument']) != set(CODES) or df.is_duplicated().any():
            raise ValueError(f'missing instrument or duplicate snapshot in {date}')
        meta[date] = dict(raw=stat,rows=df.height,panel_sha256=digest(path))
        print(date,df.height,flush=True)
    dump(OUT/'inputs.json',meta)


if __name__ == '__main__':
    prepare()
