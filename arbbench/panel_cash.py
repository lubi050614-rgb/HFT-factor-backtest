"""Post-trade-only PCF alignment. Never imported by the strategy or simulation."""
from datetime import date
from decimal import Decimal as D
import json
import polars as pl
import pyarrow.parquet as pq
from hft_platform.arb.pcf import to_rq_code
from .panel import ETF,PCF,STORE,write,ready
from .protocol import PANEL,guard,record


def links(rows):
    current,following = {},{}
    for r in rows:
        d = r['trade_date'].replace('-','')
        prev = r['pre_date'].replace('-','')
        if (r['date']!=r['trade_date'] or d<=prev or d in current or prev in following
                or r['unit_subscribe_redeem']!=1000000):
            raise ValueError('ambiguous PCF date or unit')
        current[d] = r
        following[prev] = r
    return current,following


def closing(d,pcf):
    guard('panel',[d])
    path = STORE/ETF/d/'basket_quotes.parquet'
    last = (pl.read_parquet(path,columns=['wind_code','price','ts']).sort('ts')
            .group_by('wind_code').agg(pl.col('price').last(),pl.col('ts').last()))
    prices = {s:D(p)/10000 for s,p,t in last.iter_rows() if p and p>0 and t.hour>=15}
    total = D(0)
    for c in pcf['components']:
        if c['substitute_flag']=='MUST':
            total += D(c['fixed_create_cash'])
        elif c['shares']:
            if c['symbol'] not in prices: return None
            total += prices[c['symbol']]*c['shares']
    return total


def audit(days):
    record('panel_lag_audit','panel',PANEL,usage='post-trade only')
    rows = pq.read_table(PCF/'etf_cash_components_2026.parquet',filters=[
        ('trade_date','in',[date.fromisoformat(d).isoformat() for d in PANEL]),
        ('order_book_id','=',to_rq_code(ETF))]).to_pylist()
    cur,next_row = links(rows)
    result = {}
    for d in days:
        guard('panel',[d])
        pcf = json.loads((STORE/ETF/d/'pcf.json').read_text(encoding='utf8'))
        row,later = cur[d],next_row.get(d)
        est = D(pcf['est_cash_component'])
        old = D(pcf['actual_cash_component']) if pcf.get('actual_cash_component') is not None else None
        published_old = D(str(row['cash_component'])) if row['cash_component'] is not None else None
        if published_old is not None and published_old.is_nan(): published_old = None
        if est!=D(str(row['est_cash_component'])) or old!=published_old:
            raise ValueError('PCF import mismatch')
        close = closing(d,pcf)
        actual = D(str(later['cash_component'])) if later and later['cash_component'] is not None else None
        if actual is not None and actual.is_nan(): actual = None
        nav = D(str(later['nav_per_basket'])) if later else None
        result[d] = dict(day=d,pre_date=row['pre_date'],est=est,same_row=old,
            publication=later['trade_date'] if later else None,aligned=actual,
            closing_basket=close,nav=nav,
            identity_error=nav-actual-close if actual is not None and close is not None else None,
            same_row_error=nav-old-close if later and old is not None and close is not None else None)
    write('cash_alignment.csv',list(result.values()))
    return result


if __name__=='__main__':
    for d,r in audit(ready()).items():
        print(d,r['identity_error'],r['same_row_error'])
