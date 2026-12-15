"""159915 development days only. Audit input files before looking at any outcomes."""
from datetime import date
import csv
import json
import pyarrow as pa
import pyarrow.parquet as pq
from hft_platform.arb import load_pcf
from tools.prepare_arb_basket import prepare_basket_day
from .protocol import BT,PANEL,WORK,RESULT,SYMBOLS,record,guard,validate,dump

ETF = SYMBOLS[0]
TABLES = ('order','trade','quote')
OUT = RESULT.parent/'panel-results'
STORE = WORK/'panel'
DATA = BT/'data'
CAL = DATA/'meta/trading_calendar_2026.parquet'
PCF = DATA/'pcf'
META = DATA/'meta'
EXPERIMENT = dict(symbol=ETF,development='fixed rules Jun-Sep14, independent daily resets',
                  policies=['original10','original','retry','half_post','gated_post'],
                  flow='frozen training through Sep07, buffer Sep08, evaluation Sep09/10/11/14')


def write(name,rows):
    OUT.mkdir(exist_ok=True)
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def inspect(path):
    try:
        with pq.ParquetFile(path) as f:
            if not {'wind_code','ts'}<=set(f.schema_arrow.names) or not f.metadata.num_rows:
                return 'bad_schema_or_empty'
            return 'ok'
    except (OSError,ValueError) as e:
        return 'footer_invalid' if 'magic bytes' in str(e) else type(e).__name__


def audit():
    record('panel_audit','panel',PANEL,**EXPERIMENT)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    rows = []
    for d in PANEL:
        guard('panel',[d])
        root = BT/d[:6]/d
        files = {k:root/(k+'.parquet') for k in TABLES}
        status = {k:inspect(p) for k,p in files.items()}
        ok = all(x=='ok' for x in status.values()) and not list(root.glob('*.part'))
        try:
            pcf = load_pcf(ETF,date.fromisoformat(d).isoformat(),PCF/'etf_cash_components_2026.parquet',
                           PCF/'etf_components_2026.parquet',META/'instrument_stock_2026.parquet')
            unit = pcf.unit_shares
            note = '' if unit==1000000 else 'unsupported unit'
        except (OSError,ValueError) as exc:
            unit,note = 0,str(exc)
        rows.append(dict(day=d,**status,unit=unit,pcf_error=note,
                         ready=int(ok and not note),**{k+'_bytes':p.stat().st_size if p.exists() else 0
                                                        for k,p in files.items()}))
    write('audit.csv',rows)
    with (OUT/'repair.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['day','table','path','local_bytes','error'])
        for row in rows:
            d = row['day']
            for k in TABLES:
                if row[k]!='ok':
                    writer.writerow([d,k,f'ETFbacktest/{d[:6]}/{d}/{k}.parquet',
                                     row[k+'_bytes'],row[k]])
    print('checked',len(rows),'days, eligible for extraction',sum(r['ready'] for r in rows),flush=True)


def ready():
    with (OUT/'audit.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if tuple(r['day'] for r in rows)!=PANEL: raise ValueError('audit scope')
    return [r['day'] for r in rows if r['ready']=='1']


def prepare(d):
    record('panel_prepare','panel',[d],symbol=ETF)
    root = STORE/ETF/d
    check = root/'checked.json'
    if check.is_file():
        verified(d)
        return
    manifest = prepare_basket_day(ETF,date.fromisoformat(d).isoformat(),BT/d[:6],PCF,META,STORE)
    meta = validate(ETF,d,panel=True)
    if not manifest['include_l3_etf'] or meta['unit_shares']!=1000000:
        raise ValueError('unexpected basket')
    dump(check,meta)


def verified(d):
    guard('panel',[d])
    meta = json.loads((STORE/ETF/d/'checked.json').read_text(encoding='utf8'))
    if validate(ETF,d,panel=True)!=meta: raise ValueError('basket changed')
    return meta


def stage():
    audit()
    days = ready()
    failed = []
    for d in sorted(days,key=lambda k:(k[:6]!='202609',k)):
        try:
            prepare(d)
            print('ready',d,flush=True)
        except Exception as exc:
            failed.append(dict(day=d,error=str(exc)))
            print('failed',d,repr(exc),flush=True)
    dump(OUT/'excluded.json',failed)


if __name__=='__main__':
    stage()
