"""Independent morning L2 snapshot and trade cross-check on the prepared ETF subset."""
import json
from pathlib import Path
import subprocess
import sys
import pyarrow.parquet as pq
from .panel import STORE,ETF,OUT,ready,verified,write
from .protocol import BT,record,guard


def run():
    days = ready()
    failed = {r['day'] for r in json.loads((OUT/'excluded.json').read_text(encoding='utf8'))}
    days = [d for d in days if d not in failed]
    record('panel_replay','panel',days)
    from replay_etf import replay
    root = STORE/'replay'
    rows = []
    for d in days:
        guard('panel',[d])
        verified(d)
        folder = root/d
        folder.mkdir(exist_ok=True,parents=True)
        for name,file in [('quote','basket_quotes'),('trade','etf_trade')]:
            source = STORE/ETF/d/(file+'.parquet')
            table = pq.read_table(source,filters=[('wind_code','=',ETF)],use_threads=False)
            pq.write_table(table,folder/(name+'.parquet'),compression='zstd')
        if not rows:
            cmd = [sys.executable,'-B',str(BT/'replay_etf.py'),str(root),'--date',d,'--symbol',ETF]
            print('CLI',*cmd,flush=True)
            result = json.loads(subprocess.check_output(cmd,text=True))
        else:
            result = replay(root,d,ETF,0.001)
        if not (result['bbo_checked']==result['bbo_matched']>0 and result['trades']==result['engine_trades']>0
                and result['source_volume']==result['engine_volume']):
            raise ArithmeticError((d,result))
        print(d,result['bbo_checked'],result['trades'],result['source_volume'],flush=True)
        rows.append(dict(day=d,**result))
    write('replay.csv',rows)


if __name__=='__main__':
    run()
