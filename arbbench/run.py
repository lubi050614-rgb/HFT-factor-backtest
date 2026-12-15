"""Reproduce the shipped one-day configs. Preserve original account outputs."""
import json
from dataclasses import asdict
import yaml
from hft_platform.arb.runner import ArbRunConfig,run_arb
from hft_platform.arb.portfolio import FeeSchedule
from .protocol import (REF,RESULT,WORK,CONFIGS,SYMBOLS,sha,validate,output,sample,record,dump)

def run(symbol,kind='original'):
    if kind not in ('original','monitor'): raise ValueError('serial modes only')
    record(kind,'basket',[REF],symbol=symbol)
    meta=validate(symbol)
    src=CONFIGS/('arb_'+symbol[:6]+'.yaml')
    cfg=ArbRunConfig.model_validate(yaml.safe_load(src.read_text(encoding='utf-8-sig')))
    if [d.strftime('%Y%m%d') for d in cfg.data.dates]!=[REF] or cfg.data.etf_symbol!=symbol:
        raise ValueError('config target changed')
    if (cfg.data.etf_mode=='l3_fifo')!=meta['include_l3_etf'] or cfg.data.l3_symbols:
        raise ValueError('wrong replay mode')
    if cfg.strategy.entry_point!='hft_platform.arb.strategy:InstantArbStrategy':
        raise ValueError('unexpected reference')
    folder=output(symbol,kind)
    folder.mkdir(exist_ok=True,parents=True)
    calendar=WORK/'input'/'trading_calendar_2026.parquet'
    cfg.data.basket_dir_template=str(sample(symbol))
    cfg.data.trading_calendar_path=str(calendar)
    cfg.output.dir=str(folder)
    if kind!='original':
        cfg.strategy.entry_point='arbbench.monitor:ObservedArb'
        cfg.strategy.params['trace_dir']=str(folder)
    params=cfg.model_dump(mode='json')
    config=folder/'effective.yaml'
    config.write_text(yaml.safe_dump(params),encoding='utf8')
    fees=asdict(FeeSchedule(**cfg.execution.fees))
    dump(RESULT/(symbol+'_'+kind+'_inputs.json'),dict(data=meta,config=params,
        reference_yaml=sha(src),calendar=sha(calendar),fees={k:str(v) for k,v in fees.items()},
        calibrated=False))
    print('start',symbol,kind,flush=True)
    if kind=='original':
        target=run_arb(config)
    else:
        from unittest.mock import patch
        from hft_platform.arb import runner
        strategy=runner.load_arb_strategy(params['strategy'])
        with patch.object(runner,'load_arb_strategy',return_value=strategy):
            target=run_arb(config)
        strategy.export()
    summary=json.loads((target/'summary.json').read_text(encoding='utf8'))
    if not summary['reconciliation_passed']: raise ArithmeticError(summary['reconciliation_diff'])
    dump(RESULT/(symbol+'_'+kind+'.json'),summary)
    dump(folder/'latest.json',{'run':target.name})
    print('done',symbol,kind,summary['rounds'],summary['net_pnl'],flush=True)

if __name__=='__main__':
    import sys
    for s in sys.argv[2:] or SYMBOLS: run(s,sys.argv[1])
