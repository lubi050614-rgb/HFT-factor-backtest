"""One independent daily account per rule. Process isolation for engine hooks."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import date
from decimal import Decimal as D
import gc
import json
import sys
from time import monotonic
from unittest.mock import patch
import yaml
from hft_platform.arb import runner
from . import grid
from .sell import Routed,SaleReplay
from hft_platform.arb.strategy import _limit
from .sell_report import check_children
from .panel import ETF,STORE,OUT,EXPERIMENT,CAL,ready,verified
from .protocol import CONFIGS,REF,record,guard,sha,dump
from microbench.protocol import TEST

RUN = STORE/'accounts'
RULES = tuple(EXPERIMENT['policies'])


class PanelReplay(SaleReplay):
    """Skip expensive context copies only for callbacks that cannot submit an intent."""
    def _callback(self,method,*args):
        st = self.strategy
        if method.__name__=='on_market' and st.state=='IDLE':
            candidates = st.candidates.get(id(args[0]))
            if not candidates or st.daily_rounds>=st.max_daily_rounds or self.now<st.next_open:
                return
            for item in candidates:
                if not item.clears(st.thresholds[True],st.thresholds[False]):
                    continue
                # Exact order reservation lower bound before nonnegative fees.
                if item.premium:
                    legs = item.legs.values()
                    cost = sum(leg.qty*leg.limit for leg in legs)
                    cash = sum(leg.deposit or leg.cash for leg in legs)
                    cost += cash + max(0,self.pcf.est_cash_component*st.baskets)
                else:
                    cost = _limit(self.market.get(ETF),True,True,st.sweep_slippage_ticks)*st._shares
                if cost<=self.portfolio.cash_available:
                    break
            else:
                return
        return super()._callback(method,*args)


def config(d):
    guard('panel',[d])
    cfg = runner.ArbRunConfig.model_validate(yaml.safe_load(
        (CONFIGS/'arb_159915.yaml').read_text(encoding='utf-8-sig')))
    if (cfg.data.etf_symbol!=ETF or cfg.data.etf_mode!='l3_fifo' or cfg.execution.seed_positions
            or cfg.execution.latency_model!='constant' or cfg.data.feed_latency_ns!=1000000
            or cfg.strategy.params['min_premium_bps']!=10 or cfg.strategy.params['min_discount_bps']!=10):
        raise ValueError('reference changed')
    cfg.data.dates = [date.fromisoformat(d)]
    cfg.data.trading_calendar_path = str(CAL)
    cfg.data.basket_dir_template = str(STORE/ETF/d)
    cfg.output.check_iopv = False
    return cfg


def reference_rounds(data):
    """Compare the legacy REF account (estimate == prior actual) on a common basis."""
    normalized = json.loads(json.dumps(data['rounds'],default=str))
    for row in normalized:
        if D(row.pop('cash_component_pnl',0)):
            raise ArithmeticError('unexpected announcement in a single session')
        if row['cr_status']=='ACCEPTED' and data['summary'].get('cash_component_basis')=='estimate_until_publication':
            row['pending_count'] -= 1
        # An estimated receipt moved from available cash to pending value.
        pending = D(row.pop('pending_value'))
        row['cr_cash_flow'] = D(row['cr_cash_flow']) + pending
        row['residual_mark_value'] = D(row['residual_mark_value']) - pending
    return normalized


def simulate(d,rules):
    record('panel_run','panel',[d],rules=rules)
    start = monotonic()
    meta = verified(d)
    cfg = config(d)
    loader = runner.load_basket_events
    tape,signals = [],{}
    def load(root,pcf,**kw):
        if not tape:
            tape.extend(loader(root,pcf,**kw))
            params = dict(cfg.strategy.params,min_premium_bps=1,min_discount_bps=1)
            scanned,n = grid.Scan(**params).scan(tape,pcf,cfg.execution)
            signals.update(scanned)
            print(d,'screened',n,len(signals),round(monotonic()-start,1),flush=True)
        return tape
    folder = RUN/d
    folder.mkdir(parents=True,exist_ok=True)
    for policy in rules:
        guard('panel',[d])
        level = 10 if policy=='original10' else 1
        cfg.strategy.params.update(min_premium_bps=level,min_discount_bps=level)
        if policy=='flow':
            from .panel_flow import Flow
            st = Flow(d,**cfg.strategy.params)
        else:
            st = Routed('original' if policy=='original10' else policy,**cfg.strategy.params)
        st.candidates = signals
        def save(base,output,tables,summary):
            data = grid.capture(st,tables,summary)
            if D(summary['reconciliation_diff']) or summary['daily'][0]['trade_date']!=date.fromisoformat(d).isoformat():
                raise ArithmeticError('reconciliation or date')
            if policy not in ('original10','original') and len(st.sales)!=summary['creates']:
                raise ArithmeticError('unrouted creation')
            for key,t in st.sales.items():
                check_children(t,tables,key)
            if d==REF and policy in ('original','retry','gated_post','half_post'):
                ref = json.loads((OUT.parent/'sell-results'/f'base_{policy}.json').read_text(encoding='utf8'))
                if (D(ref['summary']['net_pnl'])!=summary['net_pnl'] or
                    reference_rounds(ref)!=reference_rounds(data)):
                    raise ArithmeticError('reference day changed')
            return dict(**data,policy=policy,day=d,sales=st.sales,source=meta['hashes'],
                        route=getattr(st,'decisions',[]),raw_config=sha(CONFIGS/'arb_159915.yaml'),
                        calendar=sha(CAL),signals=len(signals))
        with patch.object(runner,'load_basket_events',load),patch.object(runner,'ArbSession',PanelReplay), \
             patch.object(runner,'load_arb_strategy',return_value=st),patch.object(runner,'_save',save):
            data = runner._run(CONFIGS,cfg)
        tmp = folder/(policy+'.tmp')
        grid.write(tmp,data)
        tmp.replace(folder/(policy+'.json'))
        print(d,policy,len(data['rounds']),data['summary']['net_pnl'],round(monotonic()-start,1),flush=True)
    tape.clear()
    signals.clear()
    gc.collect()


def run(flow=False,workers=2,subset=None):
    if workers not in (1,2,3,4): raise ValueError('one to four workers')
    record('panel_batch','panel',ready(),flow=flow)
    todo = {}
    for d in sorted(ready(),key=lambda k:(k[:6]!='202609',k)):
        if subset and d not in subset: continue
        if flow and d not in TEST: continue
        guard('panel',[d])
        if not (STORE/ETF/d/'checked.json').is_file(): continue
        missing = [p for p in (('flow',) if flow else RULES) if not (RUN/d/(p+'.json')).is_file()]
        if missing: todo[d]=missing
    failed = []
    print('queued',len(todo),flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(simulate,d,rules):d for d,rules in todo.items()}
        for f in as_completed(jobs):
            try:
                f.result()
            except Exception as exc:
                failed.append(jobs[f])
                print(jobs[f],repr(exc),exc.__cause__,flush=True)
    if failed: raise RuntimeError(f'failed dates: {failed}')


def parity(use_initial_run=False):
    # Compare the context-copy shortcut against the pre-existing event/session adapter.
    d = '20260615'
    record('panel_callback_parity','panel',[d])
    result = {}
    roots = [STORE/'callback_check'/name for name in ('full','screened')]
    if use_initial_run:
        roots[0] = RUN  # First panel batch ran before the shortcut was enabled.
    for root,adapter in zip(roots,(SaleReplay,PanelReplay)):
        if root==RUN:
            continue
        with patch.object(sys.modules[__name__],'RUN',root), \
             patch.object(sys.modules[__name__],'PanelReplay',adapter):
            simulate(d,RULES)
    for k in RULES:
        files = [root/d/(k+'.json') for root in roots]
        if json.loads(files[0].read_text())!=json.loads(files[1].read_text()):
            raise ArithmeticError(('callback mismatch',k))
        result[k] = [sha(p) for p in files]
    dump(OUT/'callback_check.json',dict(day=d,hashes=result))
    print('verified all callbacks',d,flush=True)


if __name__=='__main__':
    run(flow='flow' in sys.argv,workers=int(sys.argv[1]) if len(sys.argv)>1 else 2)
