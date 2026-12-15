"""T04. Compare the provided sample terms on identical local quote updates.
No account or orders. Alternative cap is a diagnosis for 159919, not a rule override.
"""
from datetime import date
from dataclasses import asdict
from types import SimpleNamespace
from collections import Counter
from decimal import Decimal as D
import json
import yaml
from hft_platform.arb.feed import load_basket_events,MarketView
from hft_platform.arb.strategy import InstantArbStrategy,_sweep,_limit
from hft_platform.arb.portfolio import FeeSchedule,MultiAssetPortfolio,ZERO
from hft_platform.arb.pcf import load_pcf,PCFSnapshot,SubstituteFlag
from .protocol import REF,record,AF,BT,RESULT,SYMBOLS,dump,sha,sample,validate

def terms(symbol):
    files=[BT/'configs/rules/instruments.yaml',AF/'.local_etfbt_runs/rules_sz4.yaml']
    risk=BT/'configs/risk/default.yaml'
    def read(f): return yaml.safe_load(f.read_text(encoding='utf-8-sig'))
    matches=[(p,r) for p in files for r in read(p) if r['symbol']==symbol and
             str(r['effective']).replace('-','')<=REF]
    if len(matches)!=1: raise ValueError('ambiguous terms')
    f,r=matches[0]
    return dict(
        sample=r,path=f.name,hash=sha(f),single_asset_risk=read(risk),risk_hash=sha(risk))

def verify_pcf(symbol):
    folder=sample(symbol)
    official=PCFSnapshot.from_dict(json.loads((folder/'pcf.json').read_text()))
    local=BT/'data'/'pcf'
    pcf=load_pcf(symbol,date.fromisoformat(REF).isoformat(),
        local/'etf_cash_components_2026.parquet',local/'etf_components_2026.parquet',
        BT/'data/meta/instrument_stock_2026.parquet')
    if pcf!=official: raise ValueError('PCF snapshot differs from local source')
    return pcf

class Pricing(InstantArbStrategy):
    def on_init(self,ctx):
        self.totals=Counter()
        self.parts={}
        self.expiration=0
        super().on_init(ctx)

    def _stock(self,ctx,c,b,side):
        v=super()._stock(ctx,c,b,side)
        part=Counter()
        if v and side and v.deposit:
            part['total']=v.cash
            if c.is_cross_market:
                part['remote']=v.cash
            elif b.pre_close<=0:
                part['unknown']=1
            else:
                part['local_ref']=(c.shares*self.baskets-v.qty)*b.pre_close
        if v and not side and v.qty and v.limit:
            part['uncovered']=v.qty-_sweep(b,False,v.qty,v.limit)[0]
        k=(c.symbol,side)
        self.totals.subtract(self.parts.get(k,{}))
        self.parts[k]=part
        self.totals.update(part)
        return v

def diagnostic(symbol):
    record('term_sensitivity','basket',[REF],symbol=symbol)
    cfg=json.loads((RESULT/(symbol+'_original_inputs.json')).read_text())
    if cfg['data']!=validate(symbol): raise ValueError('inputs changed')
    pcf=verify_pcf(symbol)
    rule=terms(symbol)
    sample_fee=rule['sample']
    ref=FeeSchedule(**cfg['fees'])
    alternate=FeeSchedule(**dict(asdict(ref),etf_commission_rate=sample_fee['commission'],
                                  etf_min_commission=sample_fee['minimum']))
    ctx=SimpleNamespace(market=MarketView(),pcf=pcf,fee_schedule=ref,
                        cross_market_create_cash=True,cross_market_redeem_cash=True)
    strategy=Pricing(**cfg['config']['strategy']['params'])
    strategy.on_init(ctx)
    cap=pcf.nav_per_basket*pcf.max_cash_ratio
    events=load_basket_events(sample(symbol),pcf,etf_mode=cfg['config']['data']['etf_mode'],
                              feed_latency_ns=cfg['config']['data']['feed_latency_ns'])
    stats={k:Counter() for k in ('premium','discount')}
    etf={}
    for event in sorted((e for e in events if e.kind!='l3_raw'),key=lambda e:e.local_ts):
        t=event.local_ts
        if (t//10**9+28800)%86400>=strategy.cutoff: continue
        ctx.market.update(event.payload)
        if event.symbol==symbol:
            etf.clear()
            b=event.payload
            if b.valid:
                for buy in (True,False):
                    limit=_limit(b,not buy,True,strategy.sweep_slippage_ticks)
                    q,value=_sweep(b,not buy,pcf.unit_shares,limit)
                    if q!=pcf.unit_shares: continue
                    etf[buy]=[value]+[MultiAssetPortfolio.calc_trade_fee(symbol,True,
                        'SELL' if buy else 'BUY',value,fees)['total'] for fees in (ref,alternate)]
        elif event.symbol in strategy._components:
            c=strategy._components[event.symbol]
            if c.shares and c.substitute_flag!=SubstituteFlag.MUST:
                strategy._expiry[c.symbol]=event.exch_ts+strategy.stale_ns
                strategy._update(ctx,c,event.payload)
        if not etf or t-ctx.market.get(symbol).exch_ts>strategy.stale_ns: continue
        if strategy.expiration<t:
            strategy.expiration=min(strategy._expiry.values(),default=0)
            if strategy.expiration<t: continue
        for buy,(value,fee,fee_alt) in etf.items():
            if len(strategy._legs[buy])!=len(strategy._components): continue
            z=strategy.totals
            if not buy and z['uncovered']: continue
            stat=stats['premium' if buy else 'discount']
            total=strategy._totals[buy]
            if total<=0: continue
            edge=(value-total if buy else total-value)-ref.cr_fixed_fee-pcf.nav_per_basket*(
                    ref.create_fee_rate if buy else ref.redeem_fee_rate)
            stat['full_depth_updates']+=1
            if buy and z['total']>cap:
                stat['model_cap_block']+=1
                if z['remote']>cap: stat['remote_alone_exceeds_cap']+=1
                if symbol!='159919.SZ' or z['unknown'] or z['local_ref']>cap: continue
                group='local_only_sensitivity'
            else: group='original'
            stat[group+'_eligible']+=1
            for cost,label in [(fee,'base'),(fee_alt,'sample')]:
                bps=float((edge-cost)*10000/total)
                k=group+'_'+label
                stat[k+'_max_bp']=max(stat.get(k+'_max_bp',-float('inf')),bps)
                stat[k+'_above']+=int(bps>=strategy.thresholds[buy])
    report=dict(**rule,pcf_equal=True,unit=pcf.unit_shares,max_cash_amount=float(cap),
        cross_market_allowed=sum(c.is_cross_market and c.substitute_flag==SubstituteFlag.ALLOW for c in pcf.components),
        original_fees=cfg['fees'],execution=cfg['config']['execution'],risk=cfg['config']['risk'],
        uncalibrated=['live_latency_distribution','creation_redemption_latency_and_cash_adjustments',
                      'negotiated_fees_rebates_and_traffic_costs'],stats=stats)
    dump(RESULT/(symbol+'_terms.json'),report)
    print(symbol,stats,flush=True)

if __name__=='__main__':
    for symbol in SYMBOLS: diagnostic(symbol)
