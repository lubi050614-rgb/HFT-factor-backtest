"""Read-only engine diagnostics. Run from workspace root as python -m backtest_review.audit [--panel]."""
import csv
import json
import sys
from datetime import datetime
from decimal import Decimal as D
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
BT = ROOT / 'ETFbacktest'
sys.path[:0] = [str(BT / x) for x in ('.hft-runtime', 'src', 'tools', '.', 'tests')]
from test_arb_m2 import (SINGLE, FEES, A, B, ETF, STOCK, OPTION, quote, event, live)
from hft_platform.arb import (ArbRiskConfig, ArbRiskGuard, ArbSession, AssetOrderIntent,
    BaseArbStrategy, CreationRedemptionEngine, HybridMatcher, MarketView, MultiAssetPortfolio,
    PCFSnapshot)
from hft_platform.arb.strategy import InstantArbStrategy
from hft_platform.arb.feed import load_basket_events
from hft_platform.runner import win_rate
from hft_platform.strategy import Smoke
from test_rate_limit import make_session, book_history


def diagnostics():
    class BuyOnce(BaseArbStrategy):
        def on_market(self, ctx, e):
            return AssetOrderIntent(A, 'BUY', D('10.01'), 100)

    def run(t, **limits):
        return ArbSession([event(quote(ts=t, delay=0))], SINGLE, MultiAssetPortfolio(5000),
            CreationRedemptionEngine(), BuyOnce(), FEES, ArbRiskGuard(ArbRiskConfig(**limits))).run()

    noon = int(datetime.fromisoformat('2026-09-01T11:30:00+08:00').timestamp()) * 10**9
    x = run(noon-1_000_000)
    y = run(noon-600*10**9, max_unhedged_notional=D(50))
    single = make_session(book_history(), Smoke(100), {'max_position': 50}, base=0)
    single.run()
    d = dict(noon_arrivals_ms=[(e['exchange_ts']-noon)/1e6 for e in x.trades_log],
             arb_limit_50_ending_notional=y.equity_curve[-1]['unhedged_notional'],
             single_limit_50_ending_qty=single.p.position)
    # 100 shares are displayed and actually sweepable, the other 900 are hypothetical.
    book = quote(qty=100)
    leg = InstantArbStrategy()._stock(SimpleNamespace(fee_schedule=FEES),
                                     replace(STOCK, shares=1000), book, False)
    residual = InstantArbStrategy(exit_mode="residual")._stock(
        SimpleNamespace(fee_schedule=FEES),replace(STOCK, shares=1000),book,False)
    d['exit'] = dict(shown=100, strict_rejected=leg is None, executable_qty=residual.executable_qty,
                     residual_qty=residual.residual_qty, stress_loss=residual.stress_loss)
    # The two trade counter snapshots cannot tell a pre-arrival print from a later one.
    matcher = HybridMatcher(ETF, l2_queue_model='strict')
    matcher.on_market_exchange(event(quote(ts=0, trade_count=0, acc_volume=0)))
    matcher.on_order_arrival(live(price='9.99', tif='LIMIT'), 2_999_000_000)
    result = matcher.on_market_exchange(event(quote(ts=3_000_000_000, trade_count=1, acc_volume=200)))
    d['l2_last_ms_fill_qty'] = sum(r.qty for r in result)
    d['sweep70'] = {}
    for n in (100, 200, 1000):
        m = HybridMatcher(ETF, l2_sweep_fill_ratio=D('.7'))
        m.on_market_exchange(event(quote(qty=n)))
        d['sweep70'][n] = sum(f.qty for f in m.on_order_arrival(live(qty=n), 120)[1])
    # Pending purchase obligation remains even if ETF holding is already sold.
    pcf = replace(SINGLE, components=(OPTION,), nav_per_basket=D(2000))
    cr = CreationRedemptionEngine()
    p = MultiAssetPortfolio(5000)
    cr.create(p, pcf, 1, {B:D(10)}, 100, FEES)
    p.apply_fill(ETF, True, 'SELL', D('1'), 1000, FEES)
    v = MarketView()
    v.update(quote(symbol=B))
    d['pending'] = dict(risk=ArbRiskGuard().unhedged_notional(p, pcf, v),
        pnl_for_price_plus_one=p.total_equity({B:11})-p.total_equity({B:10}),
        due=[(i.kind, i.settle_date) for i in p.pending_settlements])
    late = cr.settle_end_of_day(p, pcf, {B:D(12)}, '20260904')
    d['late'] = [dict(kind=r.kind, cash_delta=r.cash_delta, pnl=r.pnl)
                 for r in late if 'SUB' in r.kind]
    # No formal credit limit or financing event accompanies a payable greater than free cash.
    p = MultiAssetPortfolio(2)
    p.seed_position(A,100)
    cr.create(p, SINGLE, 1, {A:D(10)}, 100, FEES)
    cr.apply_pcf(p,replace(SINGLE,trade_date='2026-09-02',pre_date=SINGLE.trade_date))
    cr.settle_end_of_day(p, SINGLE, {}, '20260903')
    p.check_invariants()
    d['cash_after_settlement'] = p.cash_available
    d['funding_shortfall'] = p.funding_shortfall
    d['oversize_etf_reject_reason'] = HybridMatcher.validate_against_book(
        quote(ETF), True, 'BUY', D('10.01'), 1_000_100, 'LIMIT', 0)
    d['stock_cage_reject_reason'] = HybridMatcher.validate_against_book(
        quote(A,limit_up=D(12),limit_down=D(8)), False, 'BUY', D('11'), 100, 'LIMIT', 0)
    import pyarrow as pa
    import pyarrow.parquet as pq
    with TemporaryDirectory() as folder:
        pq.write_table(pa.table(dict(ts=[20260901100100000],wind_code=[ETF],
            bid_price_1=[9990],ask_price_1=[10000],bid_volume_1=[100],ask_volume_1=[100])),
            Path(folder)/'basket_quotes.parquet')
        try:
            load_basket_events(folder,SINGLE,etf_mode='l3_fifo')
        except ValueError as err:
            if "L3" not in str(err):
                raise
            d['missing_l3']=dict(rejected=str(err),fills=0)
        else:
            raise AssertionError("Missing L3 was accepted")
    def trade(side, n, px):
        return dict(side=side, qty=n, value=n*px, fee=0)
    common = [trade('BUY',1000,10), trade('SELL',900,9)]
    d['win_rate_same_pnl_minus800'] = [win_rate(common+[trade('SELL',100//n,11)]*n) for n in (1,10)]
    d['quantity_win_rates'] = [win_rate(common+[trade('SELL',100//n,11)]*n,
                                       quantity_weighted=True) for n in (1,10)]
    return d


def panel(raw_quotes=False):
    from arbbench.protocol import record, PANEL, REF, sample, SYMBOLS, guard, WORK
    import polars as pl
    record('backtest_review','panel', PANEL)
    record('backtest_review','basket',[REF])
    base = ROOT/'arbbench'
    def rows(name):
        with (base/'panel-results'/name).open(encoding='utf-8-sig',newline='') as f:
            data = list(csv.DictReader(f))
        guard('panel',[x['day'] for x in data])
        return data
    accounts, rounds = rows('accounts.csv'), rows('rounds.csv')
    align = {x['day']:x for x in rows('cash_alignment.csv') if x['aligned']}
    d = {'identities':{k:sum(D(x['closing_basket'])+D(x[k])==D(x['nav'])
          for x in align.values()) for k in ('same_row','aligned')}}
    closing={}
    for day in align:
        guard('panel',[day])
        file=(BT/day[:6]/day/'quote.parquet' if raw_quotes else
              WORK/'panel'/SYMBOLS[0]/day/'basket_quotes.parquet')
        quotes=(pl.scan_parquet(file).select('wind_code','price','ts')
                .filter(pl.col('ts').dt.hour()>=15)
                .sort('ts').group_by('wind_code').agg(pl.col('price').last(),pl.col('ts').last()).collect())
        closing[day]={s:D(p)/10000 for s,p,t in quotes.iter_rows() if p and p>0 and t.hour>=15}
    for strategy in ('original10','original','retry','half_post','gated_post'):
        days = [x for x in accounts if x['policy']==strategy and x['day'] in align]
        assert len(days)==len(set(x['day'] for x in days))==len(align)
        trades = [x for x in rounds if x['policy']==strategy and x['day'] in align]
        marks=[]
        for day in days:
            key=day['day']
            account=json.loads((WORK/'panel'/'accounts'/key/(strategy+'.json')).read_text())
            summary=account['summary']
            assert summary['reconciliation_passed'] and D(str(summary['net_pnl'])) == D(day['pnl'])
            positions=summary['residual_positions']
            close_value=sum(n*closing[key][s] for s,n in positions.items())
            marks.append(close_value-D(day['holdings_mark']))
            a = align[day['day']]
            group = [x for x in trades if x['day']==day['day']]
            k = sum(int(x['baskets'])*(1 if x['direction']=='DISCOUNT' else -1)
                    for x in group if x['cr_status']=='ACCEPTED')
            for key, col in [('est','at_est'),('aligned','aligned_pnl')]:
                assert D(day['pnl'])+k*(D(a[key])-D(a['same_row'])) == D(day[col])
        def total(key):
            return sum(D(x[key]) for x in days)
        vals = [D(x['aligned_pnl']) for x in days]
        d[strategy] = dict(days=len(days), rounds=len(trades), raw=total('pnl'),
            close_position_delta=sum(marks),max_abs_day_mark_change=max(map(abs,marks)),
            est=total('at_est'), aligned=sum(vals), date_delta=sum(vals)-total('pnl'),
            excluding_best=sum(vals)-max(vals), best=max(vals), winning_days=sum(v>0 for v in vals),
            accepted=sum(x['cr_status']=='ACCEPTED' for x in trades),
            entry_flips=sum(x['cr_status']=='ACCEPTED' and D(x['est_net'])>0 and
                D(x['est_net'])+D(x['aligned_pnl'])-D(x['at_est'])<0 for x in trades),
            discount=sum(x['direction']=='DISCOUNT' for x in trades),
            discount_short=sum(x['direction']=='DISCOUNT' and int(x['short_exit_qty'])>0 for x in trades),
            discount_short_accepted=sum(x['direction']=='DISCOUNT' and int(x['short_exit_qty'])>0
                    and x['cr_status']=='ACCEPTED' for x in trades),
            sign_changes=sum(D(x['net_pnl'])*D(x['aligned_pnl'])<0 for x in trades),
            discount_accepted=sum(x['direction']=='DISCOUNT' and x['cr_status']=='ACCEPTED' for x in trades),
            est_sign_changes=sum(D(x['at_est'])*D(x['aligned_pnl'])<0 for x in trades))
    pc = PCFSnapshot.from_dict(json.loads((sample(SYMBOLS[1])/'pcf.json').read_text(encoding='utf8')))
    d['cross'] = dict(unit=pc.unit_shares,cap=pc.nav_per_basket*pc.max_cash_ratio,
        remote_allow=sum(c.is_cross_market and c.substitute_flag.value=='ALLOW' for c in pc.components),
        summary=pc.summary_cash_row)
    q=pl.read_parquet(sample(SYMBOLS[1])/'basket_quotes.parquet',columns=['wind_code','pre_close'])
    prices={}
    for sym, price in q.unique().iter_rows():
        if price and price>0:
            assert sym not in prices
            prices[sym]=D(price)/10000
    remote=[c for c in pc.components if c.is_cross_market and c.substitute_flag.value=='ALLOW']
    d['cross'].update(preclose=sum(c.shares*prices[c.symbol] for c in remote),
        allow_with_premium=sum(c.shares*prices[c.symbol]*(1+c.premium_ratio) for c in remote),
        must_create=sum(c.fixed_create_cash for c in pc.components if c.is_cross_market and c.substitute_flag.value=='MUST'),
        must_redeem=sum(c.fixed_redeem_cash for c in pc.components if c.is_cross_market and c.substitute_flag.value=='MUST'))
    return d


if __name__=='__main__':
    out = {'diagnostics':diagnostics()}
    if '--panel' in sys.argv:
        out['panel'] = panel(raw_quotes='--raw-quotes' in sys.argv)
    print(json.dumps(out,ensure_ascii=False,indent=2,default=str))
