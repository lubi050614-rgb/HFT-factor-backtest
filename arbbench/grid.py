"""Single-day 159915 net threshold grid. Run from the workspace via arbbench CLI."""
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal as D
from itertools import product
import json
from types import SimpleNamespace
from unittest.mock import patch

import yaml
from hft_platform.arb import runner
from hft_platform.arb.feed import MarketView
from hft_platform.arb.strategy import InstantArbStrategy, _sweep
from .audit import reconcile
from .protocol import REF, CONFIGS, WORK, RESULT, record, sample, validate, sha

SYMBOL = '159915.SZ'
LEVELS = (1, 2, 3, 5)
PAIRS = [*product(LEVELS, repeat=2), (10, 10)]
OUT = RESULT.parent / 'grid-results'


@dataclass
class Signal:
    ts: int
    premium: bool
    numerator: D
    total: D
    legs: dict
    expiry: dict

    def clears(self, p, d):
        return self.numerator >= self.total * (p if self.premium else d)


class Scan(InstantArbStrategy):
    """Admission by the original strategy on an always idle, unconstrained account."""
    def _open(self, ctx, book, premium, threshold):
        intent = super()._open(ctx, book, premium, threshold)
        if intent is None:
            return
        trigger = self.round_triggers.pop(self.arb_id)
        scaled = (trigger['theoretical_edge'] - trigger['estimated_fees']) * 10000
        signal = Signal(ctx.now, premium, scaled, self._totals[premium],
                        self._legs[premium].copy(), self._expiry.copy())
        self.signals.setdefault(self.key, []).append(signal)
        self._idle()
        self.daily_rounds = self.next_open = 0
        self._pending.clear()

    def scan(self, events, pcf, exe):
        self.signals = {}
        ctx = SimpleNamespace(pcf=pcf, market=MarketView(), portfolio=runner.MultiAssetPortfolio(10**15),
                              fee_schedule=runner.FeeSchedule(**exe.fees),
                              cross_market_create_cash=exe.cross_market_create_cash and self.cross_market_cash,
                              cross_market_redeem_cash=exe.cross_market_redeem_cash and self.cross_market_cash,
                              max_cash_ratio_enforce=exe.max_cash_ratio_enforce)
        self.on_init(ctx)
        # Loader supplies exchange time / symbol order. Stable ties reproduce the engine heap.
        stream = sorted((e for e in events if e.kind != 'l3_raw'), key=lambda e: e.local_ts)
        for e in stream:
            ctx.now, self.key = e.local_ts, id(e)
            ctx.market.update(e.payload)
            self.on_market(ctx, e)
        return self.signals, len(stream)


class Observed(InstantArbStrategy):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.details = {}

    def _open(self, ctx, book, premium, threshold):
        intent = super()._open(ctx, book, premium, threshold)
        if intent is not None:
            missed = 0
            if not premium:
                for sym, leg in self._legs[premium].items():
                    if leg.qty:
                        n, _ = _sweep(ctx.market.get(sym), False, leg.qty, leg.limit)
                        missed += leg.qty - n
            self.details[self.arb_id] = dict(total=self._totals[premium], short_exit_qty=missed)
        return intent


class Screened(Observed):
    def on_market(self, ctx, event):
        if self.state != 'IDLE':
            return super().on_market(ctx, event)
        if self.daily_rounds >= self.max_daily_rounds or ctx.now < self.next_open:
            return
        for signal in self.candidates[id(event)]:
            side = signal.premium
            self._legs[side] = signal.legs.copy()
            self._totals[side] = signal.total
            self._expiry = signal.expiry.copy()
            intent = self._open(ctx, ctx.market.get(self._etf), side, self.thresholds[side])
            if intent:
                return intent


class Replay(runner.ArbSession):
    """Keep all exchange events, reports, fills, accounting and risk on the original clock."""
    def _callback(self, method, *args):
        st = self.strategy
        if method.__name__ == 'on_market':
            e = args[0]
            if st.state == 'IDLE' and id(e) not in st.candidates:
                return
            if st.state != 'IDLE' and e.symbol not in st._remaining:
                return
        if method.__name__ == 'on_timer' and not st._remaining:
            return
        return super()._callback(method, *args)


def write(path, data):
    path.write_text(json.dumps(data, default=str, ensure_ascii=False, indent=2), encoding='utf8')


def config(case):
    record('threshold_grid', 'basket', [REF], symbol=SYMBOL, case=case)
    src = CONFIGS / 'arb_159915.yaml'
    calendar = WORK / 'input/trading_calendar_2026.parquet'
    meta = validate(SYMBOL)
    previous = json.loads((RESULT / f'{SYMBOL}_original_inputs.json').read_text(encoding='utf8'))
    if (meta != previous['data'] or sha(src) != previous['reference_yaml']
            or sha(calendar) != previous['calendar']):
        raise ValueError('baseline inputs changed')
    cfg = runner.ArbRunConfig.model_validate(yaml.safe_load(src.read_text(encoding='utf-8-sig')))
    cfg.data.basket_dir_template = str(sample(SYMBOL))
    cfg.data.trading_calendar_path = str(calendar)
    cfg.output.check_iopv = False  # Only a reporting statistic in runner._day.
    if (cfg.data.etf_symbol != SYMBOL or [d.strftime('%Y%m%d') for d in cfg.data.dates] != [REF]
            or cfg.strategy.entry_point != 'hft_platform.arb.strategy:InstantArbStrategy'
            or cfg.execution.seed_positions or cfg.data.etf_mode != 'l3_fifo'):
        raise ValueError('applies only to the single-day unseeded reference')
    if case in ('stress', 'jitter'):
        cfg.execution.latency_model = 'lognormal'
        cfg.execution.jitter_sigma = 0.5
    if case in ('stress', 'depth'):
        cfg.execution.l2_sweep_fill_ratio = D('0.7')
    elif case not in ('base', 'jitter'):
        raise ValueError(case)
    return cfg


def capture(st, tables, summary):
    if not summary['reconciliation_passed'] or len(st.details) != summary['rounds']:
        raise ArithmeticError(summary)
    rounds = []
    for r in tables['round_trips']:
        reconcile(r)
        key = r['arb_id']
        trigger = st.round_triggers[key]
        estimate = trigger['theoretical_edge'] - trigger['estimated_fees']
        fee0 = trigger['estimated_fees']
        detail = st.details[key]
        flows = [e for e in tables['cr_events'] if e['tag'].startswith(key + ':')]
        fills = [t for t in tables['trades'] if t['tag'].startswith(key + ':')]
        orders = [o for o in tables['orders'] if o['tag'].startswith(key + ':')]
        qty = sum(t['qty'] for t in fills if t['symbol'] == SYMBOL)
        entry = ':BASKET_BUY' if r['direction'] == 'PREMIUM' else ':ETF_BUY'
        sent_qty = sum(o['qty'] for o in orders if o['tag'].endswith(entry)
                       and o['status'] in ('PENDING_NEW','REJECTED') and not o.get('exchange_ts'))
        got_qty = sum(t['qty'] for t in fills if t['tag'].endswith(entry))
        rounds.append(dict(**r, **detail, est_net=estimate, estimated_fees=fee0,
                           net_bp=estimate * 10000 / detail['total'], decay=estimate - r['net_pnl'],
                           cash_sub_est=trigger['cash_sub_value'], etf_filled=qty,
                           first_requested=sent_qty, first_filled=got_qty,
                           cr_status=flows[0]['status'] if flows else 'NONE',
                           cr_reason=flows[0].get('reason') if flows else '',
                           sub_frozen=sum(e['sub_deposit_frozen'] for e in flows),
                           pending_count=sum(not item['settled'] for e in flows for item in e['settlements']),
                           rejected=sum(o['status']=='REJECTED' for o in orders),
                           cancelled=sum(o['status']=='CANCELLED' for o in orders)))
    return dict(summary=summary, rounds=rounds,
                rejects=dict(Counter(o.get('reason') for o in tables['orders'] if o['status']=='REJECTED')))


def run(case):
    cfg = config(case)
    OUT.mkdir(exist_ok=True)
    folder = WORK / 'grid' / case
    folder.mkdir(parents=True, exist_ok=True)
    params = cfg.strategy.params
    params.update(min_premium_bps=1, min_discount_bps=1)
    original_loader = runner.load_basket_events
    tape = []
    signals = {}
    index = {}
    stats = {}

    def load(root, pcf, **kw):
        if not tape:
            tape.extend(original_loader(root, pcf, **kw))
            print(case, 'market loaded', len(tape), flush=True)
            scanned, n = Scan(**params).scan(tape, pcf, cfg.execution)
            signals.update(scanned)
            stats['callbacks'] = n
            print(case, n, 'callbacks', len(signals), 'candidate updates', flush=True)
        return tape

    def replay(st, session):
        def save(base, output, tables, summary):
            result = capture(st, tables, summary)
            # Keep the detailed order and obligation trail outside the published results.
            write(folder / (name + '.json'), {k:v for k,v in tables.items() if k != 'equity_curve'})
            return result
        with patch.object(runner, 'load_basket_events', load), patch.object(runner, 'ArbSession', session), \
             patch.object(runner, 'load_arb_strategy', return_value=st), patch.object(runner, '_save', save):
            return runner._run(CONFIGS, cfg)

    print(case, 'loading', flush=True)
    for p, d in PAIRS:
        params.update(min_premium_bps=p, min_discount_bps=d)
        # Identical admissible event/direction sets give identical control flow and RNG draws.
        eligible = tuple((i, s.premium) for i, group in signals.items() for s in group if s.clears(p, d))
        if not index or eligible not in index:
            name = f'p{p}_d{d}'
            st = Screened(**params)
            st.candidates = signals
            result = replay(st, Replay)
            if not index:
                eligible = tuple((i, s.premium) for i, g in signals.items() for s in g if s.clears(p, d))
            index[eligible] = name
            write(OUT / f'{case}_{name}.json', result)
            print(case, name, 'rounds', result['summary']['rounds'], 'net', result['summary']['net_pnl'], flush=True)
        stats[f'{p}_{d}'] = dict(run=index[eligible], premium=sum(s for _,s in eligible),
                                 discount=sum(not s for _,s in eligible))
    write(OUT / f'{case}_index.json', stats)


if __name__ == '__main__':
    import sys
    run(sys.argv[1])
