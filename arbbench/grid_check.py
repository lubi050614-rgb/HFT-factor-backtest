"""Unscreened reference run for the two 1/1 bp cells, on a fresh tape."""
import json
from types import SimpleNamespace, MappingProxyType
from unittest.mock import patch
from .grid import runner, OUT, WORK, config, write, Observed, capture, SYMBOL, RESULT
from .protocol import sha
from hft_platform.arb.feed import MarketView


class Direct(runner.ArbSession):
    """Original on_market at every tick. Expose only the built-in callback's read-only inputs."""
    def _callback(self, method, *args):
        if method.__name__ == 'on_market':
            market = MarketView()
            market.books = MappingProxyType(self.market.books)
            cash = SimpleNamespace(cash_available=self.portfolio.cash_available,
                                   calc_trade_fee=runner.MultiAssetPortfolio.calc_trade_fee)
            ctx = SimpleNamespace(now=self.now, market=market, pcf=self.pcf, portfolio=cash,
                                  fee_schedule=self.fee_schedule,
                                  cross_market_create_cash=self.cr_engine.cross_market_create_cash,
                                  cross_market_redeem_cash=self.cr_engine.cross_market_redeem_cash,
                                  max_cash_ratio_enforce=self.cr_engine.max_cash_ratio_enforce)
            intent = method(ctx, *args)
            if intent is not None:
                return super()._callback(lambda _: intent)
            return
        return super()._callback(method, *args)


def canonical(value):
    return json.loads(json.dumps(value, default=str),
                      object_hook=lambda x:{k:v for k,v in x.items() if k not in ('cr_id','settlement_id')})


def check(case):
    cfg = config(case)
    cfg.strategy.params.update(min_premium_bps=1, min_discount_bps=1)
    st = Observed(**cfg.strategy.params)
    ref = OUT / f'{case}_p1_d1.json'
    ablation = case in ('depth', 'jitter')
    expected = None if ablation else json.loads(ref.read_text(encoding='utf8'))
    folder = WORK / 'grid' / case
    folder.mkdir(parents=True, exist_ok=True)
    def save(base, output, tables, summary):
        if ablation:
            write(ref, capture(st, tables, summary))
            write(folder / 'p1_d1.json', {k:v for k,v in tables.items() if k != 'equity_curve'})
            return summary['net_pnl']
        if canonical(capture(st, tables, summary)) != expected:
            raise ValueError('unfiltered reference metrics differ')
        logs = json.loads((folder / 'p1_d1.json').read_text(encoding='utf8'))
        counts = {}
        for name, rows in logs.items():
            if canonical(tables[name]) != canonical(rows):
                raise ValueError('unfiltered reference differs: ' + name)
            counts[name] = len(rows)
        return counts
    with patch.object(runner, 'ArbSession', Direct), patch.object(runner, '_save', save), \
         patch.object(runner, 'load_arb_strategy', return_value=st):
        result = runner._run(RESULT, cfg)
    if not ablation:
        write(OUT / f'{case}_parity.json', dict(matching_rows=result, cell_sha256=sha(ref),
            inputs_sha256=sha(RESULT / f'{SYMBOL}_original_inputs.json')))
    print(case, result)


if __name__ == '__main__':
    import sys
    check(sys.argv[1])
