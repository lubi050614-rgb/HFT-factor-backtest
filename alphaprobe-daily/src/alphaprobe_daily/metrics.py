"""Daily information coefficients and staggered pure-long simulation."""
from collections import defaultdict
import numpy as np

from .operators import EvalContext, _rankdata, eval_2d

NAN = float("nan")
NEUTRALIZE_MODES = ("none", "ind", "barra_ind")


def neutralize_values(values, panel, mode):
    if mode == "none":
        return values
    if mode not in NEUTRALIZE_MODES:
        raise ValueError(f"Unknown neutralization mode {mode}")
    ctx = EvalContext(panel.tradable_mask, panel.industry_codes, panel.barra_exposures)
    op = "cs_ind_neutral" if mode == "ind" else "cs_barra_neutral"
    return eval_2d(op, [values], ctx)


def _mean(x):
    return float(np.mean(x)) if len(x) else NAN


def _pearson(x, y):
    if len(x) < 2:
        return NAN
    a, b = x - x.mean(), y - y.mean()
    denom = np.sqrt((a @ a) * (b @ b))
    return float(np.clip((a @ b) / denom, -1, 1)) if denom > 0 else NAN


def spearman(x, y):
    x, y = np.asarray(x), np.asarray(y)
    mask = np.isfinite(x) & np.isfinite(y)
    return _pearson(_rankdata(x[mask]), _rankdata(y[mask]))


def newey_west_n_eff(x, max_lag):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return float(n)
    z = x - x.mean()
    ss = z @ z
    if ss <= 0:
        return float(n)
    lag = min(max_lag, n - 1)
    inflation = 1 + 2 * sum((1 - k / (lag + 1)) * (z[k:] @ z[:-k]) / ss
                            for k in range(1, lag+1))
    return float(n / max(inflation, 1e-12))


def _buckets(sorted_returns, k):
    # Equal-count groups, with any remainder assigned to the first groups.
    n = len(sorted_returns)
    sizes = n // k + (np.arange(k) < n % k)
    return np.add.reduceat(sorted_returns, np.cumsum(sizes) - sizes) / sizes


def _portfolio(values, panel, days, labels, direction, h, top_k, cost, results):
    daily = panel.data.get("fwd_open_ret_1d")
    sleeves = np.zeros((h, values.shape[1]))
    weights = np.zeros(values.shape[1])
    returns, turnovers = [], []
    quantiles = {5: [], 10: []}
    for t, (i, idx, quantile_ok) in enumerate(days):
        old = sleeves[t % h]
        new = np.zeros_like(weights)
        if len(idx):
            order = np.argsort(direction * values[i, idx], kind="stable")
            ranked = idx[order]
            if quantile_ok:
                for k in quantiles:
                    quantiles[k].append(_buckets(labels[i, ranked], k))
            # The one-day mark is a portfolio constraint only. IC and quantiles
            # use all valid horizon returns, including stocks missing that mark.
            idx = ranked if daily is None else ranked[np.isfinite(daily[i, ranked])]
            if len(idx):
                picks = idx[-top_k:]
                new[picks] = 1 / (h * len(picks))
        delta = new - old
        turnover = .5 * np.abs(delta).sum()
        weights += delta
        old[:] = new
        if not len(idx):
            # Age existing sleeves even when no new signal can be scored.
            continue
        if daily is None:
            gross = (labels[i, picks].mean() - labels[i, idx].mean()) / h
        else:
            # A held name with no mark is carried flat for that day.
            finite = np.isfinite(daily[i])
            gross = weights[finite] @ daily[i, finite] - daily[i, idx].mean()
        returns.append(gross)
        turnovers.append(turnover)
    for k, rows in quantiles.items():
        means = np.mean(rows, axis=0) if rows else np.full(k, NAN)
        results[f"quantile_{k}_means"] = means.tolist()
        results[f"mono_{k}"] = spearman(np.arange(k), means)
        results[f"ls_spread_{k}"] = float(means[-1] - means[0])
    net = np.array(returns) - 2 * cost / 1e4 * np.array(turnovers)
    std = net.std(ddof=1) if len(net) > 1 else NAN
    curve = np.cumprod(np.r_[1., 1 + net])
    results.update(topk_gross_excess_ann=_mean(returns)*242, topk_net_excess_ann=_mean(net)*242,
                   topk_net_sharpe=float(_mean(net)/std*np.sqrt(242)) if std > 1e-15 else NAN,
                   topk_daily_turnover=_mean(turnovers),
                   topk_max_drawdown=float(np.min(curve / np.maximum.accumulate(curve) - 1))
                   if len(net) else NAN)


def evaluate_daily_factor(values, panel, *, horizon_d=5, direction=None, top_k=50,
                          cost_bps_oneway=15., min_cs_size=20, neutralize_mode="none"):
    if direction not in (None, -1., 1.) or horizon_d < 1 or top_k < 1 or min_cs_size < 2:
        raise ValueError("Invalid direction, horizon, breadth or portfolio size")
    labels = panel.data[f"fwd_open_ret_{horizon_d}d"]
    values = neutralize_values(values, panel, neutralize_mode)
    styles = defaultdict(list)
    days, raw, years, vol, ac = [], [], [], [], []
    total = finite = active = 0
    prev = None
    for i in np.flatnonzero(panel.eval_row_mask):
        x = values[i]
        valid = panel.tradable_mask[i] & np.isfinite(x)
        total += int(panel.tradable_mask[i].sum())
        v = x[valid]
        finite += len(v)
        if len(v) and v.max() > v.min():
            active += len(v)
            # Diagnostics use today's tradable stocks, independent of future labels/entry.
            if panel.barra_exposures is not None:
                ranks = _rankdata(v)
                exposures = panel.barra_exposures[i, valid, :]
                for name, col in zip(panel.barra_names, exposures.T):
                    good = np.isfinite(col)
                    if good.sum() < 2:
                        continue
                    rho = (_pearson(ranks, _rankdata(col)) if good.all()
                           else spearman(v[good], col[good]))
                    if np.isfinite(rho):
                        styles[name].append(rho)
        eligible = valid & panel.entry_mask[i] & np.isfinite(labels[i])
        if prev is not None and prev[0] == i-1:
            common = prev[1] & eligible
            if common.sum() >= 2:
                rho = spearman(values[i-1, common], x[common])
                if np.isfinite(rho):
                    ac.append(rho)
        prev = i, eligible
        if eligible.sum() >= min_cs_size:
            y = labels[i, eligible]
            ic = spearman(x[eligible], y)
            if np.isfinite(ic):
                raw.append(ic)
                years.append(panel.dates[i][:4])
                vol.append(y.std())
        idx = np.flatnonzero(eligible)
        days.append((i, idx, len(idx) >= max(10, min_cs_size)))
    mean = _mean(raw)
    if direction is None:
        direction = -1. if mean < 0 else 1.
    signed = np.asarray(raw) * direction
    std = float(signed.std(ddof=1)) if len(signed) > 1 else NAN
    icir = _mean(signed) / std if std > 1e-15 else NAN
    by_year = defaultdict(list)
    for year, ic in zip(years, signed):
        by_year[year].append(ic)
    regimes = {}
    if vol:
        low = np.asarray(vol) <= np.median(vol)
        regimes = {"low_vol": _mean(signed[low]), "high_vol": _mean(signed[~low])}
    results = dict(raw_mean_ic=mean, signed_mean_ic=_mean(signed), direction=float(direction),
                   sign_consistent=bool(_mean(signed) > 0), ic_std=std, icir=icir,
                   t_stat_nw=float(icir * np.sqrt(newey_west_n_eff(signed, horizon_d))),
                   ic_win_rate=_mean(signed > 0), n_days=len(raw),
                   finite_frac=finite / max(total, 1), active_frac=active / max(finite, 1),
                   signal_rank_ac1=_mean(ac), yearly_ic={k: _mean(v) for k, v in by_year.items()},
                   regime_ic=regimes)
    corr = {name: _mean(series) for name, series in styles.items()}
    results.update(style_corr_size=corr.get("barra_size", NAN),
                   style_corr_liquidity=corr.get("barra_liquidity", NAN),
                   max_abs_style_corr=max(map(abs, corr.values()), default=NAN))
    _portfolio(values, panel, days, labels, direction, horizon_d, top_k, cost_bps_oneway, results)
    return results
