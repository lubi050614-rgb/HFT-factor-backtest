"""Training-only EOD beta diagnostic. Run via tools/remote_run.ps1 on etf-srv."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path('/mnt/nas/bdeng/hft/experiments/20261218_nav_index/out')
KEY = ['fund_code', 'T']
START, FIT, END = 20260701, 20260730, 20260828
STRESS = 20260727


def get(name, columns):
    table = pq.read_table(ROOT / (name + '.parquet'), columns=KEY + columns,
                          filters=[('T', '>=', START), ('T', '<=', END)],
                          use_threads=False)
    df = table.to_pandas()
    assert df['T'].between(START, END).all() and not df.duplicated(KEY).any()
    return df


def data():
    a = get('final', ['idx_ret', 'nav_ret', 'bk_share', 'bk_ret', 'cu_changed'])
    b = get('dc_estimate', ['dC_bp', 'div_bk', 'est0', 'est1'])
    df = a.merge(b, on=KEY, validate='1:1').dropna()
    df = df.loc[~df.cu_changed.astype(bool)].copy()
    df['x'] = df.idx_ret
    df['z'] = df.nav_ret - df.x - df.div_bk
    df['err'] = df.dC_bp - df.est1
    df = df.sort_values(KEY)
    # Approximation of the strategy's universe on the available cleaned days.
    df['trail'] = df.groupby('fund_code').dC_bp.transform(
        lambda s: s.abs().clip(upper=30).shift().rolling(20, min_periods=10).mean())
    assert np.allclose(df.est0, df.x - df.bk_share * df.bk_ret)
    assert np.allclose(df.est1, df.est0 + df.div_bk)
    assert np.isfinite(df[['x', 'z', 'err']].to_numpy()).all()
    return df.sort_values(KEY)


def metrics(m, col):
    e = m[col].to_numpy()
    base = m.fixed.to_numpy()
    days = pd.DataFrame({'T': m['T'], 'delta': abs(e) - abs(base),
                         'delta_sq': e**2 - base**2}).groupby('T').mean()
    return dict(mae=abs(e).mean(), rmse=np.mean(e**2)**0.5, bias=e.mean(),
                p95=np.quantile(abs(e), .95), p99=np.quantile(abs(e), .99),
                days_mae_better=int((days.delta < -1.e-10).sum()),
                days_mse_better=int((days.delta_sq < -1.e-10).sum()),
                worst_day_mae_delta=days.delta.max(),
                mean_day_mae_delta=days.delta.mean())


def study(df, omit=False):
    # Leave July 31 out of fitting as a publication buffer. Keep all evaluation dates.
    tr = df[df['T'] <= FIT]
    if omit:
        tr = tr[tr['T'] != STRESS]
    params = []
    for code, g in tr.groupby('fund_code'):
        x = g.x.to_numpy()
        z = g.z.to_numpy()
        if len(g) < 15 or x.std() < 1:
            continue
        xc, zc = x - x.mean(), z - z.mean()
        b = xc @ zc / (xc @ xc)
        a = z.mean() - b * x.mean()
        b0 = x @ z / (x @ x)
        raw = g.nav_ret.to_numpy()
        raw_b = xc @ (raw - raw.mean()) / (xc @ xc)
        rho = np.corrcoef(raw, x)[0, 1]
        assert np.isclose((raw - raw_b * x).var(), raw.var() * (1 - rho**2),
                          atol=1e-8)
        assert np.isclose(z.var(), (z - b*x).var() + b*b*x.var())
        # Fixed, pre-specified robust comparator. Huber IRLS on deviation from beta=1.
        X = np.column_stack((np.ones(len(g)), x))
        w = np.array([a, b])
        for _ in range(60):
            res = z - X @ w
            scale = max(.5, 1.4826 * np.median(abs(res - np.median(res))))
            root_w = np.sqrt(np.minimum(1., 1.345 * scale / np.maximum(abs(res), 1.e-10)))
            new = np.linalg.lstsq(X * root_w[:, None], z * root_w, rcond=None)[0]
            if np.max(abs(w - new)) < 1.e-9:
                w = new
                break
            w = new
        params.append(dict(fund_code=code, alpha=a, delta=b, delta0=b0, intercept=z.mean(),
                           h_a=w[0], h_b=w[1], beta_raw=raw_b, rho_raw=rho, beta_div=1+b,
                           train_sd_fixed=z.std(), train_sd_fit=(z-b*x).std(),
                           train_var_reduction=b*b*x.var()/max(z.var(),1.e-12)))
    p = pd.DataFrame(params)
    m = df.loc[df['T'] >= 20260801].merge(p, on='fund_code', validate='m:1')
    assert len(m) and m['T'].min() > tr['T'].max()
    m['no_div'] = m.dC_bp - m.est0
    m['fixed'] = m.err
    m['intercept_only'] = m.err - m.intercept
    m['beta_only'] = m.err - m.delta0*m.x
    m['ols'] = m.err - m.alpha - m.delta*m.x
    m['half_beta_only'] = m.err - .5*m.delta0*m.x
    m['half_joint'] = m.err - .5*(m.alpha + m.delta*m.x)
    m['huber'] = m.err - m.h_a - m.h_b*m.x
    m['huber_beta_only'] = m.err - m.h_b*m.x
    m['common_beta'] = m.err - p.delta0.median()*m.x
    m['robust_half_to_one'] = m.err - .5*m.h_b*m.x
    m['robust_half_to_median'] = m.err - .5*(m.h_b+p.h_b.median())*m.x
    keys = ['no_div','fixed','intercept_only','beta_only','ols','half_beta_only',
            'half_joint','huber','huber_beta_only','common_beta',
            'robust_half_to_one','robust_half_to_median']
    small = m[m.trail < 5]
    gap = abs(m.err - m.z)
    flagged = m[gap > .1]
    core = m[gap <= .1]
    extra = ['fixed','beta_only','ols','huber','huber_beta_only',
             'robust_half_to_one','robust_half_to_median']
    q = p.drop(columns='fund_code').quantile([.1,.5,.9]).T.to_dict('index')
    fit = dict(train_dates=int(tr['T'].nunique()), fitted=len(p),
               dates=int(m['T'].nunique()), rows=len(m), funds=m.fund_code.nunique(),
               train_q10_median_q90=q, identity_abs_p999=np.quantile(abs(m.err-m.z),.999),
               identity_abs_max=abs(m.err-m.z).max(),
               identity_over_point1bp=len(flagged),
               identity_check_scores={k: metrics(core,k) for k in extra},
               low_dc=dict(n=len(small), funds=small.fund_code.nunique(),
                           dates=small['T'].nunique(),
                           scores={k: metrics(small,k) for k in extra}),
               scores={k: metrics(m,k) for k in keys})
    return fit, m[KEY]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    out = ap.parse_args().out
    d = data()
    base, keys = study(d)
    stress, ks = study(d, True)
    if not keys.equals(ks):
        eligible = set(keys.fund_code) & set(ks.fund_code)
        common = d.loc[d.fund_code.isin(eligible)]
        base, keys = study(common)
        stress, ks = study(common, True)
    assert keys.equals(ks)
    summary = dict(source=str(ROOT), fit=[START, FIT], test=[20260803, END],
                   numpy=np.__version__, pandas=pd.__version__, main=base, omit_0727=stress)
    out.mkdir(parents=True, exist_ok=False)
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False),encoding='utf-8')
    rows = ['# NAV 与指数斜率对 dC 的影响', '',
            '仅限训练期。2026 年 7 月 1–30 日拟合，每只产品至少 15 个有效日，7 月 31 日留作披露缓冲。8 月 3–28 日按相同 ETF 日比较收盘估值，单位为 bp。','',
            '误差为已披露 dC 减估计 dC。除 no_div 外均使用成分股分红修正。在原研究日表上排除申赎单位变化，未复现盘中策略或验证期。','']
    for label, v in [('含 7 月 27 日',base),('仅拟合时剔除 7 月 27 日的敏感性检查',stress),
                     ('低 dC 子样本，含 7 月 27 日拟合',dict(base['low_dc'],rows=base['low_dc']['n']))]:
        rows.extend(['## '+label, '',
                     f"共 {v['funds']} 只 ETF，{v['dates']} 个比较日，{v['rows']} 个 ETF 日。胜出天数按当日平均绝对误差低于 fixed 计算。", '',
                     '|模型|MAE|RMSE|偏差|绝对误差P95|绝对误差P99|胜出天数|',
                     '|---|---:|---:|---:|---:|---:|---:|'])
        for k, s in v['scores'].items():
            rows.append(f"|{k}|{s['mae']:.4f}|{s['rmse']:.4f}|{s['bias']:.4f}|{s['p95']:.4f}|{s['p99']:.4f}|{s['days_mae_better']}|")
        rows.append('')
    rows.extend(['fixed 固定斜率 1、截距 0。intercept_only 只估截距，beta_only 强制过原点，ols 同时估两项。half 表示对相应预测修正只取一半。common_beta 取各基金过原点的斜率中位数。huber 用稳健回归，huber_beta_only 仅应用稳健回归的斜率。robust_half_to_one 和 robust_half_to_median 分别把稳健斜率向 1 和稳健斜率横截面中位数收缩一半，预测截距为零。', '',
                 '低 dC 分组属于补充探索。按本研究可得清洗样本，取此前最多 20 个有效观测的绝对 dC 均值低于 5 bp，每天封顶 30 bp，最少 10 个历史观测。与策略原始 PCF 日历和盘前可见性存在差异。', '',
                 f"实测 dC 误差与分红调整后 NAV 残差之差的绝对值超过 0.1 bp 的有 {base['identity_over_point1bp']} 条，最大 {base['identity_abs_max']:.3f} bp。主表保留这些记录，敏感性检查见 summary.json 的 identity_check_scores。", '',
                 '历史数据的样本清洗包含事后条件。20 日比较只能用于训练期诊断。'])
    (out/'report.md').write_text('\n'.join(rows)+'\n',encoding='utf-8')
    print('\n'.join(rows))
    print(base['train_q10_median_q90'], base['identity_abs_p999'], base['identity_abs_max'])


if __name__ == '__main__':
    main()
