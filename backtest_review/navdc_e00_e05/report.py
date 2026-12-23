"""Compile compact paired checks and a Chinese report, keeping the full tables on NAS."""
import os,json,hashlib
from pathlib import Path
import pandas as pd,numpy as np
O=Path(os.environ['OUT'])
def load(k):return json.loads((O/(k+'.json')).read_text())
r=load('evaluation')
e=load('legacy_parity')
c=load('controls')
ort=load('orthogonal')
p=r['primary']
u=r['counts']
q=pd.read_parquet(O/'stress.parquet')
assert q['T'].between(20260803,20260828).all() and q[['T','fund_code']].duplicated().sum()==0
assert len(q)==p['S2']['n']==c['real'][0]==ort['n']
assert u['low_before']==len(q)+u['no_index']+u['no_basket']+u['pending']
for model,stat in p.items():
    paired=abs(q.dc-q[model])
    assert np.isfinite(paired).all()
    assert abs(np.mean([v.mean() for _,v in paired.groupby(q['T'])])-stat['mae'])<1e-9
    assert abs(np.quantile(paired,.99)-stat['p99'])<1e-8
assert p['S2']['changed']==c['real'][1]
# The last (Aug 31) single-product row is a previously published local summary, no September release read.
archived=abs(1.9120165004720775-2.669276237487793)
old34=(e['jbl33_sum']+archived)/34
assert abs(old34-1.3896)<.00005
B=p['B1']; S=p['S2']; raw=p['B0'];j=r['jbl']
win=int(((abs(q.dc-q.B0)-abs(q.dc-q.B1)).groupby(q.fund_code).mean()>0).sum())
close=abs(q.dc-q.bclose-q.delta.fillna(0)*q.idx_ret).groupby(q['T']).mean().mean()
diff=q.groupby('T').gain.mean()
one_day=(diff.sum()-diff.min())/(len(diff)-1)
root=Path('.')
r.update(controls=c,orthogonal=ort,legacy=e,horizon=load('horizon'),jbl34=old34,win_funds=win,
    beta_close=close,beta_median=1+q.delta.median(),s2_skip_worst_day=one_day,run_id=O.name,
    files={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in root.glob('*.py') if f.name!='replay_etf.py'})
(O/'summary.json').write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False))
l=[]
def add(s=''):l.append(s)
add(f"""# E00—E05 实验结果 · ETF 净值残差与盘中 dC
2026 年 7—8 月训练研究　｜　运行号 `{O.name}`　｜　[数据汇总](summary.json)　｜　[设计稿](../../research-plan/NAV_DC_1222.md)

**保留 B1 滚动稳健 β 进入后续开窗验证。S2 不通过本轮估值筛选。** 这次衡量的是估值误差，尚未验证成交、资金、交收或净收益。没有更改策略。

## 1　主结果

8 月 3—28 日共 {B['days']} 个交易日，{B['funds']} 只 ETF，{B['n']:,} 个低历史 |dC| 的 ETF 日。每天先对合格产品等权，再对交易日等权。误差为披露 dC 减估计值，单位 bp。RMSE、偏差与分位数按全部配对记录计算。P99 针对绝对误差。

| 模型 | 14:56 MAE | RMSE | 有符号偏差 | P95 | P99 |
|---|---:|---:|---:|---:|---:|""")
names=['B0 固定 β=1','B1 滚动 Huber 仅用斜率','July 7 月固定斜率','half 向当日中位数收缩一半','S0 直接 Lasso','S1 连续确认再重估','S2 确认加异常保护','S3 Huber-Lasso','C1 相关性筛选加保护','C2 过去 10 日残差中位数']
for name in names:
    s=p[name.split()[0]]
    add('| '+name+' | '+' | '.join(f'{s[k]:.4f}' for k in ['mae','rmse','bias','p95','p99'])+' |')
add(f"""
- B1 对 B0 的 MAE 下降 {B['gain']:.4f} bp（{100*B['gain']/raw['mae']:.1f}%），{B['wins']}/20 天获胜，{win}/{B['funds']} 只基金按各自可用日均值改善。有效滚动 β 中位数 {r['beta_median']:.5f}。平均有符号偏差增大，申购方向需检查误开。收缩组的 P99 更低，作为次要对照保留。
- S2 相比 B1 的 MAE 增加 {-S['gain']:.4f} bp，仅 {S['wins']}/20 天获胜，P99 同样恶化。{int(c['real'][3])} 次确认中保护后剩 {S['changed']} 个 ETF 日，{S['better']} 次改善，{S['worse']} 次变差。直接 Lasso、Huber-Lasso 和简单相关系数筛选也没超过 B1。
- 以基线误差减新误差定义改善，连续 5 个交易日成块重采样 5,000 次。B1 对 B0 的 95% 区间 [{r['ci']['beta_gain']['5'][0]:.4f}, {r['ci']['beta_gain']['5'][1]:.4f}]，S2 对 B1 为 [{r['ci']['gain']['5'][0]:.4f}, {r['ci']['gain']['5'][1]:.4f}]。仅有 20 天，区间用来检验结果对抽样的敏感性。
- 去掉低 dC 条件的可计算样本有 {r['broad']['B0']['funds']} 只、{r['broad']['B0']['n']:,} 个 ETF 日。B0、B1、S2 的 MAE 分别为 {r['broad']['B0']['mae']:.3f}、{r['broad']['B1']['mae']:.3f}、{r['broad']['S2']['mae']:.3f}。未使用当日真实偏差、全日盘口审计或成交结果筛选。

## 2　盘中时点与报价口径

| 时点 | ETF 日 | B0 | B1 | S2 |
|---|---:|---:|---:|---:|""")
for h,(b,s) in r['timing'].items():add(f"| {h[:2]}:{h[2:]} | {b['n']} | {b['base']:.3f} | {b['mae']:.3f} | {s['mae']:.3f} |")
k,v=r['mid_check'][:2]
add(f"""
主表用分钟指数与当时可见的股票快照最新价，指数 lag 在 7 月从 0/3/6/9/12 秒中按路径粗糙度校准，8 月固定。共校准 {sum(e['lag'].values())} 个指数。收盘时 B0、B1 在相同主样本的 MAE 为 {r['bridge']['low']['mae']:.3f}、{close:.3f}。越靠近开盘，β 对终值偏差的改进越小。

旧 cells 以盘口中价计篮子。只在旧 lag 与本轮 7 月校准值一致且旧值可用的 {k['n']:,} 个 ETF 日，换回原中价基线后叠加相同修正，B0、B1、S2 分别为 {k['base']:.3f}、{k['mae']:.3f}、{v['mae']:.3f}。这是报价敏感性对照。旧数据曾经过跨期筛选，不用作新样本准入。

## 3　个股偏离与误报

159915 在 7/15—8/7 的 18 个窗口中，按固定 β 剩余误差筛选，江波龙负向居首 {j['fixed_first']} 次。先扣掉逐日稳健 β 后变成 {j['robust_first']} 次。7/27—8/7，江波龙每股涨跌金额与原残差相关为 {j['corr']['z']['chg']:.4f}，与扣 β 后的残差相关为 {j['corr']['u']['chg']:.4f}，它与指数收益本身的相关为 {j['corr']['idx_ret']['chg']:.4f}。

追加诊断用同一 10 日窗口分别剔除目标和每只股票的指数线性分量，再做稀疏筛选。江波龙恢复到 {ort['jbl_first']}/18，8/10 前最后一个窗口的偏相关为 {ort['jbl'][-1]['jbl_r']:.3f}。全部主样本 MAE 仍为 {ort['mae']:.4f}。模型筛出个股和改善 dC 是两个不同检验。不能据相关性确认实际股份变动。

| S2 相比 B1 的压力测试 | MAE 改善，负值为变差 |
|---|---:|""")
for name,key in [('排除江波龙清单','noJBL'),('排除 159915','no915'),('排除 8/10','no810'),('排除改善最大两天','no2'),('排除最差一条记录','no_worst'),('排除核算差 >0.1 bp','no_gap'),('仅沪市','onSH'),('仅深市','onSZ'),('篮子至少 100 只可变数量证券','large'),('少于 100 只','small')]:
    add(f"| {name} | {r['stress'][key]['gain']:+.4f} |")
bad=r['worst'][0]
add(f"""
最差修正为 {bad['T']} 的 {bad['fund_code']}，B1 估计 {bad['B1']:.2f}，S2 估计 {bad['S2']:.2f}，实际 {bad['dc']:.2f}。剔除 S2 表现最差的整天，MAE 改善仍为 {one_day:+.4f}。逐指数剔除后改善区间 [{r['leave']['ix']['min']:.4f}, {r['leave']['ix']['max']:.4f}]。管理人剔除只覆盖深市信息中的 {r['leave']['mgr']['coverage']} 行。完整敏感性见 summary.json 中的 sensitivity、shock 和 leave。

固定 β 后直接加个股保护规则，较 B0 改善 {r['sensitivity']['fixed']['gain']:.4f}，远小于单用稳健 β 的改善。延后一天获得历史标签，S2 较延后版 B1 改善 {r['sensitivity']['lag1']['gain']:+.4f}。用收益率替代每股涨跌金额时改善 {r['sensitivity']['ret']['gain']:+.4f}。预设 5、15、20 日窗口均未超过 B1。

## 4　E05 对照

用共同的五日分块打乱各产品的历史剩余误差，保持横截面联动。200 次置换的平均触发数 {c['perm_mean'][1]:.1f}，其中 {c['greater_equal']} 次达到或超过真实的 {int(c['real'][1])}。持续入选频率没有超过随机重排的常见范围。未把原始持仓未知的信号直接视为假阳性。

对历史完整、注入窗口成分稳定的产品，用固定种子选每只 ETF 中的一只股票，在已扣 B1 的历史残差上施加低配影响。下表为注入后 10 或 20 个可用日内，得到至少一次针对指定股票的受保护确认的比例。零注入行是巧合命中率。存在其他真实敞口的可能，不能将其他名字全部判为错误。

| 持续日 | 低配百分点 | 基金数 | 无跳变命中 | −15 bp 跳变命中 | +15 bp 跳变命中 | 无跳变命中延迟中位日 |
|---|---:|---:|---:|---:|---:|---:|""")
for d in [10,20]:
    for w in [0,.001,.003,.005]:
        inj={i['shock']:i for i in c['injection'] if i['duration']==d and i['w']==w}
        add(f"| {d} | {w*100:.1f} | {inj[0]['n']} | {inj[0]['hit']:.1%} | {inj[-15]['hit']:.1%} | {inj[15]['hit']:.1%} | {inj[0]['delay']} |")
add(f"""
该注入实验在 β 拟合之后进行，考察已知残差中的稀疏识别能力，未模拟重新估计 β 对注入信号的吸收。每个跳变情景在注入区间中间加入一次冲击。

## 5　数据复核和未决事项

- 复算旧收盘基线 {e['legacy']['scores']['fixed']['mae']:.4f}、稳健 β {e['legacy']['scores']['huber_beta_only']['mae']:.4f}。159915 原 34 日 MAE {old34:.4f}，8/31 一条取自已有本地单品种记录。主验证只截至 8/28，最后一份需要的 PCF 为 8/31。旧 22,130 条收盘对照的披露标签差异 {r['bridge']['label_diff']} 条；盘前可比子集 {r['bridge']['pre']['n']:,} 条，新旧收盘基线 MAE 相差 {abs(r['bridge']['pre']['gain']):.6f} bp。
- 8 月主时段共 {u['aug']:,} 条 PCF，初选 {u['reason']['ok']:,}。按历史最多 20 个已披露有效 |dC|、单日封顶 30、至少 10 个、均值严格小于 5，剩 {u['low_before']:,} 条。缺分钟指数 {u['no_index']}，篮子行情不足 {u['no_basket']}，次日单位变化或标签缺失 {u['pending']}，主样本占初选低 dC 样本 {B['n']/u['low_before']:.1%}。缺篮子报价涉及北交所股票，覆盖差异可能影响代表性。未校准 lag 的 {u['no_lag']} 条按零秒处理。
- B1 采用最近 20 个有效日、至少 15 日、带截距 Huber 拟合，仅应用斜率。{u['beta_missing']} 条无斜率回退 B0。稀疏回归用当日 PCF，保留零数量成分，窗口内用日价、快照记录和除权变化筛选有效特征。10 日标准化，惩罚为 λmax 的一半，连续三日同一负向第一才单股重估。单日贡献超过 50% 则暂停。{u['sparse_missing']} 条缺有效稀疏拟合回退至 B1；Huber-Lasso 对照中有 {u['s3_failed']} 条未收敛，同样不修正。
- 旧表中五条异常全部满足“模型推算的预估现金偏差减实际现金偏差，再按 V 归一”这一恒等式，预估端误差近零。最大为 8/5 的 510560，实际现金偏差 7,416.49 元。三只产品均为国寿安保。没有基金会计流水，差异的业务原因待查。主样本含 {u['resid_high']} 条，按披露值评分。
- 通过模型层未来扰动检查，覆盖 159915、512200、159780 三只产品和三个截点。以当日有效 PCF 视为盘前可用、指数分钟结束后 50 ms 可见。缺少逐版本实际推送和修订时间，部分指数映射依赖静态资料，未逐笔核实停牌状态与报价新鲜度。这里是可复算的研究代理口径，未完成生产级时钟验收。

## 6　决策与复现

只建议 B0 与 B1 进入同盘口、同费用、同资金规则的开窗对照，重点检查有符号偏差、早盘、申购误开和尾部风险。S2 保留为异常敞口研究工具。没有开展定增事件库、真实开窗或账户检验，没有打开 9 月或 10 月数据。

运行入口为本目录 run.ps1，使用独立运行号加 -Sync -Pull，依次执行缓存、核算、模型、配对、置换、追加诊断与汇总。依赖 ../nav_beta_1222/study.py。大表留在远端 outputs/{O.name}，本地保留报告、汇总与代码。
""")
(O/'report.md').write_text('\n'.join(l),encoding='utf-8')
print('verified',O,B['gain'],S['gain'],old34)
