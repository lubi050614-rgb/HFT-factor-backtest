import json, os, numpy as np, pandas as pd
from pathlib import Path
O=Path(os.environ['OUT'])
z=json.load(open('results.json'))
r=json.load(open('events.json'))
S=z['outcomes']
f=S['first_B0_10']
p=S['peak_B0_10']
g=S['full_B0_10']
w=pd.read_parquet(O/'windows.parquet')
e=w[w['sample']=='first']
c=pd.read_parquet(O/'coverage.parquet')
q=pd.read_parquet(O/'events.parquet')
case=e[(e.fund_code=='159915.SZ')&(e['T']==20260810)]
z['case_159915']=json.loads(case[['dir','st','n','xnet0','dc','B0','corr','margin','a','b','y']].to_json(orient='records'))
assert len(case)==2 and case[case.y].st.tolist()==[6992] and not case.b.any()
r['alert_windows']=[]
for t in q[q.ann.eq(True)&q.min3.notna()].itertuples():
    days=sorted(c.loc[c['T']>=t.T,'T'].unique())[:3]
    n=c[(c.fund_code==t.etf)&c['T'].isin(days)].archive.sum()
    x=e[(e.fund_code==t.etf)&e['T'].isin(days)]
    r['alert_windows'].append(dict(etf=t.etf,T=t.T,covered=int(n),first=len(x),opens=int(x.b.sum()),oracle=int(x.y.sum())))
assert sum(x['covered'] for x in r['alert_windows'])==15 and sum(x['opens'] for x in r['alert_windows'])==0
assert r['3']['ann']['tp']==2 and r['loo3']['1225464883']['ann']['tp']==0
assert f['all']['n']==37116 and abs(f['all']['gain']-1094.907)<.001 and g['all']['gain']==0
for v in S.values():
    for side in ['all','create','redeem']:
        a=v[side]
        assert abs(a['B0']['loss']-a['B1']['loss']-a['gain'])<1e-6
        assert a['B1']['opens']-a['B0']['opens']==a['add']-a['drop']
        for model in ['B0','B1']:
            j=a[model]
            assert j['opens']-j['fp']==a['truth']-j['fn']
def clean(x):
    if isinstance(x,float) and not np.isfinite(x):return None
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):return [clean(v) for v in x]
    return x
(O/'summary.json').write_text(json.dumps(clean(dict(E06=r,E07=z)),ensure_ascii=False,indent=2,allow_nan=False))
lines=[]
def put(s):lines.append(s)
put("""# 稳健 β 能改变开窗吗？定增能提前预警吗？

2026 年 7—8 月训练研究 · E06、E07 · [结构化结果](summary.json) · [估值实验](../navdc_e00_e05/report.md) · [预先设计](../../research-plan/NAV_DC_1222.md)

**暂不把 B1 接入 main 账户。** 估值误差的改善能传到一部分开窗判断，但 +10 bp 下的效果高度依赖 8 月 4 日的华泰柏瑞中证 2000 ETF。159915 未观察到首点判断变化。完整时序样本未出现独立窗口后悔值下降，广覆盖样本缺少逐点路径。E08 未执行，收益和回撤尚无结论。

## 1　+10 bp 下的首点判断

8 月 3—28 日，先用历史低 |dC| 池，再从可用的 50 ms 窗口档案提取费用后 x > 0 的每段首点。共 17 天、256 只 ETF、37,116 个窗口。申购用 x−估计 dC，赎回用 x+估计 dC，严格大于阈值才开。披露 dC 只用于事后判定。误开率分母是模型开窗数，漏开率分母是事后应开数。偏差为预测净机会减事后净机会，单位 bp。

| 方向 | 模型 | 开窗 | 误开 | 误开率 | 漏开 | 漏开率 | 偏差 | 后悔值合计 |
|---|---|---:|---:|---:|---:|---:|---:|---:|""")
for label,side in [('申购','create'),('赎回','redeem'),('合计','all')]:
    for k in ['B0','B1']:
        x=f[side][k]
        put(f"| {label} | {k} | {x['opens']} | {x['fp']} | {x['false_share']:.1%} | {x['fn']} | {x['miss_share']:.1%} | {x['bias']:+.3f} | {x['loss']:.2f} |")
put("""
后悔值是错判时事后净机会离阈值的距离，每个窗口计一次。表中相加的 bp 没有资金权重，也没有成交路径，不能换算为账户回报。新增的 101 次中 42 次正确，取消的 130 次中 126 次正确。赎回虽然少错了几次，错判幅度反而更大。

### 改善集中在哪里

- 8 月 4 日 563300.SH 的 β 约 1.061。113 个申购首点的修正为 +8.59 至 +18.70 bp，披露 dC 为 +0.83 bp。B1 避开 113 次误开，后悔值减少 1,199.54，超过全样本净改善。
- 8 月 5 日同一基金 β 约 1.068。披露 dC 为 −5.37 bp，尾盘 B1 上调约 17.9 bp，错误新增 7 次赎回，另漏掉 2 次申购。合计多损失 112.40 个后悔值单位。
- 去掉 8 月 4 日，全样本改善变为 −105.59。去掉 563300 的所有日期只剩 +7.77。主口径 7 天改善、5 天恶化、5 天持平。逐日先平均每个窗口的改善，再跨日等权为 +0.0380 bp。按保留交易日连续 5 日块重采样 5,000 次，95% 区间 [−0.0021, +0.0773]。剔除日使部分块跨过缺口，区间仅作敏感性参考。

| 检验 | 窗口 | 新增 | 取消 | 后悔值减少 | 去掉改善最大的两天 |
|---|---:|---:|---:|---:|---:|""")
for name,k in [('首点 +10','first_B0_10'),('同分钟内曾过线 +10','peak_B0_10'),('中价首点 +10','first_mid_10'),('中价同分钟内曾过线 +10','peak_mid_10'),('首点 +5','first_B0_5'),('同分钟内曾过线 +5','peak_B0_5')]:
    a=S[k]['all']
    put(f"| {name} | {a['n']} | {a['add']} | {a['drop']} | {a['gain']:+.2f} | {a['drop2']:+.2f} |")
put("""
+5 是预定敏感性测试。保留 +10 主阈值。下一轮优先对抽样复制程度高、斜率偏离大的 ETF 检验向 1 收缩，比较分方向的决策损失。不能按本轮结果删除 563300。

## 2　逐点和窗口结果的边界

- 原低 |dC| 池 9,059 个 ETF 日。8 月 19、26、27 日的旧盘口重建存在错误，前两天窗口文件为空。剔除后 7,468 个 ETF 日。旧档案已按全天盘口审计、纯 A 股和 dC 可得性筛选，覆盖 6,100 个 ETF 日。全日筛选引入事后选择，无法推及盘前全池。
- 50 ms 档案取所有 sig=0 连续窗口，未用成交、未来盘口或旧阈值信号过滤。40,064 个首点中 37,116 个可比，覆盖 92.6%。剔除每半天首个分钟结束前、方向受限和无法计算的点。B0 沿用上轮最新价篮子与 7 月 lag，B1 增加 (β−1)×指数涨跌幅。指数分钟结束后 50 ms 可用，行情延迟 50 ms。按当日 PCF 盘前可见，实际推送和修订时间待核。旧中价仅用指数、lag、V 一致的子样本，修正分红口径，37,304 个非边界首点与原中价估计核对通过。
- 34,893 个同分钟窗口内估计不变。峰值只用于事后判断该段是否曾开窗。双方均过线的申购中，B1 可确认提前 19、延后 1、同时 193、无法判断 76。赎回依次为 2、4、94、72。无法判断的两组都在首点以后过线。另有 2,223 个跨分钟窗口，利用估计上下界和已知首点，仍有 124 个窗口至少一个模型是否过线未知。计入跨分钟窗口后，按峰值评分的总改善界为 [1,057.57, 1,506.54]，去掉 8 月 4 日为 [−37.09, 395.02]。这些界不代表可成交的时点。
- 100 ms 完整序列原有 8 只 ETF，筛选后 4 只、38 个 ETF 日。与 50 ms 档案重合的 683 个窗口首点净报价完全一致。32,891 个正 x 采样点中 31,029 个可比。B0、B1 独立开窗次数分别为 1、2，同一个申购正 x 窗口里 B1 中途关窗又重开。按独立正 x 窗口合并，双方各误开 1、漏开 2，均是 510050，后悔值同为 1.792。不能以逐点指标替代独立机会比较。

### 回到 8 月 10 日的 159915

50 ms 档案有 252 个可评首点，+10 下 B0、B1 都没有开窗。唯一事后达标的首点在 8 月 10 日 09:35:49.700。申购 x 为 0.332 bp，B0 估计 dC 为 +4.385 bp，B1 为 +4.577 bp，披露值为 −13.734 bp。事后净机会 14.066 bp，两组均漏开。只持续一个网格点，100 ms 采样没有捕捉到。没有证据证明这一点能完成两腿成交。

## 3　E06 定增公告与历史负敞口

按巨潮公开档案搜索 7—8 月“发行情况报告书”，76 条中 39 份标题以该词结尾。以公告所标日期之后首个交易日为观察日，限 8 月 3—28 日，有 24 份落入研究时段。按当日低 |dC| 池和 PCF 成分匹配出 161 对，62 对缺原始管理人字段，未按名称猜测。保留 99 对、15 批。三日完整标签有 88 对、12 批。该检索未证明覆盖所有发行方式或最早公开版本。

仅认发行报告的实际获配名单，剔除只参与报价的管理人。历史条件取观察日前最近 5 个有稀疏拟合结果的交易日，至少一次连续三日确认该股为负向第一。3 对历史不足 5 日，剔除后命中及预警数不变。目标为观察日开始 1 或 3 个交易日中，披露 dC 减 B1 收盘估计至少一次 ≤ −10 bp。误报按目标是否发生判定，不能推断基金是否实际持股。

| 期间 | 规则 | 提示 | 命中 | 误报 | 漏报 | 绝对偏差 ≥10 命中 |
|---|---|---:|---:|---:|---:|---:|""")
for j in ['1','3']:
    for k,label in [('none','不提示'),('ann','管理人获配'),('hist','历史负敞口'),('both','同时满足')]:
        x=r[j][k]
        put(f"| {j} 日 | {label} | {x['alerts']} | {x['tp']} | {x['fp']} | {x['fn']} | {x['abs_tp']} |")
put("""
三日公告组精确率 2/7，召回率 2/3，负例误报率 5/85。两次命中都在首个交易日，来自[江波龙 8 月 7 日发行报告第 12 页](https://static.cninfo.com.cn/finalpage/2026-08-07/1225464883.PDF)。159915、159903 的 8 月 10 日误差分别为 −15.60、−12.93 bp。去掉整批江波龙后仅余 4 次提示，0 命中。[易方达 8 月 12 日的基金级披露](https://static.cninfo.com.cn/finalpage/2026-08-12/1225469084.PDF)只用于事后核对。公告日期无法证明分钟级提前量。

其余匹配核对了[丰立智能第 13 页](https://static.cninfo.com.cn/finalpage/2026-08-18/1225479007.PDF)、[新希望第 29 页](https://static.cninfo.com.cn/finalpage/2026-08-22/1225489440.PDF)和[广生堂第 10 页](https://static.cninfo.com.cn/finalpage/2026-08-26/1225556702.pdf)。广生堂缺完整三日区间。三日预警的 21 个 ETF 日中，15 个有对应合格盘口档案。可评首点没有 B1 开窗，不能据此估算暂停交易避开的实际损失或放弃的利润。负向 dC 偏差使申购更有利、赎回更不利，双向暂停缺乏支持。

## 4　复现与下一步

运行目录 navdc_1222_e07a。用本目录 run.ps1 -Sync -Pull 经限额入口执行，复用 navdc_1222_s7p2 的 SSD 缓存与派生表。远端 outputs 下保留 windows.parquet、coverage.parquet、events.parquet、event_pairs.csv。summary.json 包含逐日结果、公告链接、文件指纹、匹配证据与逐批剔除结果。公告缓存、完整点序列和中间表留服务器 SSD。名单是本次候选管理人的人工核对结果，新增批次需重新复核。

未读取 9 月、10 月数据。下一步需要用盘前池补建全时序，先核查异常日及 563300、159915 的 50 ms 行情，复核盘口、成交笔数、成交量和替代条款。其后再决定是否运行同资金、同限制的 main 账户。""")
(O/'report.md').write_text('\n'.join(lines)+'\n')
print('validated',O)
