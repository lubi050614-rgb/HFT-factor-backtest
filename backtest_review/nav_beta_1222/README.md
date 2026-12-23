# NAV 跟踪偏差与 dC 估计

[训练期内时间切分结果](report.md) ｜ [完整统计](summary.json) ｜ [计算与一致性检查](study.py)

## 要解决的问题

同一产品、同一天，以 bp 计，记 x 为价格指数收益，y 为 NAV 收益，D 为成分股分红修正，B 为按昨日申赎单位净值缩放的篮子价格变化。无 ETF 自身除权事件且 PCF 可核验的原研究日样本上，dC 约等于 y − B。当前收盘估计是 x + D − B。故以 z = y − D − x 为拟合目标，对 z 估计 a + δx，相当于给 y − D 的指数斜率估计 β = 1 + δ。打分直接比较披露的 dC 和 x + D − B + a + δx。这里使用了收盘指数与收盘篮子，不能推断盘中成交收益。

原 [stats.py](https://github.com/YSZN-Ainvest/ETFbacktest/blob/a91e1e77/experiments/20261218_nav_index/analysis/stats.py#L17-L30) 将指数放在第二列，协方差矩阵的 c[1,1] 是指数方差。原研究的 0.9997 和 0.992 是长样本的两个逐产品中位数。本实验不代入这些数字，且在拟合前单独去掉对成分股分红的估计。

## 怎么看结果

- 倾向用稳健斜率，预测时截距固定为零。7 月先逐 ETF 用含截距的 Huber 迭代加权回归，阈值为 1.345 倍稳健尺度，尺度为 1.4826 倍残差 MAD 且下限 0.5 bp。预测时只采用拟合斜率。全体产品的稳健 β 中位数约 0.99309。与斜率固定为 1 相比，8 月收盘 dC 的 MAE 下降 21.5%，低 dC 子样本下降 28.0%。
- 补充试验将稳健斜率与 7 月合格产品稳健斜率的中位数等权平均。这一方法 MAE 略高于不收缩的稳健斜率，但 RMSE 和绝对误差 P99 更低。收缩权重是试验设定，未证明最优。比较日只有 20 天，同日产品误差也可能相关，不应把 22,130 行当作独立样本。
- 原始带截距 OLS 对 7 月 27 日敏感。只在拟合时去掉这一天，逐产品截距中位数从 +0.646 降至 −0.047 bp，8 月 MAE 从 2.809 降至 1.941 bp。主结果保留 7 月 27 日。稳健斜率相应的 MAE 从 1.872 变化到 1.860 bp。
- 绝对误差和有符号偏差要分开看。估计偏低时，溢价申购的预期收益被高估。下一阶段应冻结模型，用信息可见时间重建申赎池，分方向、交易日和产品检查偏差、阈值误判及成交损益。此次未运行 9 月或 10 月验证。

## 研究依据

[Huber 1973](https://doi.org/10.1214/aos/1176342503) 给出了稳健回归的理论和模拟研究。[Vasicek 1973](https://doi.org/10.1111/j.1540-6261.1973.tb01452.x) 讨论利用横截面信息估计证券 β。[Hollstein 等 2019](https://doi.org/10.1016/j.finmar.2019.03.001) 在美国股票上比较未来 β 预测，支持检验简单收缩与时间加权。本文的等权收缩只是对照，并未拟合经验贝叶斯模型。[Brogaard、Heath 与 Huang](https://www.cambridge.org/core/journals/journal-of-financial-and-quantitative-analysis/article/etf-sampling-and-index-arbitrage/EE6BA16F9C54C1E01DD726FF23796FC7) 讨论 ETF 申赎篮子抽样和交易成本。上述文献均不能直接给出本样本的最优 β。

## 复现

在工作区根目录用 PowerShell 执行。派发器按 SSH 用户解析 NAS 日志路径。实际作业为 nav_beta_1222_5dkrqs_v2，脚本经标准输入写入单独的服务器 SSD 目录，复用现有虚拟环境。NAS 原研究文件仅查训练期列，加载时限定 T 在 20260701 到 20260828 之间。旧日表含事后清洗及披露标签，仅作收盘诊断。

```powershell
$id = 'nav_beta_' + [guid]::NewGuid().ToString('N').Substring(0,8)
$userName = ((ssh -G etf-srv | Where-Object { $_ -match '^user ' }) -split ' ')[1]
$base = "/home/$userName/projects/ETFbacktest"
$repo = "$base/.tmp_disk/$id"
$out = "/mnt/nas/$userName/etf_workspace/outputs/$id"
$script = 'ETFbacktest/tools/remote_run.ps1'
$source = [IO.File]::ReadAllText((Resolve-Path 'backtest_review/nav_beta_1222/study.py'))
$cmd = "cat > nav_beta.py <<'PY'`n$source`nPY`n$base/.venv/bin/python nav_beta.py $out"
& $script -Action sync -RemoteRepo $repo
& $script -Action run -RemoteRepo $repo -JobName $id -Cmd $cmd
& $script -Action pull-report -RemotePath $out -LocalDest "backtest_review/$id"
```
