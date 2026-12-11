# iter-003 第17轮评估报告（588000，59 列宽表持续迭代）

日期：2026-08-11　批次：iter003_round17
前置：库 419；本轮按经验定向挖 4 个方向。

## 一句话结果

56 个候选 → eval-v2 门槛过 50 → 对 419 因子库 pooled Spearman 去重砍 69 → **入库 25，库总计 444**。

## 批次构成

| 组 | 个数 | 过筛 | 入库 |
|---|---|---|---|
| R17A | 14 | 14 | 6 |
| R17B | 14 | 9 | 5 |
| R17C | 14 | 14 | 6 |
| R17D | 14 | 13 | 8 |

## 入库因子（按最强 OOS |t| 排序）

| 因子 | 含义 | 过几个h | 最强 OOS IC（t） | 面板\|ρ\| |
|---|---|---|---|---|
| five_one_consensus_xwin_persist_dur_x_volregime_abs | Volatility-regime lens on the consensus … | 3 | 15s +0.1412（+36.25） | 0.377 |
| five_one_odd_consensus_dur_ltshare_w_agree_max_abs | Belief-weighting law port onto the parti… | 2 | 15s +0.1780（+26.24） | 0.527 |
| wdi_fbi_zvel_agree_meanrun_ltns_gate | Depth-vs-reserve coherence gated by the … | 3 | 15s +0.0953（+25.89） | 0.205 |
| five_one_odd_consensus_dur_ntrades_w_agree_max_abs | Belief-weighting law port onto the tempo… | 2 | 15s +0.1737（+23.99） | 0.524 |
| touchconc_zext_ofi_agree_dur_w_ltshare_abs | Flow-validated extremity under stretched… | 2 | 15s +0.1784（+23.52） | 0.676 |
| five_one_odd_consensus_dur_tradegap_w_agree_max_abs | Belief-weighting law port onto the timin… | 2 | 15s +0.1672（+22.89） | 0.526 |
| wdi_fbi_zvel_agree_meanrun_x_volregime_abs_x_spreadz_abs | Double-condition composite on the second… | 3 | 15s +0.1232（+21.63） | 0.25 |
| wdi_zext_fade_dur_60s_w_ltshare_abs | Trade-participation weighting of the dep… | 3 | 15s -0.1642（-21.27） | 0.562 |
| touchconc_zext_fade_minus_persist_dur_60s | Fast-window regime balance of extremity'… | 2 | 15s -0.1438（-19.57） | 0.349 |
| touchconc_zext_ofi_agree_dur_ltns_gate | Flow-validated extremity during a block-… | 2 | 15s +0.1276（+18.21） | 0.501 |
| touchconc_zext_ofi_agree_dur_ltshare_gate | Flow-validated extremity during a block-… | 1 | 15s +0.0812（+18.07） | 0.347 |
| ofi_fbi_zvel_agree_spell_w_ltns_abs | Trade-behavior lens weight on the weak-m… | 3 | 15s +0.0737（+17.50） | 0.082 |
| touchconc_zext_fade_minus_persist_dur_150s_w_ltns_abs | Block-flow-footprint conviction on the p… | 3 | 15s -0.1670（-17.20） | 0.606 |
| wdi_fbi_zvel_agree_meanrun_x_volregime_abs | Volatility-regime lens port to the secon… | 4 | 15s +0.1344（+16.87） | 0.258 |
| touchconc_zext_fade_minus_persist_dur_150s_ntrades_gate | Tempo-gated regime balance on the contra… | 3 | 15s -0.0983（-15.52） | 0.28 |
| touchconc_zext_fade_minus_persist_dur_300s | Long-window regime balance of extremity'… | 2 | 15s -0.1716（-15.40） | 0.653 |
| touchconc_zext_ofi_agree_dur_x_spreadz_abs_w_ltshare_abs | Spread-z x participation-lens double con… | 4 | 15s +0.1568（+15.32） | 0.478 |
| wdi_zext_fade_minus_persist_dur_60s | Regime balance of extremity's two faces … | 3 | 15s -0.1455（-14.64） | 0.311 |
| five_one_odd_consensus_dur_ltns_gate | Supermajority concession read under a st… | 2 | 15s +0.0887（+14.35） | 0.287 |
| ofi_fbi_zvel_ts_agree_spell_w_ofi_abs | Timescale-confirmation gate on the weak-… | 3 | 30s +0.0754（+12.00） | 0.094 |
| wdi_fbi_zvel_agree_meanrun_tradegap_gate | Depth-vs-reserve coherence read through … | 1 | 15s +0.0347（+7.97） | 0.081 |
| ofi_zext_fade_minus_persist_dur_60s | Fast-window regime balance of extremity'… | 3 | 15s -0.0644（-6.51） | 0.159 |
| five_one_odd_consensus_dur_tradegap_gate | Supermajority concession read through a … | 2 | 15s +0.0419（+6.10） | 0.132 |
| ofi_zext_fade_spell_150s_x_spreadz_abs | Liquidity-state conditioning of the fade… | 2 | 15s -0.0570（-5.25） | 0.138 |
| odd_wdi_agree_max_spreadz_plus_div_z_spread_z | Balanced sum composite of the watchlist … | 1 | 15s -0.0392（-4.21） | 0.09 |

## 去重

砍 69 个：

- **fbi_lead_premiumlevel_quad_dur_x_spreadz_abs_w_ltshare_abs_x_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-14.95 (3h)
- **fbi_lead_premiumlevel_quad_dur_x_spreadz_abs_w_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-14.05 (3h)
- **five_one_odd_consensus_dur_w_ltshare_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=29.23 (2h)
- **fbi_lead_premiumlevel_quad_dur_x_spreadz_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-12.89 (3h)
- **odd_wdi_quad_dur_x_volregime_abs_x_spreadz_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=21.15 (3h)
- **fbi_lead_premiumlevel_quad_dur_x_spreadz_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-12.89 (3h)
- **fbi_lead_premiumlevel_quad_dur_x_spreadz_abs_w_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-14.05 (3h)
- **touchconc_zext_ofi_agree_dur_x_spreadz_abs_w_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.14 (4h)
- **wdi_zext_fade_spell_60s_w_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-12.66 (3h)
- **five_one_consensus_xwin_persist_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=31.38 (3h)
- **five_one_odd_consensus_dur_w_agree_max_abs_x_ltshare_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=29.98 (2h)
- **five_one_consensus_xwin_persist_dur_w_agree_max_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=32.61 (3h)
- **five_one_consensus_xwin_persist_dur_w_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=34.55 (3h)
- **touchconc_zext_ofi_agree_minus_fade_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-14.79 (2h)
- **five_one_odd_consensus_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=28.01 (2h)
- **five_one_odd_consensus_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=28.01 (2h)
- **quad_wdi_one_odd_consensus_dur_w_agree_max_abs_x_ltshare_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=17.89 (2h)
- **five_one_odd_consensus_dur_ltshare**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=24.40 (2h)
- **five_one_odd_consensus_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=28.01 (2h)
- **five_one_odd_consensus_dur_ntrades**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=20.11 (2h)
- **quad_wdi_one_odd_consensus_dur_w_consensus_mean_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=17.47 (2h)
- **five_one_odd_consensus_dur_w_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=29.42 (2h)
- **five_one_odd_consensus_dur_tradegap**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=21.64 (2h)
- **five_one_odd_consensus_dur_w_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=29.42 (2h)
- **five_one_odd_consensus_dur_w_ltshare_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=29.23 (2h)
- **five_one_odd_consensus_dur_w_ltshare_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=29.23 (2h)
- **quad_wdi_one_odd_consensus_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=17.02 (2h)
- **touchconc_zext_fade_150s_x_spreadz_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-12.70 (3h)
- **touchconc_zext_fade_150s_x_spreadz_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-12.70 (3h)
- **wdi_fbi_zvel_agree_meanrun_w_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=24.77 (4h)
- **odd_wdi_quad_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=20.62 (2h)
- **ofi_fbi_zvel_agree_spell_w_ofi_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.07 (3h)
- **odd_wdi_quad_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=20.62 (2h)
- **touchconc_zext_fade_minus_persist_dur_150s_x_spreadz_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-12.74 (3h)
- **touchconc_zext_fade_minus_persist_dur_150s_x_spreadz_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-12.74 (3h)
- **touchconc_zext_fade_150s_x_spreadz_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-12.70 (3h)
- **odd_wdi_quad_dur_w_agree_max_abs_x_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=20.56 (3h)
- **wdi_zext_fade_dur_60s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-19.34 (3h)
- **touchconc_zext_fade_minus_persist_dur_150s_x_volregime_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-14.56 (2h)
- **wdi_zext_fade_dur_60s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-19.34 (3h)
- **odd_wdi_quad_dur_w_agree_max_abs_x_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=20.56 (3h)
- **wdi_zvel_x_spread_z**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-21.13 (5h)
- **wdi_zext_fade_dur_60s_x_spreadz_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-17.32 (4h)
- **wdi_zext_fade_dur_60s_x_spreadz_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-17.32 (4h)
- **touchconc_zext_ofi_agree_dur_w_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=20.77 (2h)
- **odd_wdi_quad_dur_w_ltshare_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=23.25 (2h)
- **odd_wdi_quad_dur_x_volregime_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=22.46 (2h)
- **odd_wdi_quad_dur_w_agree_max_abs_x_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=20.56 (3h)
- **ofi_zext_fade_spell_150s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-6.16 (2h)
- **odd_wdi_quad_dur_x_volregime_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=22.46 (2h)
- **touchconc_zext_ofi_agree_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=21.58 (2h)
- **odd_wdi_quad_dur_w_agree_max_abs_x_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=20.56 (3h)
- **wdi_zext_fade_dur_60s_x_volregime_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-19.73 (2h)
- **wdi_fbi_zvel_agree_meanrun_w_agree_max_abs_x_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=27.62 (5h)
- **touchconc_zext_fade_minus_persist_dur_150s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-14.90 (2h)
- **touchconc_zext_fade_minus_persist_dur_150s_x_volregime_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-14.56 (2h)
- **touchconc_zext_persist_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=18.62 (2h)
- **touchconc_zext_persist_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=18.62 (2h)
- **touchconc_zext_fade_dur_150s_x_volregime_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-14.70 (1h)
- **touchconc_zext_ofi_agree_dur_w_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=20.77 (2h)
- **touchconc_zext_fade_minus_persist_dur_150s_x_volregime_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-14.56 (2h)
- **touchconc_zext_fade_dur_150s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-14.74 (2h)
- **wdi_zext_fade_spell_60s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-12.73 (3h)
- **wdi_zext_fade_spell_60s_w_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-12.66 (3h)
- **wdi_fbi_zvel_agree_meanrun_w_wdi_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=23.89 (5h)
- **ofi_zext_fade_minus_persist_dur_150s_w_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-6.88 (2h)
- **wdi_zext_fade_minus_persist_dur_60s_x_spreadz_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-12.53 (3h)
- **wdi_fbi_zvel_agree_meanrun_w_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=24.77 (4h)
- **touchconc_zext_fade_minus_persist_dur_150s_x_volregime_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-14.56 (2h)

观察名单（0.70–0.85，记账不砍）：
- ofi_fbi_zvel_ts_agree_spell_w_ofi_abs x ofi_fbi_zvel_agree_spell_w_ofi_abs rho=+0.844
- wdi_zext_fade_dur_60s_w_ltshare_abs x wdi_zext_fade_60s rho=+0.828
- wdi_zext_fade_minus_persist_dur_60s x wdi_zext_fade_dur_60s rho=+0.813
- touchconc_zext_fade_minus_persist_dur_300s x touchconc_zext_fade_minus_persist_dur_150s rho=+0.809
- wdi_fbi_zvel_agree_meanrun_x_volregime_abs x wdi_fbi_zvel_agree_meanrun_w_agree_max_abs rho=+0.809
- touchconc_zext_fade_minus_persist_dur_300s x touchconc_zext_fade_dur_150s rho=+0.799
- wdi_fbi_zvel_agree_meanrun_x_volregime_abs x wdi_fbi_zvel_agree_meanrun_w_wdi_abs rho=+0.799
- ofi_fbi_zvel_agree_spell_w_ltns_abs x ofi_fbi_zvel_ts_agree_spell_w_ofi_abs rho=+0.797
- touchconc_zext_ofi_agree_dur_w_ltshare_abs x touchconc_zext_fade_dur_150s rho=-0.792
- ofi_fbi_zvel_agree_spell_w_ltns_abs x ofi_15s_zvel_extreme_15s rho=+0.784
- touchconc_zext_ofi_agree_dur_w_ltshare_abs x touchconc_zext_fade_150s rho=-0.778
- ofi_zext_fade_minus_persist_dur_60s x ofi_zext_fade_150s rho=+0.773
- ofi_fbi_zvel_agree_spell_w_ltns_abs x fullbook_imb_vel15_accel60_div_15s rho=+0.773
- ofi_fbi_zvel_agree_spell_w_ltns_abs x ofi_fbi_zvel_agree_meanrun_w_ofi_abs rho=+0.769
- ofi_fbi_zvel_agree_spell_w_ltns_abs x fullbook_imb_vel_accel_div_15s rho=+0.763
- touchconc_zext_fade_minus_persist_dur_300s x touchconc_zext_fade_minus_persist_dur_150s_w_ltns_abs rho=+0.758
- five_one_consensus_xwin_persist_dur_x_volregime_abs x five_one_consensus_xwin_persist_dur_f30s rho=+0.757
- wdi_zext_fade_dur_60s_w_ltshare_abs x odd_wdi_quad_dur rho=-0.755
- touchconc_zext_ofi_agree_dur_w_ltshare_abs x touchconc_zext_fade_60s rho=-0.753
- wdi_fbi_zvel_agree_meanrun_x_volregime_abs x wdi_zvel_extreme_15s rho=+0.745
- wdi_zext_fade_minus_persist_dur_60s x wdi_zext_fade_dur_60s_w_ltshare_abs rho=+0.745
- touchconc_zext_fade_minus_persist_dur_300s x touchconc_zext_fade_150s rho=+0.744
- wdi_zext_fade_dur_60s_w_ltshare_abs x odd_wdi_quad_dur_w_odd_wdi_abs rho=-0.741
- touchconc_zext_fade_minus_persist_dur_300s x touchconc_zext_fade_60s rho=+0.738
- five_one_consensus_xwin_persist_dur_x_volregime_abs x five_one_odd_consensus_dur_w_agree_max_abs rho=+0.736
- ofi_fbi_zvel_ts_agree_spell_w_ofi_abs x ofi_fbi_zvel_agree_meanrun_w_ofi_abs rho=+0.735
- touchconc_zext_ofi_agree_dur_w_ltshare_abs x touchconc_ofi_dual_zext_persist_dur rho=+0.731
- touchconc_zext_ofi_agree_dur_w_ltshare_abs x touchconc_zext_persist_dur_60s rho=+0.727
- ofi_fbi_zvel_ts_agree_spell_w_ofi_abs x ofi_15s_zvel_extreme_15s rho=+0.727
- five_one_consensus_xwin_persist_dur_x_volregime_abs x five_one_odd_consensus_dur rho=+0.724
- touchconc_zext_fade_minus_persist_dur_150s_w_ltns_abs x touchconc_zext_fade_150s rho=+0.717
- wdi_fbi_zvel_agree_meanrun_x_volregime_abs_x_spreadz_abs x oir_fbi_zvel_agree_meanrun_w_spreadz_abs rho=+0.715
- five_one_odd_consensus_dur_tradegap_gate x five_one_consensus_xwin_persist_dur_tradegap_gate rho=+0.710

## 死因地图

| 组/模式 | 个数 | 因子 |
|---|---|---|
| R17B/is_dead | 1 | oir_fbi_zvel_spell_minus_meanrun |
| R17B/oos_collapse | 4 | ofi_fbi_zvel_spell_minus_meanrun, ti60_zext_up_minus_down_persist_dur_300s, ti60_zext_fade_minus_persist_dur_150s, wdi_zext_up_minus_down_persist_dur_300s |
| R17D/is_dead | 1 | odd_wdi_agree_max_spreadz_agree_gate_div_z_spread_z |

- R17A（成交流透镜跨载体移植，14 specs）：14 过筛 / 6 入库（零 screen 死）。入库 6：wdi_fbi_zvel_agree_meanrun_ltns_gate（+0.0953@15s t +25.89 3h，透镜门控第二载体活）、touchconc_zext_ofi_agree_dur_w_ltshare_abs（+0.1784 t +23.52，**本轮 IC 最高**，ρ0.9191 弑父替换载体父本）、touchconc_zext_ofi_agree_dur_ltns_gate（t +18.21）、_ltshare_gate（t +18.07）、touchconc_zext_ofi_agree_dur_x_spreadz_abs_w_ltshare_abs（+0.1568 t +15.32 ret 1.32，ρ−0.9681 负 ρ 替换 touchconc_zext_fade_150s_x_spreadz_abs）、five_one_odd_consensus_dur_ltns_gate（t +14.35）。去重砍 8：fbi_lead_premiumlevel quad dur×spreadz 的 ltns/ltshare×ltns 双透镜 3 兄弟被 R16 ltshare 版全吞（premiumlevel 载体上 ltns 再败 ltshare）、five_one_odd w_ltns/w_ltshare 单加权被 agree_max 家族杀（信念赢透镜）、odd_wdi_quad_dur_w_ltshare_abs 被 w_odd_wdi_abs 自加权吞（odd_wdi 载体自信念最强）、touchconc w_ltns 被父本 + ltshare 版双杀（touchconc 载体 ltshare > ltns）。
- R17B（负 ρ regime 差值模板推广，14 specs）：9 过筛 / 5 入库（**本轮 5 个 screen 死集中于此**——模板推广触及经济学边界）。入库 5：touchconc_zext_fade_minus_persist_dur_60s（−0.1438 t −19.57 ret 1.67 **本轮 ret 最高**）、touchconc_zext_fade_minus_persist_dur_150s_w_ltns_abs（−0.1670 t −17.20，ρ0.9035 真替换 R16C regime 差值冠军单腿）、touchconc_zext_fade_minus_persist_dur_300s（−0.1716 t −15.40，本轮最高 |IC| 之一）、wdi_zext_fade_minus_persist_dur_60s（−0.1455 t −14.64 ret 1.50）、ofi_zext_fade_minus_persist_dur_60s（−0.0644 t −6.51 边缘 3h）。screen 死 5：spell_minus_meanrun 差值对全灭（oir is_dead + ofi oos_collapse——两时长统计同源，差值面板对 base 相关仅 0.11/0.07，|IC| 全程低于地板：活体时长减均值记忆无残差）+ ti60/wdi up_minus_down persist 对立对 3/3 oos_collapse（方向承诺差对称无效，差值为噪声）。去重砍 4：ofi fade_minus_persist 150s×ltns 被未加权版吞、touchconc_ofi_agree_minus_fade 被 fade_minus_persist_300s 吞、touchconc fade_minus_persist 150s×spreadz 被 ofi_agree×spreadz 兄弟吞（链式：先参与杀 touchconc_zext_fade_150s_x_spreadz_abs）、wdi fade_minus_persist 60s×spreadz 被 wdi_fade_60s×spreadz 吞。
- R17C（volregime 透镜移植 + spell age 弱记忆 base，14 specs）：14 过筛 / 6 入库（零 screen 死；研究员预警的近克隆风险因子 five_one_consensus_xwin_persist_dur_x_volregime_abs 不但过库还加冕）。入库 6：five_one_consensus_xwin_persist_dur_x_volregime_abs（+0.1412@15s t **+36.25 本轮冠军 + 全项目新王**——ρ0.9920 弑杀 R16 冠军 ltns 加权版，volregime 纯幅度轴对共识载体增量最大）、wdi_fbi_zvel_agree_meanrun_x_volregime_abs_x_spreadz_abs（+0.1232 t +21.63 ret 1.58，ρ−0.9365 负 ρ 替换库因子 wdi_zvel_x_spread_z）、ofi_fbi_zvel_agree_spell_w_ltns_abs（t +17.50，ρ0.9539 真替换自家 w_ofi_abs 父本——spell 谱系透镜第二代）、wdi_fbi_zvel_agree_meanrun_x_volregime_abs（+0.1344 t +16.87 4h）、ofi_fbi_zvel_ts_agree_spell_w_ofi_abs（t +12.00@30s）、ofi_zext_fade_spell_150s_x_spreadz_abs（−0.0570 t −5.25 ret 1.38 边缘）。去重砍 8：touchconc fade 150s×volregime 被父本吞（volregime 在 fade 载体无增量）、wdi_zext_fade_spell_60s 双兄弟被 wdi_zext_fade_60s 父本吞（黏性载体 spell 死律延续 R16）、touchconc fade_minus_persist 150s×volregime 四方夹杀（volregime 在 regime 差值载体亦无增量）、odd_wdi quad×volregime 双兄弟被 agree_max/ltshare 家族吞、ofi_zext_fade_spell_150s 被 ofi_zext_fade_150s 父本吞。
- R17D（agree_max 双加权 + fifth-vote-swap 第二轮 + watchlist 定向，14 specs）：13 过筛 / 8 入库（**本轮最富家族**）。入库 8：five_one_odd_consensus_dur_ltshare_w_agree_max_abs（+0.1780@15s t +26.24，ρ0.9894 弑父替换 R16B ltshare 透镜载体）、five_one_odd_consensus_dur_ntrades_w_agree_max_abs（+0.1737 t +23.99，ρ0.9892 弑父）、five_one_odd_consensus_dur_tradegap_w_agree_max_abs（+0.1672 t +22.89，ρ0.9886 弑父——**fifth-vote-swap 第二轮三连弑父**）、wdi_zext_fade_dur_60s_w_ltshare_abs（−0.1642 t −21.27，ρ0.9468 弑父——**watchlist 定向打击首次命中**：父本上轮因与幅度父本 ρ0.849 被挂 watchlist）、touchconc_zext_fade_minus_persist_dur_150s_ntrades_gate（−0.0983 t −15.52，透镜门控在负号 regime 差值载体活）、five_one_odd_consensus_dur_tradegap_gate（t +6.10 边缘）、odd_wdi_agree_max_spreadz_plus_div_z_spread_z（−0.0392 t −4.21 边缘——watchlist 负对求和探针勉强过闸）。screen 死 1：odd_wdi_agree_max_spreadz_agree_gate_div_z_spread_z（is_dead——watchlist ρ−0.833 对的同号一致行太稀疏，|IC| 地板下无信号）。去重砍 5：quad_wdi one_odd agree_max×ltshare 被 agree_max 单加权父本吞、odd_wdi agree_max×ltns 四方夹杀、wdi_fade_60s×spreadz 被 odd_wdi agree_max×spreadz 兄弟吞（链式）、five_one_odd agree_max×ltshare 双加权被 agree_max 父本吞（信念加权单层饱和）、wdi_fbi agree_max×ltns 被 agree_max 父本吞。

## 经验沉淀

- 新 gate 第六轮 50/56 过筛，**R16 全过纪录终结**：6 个经济死（is_dead 2 + oos_collapse 4）全部有明确经济学归因（零实现 bug 死延续 R15 DSL 禁令成效）——5 死集中在 R17B regime 差值模板推广：spell vs meanrun 差值对全灭（同源时长统计相减无残差）+ ti60/wdi up vs down persist 差值 3/3 oos_collapse（方向对称状态差值为噪声）。健康信号：**死因回归经济学**，模板推广的边界被实证划定。
- 本轮冠军 + 全项目新王：five_one_consensus_xwin_persist_dur_x_volregime_abs +0.1412@15s t **+36.25**，ρ0.9920 弑杀 R16 冠军 ltns 加权版（t +34.55）。**连续第三轮替换式加冕**（R15 spell → R16 ltns → R17 volregime）——five_one 共识载体的加权等级持续改写：volregime（波动体制幅度）> ltns（大单净流）> agree_max > consensus_mean。rv_300s 是纯幅度轴，与 book/flow/iopv 共识构造近正交，且跨载体携带增量（wdi_fbi meanrun×volregime 单条件 4h、×spreadz 双条件 ret 1.58 均入库）。
- **fifth-vote-swap 第二轮三连弑父**（R17D 8 入库本轮最富）：agree_max 信念泛函在 R16B 的 ltshare/ntrades/tradegap 三个透镜载体上全部 ρ≈0.989 弑父——解决 R16 之争：**five_one_odd 共识载体上信念加权等级仍是 agree_max > 透镜**，透镜的增量位置在第五票槽位（载体构成）而非加权槽位。对照 R16 five_one xwin persist 载体上 ltns > agree_max：**透镜 vs 信念谁强取决于载体的异议结构**——一轮内两套载体验证了加权等级的载体相关性。
- **watchlist 定向打击首次命中**：wdi_zext_fade_dur_60s_w_ltshare_abs ρ0.9468 弑父入库——该父本上轮因与幅度父本 ρ0.849 被挂 watchlist（替换射程），本轮 ltshare 加权变体直接完成替换。**watchlist ρ0.8-0.85 对是下一轮替换因子的直接种子**：本轮 33 对 watchlist 新增 ofi_fbi ts_agree_spell×agree_spell ρ0.844、wdi_fade ltshare 版×幅度父本 ρ0.828（再进替换射程）、touchconc regime 差值 300s×150s ρ0.809、wdi_fbi volregime×agree_max ρ0.809 等。
- **两条负 ρ 替换**（延续 R15/R16 负对定律）：touchconc_zext_ofi_agree_dur_x_spreadz_abs_w_ltshare_abs ρ−0.9681 替换 touchconc_zext_fade_150s_x_spreadz_abs、wdi_fbi meanrun×volregime×spreadz ρ−0.9365 替换 wdi_zvel_x_spread_z——两条都是**符号反转 + 载体精化**：新因子用更精细的 regime 载体（ofi_agree 对 fade、双条件对单 spreadz）承载反向信息。负 ρ 替换链累计 4 条（R15 一条 + R16 一条 + 本轮两条），watchlist 负对仍在增加（本轮新入库因子贡献 −0.792/−0.778 两对）。
- **透镜门控形式第二生命**：ltns_gate/ltshare_gate 从 R16 的 odd_wdi 单载体推广到 4 个新载体全活（wdi_fbi meanrun t +25.89、touchconc ofi_agree 双门控 t +18.21/+18.07、负号 regime 差值载体 ntrades_gate t −15.52）。对照：**agree_max×透镜双加权4/4 全灭**（odd_wdi/quad_wdi/five_one_odd/wdi_fbi 载体全被单加权父本吞）——信念×透镜双加权已饱和，**门控（乘性零化）是比加权更纯的交互形式**。
- regime 差值模板的边界定律：fade vs persist 差值全活（touchconc 60s/300s + wdi 60s + ofi 60s 四个入库，ret 1.67/1.50 领衔 OOS 增强，ltns 加权版 ρ0.9035 真替换 R16C 冠军）——但 **spell vs meanrun 差值死**（两时长统计同源，差值对 base 相关仅 0.11/0.07）、**up vs down persist 差值死**（方向对称状态差值为噪声，3/3 oos_collapse）。推广定律：**差值两态须有机制级对立（衰减 vs 维持）才有残差；同质统计或对称方向状态的差值无信息**。
- 去重账本：69 kill events（较 R16 99 回落）= 41 new-side（20 new-vs-new 15 唯一 + 21 对库 19 唯一；并集 25 唯一 = 50−25 ✓）+ **10 真替换（平 R14 轮次纪录：1 冠军弑杀 + 3 fifth-vote-swap 弑父 + 2 负 ρ 替换 + 1 watchlist 定向 + 1 spell 透镜代际 + 2 载体透镜加权弑父）** + 3 链式 + 15 复杀。入库 25（A6/B5/C6/D8），净新增 15，有效库 373。R18 种子：volregime 继续移植（premiumlevel/touchconc ofi_agree 载体）、agree_max 加深剩余透镜载体、门控形式扩展、watchlist ρ0.8-0.85 四对定向打击、ret>1 regime 差值谱系加深；回避：spell_minus_meanrun/up_minus_down 差值、agree_max×透镜双加权、fade/黏性载体 volregime 单加权、wdi fade spell、premiumlevel ltns 透镜。

## 归档

- library/candidates.json 键 `iter003_round17`；scratch-iter003/：round17_admitted_detail.json、round17_deathmap.json、本报告。服务器副本 /data/factor_lzt/prod/iterations/iter003_round17/。
