# iter-003 第16轮评估报告（588000，59 列宽表持续迭代）

日期：2026-08-11　批次：iter003_round16
前置：库 399；本轮按经验定向挖 4 个方向。

## 一句话结果

56 个候选 → eval-v2 门槛过 56 → 对 399 因子库 pooled Spearman 去重砍 99 → **入库 20，库总计 419**。

## 批次构成

| 组 | 个数 | 过筛 | 入库 |
|---|---|---|---|
| R16A | 14 | 14 | 4 |
| R16B | 14 | 14 | 7 |
| R16C | 14 | 14 | 4 |
| R16D | 14 | 14 | 5 |

## 入库因子（按最强 OOS |t| 排序）

| 因子 | 含义 | 过几个h | 最强 OOS IC（t） | 面板\|ρ\| |
|---|---|---|---|---|
| five_one_consensus_xwin_persist_dur_w_ltns_abs | Durable commitment under an extreme bloc… | 3 | 15s +0.1392（+34.55） | 0.373 |
| wdi_fbi_zvel_agree_meanrun_w_agree_max_abs | Agree-max belief weight on the all-5-hor… | 5 | 15s +0.1565（+31.58） | 0.289 |
| fbi_lead_premiumlevel_quad_dur_x_volregime_abs | Lens expansion of the strongest duration… | 4 | 15s -0.1102（-31.56） | 0.317 |
| five_one_odd_consensus_dur_premiumlevel_w_agree_max_abs | Belief-weighting law port onto the premi… | 2 | 15s +0.1709（+27.42） | 0.498 |
| five_one_odd_consensus_dur_ltshare | Alternative fifth lens -- large-trade pa… | 2 | 15s +0.1717（+24.40） | 0.514 |
| oir_fbi_zvel_agree_spell_w_spreadz_abs | Liquidity-state belief weight on the R15… | 3 | 30s +0.1034（+23.76） | 0.192 |
| odd_wdi_quad_dur_ntrades_gate | Depth odd-man read during a print flurry… | 3 | 15s +0.0985（+21.91） | 0.281 |
| odd_wdi_quad_dur_w_agree_max_abs_x_spreadz_abs | Double-belief composite on the deep odd-… | 3 | 15s +0.1541（+21.88） | 0.385 |
| five_one_odd_consensus_dur_tradegap | Alternative fifth lens -- trade-timing v… | 2 | 15s +0.1607（+21.64） | 0.51 |
| five_one_odd_consensus_dur_ntrades | Alternative fifth lens -- trade-count te… | 2 | 15s +0.1672（+20.11） | 0.51 |
| wdi_zext_fade_dur_60s | Duration-ification of the contrarian fad… | 3 | 15s -0.1635（-19.34） | 0.554 |
| fbi_lead_x_oir_x_ofi_x_touchconc_zaccel_quad_w_agree_max_abs_x_spreadz_abs | Double composite on the champion-lineage… | 2 | 15s +0.0633（+15.75） | 0.117 |
| ofi_fbi_zvel_agree_spell_w_ofi_abs | Spell-age form port to the executed-flow… | 3 | 15s +0.0802（+15.07） | 0.094 |
| fbi_lead_premiumlevel_quad_dur_x_spreadz_abs_w_ltshare_abs | Second lens on the strongest spread-z co… | 3 | 60s -0.0558（-14.97） | 0.24 |
| touchconc_zext_fade_minus_persist_dur_150s | Regime balance of the two faces of extre… | 2 | 15s -0.1654（-14.90） | 0.62 |
| touchconc_zext_fade_spell_150s | Fade-state spell age on the touch-concen… | 2 | 15s -0.1219（-14.24） | 0.473 |
| fbi_lead_x_oir_x_ofi_x_premiumdiff15_quad_w_spreadz_abs | Spread-z lens weighting of the fast prem… | 2 | 15s +0.0696（+13.76） | 0.139 |
| ofi_fbi_zvel_agree_spell_w_spreadz_abs | Spell-age x liquidity-state on the execu… | 3 | 15s +0.0721（+11.46） | 0.047 |
| ofi_zext_fade_minus_persist_dur_150s | Regime balance of extremity's two faces … | 2 | 15s -0.0767（-7.57） | 0.22 |
| five_one_consensus_xwin_persist_dur_tradegap_gate | Durable commitment read through a silent… | 2 | 15s +0.0414（+6.92） | 0.108 |

## 去重

砍 99 个：

- **fbi_lead_premiumlevel_quad_spell_x_spreadz_abs**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=8.74 (2h)
- **fbi_lead_premiumlevel_quad_spell_w_oir_abs_x_spreadz**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=8.78 (2h)
- **fbi_lead_premiumlevel_quad_spell_x_spreadz_abs**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=8.74 (2h)
- **fbi_lead_x_oir_x_ofi_x_premiumdiff300_quad_w_tradeimb_abs**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=15.37 (2h)
- **fbi_lead_premiumlevel_quad_spell_w_lead_abs**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=14.32 (2h)
- **fbi_lead_x_oir_x_ofi_x_rangeposvel_sfgap_quad_w_agree_max_abs**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=14.10 (2h)
- **fbi_lead_x_oir_x_ofi_x_touchconc_zaccel_quad_w_agree_max_abs**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=21.02 (2h)
- **fbi_lead_x_oir_x_ofi_x_premiumlevel_quad_w_agree_max_abs**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=14.40 (2h)
- **premiumlevel_rangeposvel_hybrid_quad_spell_w_lead_abs**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=20.86 (2h)
- **five_one_consensus_xwin_persist_dur_x_spreadz_abs_x_ntrades_abs**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=23.68 (3h)
- **fbi_lead_x_oir_x_ofi_x_rangeposaccel_quad_w_agree_max_abs**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=18.69 (2h)
- **fbi_lead_x_oir_x_ofi_x_premiumlevel_rangeposvel_hybrid_quad_w_agree_max_abs**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=21.00 (2h)
- **five_one_consensus_xwin_persist_dur_w_voltempo_abs**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=33.72 (3h)
- **fbi_lead_premiumlevel_quad_spell_w_lead_abs**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=14.32 (2h)
- **fbi_lead_premiumlevel_quad_spell_w_oir_abs**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=14.45 (2h)
- **fbi_lead_premiumlevel_quad_spell_w_lead_abs**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=14.32 (2h)
- **premiumlevel_rangeposvel_hybrid_quad_spell_w_lead_abs**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=20.86 (2h)
- **fbi_lead_x_oir_x_ofi_x_premiumlevel_quad_w_agree_max_abs**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=14.40 (2h)
- **quad_wdi_one_odd_consensus_spell_w_agree_max_abs_x_spreadz_abs**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=19.13 (3h)
- **five_one_consensus_xwin_persist_dur_w_agree_max_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=32.61 (3h)
- **five_one_consensus_xwin_persist_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=31.38 (3h)
- **five_one_consensus_xwin_persist_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=31.38 (3h)
- **fbi_lead_premiumlevel_quad_dur_x_spreadz_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-12.89 (3h)
- **five_one_consensus_xwin_persist_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=31.38 (3h)
- **fbi_lead_premiumlevel_quad_dur_x_spreadz_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-12.89 (3h)
- **five_one_consensus_xwin_persist_dur_w_agree_max_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=32.61 (3h)
- **five_one_consensus_xwin_persist_dur_w_agree_max_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=32.61 (3h)
- **five_one_consensus_xwin_persist_dur_w_voltempo_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=33.72 (3h)
- **five_one_consensus_xwin_persist_dur_w_agree_max_abs_x_voltempo_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=34.33 (3h)
- **oir_wdi_zvel_agree_meanrun_w_spreadz_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=24.93 (3h)
- **fbi_lead_premiumlevel_quad_dur_x_spreadz_x_tradeimb_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-13.53 (3h)
- **quad_wdi_one_odd_consensus_dur_w_agree_max_abs_x_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.94 (2h)
- **quad_wdi_one_odd_consensus_spell_w_agree_max_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.61 (2h)
- **quad_wdi_one_odd_consensus_dur_w_agree_max_abs_x_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.94 (2h)
- **quad_wdi_one_odd_consensus_spell_w_agree_max_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.61 (2h)
- **five_one_odd_consensus_dur_premiumlevel**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=25.01 (2h)
- **quad_wdi_one_odd_consensus_spell_w_agree_max_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.61 (2h)
- **quad_wdi_one_odd_consensus_dur_w_agree_max_abs_x_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.94 (2h)
- **quad_wdi_one_odd_consensus_spell_w_agree_max_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.61 (2h)
- **oir_wdi_zvel_agree_meanrun_w_agree_max_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=27.92 (3h)
- **oir_wdi_zvel_agree_meanrun_w_wdi_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=23.56 (4h)
- **ofi_zext_fade_dur_150s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-7.12 (2h)
- **odd_wdi_quad_dur_w_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=17.84 (3h)
- **touchconc_zext_fade_dur_150s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-14.74 (2h)
- **touchconc_zext_fade_x_persist_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.79 (2h)
- **fbi_lead_premiumlevel_quad_dur_x_tradeimb_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-23.98 (4h)
- **fbi_lead_premiumlevel_quad_dur_x_tradesize_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-25.17 (4h)
- **fbi_lead_premiumlevel_quad_dur_w_lead_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-25.89 (4h)
- **oir_wdi_zvel_agree_meanrun_w_agree_max_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=27.92 (3h)
- **oir_wdi_zvel_agree_meanrun_w_wdi_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=23.56 (4h)
- **touchconc_zext_fade_gate_nopersist_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-13.10 (3h)
- **wdi_zvel_x_spread_z**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-21.13 (5h)
- **touchconc_zext_fade_dur_150s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-14.74 (2h)
- **fbi_lead_quad_dur_w_lead_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-20.00 (4h)
- **odd_wdi_quad_dur_w_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=17.84 (3h)
- **touchconc_zext_fade_150s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-14.21 (1h)
- **fbi_lead_quad_dur_w_lead_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-20.00 (4h)
- **oir_wdi_zvel_agree_spell_w_spreadz_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=23.80 (3h)
- **fbi_lead_quad_dur_w_lead_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-20.00 (4h)
- **oir_wdi_zvel_agree_spell_w_spreadz_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=23.80 (3h)
- **wdi_fbi_zvel_agree_meanrun_w_spreadz_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=23.61 (3h)
- **fbi_lead_oir_zvel_diff_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-18.13 (5h)
- **wdi_fbi_zvel_agree_meanrun_w_wdi_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=23.89 (5h)
- **five_one_odd_consensus_dur_ltnetshare**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=28.68 (2h)
- **fbi_lead_premiumlevel_quad_dur_x_tradeimb_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-23.98 (4h)
- **fbi_lead_oir_zvel_diff_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-18.13 (5h)
- **fbi_lead_oir_zvel_diff_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-18.13 (5h)
- **oir_wdi_zvel_agree_meanrun_w_wdi_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=23.56 (4h)
- **touchconc_zext_fade_x_persist_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.79 (2h)
- **fbi_lead_premiumlevel_quad_dur_x_tradeimb_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-23.98 (4h)
- **fbi_lead_premiumlevel_quad_dur_x_tradesize_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-25.17 (4h)
- **touchconc_zext_fade_gate_nopersist_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-13.10 (3h)
- **wdi_fbi_zvel_agree_spell_w_wdi_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=29.20 (4h)
- **touchconc_zext_persist_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=18.62 (2h)
- **oir_wdi_zvel_agree_spell_w_oir_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=27.20 (4h)
- **touchconc_zext_persist_gate_nofade_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.20 (2h)
- **fbi_lead_x_oir_x_ofi_x_premiumlevel_quad_w_agree_max_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.40 (2h)
- **fbi_lead_premiumlevel_quad_spell_w_lead_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.32 (2h)
- **fbi_lead_premiumlevel_quad_spell_w_oir_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.45 (2h)
- **fbi_lead_x_oir_x_ofi_x_premiumlevel_quad_w_agree_max_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.40 (2h)
- **fbi_lead_x_oir_x_ofi_x_premiumlevel_quad**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.42 (2h)
- **fbi_lead_premiumlevel_quad_spell_w_lead_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.32 (2h)
- **fbi_lead_premiumlevel_quad_spell_w_lead_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.32 (2h)
- **fbi_lead_x_oir_x_ofi_x_premiumlevel_quad_w_agree_max_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.40 (2h)
- **fbi_lead_x_oir_x_ofi_x_premiumlevel_quad**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.42 (2h)
- **fbi_lead_premiumlevel_quad_spell_w_oir_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.45 (2h)
- **fbi_lead_premiumlevel_quad_spell_w_oir_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.45 (2h)
- **wdi_zvel_x_spread_z**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-21.13 (5h)
- **touchconc_zext_persist_gate_nofade_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.20 (2h)
- **wdi_fbi_zvel_agree_spell_w_spreadz_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=22.78 (3h)
- **oir_fbi_zvel_mismatch_dur_w_oir_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=20.10 (4h)
- **touchconc_zext_fade_x_persist_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.79 (2h)
- **oir_wdi_zvel_agree_spell_w_oir_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=27.20 (4h)
- **oir_wdi_zvel_agree_spell_w_oir_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=27.20 (4h)
- **touchconc_zext_fade_spell_150s_x_spreadz_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-11.32 (3h)
- **touchconc_zext_persist_dur_w_ltshare_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=20.90 (2h)
- **ofi_15s_zvel_extreme_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=4.32 (4h)
- **oir_fbi_zvel_agree_meanrun_300s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=25.96 (3h)
- **ofi_fbi_zvel_agree_meanrun_w_ofi_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=8.80 (3h)

观察名单（0.70–0.85，记账不砍）：
- wdi_zext_fade_dur_60s x wdi_zext_fade_60s rho=+0.849
- odd_wdi_quad_dur_w_agree_max_abs_x_spreadz_abs x div_z_x_spread_z rho=-0.833
- touchconc_zext_fade_spell_150s x touchconc_zext_fade_60s rho=+0.816
- fbi_lead_premiumlevel_quad_dur_x_volregime_abs x fbi_lead_ts_agree rho=+0.812
- wdi_fbi_zvel_agree_meanrun_w_agree_max_abs x wdi_zvel_extreme_15s rho=+0.807
- ofi_fbi_zvel_agree_spell_w_ofi_abs x fullbook_imb_vel15_accel60_div_15s rho=+0.800
- fbi_lead_premiumlevel_quad_dur_x_volregime_abs x fbi_lead_premiumlevel_quad_agree_meanrun_300s rho=+0.796
- ofi_fbi_zvel_agree_spell_w_ofi_abs x fullbook_imb_vel_accel_div_15s rho=+0.795
- touchconc_zext_fade_spell_150s x touchconc_zext_fade_dur_150s rho=+0.792
- fbi_lead_premiumlevel_quad_dur_x_volregime_abs x fbi_lead_premiumvel_quad_agree_meanrun_300s rho=+0.770
- wdi_zext_fade_dur_60s x odd_wdi_quad_dur rho=-0.763
- five_one_consensus_xwin_persist_dur_w_ltns_abs x five_one_consensus_xwin_persist_dur_f30s rho=+0.762
- ofi_zext_fade_minus_persist_dur_150s x triple_odd_ofi_dur rho=-0.760
- ofi_zext_fade_minus_persist_dur_150s x oir_ofi_mismatch_dur rho=-0.756
- touchconc_zext_fade_minus_persist_dur_150s x touchconc_zext_fade_150s rho=+0.755
- ofi_zext_fade_minus_persist_dur_150s x quad_two_two_fast_pair_dur rho=-0.754
- ofi_zext_fade_minus_persist_dur_150s x oir_ofi_agree_dur rho=-0.753
- fbi_lead_premiumlevel_quad_dur_x_volregime_abs x fbi_lead_x_oir_div rho=+0.751
- ofi_zext_fade_minus_persist_dur_150s x ofi_zext_fade_150s rho=+0.750
- ofi_zext_fade_minus_persist_dur_150s x triple_odd_ofi_dur_w_agree_max_abs rho=-0.744
- wdi_zext_fade_dur_60s x odd_wdi_quad_dur_w_odd_wdi_abs rho=-0.744
- five_one_consensus_xwin_persist_dur_w_ltns_abs x five_one_odd_consensus_dur_w_agree_max_abs rho=+0.740
- oir_fbi_zvel_agree_spell_w_spreadz_abs x oir_fbi_zvel_agree_meanrun_w_spreadz_abs rho=+0.732
- five_one_consensus_xwin_persist_dur_w_ltns_abs x five_one_odd_consensus_dur rho=+0.728
- touchconc_zext_fade_spell_150s x touchconc_zext_persist_dur rho=-0.724
- ofi_fbi_zvel_agree_spell_w_ofi_abs x ofi_15s_z_120s rho=+0.721
- wdi_fbi_zvel_agree_meanrun_w_agree_max_abs x oir_fbi_zvel_agree_meanrun_300s rho=+0.721
- ofi_zext_fade_minus_persist_dur_150s x oir_ofi_agree_dur_w_ofi15_abs rho=-0.713
- touchconc_zext_fade_spell_150s x touchconc_zext_ofi_agree_dur rho=-0.705
- wdi_fbi_zvel_agree_meanrun_w_agree_max_abs x oir_fbi_zvel_agree_meanrun_w_oir_abs rho=+0.703
- touchconc_zext_fade_minus_persist_dur_150s x touchconc_zext_fade_60s rho=+0.701

## 死因地图

- R16A（spell age 活体时长移植，14 specs）：14 过筛 / 4 入库（零 screen 死，全部用 cum_max(ts_ms) 安全配方）。入库 4：oir_fbi_zvel_agree_spell_w_spreadz_abs（+0.1034@30s t 23.76 ret 1.50，R15 冠军 spell 载体接 spreadz 轴）、ofi_fbi_zvel_agree_spell_w_ofi_abs（t 15.07，真替换自家 meanrun 父本 ρ0.8501——spell 替换中 ρ 最低、最接近独立）、ofi_fbi spell×spreadz（t 11.46 ret 1.40）、touchconc_zext_fade_spell_150s（−0.1219 t −14.24，真替换 fade_150s 窗口形 ρ0.9298）。去重砍 10（四家族并列最多）：**premiumlevel quad spell 全族 4/4 覆灭**——R15 冤案方向本轮正式受审，经济学判死（被 premiumlevel quad/hybrid quad 库因子多方吞 ρ>0.85：该载体上 spell 与 quad 本体同质）；wdi_fbi spell 被 oir_fbi 冠军 spell 吞（oir≈wdi 代理在 spell 形上同质度更高）；quad_wdi one_odd spell 对被 dur 家族吞（黏性异议载体上 spell 无增量）；fade_spell×spreadz 被 fade_150s×spreadz 库因子吞。
- R16B（第五层成交行为透镜，14 specs）：14 过筛 / 7 入库（**本轮最富家族**，零 screen 死）。入库 7：five_one_consensus_xwin_persist_dur_w_ltns_abs（+0.1392@15s t +34.55 **本轮冠军**——large_trade_net_share 透镜真替换 agree_max 加权版 ρ0.9979：成交流透镜在 five_one 载体击败信念加权）、five_one_odd_consensus_dur_ltshare（+0.1717 t 24.40，fifth-vote-swap 换票：大单参与率替换 iopv_velocity 作第五票）、ntrades 换票（+0.1672 t 20.11）、tradegap 换票（+0.1607 t 21.64，成交空窗=沉默体制）、odd_wdi_quad_dur_ntrades_gate（t 21.91，**透镜门控形式首次活**：深簿异议 × 高频成交窗口）、fbi_lead_premiumlevel_quad_dur_x_spreadz_abs_w_ltshare_abs（−0.0558@60s t −14.97 ret 1.79，真替换第一透镜父本 ρ0.9979）、five_one_xwin_persist_dur_tradegap_gate（t 6.92 边缘）。去重砍 7：voltempo 对被 ltns 吞（ltns 主宰成交行为透镜族）、odd_wdi×ltns 被 base 家族吞、touchconc_persist×ltshare 被 touchconc_zext_ofi_agree_dur 吞、spreadz×ntrades 三重被 spreadz 父本吞、quad_wdi agree_max×ltns 被 quad_wdi 家族吞、ltnetshare 换票被 tradeimb 透镜吞（带符号净块流≈taker 失衡）。
- R16C（oir_wdi port 扩展 + fade×persist regime，14 specs）：14 过筛 / 4 入库（零 screen 死）。入库 4：wdi_fbi_zvel_agree_meanrun_w_agree_max_abs（+0.1565@15s t +31.58 全 5 horizons，真弑父替换 w_wdi_abs 版 ρ0.9160）、touchconc_zext_fade_minus_persist_dur_150s（−0.1654 t −14.90，**负 ρ regime 假设验证**：fade 与 persist 体制差值真替换 fade 单腿 ρ0.9560）、wdi_zext_fade_dur_60s（−0.1635 t −19.34，wdi fade 甜窗 60s 确认）、ofi_zext_fade_minus_persist_dur_150s（−0.0767 t −7.57 2h）。去重砍 10（并列最多）：**oir_wdi port 扩展 5/5 全灭**（spell/meanrun × w_wdi/spreadz/agree_max 全被 oir_fbi 兄弟与 oir_wdi 父本吞——port 增量一次性耗尽）；wdi_fbi_meanrun×spreadz 链式（先杀库因子 wdi_zvel_x_spread_z ρ−0.9357 后自身被 oir_wdi_spell×spreadz 杀、后者又被 oir_fbi_meanrun_spreadz 吞）；fade_gate_nopersist/persist_gate_nofade/fade×persist 乘积被 fade/persist 既有因子吞（门控分解形无增量）；ofi_zext_fade_dur_150s 被自家 regime 差值兄弟吞。
- R16D（premiumlevel 透镜扩展 + agree_max 移植，14 specs）：14 过筛 / 5 入库（零 screen 死）。入库 5：fbi_lead_premiumlevel_quad_dur_x_volregime_abs（−0.1102@15s t −31.56 4h，**真替换 R14 负号冠军 dur×w_lead ρ0.9441——premiumlevel 负号谱系第三代**：volregime 透镜击败 lead 绝对值加权）、five_one_odd_consensus_dur_premiumlevel_w_agree_max_abs（+0.1709 t 27.42，agree_max 弑父 ρ0.9900）、odd_wdi_quad_dur_w_agree_max_abs_x_spreadz_abs（+0.1541 t 21.88 ret 1.55，与 R14 冠军父本 ρ<0.85 独立共存）、touchconc_zaccel_quad_agree_max×spreadz（t 15.75 ret 1.44）、premiumdiff15_quad×spreadz（t 13.76 ret 1.46）。去重砍 9：premiumlevel_dur×tradeimb/tradesize 被 volregime 兄弟吞（三透镜中 volregime 最强）、agree_max 移植 4/6 死（hybrid_quad/sfgap/rangeposaccel/zaccel 单加权版被各自未加权父本吞——**agree_max 增量是载体相关的，非异议 quad 上不加**）、premiumlevel_quad_agree_max 被五方夹杀（含被 R16A spell 因子杀：该载体上 spell 与 agree_max 都与 quad 本体同质）、premiumdiff300×tradeimb 被父本吞、spreadz×tradeimb 双透镜被 spreadz×ltshare 兄弟吞（ltshare 赢 tradeimb 第二次）。

## 经验沉淀

- 历史首个全过轮 56/56（新 gate 第五轮）：零 screen 死——R15 的两条补救（DSL 禁区 cum_sum().over(内联窗口表达式)、smoke 非常数面板检查）生效，零实现 bug 死且零经济死。但过筛率↑≠入库↑：去重砍 99 events 创新时代新高（R15 为 65），入库 20 < R15 的 35——399 因子库对四个方向形成强吸附墙。**轮次模式转变：过筛易、去重难**，未来轮的产出瓶颈在信息正交性而非因子质量。
- 本轮头号发现：**成交行为透镜矿脉爆发**（R16B 7 入库本轮最富）：large_trade_net_share 成新透镜王（冠军 t +34.55 且 ρ0.9979 弑杀 agree_max 版）；fifth-vote-swap 换票宇宙 4 中 3（ltshare +0.1717/ntrades +0.1672/tradegap +0.1607；ltnetshare≈tradeimb 被吞）；透镜门控形式首次活（ntrades_gate t 21.91）。**加权等级改写**：five_one xwin persist 载体上 成交流透镜 > agree_max 信念 > consensus_mean；但 agree_max 在异议 quad 载体仍赢（wdi_fbi ρ0.9160、five_one_odd_premiumlevel ρ0.9900 双弑父）——透镜与信念加权的强弱序是载体相关的。ltns 与 ltshare 同族不互相吞（带符号净流 vs 无符号参与率各携带增量）、ltshare 两次击败 tradeimb。
- **负 ρ regime 假设验证成功**：touchconc_zext_fade_minus_persist_dur_150s（−0.1654 t −14.90）真替换 fade 单腿（ρ0.9560）——fade 与 persist 的体制差值比任一单侧携带更强信息；ofi 版也入库；乘积形与门控分解形反死（被既有因子吞）。R15 watchlist 首批负 ρ 对（−0.822）直接转化为真替换。**负 ρ 对是下一代因子的路标**：本轮 chain 记录再现两条 ρ −0.93 强负对（wdi_zvel_x_spread_z、fade_dur_150s），watchlist 负对数量在增加。
- spell age 谱系分化续集：ofi_fbi spell 真替换自家 meanrun 父本（ρ0.8501——所有 spell 替换中 ρ 最低：**base 记忆性越弱，spell 形与 meanrun 的分化越大**，与 R15 定律互为镜像验证）；fade_spell 替换 fade 窗口形（ρ0.9298）；oir_fbi spell×spreadz ret 1.50。但 spell 形增量有载体选择性：premiumlevel quad spell 4/4 全灭、quad_wdi one_odd spell 对被 dur 吞——黏性/异议载体上 spell≈既有统计。**R15 polars 陷阱冤案方向（premiumlevel quad spell）本轮正式受审获双重死亡判决**：即使当时配方正确也躲不过去重。
- oir_wdi port 矿脉耗尽：扩展候选 5/5 全灭（被 oir_fbi 兄弟与 oir_wdi 父本吞 ρ≥0.85）——R15 的 port 增量（wdi≈oir 代理的新信息）是一次性的；可见 book 对（oir/wdi）在 spell/meanrun × 加权组合空间已收敛到 oir_fbi 主线与 oir_wdi 父本本身。wdi_fbi agree_max 弑父是 R16C 仅有的真替换之一。**port 类方向的生命周期短**：一次替换后饱和，不应连续两轮深挖同一 port。
- premiumlevel 负号谱系第三代替换：dur×w_lead（R14 冠军 −0.1177 t −25.89）→ dur×volregime（−0.1102 t −31.56，ρ0.9441）——volregime 透镜击败 lead 绝对值加权；tradeimb/tradesize 兄弟被 volregime 吞（该载体三透镜排序：volregime > tradeimb≈tradesize）。premiumlevel_dur×spreadz×ltshare ret 1.79 延续 spreadz 系 OOS 增强定律（本轮 ret>1.4 共 7 个：spreadz/透镜复合加权全活）。agree_max 移植清点：异议/超级多数载体活（3 弑父级），非异议 quad 载体单加权全死——**agree_max 只给有异议结构的载体**。
- 去重账本：99 kill events = 70 new-side（27 new-vs-new 19 唯一 + 43 new-对库 30 唯一；并集 36 唯一新因子被砍 = 56−20 ✓）+ 29 对库记录（8 真替换 [2 透镜弑父 + 2 agree_max 弑父 + 2 spell 代际升级 + 1 regime 替换 + 1 volregime 替换] + 6 链式 + 15 复杀）。真替换 8（轮次纪录保持者仍是 R14 的 10）。复杀 15（R15 为 19，仍高：fbi_lead dur/ts_agree 残影持续被新轮打）。watchlist 47 → 31：top 对 wdi_zext_fade_dur_60s × wdi_zext_fade_60s ρ0.849（老 R14 因子进入替换射程）、odd_wdi agree_max×spreadz × div_z_spread_z ρ−0.833、新入库因子三对负 ρ（−0.763/−0.760/−0.756）。
- R17 种子：活面 = 成交行为透镜继续深挖（ltns/ltshare 移植 odd_wdi/touchconc/premiumlevel 其他载体、透镜×agree_max 双加权组合、剩余未用成交列）、负 ρ regime 差值模板推广（fade_minus_persist 移植 wdi/premium base、寻找其他 persist vs transient 对立结构对）、volregime 透镜移植其他负号 dur 谱系、spell age 移植弱记忆 base（ofi_fbi 谱系继续）、透镜×spreadz 双条件 ret>1 谱系扩展。死向回避：oir_wdi port 扩展（已耗尽）、premiumlevel quad spell（陷阱+去重双死）、黏性载体 spell 形（five_one/quad_wdi one_odd）、非异议载体 agree_max 单加权、voltempo/ltnetshare（被 ltns 吞）、xwin persist flow-lead 载体、term_structure duration base、premiumlevel dur 非 300s 窗口、wdi fade 150s。

## 归档

- library/candidates.json 键 `iter003_round16`；scratch-iter003/：round16_admitted_detail.json、round16_deathmap.json、本报告。服务器副本 /data/factor_lzt/prod/iterations/iter003_round16/。
