# iter-003 第18轮评估报告（588000，59 列宽表持续迭代）

日期：2026-08-11　批次：iter003_round18
前置：库 444；本轮按经验定向挖 4 个方向。

## 一句话结果

56 个候选 → eval-v2 门槛过 54 → 对 444 因子库 pooled Spearman 去重砍 77 → **入库 25，库总计 469**。

## 批次构成

| 组 | 个数 | 过筛 | 入库 |
|---|---|---|---|
| R18A | 14 | 14 | 3 |
| R18B | 14 | 13 | 6 |
| R18C | 14 | 14 | 12 |
| R18D | 14 | 13 | 4 |

## 入库因子（按最强 OOS |t| 排序）

| 因子 | 含义 | 过几个h | 最强 OOS IC（t） | 面板\|ρ\| |
|---|---|---|---|---|
| wdi_fbi_zvel_agree_meanrun_w_ltshare_abs | Trade-participation lens on the wdi x fb… | 4 | 15s +0.1268（+30.28） | 0.247 |
| wdi_zext_fade_dur_60s_w_ltshare_abs_ntrades_gate | Tempo-gated watchlist strike on the dept… | 3 | 15s -0.0953（-23.18） | 0.283 |
| oir_fbi_zvel_agree_meanrun_x_volregime_abs | First volregime lens on the oir_fbi mean… | 4 | 30s +0.0891（+22.19） | 0.256 |
| wdi_zext_fade_dur_60s_w_ltshare_abs_x_volregime_abs | King axis on the participation-weighted … | 3 | 15s -0.1675（-21.84） | 0.57 |
| five_one_odd_consensus_dur_volregime_w_agree_max_abs | Belief-weighting law port onto the volat… | 2 | 15s +0.1679（+21.55） | 0.52 |
| touchconc_zext_fade_minus_persist_dur_60s_w_ltns_abs | Block-flow-footprint conviction on the C… | 2 | 15s -0.1421（-21.53） | 0.333 |
| odd_wdi_quad_dur_volregime_gate | Volregime as GATE on the deep odd-man ca… | 3 | 15s +0.1386（+19.09） | 0.438 |
| five_one_odd_consensus_dur_ltshare_ntrades_gate | Participation-lens dissent read through … | 3 | 15s +0.1190（+19.09） | 0.321 |
| five_one_consensus_xwin_persist_dur_ltns_gate | Supermajority persisting through stretch… | 2 | 15s +0.0836（+18.79） | 0.235 |
| fbi_lead_premiumlevel_quad_dur_ltns_gate | Backed-extension exhaustion gated on the… | 3 | 15s -0.0705（-18.51） | 0.202 |
| touchconc_zext_fade_minus_persist_dur_300s_w_ltns_abs | Block-flow-footprint conviction on the L… | 2 | 15s -0.1716（-18.35） | 0.659 |
| odd_wdi_quad_dur_ltshare_gate | Deep-dissent conviction under institutio… | 2 | 15s +0.1129（+18.09） | 0.365 |
| five_one_consensus_xwin_persist_dur_ltshare_gate | Supermajority persisting through the ins… | 2 | 15s +0.0818（+18.03） | 0.236 |
| wdi_fbi_zvel_agree_meanrun_ltns_gate_x_spreadz_abs | Gate + ret-axis double condition on the … | 3 | 15s +0.0812（+17.78） | 0.164 |
| touchconc_zext_ofi_agree_dur_ntrades_gate | Flow-validated extremity read through th… | 2 | 15s +0.1352（+17.05） | 0.471 |
| oir_fbi_zvel_agree_meanrun_ltshare_gate | Touch-vs-reserve coherence runs gated on… | 3 | 15s +0.0836（+16.62） | 0.184 |
| wdi_zext_fade_minus_persist_dur_60s_w_ltshare_abs | Participation-weighted depth regime bala… | 3 | 15s -0.1403（-16.09） | 0.304 |
| odd_wdi_quad_dur_ltns_gate | Deep-dissent conviction while institutio… | 3 | 15s +0.1176（+13.66） | 0.385 |
| wdi_zext_fade_dur_60s_tradegap_gate | Depth unwinding during tape silence: the… | 3 | 60s -0.0372（-13.44） | 0.182 |
| fbi_lead_premiumlevel_quad_dur_ltshare_gate | Backed-extension exhaustion gated on ins… | 3 | 60s -0.0385（-13.41） | 0.176 |
| ofi_fbi_zvel_ts_agree_spell_w_ltshare_abs | Trade-participation lens on the timescal… | 3 | 30s +0.0722（+12.18） | 0.09 |
| ofi_fbi_zvel_agree_spell_w_ltns_abs_x_spreadz_abs | Spell age x block-flow lens x ret axis o… | 3 | 15s +0.0731（+11.94） | 0.047 |
| odd_wdi_quad_dur_tradegap_gate | Deep-dissent conviction read through the… | 3 | 60s +0.0370（+11.46） | 0.176 |
| fbi_lead_premiumlevel_quad_dur_x_spreadz_abs_volregime_gate | Volregime as GATE on the spreadz-crossed… | 2 | 15s -0.0696（-9.85） | 0.179 |
| ofi_fbi_zvel_agree_meanrun_ltshare_gate | Executed-flow-vs-reserve coherence runs … | 1 | 30s +0.0301（+5.88） | 0.036 |

## 去重

砍 77 个：

- **five_one_consensus_xwin_persist_dur_x_volregime_abs_x_spreadz_abs**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=23.00 (3h)
- **five_one_odd_consensus_dur_premiumlevel_w_agree_max_abs_x_spreadz_abs**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=24.39 (3h)
- **five_one_consensus_xwin_persist_dur_w_agree_max_abs_x_volregime_abs**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=36.46 (3h)
- **five_one_consensus_xwin_persist_dur_x_volregime_abs_w_ltns_abs**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=37.20 (3h)
- **five_one_consensus_xwin_persist_dur_x_volregime_abs_w_ltshare_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=35.83 (3h)
- **five_one_consensus_xwin_persist_dur_w_agree_max_abs_x_volregime_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=36.46 (3h)
- **ofi_fbi_zvel_agree_spell_w_spreadz_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=11.46 (3h)
- **five_one_consensus_xwin_persist_dur_x_volregime_abs_w_ltshare_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=35.83 (3h)
- **five_one_consensus_xwin_persist_dur_x_volregime_abs_w_ltshare_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=35.83 (3h)
- **fbi_lead_premiumlevel_quad_dur_x_volregime_abs_x_spreadz_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-11.37 (3h)
- **five_one_odd_consensus_dur_premiumlevel_w_volregime_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=24.79 (2h)
- **touchconc_zext_ofi_agree_dur_x_spreadz_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.53 (4h)
- **fbi_lead_premiumlevel_quad_dur_x_volregime_abs_x_spreadz_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-11.37 (3h)
- **oir_fbi_zvel_agree_meanrun_x_volregime_abs_x_spreadz_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=21.32 (3h)
- **five_one_consensus_xwin_persist_dur_w_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=34.55 (3h)
- **five_one_consensus_xwin_persist_dur_w_agree_max_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=32.61 (3h)
- **five_one_consensus_xwin_persist_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=31.38 (3h)
- **five_one_consensus_xwin_persist_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=31.38 (3h)
- **five_one_consensus_xwin_persist_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=31.38 (3h)
- **five_one_consensus_xwin_persist_dur_w_agree_max_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=32.61 (3h)
- **five_one_consensus_xwin_persist_dur_w_agree_max_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=32.61 (3h)
- **five_one_consensus_xwin_persist_dur_w_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=34.55 (3h)
- **five_one_consensus_xwin_persist_dur_w_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=34.55 (3h)
- **five_one_odd_consensus_dur_volregime**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=20.22 (2h)
- **ofi_fbi_zvel_ts_agree_spell_w_ofi_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=12.00 (3h)
- **ofi_fbi_zvel_ts_agree_spell_w_ofi_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=12.00 (3h)
- **ofi_fbi_zvel_ts_agree_spell_w_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=12.05 (3h)
- **five_one_odd_consensus_dur_premiumlevel_w_agree_max_abs_x_volregime_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=25.63 (2h)
- **five_one_odd_consensus_dur_premiumlevel_w_volregime_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=24.79 (2h)
- **five_one_odd_consensus_dur_premiumlevel**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=25.01 (2h)
- **odd_wdi_quad_dur_w_agree_max_abs_x_volregime_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=25.80 (2h)
- **wdi_zext_fade_dur_60s_w_ltshare_abs_x_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-19.44 (3h)
- **five_one_odd_consensus_dur_premiumlevel_w_volregime_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=24.79 (2h)
- **touchconc_zext_fade_150s_x_spreadz_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-12.70 (3h)
- **wdi_zext_fade_dur_60s_w_ltshare_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-21.27 (3h)
- **odd_wdi_quad_dur_w_odd_wdi_abs_x_volregime_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=26.55 (3h)
- **touchconc_zext_fade_dur_150s_ntrades_gate**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-16.60 (2h)
- **wdi_fbi_zvel_agree_meanrun_x_volregime_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.87 (4h)
- **touchconc_zext_fade_minus_persist_dur_60s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-19.57 (2h)
- **touchconc_zext_fade_dur_150s_ltns_gate**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-16.46 (2h)
- **touchconc_zext_ofi_agree_dur_w_ltshare_abs_x_ntrades_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=22.65 (2h)
- **wdi_zext_fade_minus_persist_dur_60s_w_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-14.00 (2h)
- **touchconc_zext_ofi_agree_dur_w_volregime_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=18.35 (2h)
- **touchconc_zext_fade_minus_persist_dur_150s_w_ltns_abs_x_spreadz_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-14.37 (3h)
- **touchconc_zext_fade_minus_persist_dur_150s_w_ltns_abs_x_spreadz_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-14.37 (3h)
- **wdi_zext_fade_minus_persist_dur_60s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-14.64 (3h)
- **wdi_zext_fade_dur_60s_w_ltshare_abs_x_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-19.44 (3h)
- **ofi_zext_fade_minus_persist_dur_60s_w_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-5.65 (2h)
- **touchconc_zext_fade_150s_x_spreadz_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-12.70 (3h)
- **odd_wdi_quad_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=20.62 (2h)
- **touchconc_zext_ofi_agree_dur_w_ltshare_abs_x_volregime_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=20.67 (2h)
- **wdi_zext_fade_dur_60s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-19.34 (3h)
- **wdi_fbi_zvel_agree_meanrun_x_volregime_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.87 (4h)
- **odd_wdi_quad_dur_w_agree_max_abs_x_volregime_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=25.80 (2h)
- **odd_wdi_quad_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=20.62 (2h)
- **wdi_zext_fade_dur_60s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-19.34 (3h)
- **wdi_zext_fade_dur_60s_w_ltshare_abs_x_spreadz_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-18.24 (4h)
- **wdi_fbi_zvel_agree_meanrun_x_volregime_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.87 (4h)
- **wdi_zext_fade_minus_persist_dur_60s_w_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-14.00 (2h)
- **wdi_fbi_zvel_agree_meanrun_x_volregime_abs_w_ltshare_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=24.35 (4h)
- **wdi_fbi_zvel_agree_meanrun_x_volregime_abs_w_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=18.49 (4h)
- **five_one_odd_consensus_dur_ltns_w_agree_max_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=27.49 (2h)
- **touchconc_zext_ofi_agree_dur_w_ltshare_abs_x_volregime_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=20.67 (2h)
- **touchconc_zext_ofi_agree_dur_w_volregime_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=18.35 (2h)
- **wdi_fbi_zvel_agree_meanrun_x_volregime_abs_w_ltshare_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=24.35 (4h)
- **wdi_fbi_zvel_agree_meanrun_x_volregime_abs_w_agree_max_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=24.66 (5h)
- **touchconc_zext_ofi_agree_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=21.58 (2h)
- **wdi_fbi_zvel_agree_meanrun_x_volregime_abs_w_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=18.49 (4h)
- **touchconc_zext_ofi_agree_dur_w_volregime_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=18.35 (2h)
- **touchconc_zext_ofi_agree_dur_w_ltshare_abs_x_volregime_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=20.67 (2h)
- **touchconc_zext_persist_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=18.62 (2h)
- **wdi_fbi_zvel_agree_spell_w_volregime_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=25.88 (4h)
- **touchconc_zext_ofi_agree_dur_w_volregime_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=18.35 (2h)
- **touchconc_zext_fade_minus_persist_dur_150s_w_ltns_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-17.20 (3h)
- **touchconc_zext_fade_minus_persist_dur_300s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-15.40 (2h)
- **touchconc_zext_fade_minus_persist_dur_300s_w_ltshare_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-19.50 (2h)
- **touchconc_zext_fade_minus_persist_dur_300s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-15.40 (2h)

观察名单（0.70–0.85，记账不砍）：
- oir_fbi_zvel_agree_meanrun_x_volregime_abs x oir_fbi_zvel_agree_meanrun_300s rho=+0.846
- wdi_zext_fade_dur_60s_w_ltshare_abs_ntrades_gate x odd_wdi_quad_dur_ntrades_gate rho=-0.841
- wdi_zext_fade_dur_60s_w_ltshare_abs_x_volregime_abs x wdi_zext_fade_60s rho=+0.820
- ofi_fbi_zvel_ts_agree_spell_w_ltshare_abs x ofi_fbi_zvel_agree_spell_w_ofi_abs rho=+0.818
- wdi_fbi_zvel_agree_meanrun_w_ltshare_abs x wdi_fbi_zvel_agree_meanrun_w_agree_max_abs rho=+0.812
- odd_wdi_quad_dur_tradegap_gate x wdi_zext_fade_dur_60s_tradegap_gate rho=-0.799
- oir_fbi_zvel_agree_meanrun_x_volregime_abs x oir_fbi_zvel_agree_meanrun_w_oir_abs rho=+0.798
- wdi_fbi_zvel_agree_meanrun_w_ltshare_abs x wdi_fbi_zvel_agree_meanrun_w_wdi_abs rho=+0.798
- ofi_fbi_zvel_ts_agree_spell_w_ltshare_abs x ofi_fbi_zvel_agree_spell_w_ltns_abs rho=+0.794
- oir_fbi_zvel_agree_meanrun_x_volregime_abs x oir_wdi_zvel_agree_meanrun_w_oir_abs rho=+0.793
- wdi_fbi_zvel_agree_meanrun_w_ltshare_abs x wdi_fbi_zvel_agree_meanrun_x_volregime_abs rho=+0.789
- oir_fbi_zvel_agree_meanrun_x_volregime_abs x wdi_fbi_zvel_agree_meanrun_x_volregime_abs rho=+0.786
- touchconc_zext_fade_minus_persist_dur_300s_w_ltns_abs x touchconc_zext_ofi_agree_dur_ltns_gate rho=-0.783
- oir_fbi_zvel_agree_meanrun_x_volregime_abs x oir_fbi_zvel_resolved_dur rho=+0.780
- wdi_zext_fade_minus_persist_dur_60s_w_ltshare_abs x wdi_zext_fade_dur_60s_w_ltshare_abs rho=+0.774
- touchconc_zext_fade_minus_persist_dur_300s_w_ltns_abs x touchconc_zext_fade_dur_150s rho=+0.770
- wdi_zext_fade_minus_persist_dur_60s_w_ltshare_abs x wdi_zext_fade_dur_60s rho=+0.766
- touchconc_zext_fade_minus_persist_dur_300s_w_ltns_abs x touchconc_zext_fade_minus_persist_dur_150s rho=+0.753
- wdi_zext_fade_dur_60s_w_ltshare_abs_x_volregime_abs x odd_wdi_quad_dur rho=-0.749
- fbi_lead_premiumlevel_quad_dur_x_spreadz_abs_volregime_gate x fbi_lead_premiumlevel_quad_dur_x_spreadz_abs rho=+0.745
- fbi_lead_premiumlevel_quad_dur_x_spreadz_abs_volregime_gate x fbi_lead_premiumlevel_quad_dur_x_spreadz_abs_w_ltshare_abs rho=+0.745
- wdi_zext_fade_minus_persist_dur_60s_w_ltshare_abs x wdi_zext_fade_dur_60s_w_ltshare_abs_x_volregime_abs rho=+0.739
- oir_fbi_zvel_agree_meanrun_x_volregime_abs x oir_vel_accel_div_15s rho=+0.739
- oir_fbi_zvel_agree_meanrun_x_volregime_abs x oir_vel_jerk_div_15s rho=+0.738
- touchconc_zext_fade_minus_persist_dur_300s_w_ltns_abs x touchconc_zext_fade_150s rho=+0.738
- wdi_zext_fade_dur_60s_w_ltshare_abs_x_volregime_abs x odd_wdi_quad_dur_w_odd_wdi_abs rho=-0.736
- touchconc_zext_fade_minus_persist_dur_300s_w_ltns_abs x touchconc_zext_fade_60s rho=+0.734
- five_one_consensus_xwin_persist_dur_ltns_gate x five_one_odd_consensus_dur_ltns_gate rho=+0.733
- wdi_fbi_zvel_agree_meanrun_w_ltshare_abs x wdi_zvel_extreme_15s rho=+0.732
- oir_fbi_zvel_agree_meanrun_x_volregime_abs x oir_fbi_zvel_mismatch_dur_w_oir_abs rho=+0.729
- odd_wdi_quad_dur_volregime_gate x odd_wdi_quad_dur rho=+0.722
- wdi_zext_fade_dur_60s_w_ltshare_abs_x_volregime_abs x wdi_zext_fade_minus_persist_dur_60s rho=+0.721
- touchconc_zext_fade_minus_persist_dur_300s_w_ltns_abs x touchconc_zext_ofi_agree_dur_w_ltshare_abs rho=-0.717
- odd_wdi_quad_dur_volregime_gate x odd_wdi_quad_dur_w_odd_wdi_abs rho=+0.709

## 死因地图

| 组/模式 | 个数 | 因子 |
|---|---|---|
| R18B/is_dead | 1 | touchconc_zext_extreme_minus_quiet_dur_150s |
| R18D/is_dead | 1 | touchconc_ofi_agree_minus_fade_dur |

- R18A（volregime 透镜继续移植，14 specs）：14 过筛 / 3 入库（零 screen 死）。入库 3：oir_fbi_zvel_agree_meanrun_x_volregime_abs（+0.0891@30s t +22.19 4h——oir_fbi meanrun 载体首次 volregime 激活）、odd_wdi_quad_dur_volregime_gate（+0.1386 t +19.09——volregime 门控在 odd_wdi 载体激活）、fbi_lead_premiumlevel_quad_dur_x_spreadz_abs_volregime_gate（−0.0696 t −9.85 ret 1.70——premiumlevel quad 载体 volregime 门控激活，负号）。去重砍 11（本轮被砍最重家族）：王载体 ×volregime×spreadz 第三腿被 x_spreadz 单条件库因子吞（volregime 第三腿冗余）、王载体 w_ltns 双加权被王本身吞、five_one_odd premiumlevel volregime 3 兄弟被 premiumlevel 父本 + agree_max 家族吞（premiumlevel 载体已饱和）、wdi_fbi meanrun volregime 双加权 2 兄弟被 R18B ltshare/agree_max 版吞、touchconc ofi_agree volregime 2 兄弟被父本 + ltshare 家族吞（volregime 在 touchconc 载体无增量——延续 R17）、oir_fbi volregime×spreadz 被库 w_spreadz 吞（单条件已吸收增量）、wdi_fbi spell×volregime 被 oir_fbi spell 库因子吞（wdi≈oir 同源定律）。
- R18B（watchlist 定向打击 + regime 差值加深，14 specs）：13 过筛 / 6 入库（1 screen 死）。入库 6：wdi_fbi_zvel_agree_meanrun_w_ltshare_abs（+0.1268@15s t **+30.28 本轮冠军** 4h——brief 偏差替补变体加冕：原 pair-4 槽位名已存在，替补的 ltshare 版同时砍掉 R18A 两个 volregime 双加权兄弟）、wdi_zext_fade_dur_60s_w_ltshare_abs_ntrades_gate（−0.0953 t −23.18——watchlist 定向第二代：R17 命中因子加 ntrades 门）、touchconc_zext_fade_minus_persist_dur_60s_w_ltns_abs（−0.1421 t −21.53 **ret 1.75 全项目新纪录**，ρ0.9579 真替换单腿父本）、touchconc_zext_fade_minus_persist_dur_300s_w_ltns_abs（−0.1716 t −18.35，双替换：ρ0.8614 窗口替换 150s ltns 版 + ρ0.8577 替换 300s 单腿）、wdi_zext_fade_minus_persist_dur_60s_w_ltshare_abs（−0.1403 t −16.09 ret 1.51，ρ0.9488 替换单腿）、ofi_fbi_zvel_ts_agree_spell_w_ltshare_abs（+0.0722@30s t +12.18，ρ0.9803 替换同门 w_ofi 版）。screen 死 1：touchconc_zext_extreme_minus_quiet_dur_150s（is_dead——新『极端 vs 平静』成交强度对立对差值无残差，差值模板第三个实证边界）。去重砍 7：ofi_fbi spell ltns 版被 ltshare 版吞（spell 载体 ltshare>ltns）、wdi_fade ltshare×spreadz 被 odd_wdi agree_max×spreadz 跨载体吞、wdi_fbi volregime×agree_max 双加权被库 agree_max 单加权吞（双加权饱和定律再现）、wdi regime 差值 ltns 版被 ltshare 版吞、touchconc regime 差值 300s ltshare 版被 ofi_agree ltshare 跨载体吞、150s ltns×spreadz 被 ofi_agree×spreadz 家族跨载体吞、ofi regime 差值 ltns 版被未加权父本吞（ofi 载体 ltns 无增量）。
- R18C（透镜门控扩展，14 specs）：14 过筛 / **12 入库（本轮最富家族，入库率 85.7% 创纪录）**。入库 12：five_one_odd_consensus_dur_ltshare_ntrades_gate（t +19.09）、five_one_consensus_xwin_persist_dur_ltns_gate（t +18.79——**王载体首次门控激活**）、five_one_consensus_xwin_persist_dur_ltshare_gate（t +18.03）、fbi_lead_premiumlevel_quad_dur_ltns_gate（−0.0705 t −18.51——premiumlevel 载体首次门控，负号）、odd_wdi_quad_dur_ltshare_gate（t +18.09）、touchconc_zext_ofi_agree_dur_ntrades_gate（t +17.05）、oir_fbi_zvel_agree_meanrun_ltshare_gate（t +16.62）、odd_wdi_quad_dur_ltns_gate（t +13.66）、wdi_zext_fade_dur_60s_tradegap_gate（−0.0372@60s t −13.44）、fbi_lead_premiumlevel_quad_dur_ltshare_gate（−0.0385@60s t −13.41）、odd_wdi_quad_dur_tradegap_gate（+0.0370@60s t +11.46）、ofi_fbi_zvel_agree_meanrun_ltshare_gate（+0.0301@30s t +5.88 边缘 1h）。去重砍 2：touchconc fade 150s 双门控被 ofi_agree 门控吞（touchconc fade 载体 R17 已被 ofi_agree 载体替换，门控跟随载体迁移）。
- R18D（agree_max 加深 + 负 ρ 跟进 + 王载体第三轴，14 specs）：13 过筛 / 4 入库（1 screen 死）。入库 4：wdi_zext_fade_dur_60s_w_ltshare_abs_x_volregime_abs（−0.1675@15s t −21.84——**watchlist 命中因子第三代升级**：ρ0.9674 替换 R17 watchlist 命中因子本身，volregime 第二腿）、five_one_odd_consensus_dur_volregime_w_agree_max_abs（+0.1679 t +21.55，ρ0.9891 弑父替换库内 volregime 单加权版——agree_max 定律第五载体复现）、wdi_fbi_zvel_agree_meanrun_ltns_gate_x_spreadz_abs（+0.0812 t +17.78 ret 1.40——门控形式扩展双条件）、ofi_fbi_zvel_agree_spell_w_ltns_abs_x_spreadz_abs（+0.0731 t +11.94 ret 1.41，ρ0.9987 高位带替换 w_spreadz 单条件版）。screen 死 1：touchconc_ofi_agree_minus_fade_dur（is_dead——ofi_agree 减 fade 同源衰减系差值无残差）。去重砍 9：touchconc ofi_agree ltshare×ntrades 双透镜被 ltshare 单加权父本吞、王载体 w_ltshare×volregime / w_agree_max×volregime 3 兄弟被王本身与 ltns 版吞（王载体双加权已饱和）、odd_wdi agree_max×volregime 与自加权×volregime 2 兄弟被 odd_wdi 自加权父本吞（odd_wdi 自信念定律再现）、wdi_fade ltshare×ltns 被 ltshare 父本 + volregime 版双杀、five_one_odd premiumlevel agree_max×spreadz 被 premiumlevel×spreadz 库因子吞、five_one_odd ltns×agree_max 被 tradeimb 库因子吞、touchconc ofi_agree×spreadz 被 ltshare×spreadz 版吞（ltshare 定律）。

## 经验沉淀

- **门控形式是本轮最大赢家**：R18C 14 specs 入库 12（入库率 85.7% 创单家族纪录），7 个从未门控的载体首试全活——王载体 ltns/ltshare 双门激活（t +18.79/+18.03）、premiumlevel quad 首次门控（负号 t −18.51）、odd_wdi 三门全活、meanrun 双载体 ltshare 门、wdi_fade tradegap 门（60s 边缘）。门控（乘性零化）已从『单载体探针』变成『泛化增量』：任何有交互潜力的载体都能靠门控获得独立的过闸信号。**门控 vs 双加权不对称定律固化**：本轮双加权 0 入库（王载体/odd_wdi/wdi_fbi 全灭），门控 12+3 入库。
- **regime 差值谱系『加权升级』丰收**：8 真替换中 4 个是 fade_minus_persist 家族的加权/窗口升级（touchconc 60s ltns 版 ρ0.9579、300s ltns 版 ρ0.8577 双替换 + 窗口替换 150s→300s ρ0.8614、wdi 60s ltshare 版 ρ0.9488）。touchconc 60s ltns 版 ret **1.75 创全项目新纪录**（OOS 大幅强于 IS）。边界定律补全：差值模板活面（fade vs persist）的加深方式是加权与窗口延展，**不是新对立对**——本轮两个新对立对探针全死（extreme vs quiet、ofi_agree vs fade，均 is_dead）。
- **watchlist 定向打击三代演化**：R17 首次命中（wdi_fade ltshare 版 ρ0.9468）→ 本轮第二代门控变体 t −23.18 + 第三代 volregime 第二腿版 ρ0.9674 **替换掉第一代命中因子本身**——一个 watchlist 对两轮产出 3 个入库因子。wdi_fade ltshare_x_volregime 又与祖父 wdi_zext_fade_60s 挂 ρ0.820 watchlist（第四代种子）。**watchlist 已验证为替换因子的直接种子库**。
- **agree_max 弑父定律跨载体稳定但作用域有限**：five_one_odd volregime 载体 w_agree_max ρ0.9891 弑父（fifth-vote-swap 定律在第五个载体复现：odd 共识载体上 agree_max > 透镜）。对照：王载体 / odd_wdi 载体上 agree_max 双加权全灭（被单加权父本吞）——**agree_max 的弑父区间限定在 five_one_odd 共识载体**，其他载体的信念增量已被自加权/单加权吸收。
- **ltshare > ltns 定律继续扩张**：ofi_fbi spell 载体 ρ0.9803 替换 w_ofi 版、wdi regime 差值载体 ltns 版被 ltshare 版吞、touchconc 家族延续 ltshare。wdi_fbi meanrun 载体 ltshare 版加冕本轮冠军（t +30.28）。**成交流两透镜等级：ltshare 在几乎所有载体胜出**，ltns 仅存于负号 regime 差值载体（touchconc/wdi 60s 加权活）。
- **跨载体吞并成为去重主形态**：30 new-by-lib 事件创新高——regime 差值载体被 ofi_agree 载体吞、wdi_fade 被 odd_wdi 吞、touchconc fade 门控跟随载体迁移被 ofi_agree 门控吞。库密度升高后『载体同源 + 形式相同』越来越容易撞库：**新因子需要载体 × 形式 × 加权三重差异化才有生存空间**（本轮入库 25 个全部至少有一维全新：新门控形式 / 新窗口 / 新第二腿）。
- 高位带替换与负对动态：ofi_fbi agree_spell ltns×spreadz ρ0.9987 替换 w_spreadz 单条件版（0.85-0.999 带高 t 胜）。本轮**无负 ρ 真替换**（R15-R17 连续三轮纪录中断），但 watchlist 负对仍在产生（ntrades_gate 对 ρ−0.841、tradegap_gate 对 ρ−0.799）。ret>1 因子 6 个：regime 差值 ltns 版 ret 1.75/1.51 + 门控×spreadz ret 1.70/1.40/1.41 领衔。
- **R19 种子**：活面 = 门控形式补齐剩余载体组合（premiumlevel/touchconc 载体 ntrades/tradegap 门，注意撞库风险）、regime 差值谱系 ltshare 窗口系列（wdi 60s ltshare 版的 150s/300s 窗口）、watchlist ρ0.82-0.85 五对定向（oir_fbi volregime×300s ρ0.846、wdi_fade 第四代 ρ0.820、ofi_fbi spell ltshare×ofi ρ0.818、wdi_fbi ltshare×agree_max ρ0.812、ntrades_gate 负对 ρ−0.841）、冠军 wdi_fbi meanrun ltshare 版的门控/双条件扩展、volregime_gate 载体第二腿（odd_wdi 门控已活）。死向回避：新对立对差值探针、volregime 双加权（王/wdi_fbi/odd_wdi 载体全灭）、touchconc fade 载体门控（已整体被 ofi_agree 载体替换）、premiumlevel ltns 透镜、ofi 载体 ltns 加权。

## 归档

- library/candidates.json 键 `iter003_round18`；scratch-iter003/：round18_admitted_detail.json、round18_deathmap.json、本报告。服务器副本 /data/factor_lzt/prod/iterations/iter003_round18/。
