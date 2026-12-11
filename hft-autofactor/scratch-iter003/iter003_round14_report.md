# iter-003 第14轮评估报告（588000，59 列宽表持续迭代）

日期：2026-08-11　批次：iter003_round14
前置：库 331；本轮按经验定向挖 4 个方向。

## 一句话结果

56 个候选 → eval-v2 门槛过 51 → 对 331 因子库 pooled Spearman 去重砍 48 → **入库 33，库总计 364**。

## 批次构成

| 组 | 个数 | 过筛 | 入库 |
|---|---|---|---|
| R14A | 14 | 13 | 8 |
| R14B | 14 | 12 | 11 |
| R14C | 14 | 13 | 7 |
| R14D | 14 | 13 | 7 |

## 入库因子（按最强 OOS |t| 排序）

| 因子 | 含义 | 过几个h | 最强 OOS IC（t） | 面板\|ρ\| |
|---|---|---|---|---|
| oir_fbi_zvel_agree_meanrun_w_oir_abs | Belief-weighted episode quality of two-l… | 3 | 15s +0.1535（+31.45） | 0.369 |
| five_one_consensus_xwin_persist_dur | Cross-window persistent five-layer super… | 3 | 15s +0.1383（+31.38） | 0.374 |
| five_one_odd_consensus_dur_w_agree_max_abs | Conviction-concentrated five-layer super… | 2 | 15s +0.1530（+31.04） | 0.462 |
| fbi_lead_term_accel_hybrid_x_oir_x_ofi_x_rangeposvel_quad | Anchor leg on the kinematic hybrid base:… | 2 | 15s +0.1089（+30.89） | 0.319 |
| five_one_odd_consensus_dur_w_consensus_mean_abs_x_spreadz_abs | Double conviction on the five-layer carr… | 3 | 15s +0.1297（+30.85） | 0.292 |
| odd_wdi_quad_dur_w_odd_wdi_abs | Minority conviction on the deep odd-man … | 3 | 15s +0.2064（+27.47） | 0.631 |
| fbi_lead_premiumlevel_quad_dur_w_lead_abs | Sustained backed-extension of a stretche… | 4 | 15s -0.1177（-25.89） | 0.337 |
| five_one_odd_consensus_dur_premiumlevel | Alternative fifth lens -- gap LEVEL: the… | 2 | 15s +0.1639（+25.01） | 0.485 |
| fbi_lead30_quad_dur_w_lead_abs | Sustained slow-lag lead coherence, durat… | 4 | 15s -0.1412（-23.56） | 0.349 |
| fbi_lead30_x_oir_x_ofi_x_rangeposvel30_quad | Double-slow propagation cell: the 30s-la… | 2 | 15s +0.0869（+23.12） | 0.27 |
| fbi_lead_term_structure_x_oir_x_ofi_x_rangeposvel_quad_w_spreadz_abs | Liquidity-state conviction on the round-… | 3 | 15s +0.1002（+22.80） | 0.192 |
| fbi_lead_x_oir_x_ofi_x_rangepremiumvel_hybrid_quad | Hybrid anchor-plus-arbitrage fourth leg … | 2 | 15s +0.0985（+22.03） | 0.298 |
| fbi_lead_premiumlevel_quad_agree_meanrun_300s | Episode quality of stretched-gap backing… | 4 | 15s -0.0912（-21.82） | 0.196 |
| fbi_lead_term_structure_x_oir_x_ofi_x_premiumlevel_quad | Stretched gap confirms propagation speed… | 3 | 15s +0.1121（+20.48） | 0.264 |
| five_one_odd_consensus_dur_bookslope | Alternative fifth lens -- display slope:… | 2 | 15s +0.1633（+20.11） | 0.507 |
| fbi_lead_term_structure_x_oir_x_ofi_x_premiumvel_quad_w_spreadz_abs | Liquidity-state conviction on the propag… | 3 | 15s +0.1020（+19.68） | 0.199 |
| fbi_lead30_x_oir_x_ofi_x_premiumvel_quad_w_spreadz_abs | Liquidity-state conviction on the slow-l… | 2 | 15s +0.0698（+18.89） | 0.147 |
| fbi_lead_x_oir_x_ofi_x_premiumvel_quad_w_spreadz_abs | Liquidity-state conviction on the premiu… | 3 | 15s +0.0810（+18.36） | 0.144 |
| fbi_lead_x_oir_x_ofi_x_premiumhybrid_quad | Double-confirmed displacement on the pre… | 2 | 15s +0.0918（+17.49） | 0.239 |
| quad_wdi_one_odd_consensus_dur_w_consensus_mean_abs | Conviction-scaled deep-book supermajorit… | 2 | 15s +0.1432（+17.47） | 0.533 |
| fbi_lead_x_oir_x_ofi_x_premiumlvprod_quad | Double-confirmed displacement, product f… | 2 | 15s +0.0874（+17.35） | 0.247 |
| fbi_lead_term_structure_x_oir_x_ofi_x_rangepremiumvel_hybrid_quad | Hybrid anchor-plus-arbitrage fourth leg:… | 2 | 15s +0.1232（+17.24） | 0.326 |
| fbi_lead_x_oir_x_ofi_x_rangeposvel_quad_w_spreadz_abs | Liquidity-state conviction on the single… | 3 | 15s +0.0893（+17.13） | 0.167 |
| fbi_lead_premiumvel_quad_agree_meanrun_300s | Episode quality on the creation-side con… | 3 | 15s -0.0895（-15.26） | 0.173 |
| fbi_lead_accel_quad_dur_w_accel_abs | Sustained acceleration-confirmed buildin… | 3 | 60s -0.0380（-14.89） | 0.176 |
| fbi_lead30_x_oir_x_ofi_x_premiumlevel_quad | Slow program meets the slowest premium a… | 2 | 15s +0.0742（+14.74） | 0.206 |
| wdi_zext_fade_60s | Decay of depth-weighted imbalance extrem… | 2 | 15s -0.1146（-14.48） | 0.476 |
| touchconc_zext_fade_150s | Slow decay of extremity is a structural … | 1 | 15s -0.1291（-14.21） | 0.562 |
| fbi_lead_term_structure_x_oir_x_ofi_x_rangeposlevel_quad | Position-state fourth leg: the round-13 … | 2 | 15s +0.1119（+12.52） | 0.29 |
| fbi_lead_x_oir_x_ofi_x_premiumdiff60_quad | Constructed drift vs engine column on th… | 2 | 15s +0.0782（+11.15） | 0.238 |
| fbi_lead_x_oir_x_ofi_x_rangeposlevel_quad | Position-state fourth leg on the single-… | 2 | 15s +0.0893（+10.62） | 0.227 |
| fbi_lead_x_oir_x_ofi_x_premiumlevel_quad_w_spreadz_abs | Liquidity-state conviction on the premiu… | 2 | 15s +0.0766（+8.82） | 0.125 |
| ofi_zext_fade_60s | Decay of aggressor-flow extremity is tak… | 2 | 30s -0.0467（-5.36） | 0.19 |

## 去重

砍 48 个：

- **five_one_odd_consensus_dur_x_spreadz_abs**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=30.78 (3h)
- **fbi_lead_term_structure_x_oir_x_ofi_x_rangeposvel_spell_dur**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=27.82 (3h)
- **five_one_odd_consensus_dur_w_consensus_mean_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=30.29 (2h)
- **five_one_odd_consensus_dur_w_odd_inv_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=27.64 (2h)
- **five_one_odd_consensus_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=28.01 (2h)
- **five_one_odd_consensus_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=28.01 (2h)
- **five_one_odd_consensus_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=28.01 (2h)
- **five_one_odd_consensus_dur_w_odd_inv_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=27.64 (2h)
- **quad_one_odd_consensus_meanrun_300s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=22.84 (2h)
- **five_one_odd_consensus_dur_w_odd_inv_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=27.64 (2h)
- **five_one_odd_consensus_meanrun_300s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=30.75 (2h)
- **five_one_odd_consensus_dur_w_odd_inv_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=27.64 (2h)
- **five_one_odd_consensus_dur_w_consensus_mean_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=30.29 (2h)
- **quad_wdi_one_odd_consensus_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=17.02 (2h)
- **oir_fbi_zvel_agree_meanrun_600s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=21.43 (4h)
- **fbi_lead_term_structure_x_oir_x_ofi_x_rangeedge_vel_quad**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=24.77 (3h)
- **odd_wdi_quad_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=20.62 (2h)
- **fbi_lead_term_structure_x_oir_x_ofi_x_rangeedge_vel_quad**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=24.77 (3h)
- **fbi_lead_quad_dur_w_lead_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-20.00 (4h)
- **quad_one_odd_consensus_meanrun_300s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=22.84 (2h)
- **fbi_lead30_oir_zvel_diff_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-20.94 (5h)
- **fbi_lead_quad_dur_w_lead_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-20.00 (4h)
- **oir_fbi_zvel_agree_meanrun_150s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=20.06 (3h)
- **odd_wdi_quad_dur_w_agree_max_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=25.96 (2h)
- **fbi_lead_oir_zvel_diff_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-18.13 (5h)
- **odd_wdi_quad_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=20.62 (2h)
- **fbi_lead_quad_dur_w_lead_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-20.00 (4h)
- **fbi_lead_x_oir_x_ofi_x_rangeposvel_quad_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-20.23 (4h)
- **touchconc_zext_fade_60s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-13.47 (1h)
- **fbi_lead_premiumvel_quad_dur_w_lead_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-23.22 (4h)
- **oir_fbi_zvel_agree_meanrun_150s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=20.06 (3h)
- **fbi_lead_x_oir_x_ofi_x_rangeposvel_quad_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-20.23 (4h)
- **fbi_lead_oir_zvel_diff_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-18.13 (5h)
- **allfive_unanimous_consensus_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=17.25 (2h)
- **fbi_lead_x_oir_x_ofi_x_premiumvel_quad**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=21.09 (2h)
- **fbi_lead_oir_zvel_diff_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-18.13 (5h)
- **touchconc_zext_fade_60s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-13.47 (1h)
- **fbi_lead_term_structure_x_oir_x_ofi_x_premiumvel_quad**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.35 (2h)
- **oir_fbi_zvel_mismatch_dur_w_oir_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=20.10 (4h)
- **touchconc_zext_persist_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=18.62 (2h)
- **fbi_lead_x_oir_x_ofi_x_rangeposvel30_quad**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=23.74 (2h)
- **touchconc_zext_persist_meanrun_300s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=19.41 (2h)
- **touchconc_zext_fade_30s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-13.60 (2h)
- **fbi_lead30_x_oir_x_ofi_x_rangeposvel_quad**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=23.02 (2h)
- **oir_fbi_zvel_agree_meanrun_300s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=25.96 (3h)
- **oir_fbi_zvel_agree_meanrun_600s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=21.43 (4h)
- **touchconc_oir_ofi_agree_meanrun_300s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=19.75 (4h)
- **oir_fbi_zvel_agree_meanrun_150s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=20.06 (3h)

观察名单（0.70–0.85，记账不砍）：
- fbi_lead_x_oir_x_ofi_x_rangepremiumvel_hybrid_quad x fbi_lead_x_oir_x_ofi_triple rho=+0.848
- fbi_lead_premiumlevel_quad_agree_meanrun_300s x fbi_lead_premiumvel_quad_agree_meanrun_300s rho=+0.847
- fbi_lead_premiumlevel_quad_dur_w_lead_abs x fbi_lead_ts_agree rho=+0.844
- oir_fbi_zvel_agree_meanrun_w_oir_abs x touchconc_oir_ofi_agree_dur_w_oir_abs rho=+0.821
- fbi_lead_premiumlevel_quad_dur_w_lead_abs x fbi_lead_premiumlevel_quad_agree_meanrun_300s rho=+0.814
- fbi_lead_x_oir_x_ofi_x_rangepremiumvel_hybrid_quad x fbi_lead_x_oir_x_ofi_x_rangeposvel_quad rho=+0.809
- odd_wdi_quad_dur_w_odd_wdi_abs x top5_book_div_z_300s rho=+0.802
- fbi_lead_x_oir_x_ofi_x_rangepremiumvel_hybrid_quad x fbi_lead_x_oir_x_ofi_x_touchconc_quad rho=+0.802
- five_one_odd_consensus_dur_w_agree_max_abs x quad_one_odd_consensus_dur_w_consensus_mean_abs rho=+0.801
- touchconc_zext_fade_150s x touchconc_zext_persist_dur rho=-0.801
- fbi_lead_term_structure_x_oir_x_ofi_x_rangepremiumvel_hybrid_quad x fbi_lead_term_structure_x_oir_x_ofi_triple rho=+0.799
- fbi_lead_premiumvel_quad_agree_meanrun_300s x fbi_lead_quad_dur_w_lead_abs rho=+0.795
- oir_fbi_zvel_agree_meanrun_w_oir_abs x oir_fbi_zvel_resolved_dur rho=+0.788
- touchconc_zext_fade_150s x touchconc_zext_ofi_agree_dur rho=-0.785
- fbi_lead30_quad_dur_w_lead_abs x fbi_lead30_x_oir_div rho=+0.782
- fbi_lead_premiumlevel_quad_agree_meanrun_300s x fbi_lead_quad_dur_w_lead_abs rho=+0.780
- fbi_lead_premiumlevel_quad_dur_w_lead_abs x fbi_lead_x_oir_div rho=+0.775
- oir_fbi_zvel_agree_meanrun_w_oir_abs x oir_vel_accel_div_15s rho=+0.773
- fbi_lead_premiumlevel_quad_dur_w_lead_abs x fbi_lead_premiumvel_quad_agree_meanrun_300s rho=+0.770
- five_one_odd_consensus_dur_w_agree_max_abs x quad_one_odd_consensus_dur rho=+0.769
- fbi_lead_term_accel_hybrid_x_oir_x_ofi_x_rangeposvel_quad x fbi_lead_term_accel_hybrid_x_oir_x_ofi_x_touchconc_quad rho=+0.769
- oir_fbi_zvel_agree_meanrun_w_oir_abs x oir_vel_jerk_div_15s rho=+0.767
- fbi_lead_term_structure_x_oir_x_ofi_x_rangepremiumvel_hybrid_quad x fbi_lead_term_structure_x_oir_x_ofi_x_touchconc_quad rho=+0.764
- wdi_zext_fade_60s x odd_wdi_quad_dur rho=-0.759
- fbi_lead_accel_quad_dur_w_accel_abs x oir_zaccel_extreme_15s rho=-0.759
- fbi_lead_accel_quad_dur_w_accel_abs x fbi_lead_oir_zvel_diff_15s rho=+0.757
- ofi_zext_fade_60s x triple_odd_ofi_dur rho=-0.754
- ofi_zext_fade_60s x triple_odd_ofi_dur_w_agree_max_abs rho=-0.748
- fbi_lead30_x_oir_x_ofi_x_rangeposvel30_quad x fbi_lead30_x_oir_x_ofi_x_premiumvel_quad rho=+0.746
- ofi_zext_fade_60s x oir_ofi_mismatch_dur rho=-0.746
- fbi_lead_x_oir_x_ofi_x_premiumhybrid_quad x fbi_lead_x_oir_x_ofi_x_premiumvel_quad rho=+0.745
- ofi_zext_fade_60s x oir_ofi_agree_dur rho=-0.743
- fbi_lead30_x_oir_x_ofi_x_rangeposvel30_quad x fbi_lead30_x_oir_x_ofi_x_touchconc_quad_w_oir_abs rho=+0.743
- fbi_lead_x_oir_x_ofi_x_premiumhybrid_quad x fbi_lead_x_oir_x_ofi_x_premiumlevel_quad rho=+0.743
- fbi_lead_x_oir_x_ofi_x_rangepremiumvel_hybrid_quad x fbi_lead_x_oir_x_ofi_x_premiumhybrid_quad rho=+0.742
- fbi_lead_accel_quad_dur_w_accel_abs x fbi_lead_quad_dur_w_lead_abs rho=+0.742
- fbi_lead_premiumlevel_quad_agree_meanrun_300s x fbi_lead_oir_zvel_diff_15s rho=+0.741
- five_one_odd_consensus_dur_w_agree_max_abs x five_one_consensus_xwin_persist_dur rho=+0.741
- ofi_zext_fade_60s x quad_two_two_fast_pair_dur rho=-0.734
- fbi_lead30_quad_dur_w_lead_abs x oir_vel_jerk_div_15s rho=-0.734
- fbi_lead_premiumvel_quad_agree_meanrun_300s x fbi_lead_oir_zvel_diff_15s rho=+0.732
- fbi_lead30_quad_dur_w_lead_abs x oir_vel_accel_div_15s rho=-0.730
- five_one_consensus_xwin_persist_dur x five_one_odd_consensus_dur rho=+0.730
- fbi_lead_term_structure_x_oir_x_ofi_x_rangepremiumvel_hybrid_quad x fbi_lead_term_structure_x_oir_x_ofi_x_rangeposvel_quad rho=+0.729
- oir_fbi_zvel_agree_meanrun_w_oir_abs x wdi_zvel_extreme_15s rho=+0.728
- fbi_lead_premiumlevel_quad_dur_w_lead_abs x fbi_lead_accel_quad_dur_w_accel_abs rho=+0.727
- fbi_lead_x_oir_x_ofi_x_premiumhybrid_quad x fbi_lead_x_oir_x_ofi_triple rho=+0.724
- fbi_lead_x_oir_x_ofi_x_rangeposvel_quad_w_spreadz_abs x fbi_lead_x_oir_x_ofi_x_premiumvel_quad_w_spreadz_abs rho=+0.721
- fbi_lead_accel_quad_dur_w_accel_abs x oir_zjerk_extreme_decay_15s rho=-0.720
- oir_fbi_zvel_agree_meanrun_w_oir_abs x touch_conc_asym_zvel_15s rho=+0.719
- fbi_lead30_x_oir_x_ofi_x_rangeposvel30_quad x fbi_lead30_x_touchconc_x_ofi_triple rho=+0.719
- fbi_lead_premiumlevel_quad_dur_w_lead_abs x oir_vel_jerk_div_15s rho=-0.718
- touchconc_zext_fade_150s x touchconc_zext_persist_dur_60s rho=-0.714
- fbi_lead_premiumlevel_quad_dur_w_lead_abs x oir_vel_accel_div_15s rho=-0.713
- fbi_lead_accel_quad_dur_w_accel_abs x oir_zjerk_extreme_15s rho=-0.709
- oir_fbi_zvel_agree_meanrun_w_oir_abs x triple_odd_touchconc_dur_w_touchzvel_abs rho=+0.704
- oir_fbi_zvel_agree_meanrun_w_oir_abs x oir_vel_accel_div_ts_agree rho=+0.702

## 死因地图

| 组/模式 | 个数 | 因子 |
|---|---|---|
| R14A/oos_collapse | 1 | fbi_lead_term_structure_x_oir_x_ofi_x_rangeposvel_quad_dur |
| R14B/oos_collapse | 2 | fbi_lead_term_premiumvel_quad_dur_w_term_abs, fbi_lead_term_premiumvel_quad_agree_meanrun_300s |
| R14C/oos_collapse | 1 | five_one_minus_allfive_contrast_dur |
| R14D/oos_collapse | 1 | fbi_lead_term_structure_quad_dur_w_term_abs |

- R14A（rangeposvel 第四腿深化，14 specs）：13 过筛 / 8 入库。screen 死 1：fbi_lead_term_structure_x_oir_x_ofi_x_rangeposvel_quad_dur（R13 冠军 quad 的 duration 形：15/30s IS/OOS |t| 全 ≥2（最大 −4.88）、retention 正常，唯 |mean IC| 0.011-0.015 远低于 0.03 地板——分类器因 60s OOS t 崩塌标为 oos_collapse，实际绑定约束是地板）。去重砍 5（唯一因子 4）：spell_dur 被 quad base 吞（ρ0.89）、rangeedge_vel_quad 被 quad+spell 双杀、rangeposvel30 base 被 rangeposvel quad 吸收（慢锚无增量）、base×rangeposvel_quad_dur 被 R14B premiumlevel/premiumvel dur 夹杀（链式记录：它先杀了库因子 fbi_lead_quad_dur_w_lead_abs ρ0.954）。入库 8：term_accel_hybrid×rangeposvel quad（t 30.89，家族冠军，混合腿+新腿双确认）、lead30×rangeposvel30（t 23.12，双慢版活）、term×rangeposvel quad_w_spreadz_abs（t 22.80、ret 1.58）、base×rangepremiumvel_hybrid_quad（t 22.03）、term×rangepremiumvel_hybrid（t 17.24）、base×rangeposvel quad_w_spreadz_abs（t 17.13、ret 1.49）、term×rangeposlevel（t 12.52）、base×rangeposlevel（t 10.62）。rangeposlevel（位置水平）活但弱于速度形；rangeedge（边缘速度）死。
- R14B（premium 深化，14 specs）：12 过筛 / 11 入库（本轮最富家族）。screen 死 2，全是 term_structure base 的 duration/meanrun 形地板死：fbi_lead_term_premiumvel_quad_dur_w_term_abs（15s IS t −3.21 / OOS t −3.49 但 |IC| 0.010-0.016）、fbi_lead_term_premiumvel_quad_agree_meanrun_300s（15s t −4.70/−3.10 但 |IC| 0.012-0.013）——term base + duration = IC 幅度崩塌定律。去重砍 1：premiumvel_quad_dur 被 premiumlevel_quad_dur 吞（ρ0.968，链式：被砍者先杀了库因子 fbi_lead_quad_dur ρ0.97）。入库 11：premiumlevel_quad_dur_w_lead_abs（−0.1177 t −25.89、4h，替换 R13 负号冠军 fbi_lead_quad_dur_w_lead_abs——负号 duration 谱系第二代）、premiumlevel_quad_agree_meanrun_300s（−0.0912 t −21.82、4h）、term×premiumlevel quad（+0.1121 t 20.5）、spreadz 加权 4 个（ret 1.24-1.82，premiumlevel_w_spreadz ret 1.82 全轮最高：OOS 强于 IS）、premiumhybrid（t 17.5）、premiumlvprod（t 17.3）、lead30×premiumlevel（t 14.7）、premiumdiff60（t 11.2）、premiumvel quad_w_spreadz（t 18.4）、lead30×premiumvel_w_spreadz（t 18.9）、term×premiumvel_w_spreadz（t 19.7）。premiumlevel（水平）全面取代 premiumvel（速度）成为 premium 主表示。
- R14C（five_one 五层共识扩展，14 specs）：13 过筛 / 7 入库。screen 死 1：five_one_minus_allfive_contrast_dur（IS +0.013..+0.022 → OOS −0.007..−0.044 全 horizon 符号翻转，真 oos_collapse，且 |IC| 亦低于地板）。去重砍 6（唯一因子 6）：five_one_w_consensus_mean_abs 被 w_agree_max_abs 与 meanrun 双杀——本轮五层载体的信念加权赢家是 agree_max_abs，连续三轮在 quad 载体上弑父的 consensus_mean_abs 在五层载体上失效；w_odd_inv_abs 被四方夹杀；allfive_unanimous 被库因子 quad_allagree 吞（全一致相对超级多数无增量）；x_spreadz_abs 乘法形被加权形吞；five_one meanrun_300s 链式死；odd_wdi_w_agree_max_abs 被 w_odd_wdi_abs 吞。入库 7：five_one_consensus_xwin_persist_dur（+0.1383 t 31.4 亚军，跨窗持续成功移植到五层载体——R13 的 xwin 仅 consensus 层活）、five_one_w_agree_max_abs（+0.1530 t 31.0，第四次信念加权弑父）、five_one_w_consensus_mean_abs_x_spreadz_abs（+0.1297 t 30.9、ret 1.54，加权父本死而 spreadz 子入库）、odd_wdi_quad_dur_w_odd_wdi_abs（+0.2064 t 27.5，本轮 IC 最高）、five_one_premiumlevel（+0.1639 t 25.0）、five_one_bookslope（+0.1633 t 20.1）、quad_wdi_w_consensus_mean_abs（+0.1432 t 17.5，第五次弑父）。five_one 载体 = 最富透镜 base。
- R14D（meanrun 体制移植 + fade 扩展 + fbi_lead dur，14 specs）：13 过筛 / 7 入库。screen 死 1：fbi_lead_term_structure_quad_dur_w_term_abs（与 R14A/R14B term-duration 死同构：15/30s |t| ≥2（最大 −4.26）但 |IC| 0.012-0.016 低于地板）。去重砍 6（唯一因子 6）：meanrun 移植 4/6 死——touchconc_oir_ofi/quad_one_odd/touchconc_zext_persist meanrun 全被同 base duration 形吞（touchconc_zext_persist_meanrun 同时复杀死因子 touchconc_zext_persist_dur）、oir_fbi meanrun 150s/600s 窗口扫描双死（300s 是甜点位）、fade_30s 被 150s 吞。入库 7：oir_fbi_zvel_agree_meanrun_w_oir_abs（+0.1535 t 31.5、3h，本轮冠军——meanrun 谱系第三代升级：加权 duration 形同时替换 meanrun_300s（ρ0.868）与 mismatch_dur_w_oir_abs（ρ0.914）双杀）、fbi_lead30_quad_dur_w_lead_abs（−0.1412 t −23.6、4h，替换 fbi_lead30_oir_zvel_diff_15s）、fbi_lead_premiumvel_quad_agree_meanrun_300s（−0.0895 t −15.3、3h，meanrun 移植仅存者之一）、fbi_lead_accel_quad_dur_w_accel_abs（−0.0380@60s t −14.9、3h）、wdi_zext_fade_60s（−0.1146 t −14.5，fade 扩展到 wdi base 活）、touchconc_zext_fade_150s（−0.1291 t −14.2，60→150s 窗口升级替换 60s 版）、ofi_zext_fade_60s（−0.0467@30s t −5.4 边缘）。zext_fade contrarian 负号链跨 base × 窗口扩展。

## 经验沉淀

- 新 GATE 第三轮画像：过筛率 51/56 = 91.1%（R13 为 94.6%），入库 33。**|IC|≥0.03 地板首次批量结构性拦截**：5 死中 4 个全是 term_structure base 的 duration/meanrun 形式，15/30s IS+OOS |t| 全 ≥2（最大 |t| 4.9）、retention 正常，唯 |mean IC| 0.010-0.016 低于地板（死因分类器无地板模式，按 t 标为 oos_collapse，实际绑定约束是地板）；第 5 死（five_one−allfive contrast）是真 OOS 符号翻转。定律：term_structure 腿是强 quad 腿（R14A/B 共 5 入库），但作 duration/meanrun base 时 IC 幅度崩塌——期限结构一致性的时长化统计真实但经济量级低于门槛。R13 预言「地板的结构性拦截要到门控/极端类候选轮才显现」提前兑现，触发者不是极端类而是 duration 类。
- R14C 信念加权赢家在五层载体上易主：agree_max_abs 胜出（t 31.0，第四次弑父），consensus_mean_abs 死——信念加权的赢家是载体相关的（quad consensus 载体 → consensus_mean_abs 三连冠 R11-R13；五层超级多数载体 → agree_max_abs：有明确异议者时，同意阵营的极端信念才最关键）。odd_wdi_dur_w_odd_wdi_abs +0.2064 = 本轮 IC 最高（信念加权在 wdi base 同样成立）。allfive 全一致扩展死于 quad_allagree（ρ0.90）：第五层的信息在超级多数/异议结构，不在全一致；five_one−allfive contrast 符号翻转死。five_one 载体是最富透镜 base：premiumlevel（+0.1639）/bookslope（+0.1633）/xwin persist（+0.1383 t 31.4，跨窗持续成功移植到五层载体）全活。
- R14B PREMIUMLEVEL 取代 PREMIUMVEL 成为最富家族（11 入库、主链零 dedup 死）：premiumlevel_quad_dur_w_lead_abs（−0.1177、4h）替换 R13 负号冠军（负号 duration 谱系第二代）；premiumlevel quad/meanrun/spreadz 全活。premiumvel 仅以混合组件存活（rangepremiumvel_hybrid/premiumhybrid/premiumlvprod）。水平（level）是比速度更稳的 premium 表示。rangepremiumvel 混合腿在 2 个 quad 里击败纯 premiumvel 腿（两条替换升级 ρ0.936/0.934）：日区间位置速度 + premium 速度的同腿组合 = 流动性确认腿。spreadz 加权移植到 premium quad 4/4 活且 retention 1.24-1.82（OOS 强于 IS）——spread-z 条件化形式在样本外增强。
- R14A RANGEPOSVEL 第四腿深化：hybrid 腿 × rangeposvel 双确认最强（term_accel_hybrid × rangeposvel quad t 30.9）；lead30 × rangeposvel30 双慢版活（t 23.1）；rangeposlevel（位置水平）活但弱于速度形（t 12.5/10.6）；rangeedge（边缘速度）死；duration 形一死（地板）一被夹杀。spreadz 加权移植到 rangeposvel quad 2/2 活（ret 1.49/1.58）。
- R14D MEANRUN 体制清点：移植 4/6 死（touchconc_oir_ofi/quad_one_odd/touchconc_zext_persist base 全被同 base duration 吞），仅 premiumvel quad meanrun（负号 −0.0895、3h）与 oir_fbi 加权 dur 活；窗口 300s 甜点位再确认（150s/600s 双死）；加权 duration 形（w_oir_abs）击败裸 meanrun——meanrun 谱系连续第三轮替换式升级产出本轮冠军（t 31.5，同时双杀 meanrun_300s 与 mismatch_dur）。zext_fade contrarian 负号链扩展：wdi base 活（t −14.5）、150s > 60s 替换升级、ofi base 边缘（t −5.4）——fade 的活窗尺度与 persist 不同（persist 60s 封顶 R13，fade 150s 活）。
- 去重账本：48 kill events = 28 new-side（17 new-vs-new 12 唯一 + 11 new-对库 10 唯一；合计 18 唯一新因子被砍 = 51−33 ✓）+ 20 条对库记录（**10 真替换 = 轮次纪录**，前纪录 R11 的 8 + 6 链式记录 killer 本轮即死 + 4 重复记录打已死因子：fbi_lead_oir_zvel_diff_15s ×3（R9 起已死）、touchconc_zext_persist_dur ×1（R13 起已死））。真替换 10：3 条信念加权弑父（five_one→agree_max_abs、quad_wdi→consensus_mean_abs、odd_wdi→odd_wdi_abs）+ 2 条混合腿升级（premiumvel quad 与 term×premiumvel quad 均让位 rangepremiumvel_hybrid）+ 2 条负号 dur 代际（premiumlevel_dur、lead30_quad_dur）+ 2 条 meanrun 谱系（agree_meanrun_w_oir_abs 双杀）+ 1 条 fade 窗口（150s→60s）。库账本 331 → 364，累计替换 36 → 46，有效库 295 → 318（净新增 23）。watchlist 57 对新高：rangepremiumvel_hybrid quad × fbi_lead_x_oir_x_ofi_triple ρ0.848 贴墙、premiumlevel_dur × fbi_lead_ts_agree ρ0.844——premiumlevel 谱系逼近 ts_agree 谱系饱和边界，下轮 premium/rangepos 变体预期批量落 watchlist。
- 下轮种子：活面 = premiumlevel 谱系深化（watchlist 0.844 贴墙需换维：dur 其他窗口/透镜、与 rangepos 交互）、five_one 载体透镜继续扩展（spreadz、更多 base）、oir_fbi meanrun 谱系加权 dur 形（w_oir_abs 换其他加权/base 移植）、zext_fade base/窗口扩展（wdi 150s、premium base）、rangeposvel 谱系换维（watchlist 0.848 贴墙）、xwin persist 移植其他载体（wdi/ofi）。死向回避：term_structure duration/meanrun base（地板）、allfive 全一致、five_one 减法 contrast、meanrun 移植 touchconc/quad_one_odd base、|vel| 幅度加权、quad base 上非 spread-z 加权。

## 归档

- library/candidates.json 键 `iter003_round14`；scratch-iter003/：round14_admitted_detail.json、round14_deathmap.json、本报告。服务器副本 /data/factor_lzt/prod/iterations/iter003_round14/。
