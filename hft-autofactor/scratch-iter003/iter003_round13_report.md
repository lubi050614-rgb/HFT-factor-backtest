# iter-003 第13轮评估报告（588000，59 列宽表持续迭代）

日期：2026-08-10　批次：iter003_round13
前置：库 297；本轮按经验定向挖 4 个方向。

## 一句话结果

56 个候选 → eval-v2 门槛过 53 → 对 297 因子库 pooled Spearman 去重砍 51 → **入库 34，库总计 331**。

## 批次构成

| 组 | 个数 | 过筛 | 入库 |
|---|---|---|---|
| R13A | 14 | 14 | 11 |
| R13B | 14 | 13 | 8 |
| R13C | 14 | 14 | 7 |
| R13D | 14 | 12 | 8 |

## 入库因子（按最强 OOS |t| 排序）

| 因子 | 含义 | 过几个h | 最强 OOS IC（t） | 面板\|ρ\| |
|---|---|---|---|---|
| fbi_lead_term_structure_x_oir_x_ofi_x_rangeposvel_quad | Envelope-confirmed propagation speed: th… | 3 | 15s +0.1170（+28.82） | 0.32 |
| five_one_odd_consensus_dur | Five-layer supermajority consensus: the … | 2 | 15s +0.1474（+28.01） | 0.45 |
| touchconc_ofi_dual_zext_persist_dur | Dual-extreme persistence is structure sq… | 2 | 15s +0.1435（+26.74） | 0.545 |
| quad_one_odd_consensus_dur_w_consensus_mean_abs | Conviction-scaled four-layer single-diss… | 2 | 15s +0.1249（+26.14） | 0.311 |
| oir_fbi_zvel_agree_meanrun_300s | Episode quality of two-layer book cohere… | 3 | 30s +0.0846（+25.96） | 0.206 |
| fbi_lead_accel_x_oir_x_ofi_x_touchconc_quad_w_spreadz_abs | Liquidity-state conviction on the accele… | 3 | 30s +0.0938（+25.33） | 0.229 |
| fbi_lead_x_oir_x_ofi_x_rangeposvel_quad | Anchor-confirmed reserve lead: the champ… | 2 | 15s +0.1025（+24.22） | 0.313 |
| fbi_lead_term_accel_hybrid_x_oir_x_ofi_x_touchconc_quad | Kinematic hybrid base quad: the admitted… | 2 | 15s +0.1208（+23.26） | 0.381 |
| quad_consensus_xwin_persist_dur | Cross-window persistent majority: the tr… | 2 | 15s +0.1803（+21.68） | 0.463 |
| touchconc_zext_ofi_agree_dur | Sustained flow-validated extremity is an… | 2 | 15s +0.1850（+21.58） | 0.681 |
| fbi_lead_x_oir_x_ofi_x_premiumvel_quad | Creation-side confirmed reserve lead: th… | 2 | 15s +0.0922（+21.09） | 0.282 |
| odd_wdi_quad_dur | Fourth dissenter -- depth odd man: the t… | 2 | 15s +0.1587（+20.62） | 0.54 |
| fbi_lead_quad_dur_w_lead_abs | Sustained quad-confirmed reserve lead: t… | 4 | 15s -0.1208（-20.00） | 0.332 |
| fbi_lead30_x_accel_x_oir_x_ofi_x_touchconc_quad | Cross-timescale verification quad: the b… | 2 | 15s +0.0720（+19.90） | 0.233 |
| quad_allagree_dur_w_maxz_abs | Conviction-scaled perfect consensus: the… | 2 | 15s +0.1677（+18.00） | 0.409 |
| touchconc_zaccel_wdi_agree_dur_w_wdi_abs | Conviction-scaled sustained whole-book-v… | 3 | 15s +0.0812（+17.14） | 0.196 |
| quad_wdi_one_odd_consensus_dur | Depth-layer supermajority consensus: the… | 2 | 15s +0.1330（+17.02） | 0.501 |
| fbi_lead30_x_oir_x_ofi_x_premiumvel_quad | Slow program meets slow arbitrage axis: … | 1 | 15s +0.0827（+16.71） | 0.276 |
| touchconc_zext_spell_dur | Live spell age of structural extremity: … | 1 | 15s +0.1411（+16.57） | 0.488 |
| touchconc_zext_persist_dur_60s | Fast-window structural extremity: the tr… | 2 | 15s +0.1782（+16.53） | 0.678 |
| fbi_lead_term_structure_x_oir_x_ofi_x_premiumvel_quad | Arbitrage-side confirmed propagation spe… | 2 | 15s +0.1204（+16.35） | 0.326 |
| touch_conc_zvel_x_wdi_veldiff_agree | Near-book mass racing with the pulse: th… | 4 | 15s +0.1103（+14.88） | 0.167 |
| dev_open_vel_x_zext_dur_x_wdi_abs_15s | Extremity-duration-legged anchor triple:… | 3 | 15s +0.1596（+14.55） | 0.314 |
| fbi_lead_x_oir_x_ofi_x_premiumlevel_quad | Backed extension of a stretched gap: the… | 2 | 15s +0.0855（+14.42） | 0.214 |
| touch_conc_zaccel_x_fbi_agree | Deep-mass-confirmed accelerating queue-p… | 2 | 15s +0.1116（+14.39） | 0.37 |
| fbi_lead_term_accel_hybrid_x_oir_x_ofi_x_premiumvel_quad | Cross-market confirmation of the kinemat… | 2 | 15s +0.0997（+13.87） | 0.294 |
| touchconc_zext_fade_60s | Decay of extremity is commitment leaving… | 1 | 15s -0.1277（-13.47） | 0.577 |
| touchconc_zaccel_ofi_agree_dur_w_ofi15_abs | Conviction-scaled sustained flow-validat… | 1 | 15s +0.0676（+11.97） | 0.215 |
| touch_conc_zaccel_x_range_pos_agree | Accelerating piling into the day's bound… | 3 | 15s +0.0628（+11.32） | 0.154 |
| triple_odd_ofi_dur_w_agree_max_abs | Consensus-conviction-scaled flow dissent… | 2 | 30s +0.0628（+8.37） | 0.293 |
| fbi_lead_x_oir_x_ofi_x_touchconc_zext_quad | Display-extremity quad: the admitted cha… | 1 | 15s +0.0573（+7.92） | 0.197 |
| touch_conc_zaccel_x_fbi_lead30_agree | Reserve-led acceleration on the slower l… | 2 | 30s -0.0415（-7.56） | 0.132 |
| quad_two_two_fast_pair_dur | Fast-against-slow even split: the traili… | 2 | 15s +0.0667（+7.37） | 0.208 |
| touch_conc_zvel_x_premium_veldiff_agree | Dislocation racing with the pulse: the t… | 2 | 15s +0.0417（+6.91） | 0.184 |

## 去重

砍 51 个：

- **fbi_lead_x_oir_x_ofi_x_touchconc_zaccel_quad_w_agree_strength**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=21.02 (2h)
- **fbi_lead30_x_oir_x_ofi_x_touchconc_quad_w_touchzvel_abs**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=31.43 (1h)
- **fbi_lead_term_structure_x_oir_x_ofi_x_touchconc_quad_w_fbi_abs**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=25.56 (2h)
- **quad_one_odd_consensus_dur_w_mean_abs**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=26.13 (2h)
- **touch_conc_zext_x_oir_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.49 (3h)
- **touchconc_zext_persist_dur_w_ext_depth**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.16 (1h)
- **quad_one_odd_consensus_dur_w_tri_max_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=25.68 (2h)
- **touch_conc_zext_x_oir_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.49 (3h)
- **quad_one_odd_consensus_dur_w_tri_max_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=25.68 (2h)
- **touchconc_zext_persist_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=18.62 (2h)
- **range_pos_vel_x_agree_dur_x_oir_abs_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=13.16 (3h)
- **touch_conc_zaccel_x_premium_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=6.92 (2h)
- **quad_one_odd_consensus_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=23.67 (2h)
- **quad_one_odd_consensus_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=23.67 (2h)
- **quad_one_odd_consensus_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=23.67 (2h)
- **triple_odd_ofi_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=3.89 (3h)
- **fbi_lead_oir_zvel_diff_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-18.13 (5h)
- **triple_odd_ofi_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=3.89 (3h)
- **fbi_lead_term_structure_x_oir_x_ofi_triple**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.82 (2h)
- **fbi_lead30_x_touchconc_x_ofi_triple**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=13.43 (1h)
- **triple_odd_ofi_dur_w_odd_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=7.85 (2h)
- **touchconc_zext_persist_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=18.62 (2h)
- **touchconc_zext_wdi_agree_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=18.85 (2h)
- **quad_two_two_flowarb_pair_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=5.72 (2h)
- **touchconc_zaccel_ofi_x_fbi_zvel_joint_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.18 (3h)
- **touch_conc_zaccel_x_premium_vel_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=7.03 (1h)
- **triple_odd_touchconc_xwin_persist_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=19.96 (3h)
- **quad_two_two_flowarb_pair_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=5.72 (2h)
- **triple_odd_ofi_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=3.89 (3h)
- **touch_conc_zaccel_x_premium_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=6.92 (2h)
- **touchconc_ofi_mismatch_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.58 (4h)
- **touchconc_zext_prem_vel_agree_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=17.90 (2h)
- **touchconc_zext_persist_dur_600s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.81 (2h)
- **touchconc_zext_prem_vel_agree_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=17.90 (2h)
- **touchconc_zext_persist_dur_600s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.81 (2h)
- **touchconc_zext_prem_vel_agree_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=17.90 (2h)
- **quad_two_two_flowarb_pair_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=5.72 (2h)
- **triple_odd_ofi_xwin_persist_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=6.64 (2h)
- **touch_conc_zaccel_x_premium_conc_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=9.02 (2h)
- **triple_odd_ofi_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=3.89 (3h)
- **touchconc_zext_persist_dur_600s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.81 (2h)
- **ofi_15s_z_120s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=5.33 (5h)
- **triple_odd_ofi_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=3.89 (3h)
- **premium_vel_x_ofi15_x_oir_double_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.01 (2h)
- **quad_two_two_ofi_pair_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=5.83 (2h)
- **triple_odd_ofi_xwin_persist_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=6.64 (2h)
- **triple_odd_ofi_dur_w_odd_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=7.85 (2h)
- **touchconc_oir_ofi_agree_maxrun_300s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=21.12 (4h)
- **quad_two_two_flowarb_pair_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=5.72 (2h)
- **oir_ofi_mismatch_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=3.68 (3h)
- **fbi_lead_ts_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-18.69 (5h)

观察名单（0.70–0.85，记账不砍）：
- fbi_lead_x_oir_x_ofi_x_rangeposvel_quad x fbi_lead_x_oir_x_ofi_triple rho=+0.849
- quad_allagree_dur_w_maxz_abs x touch_conc_zvel_x_premium_x_oir rho=+0.839
- dev_open_vel_x_zext_dur_x_wdi_abs_15s x dev_open_vel_x_wdiz_agree_15s rho=+0.830
- oir_fbi_zvel_agree_meanrun_300s x oir_fbi_zvel_resolved_dur rho=+0.830
- dev_open_vel_x_zext_dur_x_wdi_abs_15s x dev_open_vel_x_oir_agree_15s rho=+0.825
- triple_odd_ofi_dur_w_agree_max_abs x oir_ofi_mismatch_dur rho=+0.816
- touchconc_zext_persist_dur_60s x touchconc_zext_fade_60s rho=-0.805
- touchconc_zext_spell_dur x touch_conc_zaccel_x_zext_oir_agree rho=+0.800
- fbi_lead_x_oir_x_ofi_x_premiumvel_quad x fbi_lead_x_oir_x_ofi_triple rho=+0.798
- fbi_lead_x_oir_x_ofi_x_rangeposvel_quad x fbi_lead_x_oir_x_ofi_x_touchconc_quad rho=+0.796
- five_one_odd_consensus_dur x quad_one_odd_consensus_dur_w_consensus_mean_abs rho=+0.792
- touchconc_zext_ofi_agree_dur x touchconc_ofi_dual_zext_persist_dur rho=+0.787
- triple_odd_ofi_dur_w_agree_max_abs x oir_ofi_agree_dur_w_ofi15_abs rho=+0.786
- fbi_lead_term_structure_x_oir_x_ofi_x_premiumvel_quad x fbi_lead_term_structure_x_oir_x_ofi_triple rho=+0.783
- touchconc_zaccel_wdi_agree_dur_w_wdi_abs x oir_zaccel_extreme_15s rho=+0.781
- fbi_lead30_x_oir_x_ofi_x_premiumvel_quad x fbi_lead30_x_oir_x_ofi_x_touchconc_quad_w_oir_abs rho=+0.779
- fbi_lead_quad_dur_w_lead_abs x fbi_lead_x_oir_div rho=+0.778
- five_one_odd_consensus_dur x quad_one_odd_consensus_dur rho=+0.775
- touchconc_zaccel_ofi_agree_dur_w_ofi15_abs x touchconc_zaccel_ofi_agree_dur rho=+0.774
- quad_allagree_dur_w_maxz_abs x touch_conc_zvel_x_oir_x_ofi_triple rho=+0.770
- dev_open_vel_x_zext_dur_x_wdi_abs_15s x dev_open_vel_x_oir_x_ofi_triple_15s rho=+0.769
- touchconc_zext_persist_dur_60s x touchconc_zext_persist_dur rho=+0.767
- touchconc_zext_fade_60s x touchconc_zext_persist_dur rho=-0.766
- touchconc_zaccel_ofi_agree_dur_w_ofi15_abs x touchconc_zaccel_wdi_agree_dur_w_wdi_abs rho=+0.765
- quad_consensus_xwin_persist_dur x quad_one_odd_consensus_dur_w_consensus_mean_abs rho=+0.762
- fbi_lead_x_oir_x_ofi_x_premiumvel_quad x fbi_lead_x_oir_x_ofi_x_touchconc_quad rho=+0.761
- touchconc_zaccel_wdi_agree_dur_w_wdi_abs x touchconc_zaccel_ofi_agree_dur rho=+0.756
- fbi_lead_term_structure_x_oir_x_ofi_x_premiumvel_quad x fbi_lead_term_structure_x_oir_x_ofi_x_touchconc_quad rho=+0.755
- touchconc_zext_persist_dur_60s x touchconc_zext_ofi_agree_dur rho=+0.755
- quad_two_two_fast_pair_dur x oir_ofi_agree_dur rho=+0.754
- fbi_lead_term_accel_hybrid_x_oir_x_ofi_x_touchconc_quad x fbi_lead_term_accel_hybrid_x_oir_x_ofi_x_premiumvel_quad rho=+0.754
- quad_consensus_xwin_persist_dur x quad_one_odd_consensus_dur rho=+0.754
- touchconc_zext_ofi_agree_dur x touchconc_zext_fade_60s rho=-0.754
- fbi_lead30_x_oir_x_ofi_x_premiumvel_quad x fbi_lead30_x_touchconc_x_ofi_triple rho=+0.752
- quad_consensus_xwin_persist_dur x touch_conc_zvel_x_premium_agree rho=+0.747
- touchconc_ofi_dual_zext_persist_dur x touchconc_zext_persist_dur rho=+0.747
- quad_two_two_fast_pair_dur x oir_ofi_mismatch_dur rho=+0.744
- quad_two_two_fast_pair_dur x oir_ofi_agree_dur_w_ofi15_abs rho=+0.735
- touchconc_zaccel_ofi_agree_dur_w_ofi15_abs x oir_zaccel_extreme_15s rho=+0.734
- fbi_lead_term_structure_x_oir_x_ofi_x_rangeposvel_quad x fbi_lead_term_structure_x_oir_x_ofi_triple rho=+0.733
- fbi_lead_x_oir_x_ofi_x_premiumvel_quad x fbi_lead_x_oir_x_ofi_x_rangeposvel_quad rho=+0.728
- fbi_lead_quad_dur_w_lead_abs x oir_vel_jerk_div_15s rho=-0.727
- fbi_lead_quad_dur_w_lead_abs x oir_vel_accel_div_15s rho=-0.723
- oir_fbi_zvel_agree_meanrun_300s x oir_vel_accel_div_15s rho=+0.721
- fbi_lead30_x_oir_x_ofi_x_premiumvel_quad x fbi_lead_term_accel_hybrid_x_oir_x_ofi_x_premiumvel_quad rho=+0.720
- oir_fbi_zvel_agree_meanrun_300s x oir_vel_jerk_div_15s rho=+0.720
- oir_fbi_zvel_agree_meanrun_300s x touchconc_lead_agree_dur rho=+0.720
- touchconc_zaccel_ofi_agree_dur_w_ofi15_abs x touch_conc_zaccel_x_ofi_agree rho=+0.719
- oir_fbi_zvel_agree_meanrun_300s x touchconc_oir_ofi_agree_dur rho=+0.719
- touchconc_zext_spell_dur x touch_conc_zext_x_ofi_agree rho=+0.717
- touchconc_zaccel_wdi_agree_dur_w_wdi_abs x touch_conc_zaccel_x_wdi_agree rho=+0.717
- oir_fbi_zvel_agree_meanrun_300s x triple_disagree_dur rho=+0.709
- quad_consensus_xwin_persist_dur x touch_conc_zvel_x_oir_x_ofi_triple rho=+0.707
- quad_allagree_dur_w_maxz_abs x premium_vel_x_oir_agree rho=+0.706
- triple_odd_ofi_dur_w_agree_max_abs x ofi_15s_z_120s rho=+0.706
- triple_odd_ofi_dur_w_agree_max_abs x dev_open_zaccel_x_ofi15z_agree_15s rho=+0.701

## 死因地图

| 组/模式 | 个数 | 因子 |
|---|---|---|
| R13B/oos_collapse | 1 | touch_conc_zaccel_x_dev_open_agree |
| R13D/is_dead | 1 | range_pos_vel_triple_agree_dur_w_vel_abs |
| R13D/oos_collapse | 1 | dev_open_vel_x_wdiz_agree_dur_w_vel_abs |

- R13A（fbi_lead quad 第四腿新源，14 specs）：14 过筛 / 11 入库（本轮唯一零 screen 死家族）。去重砍 3，全是加权变体近克隆：w_agree_strength 对 zaccel quad ρ1.0000、w_touchzvel_abs 对 lead30 quad_w_oir_abs ρ0.9996、w_fbi_abs 对 term-structure quad ρ0.9995——quad base 上加权边际信息枯竭，唯一存活的加权是 w_spreadz_abs（ρ 低、retention 1.33，流动性状态真新维度）。入库：term_structure×rangeposvel quad（本轮冠军 t 28.8）、base×rangeposvel quad（t 24.2）、accel quad_w_spreadz_abs（t 25.3）、term_accel_hybrid×touchconc quad（t 23.3）、base×premiumvel quad（t 21.1）、lead30×accel quad（t 19.9）、lead30×premiumvel quad（t 16.7）、term_structure×premiumvel quad（t 16.4）、base×premiumlevel quad（t 14.4）、term_accel_hybrid×premiumvel quad（t 13.9）、base×touchconc_zext quad（t 7.9 边缘）。新第四腿：rangeposvel 最强（双入库），premiumvel/premiumlevel 全活，touchconc_zext 腿仅剩边缘。
- R13B（touch-conc zaccel 第三透镜 + zext 持续，14 specs）：13 过筛 / 8 入库。screen 死 1：touch_conc_zaccel_x_dev_open_agree（oos_collapse：IS 全 horizon |t|<2，dev_open 门在 touch 加速度基上无 IS 显著性）。去重砍 9 条（3 个唯一因子）：zext_persist_dur_600s 被 persist_dur/wdi 版/ofi 版三方夹杀（ρ0.88-0.90，600s 长窗持续被 15s 家族吸收）；zext_prem_vel_agree_dur 被 ofi 版/persist/wdi 版夹杀（ρ0.89-0.90，premium 速度门冗余）；zaccel_x_premium_vel_agree 被 premium_conc 版吞（ρ0.92）后者再链式死于库因子 touch_conc_zvel_x_premium_agree（ρ0.89）——premium 第三透镜链全灭。入库：zext_ofi_agree_dur（+0.1850 t 21.6 家族最强）、zext_persist_dur_60s（+0.1782 t 16.5）、zext_fade_60s（−0.1277 t −13.5，contrarian 负号显著）、zaccel_x_fbi_agree（t 14.4，fbi = 新活透镜）、zaccel_x_fbi_lead30_agree（−0.0415@30s t −7.6 负号入库）、zaccel_x_range_pos_agree（t 11.3、retention 1.13）、zvel_x_wdi_veldiff_agree（t 14.9、4h）、zvel_x_premium_veldiff_agree（t 6.9 边缘）。
- R13C（共识聚合扩展，14 specs）：14 过筛 / 7 入库（零 screen 死）。去重砍 13 条（6 个唯一因子）：quad_one_odd 加权变体互杀——w_mean_abs 被 w_consensus_mean_abs 吞（ρ0.9994）、w_tri_max_abs 被两者吞（ρ0.9969-0.9977），只有共识均值加权存活；triple_odd_ofi 方向全被入库的 triple_odd_ofi_dur_w_agree_max_abs 及其链吸收（xwin_persist ρ0.89、w_odd_abs ρ0.86）；quad_two_two_flowarb_pair_dur 被 4 方夹杀（ρ0.86-0.94，flow-arbitrage 2-vs-2 无增量）；triple_odd_touchconc_xwin_persist_dur 被父本 triple_odd_touchconc_dur 吞（ρ0.91，touchconc 异议层跨窗持续不超同窗）。入库：five_one_odd_consensus_dur（+0.1474 t 28.0，五层超级多数共识新载体）、quad_consensus_xwin_persist_dur（+0.1803 t 21.7，跨窗共识持续）、quad_allagree_dur_w_maxz_abs（+0.1677 t 18.0，替换 premium_vel_x_ofi15_x_oir_double_agree）、odd_wdi_quad_dur（+0.1587 t 20.6）、quad_wdi_one_odd_consensus_dur（+0.1330 t 17.0）、triple_odd_ofi_dur_w_agree_max_abs（t 8.4，替换 triple_odd_ofi_dur）、quad_two_two_fast_pair_dur（t 7.4 边缘，2-vs-2 唯一存活）。
- R13D（duration 加权新 base + run-length 体制，14 specs）：12 过筛 / 8 入库。screen 死 2：range_pos_vel_triple_agree_dur_w_vel_abs（is_dead，全 horizon IC≈0）、dev_open_vel_x_wdiz_agree_dur_w_vel_abs（oos_collapse，15/30s IS 负 → OOS 正符号翻转）——|vel| 幅度加权对锚速度 duration 是毒药（同轮同向 2/2 死）。去重砍 4：touchconc_zext_persist_dur_w_ext_depth 对 touchconc_zext_spell_dur ρ0.9983 近克隆（spell 形胜出）、range_pos_vel_x_agree_dur_x_oir_abs_15s 负于库因子 range_pos_vel_x_oir_x_touchzvel_triple_15s（ρ0.9892）、touchconc_zaccel_ofi_x_fbi_zvel_joint_dur 被 touchconc_zaccel_ofi_agree_dur 吞（ρ0.9252）、touchconc_oir_ofi_agree_maxrun_300s 被 touchconc_oir_ofi_agree_dur 吞（ρ0.8621，同 base maxrun 死于 duration——meanrun 活 maxrun 死）。入库：touchconc_ofi_dual_zext_persist_dur（+0.1435 t 26.7）、quad_one_odd_consensus_dur_w_consensus_mean_abs（+0.1249 t 26.1，替换未加权父本）、oir_fbi_zvel_agree_meanrun_300s（+0.0846@30s t 26.0，run-length 体制新载体、3h）、fbi_lead_quad_dur_w_lead_abs（−0.1208@15s t −20.0、4h 全负，替换 fbi_lead_ts_agree）、touchconc_zaccel_wdi_agree_dur_w_wdi_abs（t 17.1）、touchconc_zext_spell_dur（t 16.6，替换 touch_conc_zext_x_oir_agree）、dev_open_vel_x_zext_dur_x_wdi_abs_15s（t 14.6、retention 1.29、3h）、touchconc_zaccel_ofi_agree_dur_w_ofi15_abs（t 12.0）。

## 经验沉淀

- 新 GATE 第二轮：过筛率 53/56 = 94.6% 创新高（R12 为 39/56），入库 34 为新 gate 轮次新高（R12 为 19；旧 gate 轮次最高 R11 入库 47）。3 个 screen 死因全是 IS t 不显著/符号翻转/IC≈0，无一死于 |IC|≥0.03 地板——本轮候选清一色高 IC 的 agree/duration/共识家族，地板的结构性作用（拦截低 IC 高 t 病理格）继续潜伏，将在门控/极端类候选轮显现。
- R13A FBI_LEAD QUAD 第四腿换新源成功：touchconc 腿收益递减（zext 腿仅边缘 t 7.9），rangeposvel = 最强新第四腿（term_structure×rangeposvel quad t 28.8 本轮冠军 + base 版 t 24.2 双入库，日区间锚速度确认储备领先已抵达成交面）；premiumvel/premiumlevel 全活（4 个入库，premium 从 R8 的流信号正式升格为 quad 腿）；term_accel_hybrid（斜率+加速度同腿）活 t 23.3。加权变体 3/3 死于 ρ≥0.9995 近克隆（quad base 上加权饱和，印证 R12 watchlist 预言），唯一例外 w_spreadz_abs（ρ0.229、retention 1.33）——spread-z 是真正交的流动性状态维度，是剩余可挖加权轴。
- R13C 共识聚合是本轮最富面（7 入库、零 screen 死）：five_one_odd_consensus_dur（+0.1474 t 28.0）证明共识层数 4→5 扩展仍有效（超级多数持续时长）；quad_consensus_xwin_persist_dur（+0.1803）证明跨窗持续维度有效（仅 consensus 层活，touchconc/ofi 异议层 xwin 全被父本吞并）；加权共识第三次弑父（w_consensus_mean_abs 替换 quad_one_odd_consensus_dur，延续 R11/R12 定律）；quad_allagree_dur_w_maxz_abs 跨家族替换 premium_vel double_agree。2-vs-2 分裂几乎全灭（fast_pair 边缘 t 7.4、ofi_pair/flowarb_pair 死于去重）：「谁反对」比「如何分裂」信息量大。
- R13B TOUCH-CONC 第三透镜清点：fbi 是新活透镜（zaccel_x_fbi_agree t 14.4，但 fbi_lead30 版转负号 −0.0415——慢领先确认下的 touch 加速度方向含义翻转）；range_pos 活（t 11.3、retention 1.13）；premium 链全灭（premium_vel 链式死、premium_conc 被库因子 touch_conc_zvel_x_premium_agree ρ0.89 吞并）——premium 的正确消费姿势是作 quad 腿（R13A）而非 touch-conc 门；dev_open 门 screen 死（IS 全不显著）。zext 家族：ofi agree duration 最强（+0.1850）、60s persist 活而 600s 被 15s 家族吸收（持续时长尺度 60s 是上限）；zext_fade_60s 负号显著（−0.1277 t −13.5，极端浓度消退 = contrarian 信号首次以负号形式入库）；veldiff 减法形式按透镜分裂：fbi 死（R12）而 wdi/premium 活（t 14.9/6.9），乘法活/除法死定律不变。
- R13D 新载体与新死律：run-length 体制 meanrun_300s 活（oir_fbi_zvel_agree_meanrun_300s t 26.0、3 horizons）而同 base maxrun 死于 duration（ρ0.86）——episode 平均长度是比最大长度更稳的载体；dual-zext persist（touchconc 与 ofi 同时极端持续）t 26.7 强；|vel| 幅度加权是毒药（2/2 死，对照 R12 的 |z|/|ofi| 加权活——加权权重要么是信念幅度要么是共识幅度，速度幅度不行）；fbi_lead_quad_dur_w_lead_abs 以全负号入库（−0.1208@15s t −20.0、4h）并替换同为负号的 fbi_lead_ts_agree：lead 加权 duration 把R6 冠军 ts_agree 的负号信号提纯放大，负号因子与正号因子同等待遇入库（IC 显著性为准）。
- 去重账本：51 kill events = 29 new-vs-new（19 个唯一候选被砍）+ 22 条对库记录（6 真替换 + 10 链式记录 killer 本轮即死 + 6 重复记录打已死因子）。真替换 6（连续第六轮 ≥5）：4 条加权/duration 弑父（共识加权替换未加权共识、zext spell 替换 zext×oir agree、zext_ofi_agree_dur 替换 zext_persist_dur、triple_odd_ofi 加权替换 base）+ 2 条跨家族（allagree_maxz 替换 premium_vel double_agree、fbi_lead_quad_dur 替换 fbi_lead_ts_agree）。库账本 297 → 331，累计替换 30 → 36，有效库 267 → 295。watchlist 56 对新高：rangeposvel quad 对 base triple ρ0.849 贴墙、five_one 对 consensus_mean_abs 加权版 ρ0.792——下轮 rangepos/共识扩展变体预期批量落 watchlist。
- 下轮种子：活面 = rangeposvel 第四腿深化（ρ0.849 贴墙，需换维：duration/加权/跨腿混合）、premiumvel 第四腿加权与 duration 化、共识扩展（five_one 加权/跨窗、wdi 共识加权）、meanrun 体制移植到其他 base（touchconc/premium/odd）、spread-z 加权移植到其他 quad、负号因子家族化（fbi_lead duration 负号链、zext_fade 负号链）。死向回避：|vel| 幅度加权、dev_open×touch-conc 门、premium×touch-conc 第三透镜、600s 长窗 persist、flowarb 2-vs-2、quad base 上非 spread-z 加权、touchconc zext ext_depth 加权（近克隆）。

## 归档

- library/candidates.json 键 `iter003_round13`；scratch-iter003/：round13_admitted_detail.json、round13_deathmap.json、本报告。服务器副本 /data/factor_lzt/prod/iterations/iter003_round13/。
