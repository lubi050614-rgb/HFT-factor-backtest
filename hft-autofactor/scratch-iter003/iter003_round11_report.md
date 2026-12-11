# iter-003 第11轮评估报告（588000，59 列宽表持续迭代）

日期：2026-08-10　批次：iter003_round11
前置：库 231；本轮按经验定向挖 4 个方向。

## 一句话结果

56 个候选 → eval-v2 门槛过 55 → 对 231 因子库 pooled Spearman 去重砍 18 → **入库 47，库总计 278**。

## 批次构成

| 组 | 个数 | 过筛 | 入库 |
|---|---|---|---|
| R11A | 14 | 14 | 13 |
| R11B | 14 | 14 | 8 |
| R11C | 14 | 13 | 13 |
| R11D | 14 | 14 | 13 |

## 入库因子（按最强 OOS |t| 排序）

| 因子 | 含义 | 过几个h | 最强 OOS IC（t） | 面板\|ρ\| |
|---|---|---|---|---|
| fbi_lead_x_oir_x_ofi_x_touchconc_quad | Maximal four-layer confirmation of the r… | 2 | 15s +0.1160（+64.26） | 0.358 |
| triple_odd_oir_dur | Which layer's dissent carries the inform… | 4 | 60s +0.1026（+59.44） | 0.66 |
| triple_odd_touchconc_dur | Which layer's dissent carries the inform… | 4 | 30s +0.0876（+37.11） | 0.249 |
| touchconc_ofi_mismatch_ext_dur | Conviction-concentrated executable-vs-fl… | 5 | 15s +0.1142（+35.89） | 0.268 |
| fbi_lead_accel_x_oir_x_ofi_triple | Flow-confirmed building lead: the admitt… | 2 | 30s +0.1122（+35.34） | 0.394 |
| touchconc_lead_agree_dur | Sustained reserve-to-executable alignmen… | 5 | 30s +0.0899（+32.76） | 0.226 |
| oir_fbi_zvel_mismatch_dur_x_fbi_extreme1p5 | Deep-commitment layer decoupling: the ad… | 2 | 15s +0.0799（+29.89） | 0.188 |
| touchconc_oir_ofi_agree_dur | Sustained full alignment on the champion… | 5 | 30s +0.0923（+27.51） | 0.306 |
| touch_conc_zext_x_premium_agree | Premium-backed extreme queue-piling: the… | 1 | 15s +0.1148（+22.03） | 0.341 |
| touchconc_ofi_mismatch_stretch_dur | Mismatch duration concentrated on stretc… | 4 | 30s +0.0864（+20.46） | 0.287 |
| oir_fbi_zvel_mismatch_dur_w_oir_abs | Conviction-scaled layer decoupling: the … | 4 | 15s +0.1548（+20.10） | 0.439 |
| touch_conc_zaccel_x_oir_x_ofi_triple | Accelerating queue-piling at the executa… | 3 | 30s +0.1424（+18.58） | 0.473 |
| oir_fbi_zvel_mismatch_dur_x_oir_extreme1p5 | Regime-concentrated layer decoupling: th… | 3 | 15s +0.0962（+17.11） | 0.29 |
| triple_disagree_resolved_dur | Disagreement-regime resolution phase: th… | 5 | 30s +0.0891（+16.87） | 0.354 |
| oir_fbi_zvel_resolved_dur | Intra-book split resolution phase: the t… | 5 | 30s +0.0881（+16.41） | 0.281 |
| touch_conc_zext_x_oir_agree | Flow-confirmed extreme queue-piling: the… | 3 | 15s +0.1476（+15.49） | 0.491 |
| fbi_lead_term_structure_x_oir_x_ofi_triple | Flow-confirmed propagation speed: the ad… | 2 | 15s +0.1484（+14.82） | 0.411 |
| fbi_lead_x_oir_x_touchconc_triple | Display-leg swap of the champion triple:… | 2 | 15s +0.1142（+14.39） | 0.468 |
| fbi_lead30_x_touchconc_x_ofi_triple | Flow-backed touch-ratified slow lead: th… | 1 | 15s +0.0852（+13.43） | 0.314 |
| touch_conc_zvel_x_premium_x_oir | Three-leg confirmation of executable que… | 2 | 15s +0.1769（+11.86） | 0.512 |
| touchconc_ofi_mismatch_dur_x_prem_stretch | Executable migration against the live or… | 4 | 15s +0.0564（+11.03） | 0.114 |
| touch_conc_zaccel_x_premium_x_oir | Fully confirmed accelerating queue-pilin… | 2 | 15s +0.1584（+10.70） | 0.463 |
| touchconc_ofi_mismatch_dur_x_range_stretch | Executable migration against the live or… | 3 | 15s +0.0721（+9.91） | 0.193 |
| touch_conc_zext_x_ofi_agree | Flow-fed extreme queue-piling: the touch… | 1 | 15s +0.1202（+9.21） | 0.345 |
| range_pos_vel_x_oir_x_premium_agree_15s | Premium-supported envelope travel: the 1… | 3 | 15s +0.1114（+8.83） | 0.274 |
| dev_open_zaccel_x_oir_x_premium_div_15s | Accelerating unsupported open-anchor str… | 3 | 15s +0.0951（+8.36） | 0.383 |
| oir_fbi_zvel_mismatch_deep_dur | Deep-signed, deep-dominant velocity spli… | 1 | 30s +0.0505（+7.86） | 0.091 |
| touch_conc_zaccel_x_premium_agree | Premium-regime-confirmed accelerating qu… | 2 | 15s +0.0814（+6.92） | 0.347 |
| fbi_lead30_x_oir_div_x_ofi15 | Stale-trap confirmation of the deeper-la… | 2 | 15s -0.0921（-6.81） | 0.507 |
| dev_open_vel_x_oir_x_premium_zext_agree_15s | The most over-extended open-anchor state… | 2 | 30s +0.0461（+6.65） | 0.115 |
| fbi_lead_x_oir_div_x_ofi15 | Aggressor-bait confirmation of the fade … | 2 | 15s -0.0910（-6.62） | 0.505 |
| range_pos_accel_x_oir_x_premium_div_15s | Convex exhaustion at the envelope's edge… | 3 | 15s +0.0838（+6.62） | 0.318 |
| dev_open_zaccel_x_oir_x_premium_agree_15s | Premium-supported curvature of the open-… | 2 | 15s +0.1149（+5.85） | 0.34 |
| range_pos_accel_x_oir_x_premium_mom_div_15s | Convex envelope travel against the premi… | 3 | 15s +0.1012（+5.84） | 0.308 |
| dev_open_vel_x_oir_x_premium_mom_div_15s | Open-anchor stretch against the premium … | 3 | 15s +0.0973（+5.69） | 0.182 |
| range_pos_vel_x_oir_x_premium_zext_agree_15s | Range-edge over-extension under a stretc… | 2 | 30s +0.0464（+5.63） | 0.079 |
| range_pos_accel_x_oir_x_premium_agree_15s | Premium-supported convex envelope travel… | 4 | 15s +0.0961（+5.57） | 0.256 |
| range_pos_vel_x_oir_x_premium_mom_div_15s | Envelope travel against the premium prog… | 2 | 15s +0.0939（+4.69） | 0.155 |
| dev_open_vel_x_oir_x_premium_div_15s | Unsupported open-anchor stretch: the 30s… | 3 | 15s +0.0698（+4.46） | 0.132 |
| touch_conc_zvel_x_fbi_lead_agree | Reserve-backed queue-piling pulse: the 1… | 2 | 30s +0.0297（+4.12） | 0.106 |
| range_pos_accel_x_oir_x_premium_zext_agree_15s | Convex over-extension at the range edge:… | 2 | 15s +0.0455（+3.98） | 0.084 |
| triple_odd_ofi_dur | Which layer's dissent carries the inform… | 3 | 30s +0.0660（+3.89） | 0.281 |
| range_pos_vel_x_oir_x_premium_div_15s | Envelope travel with the premium divergi… | 3 | 15s +0.0723（+3.69） | 0.128 |
| fbi_lead_x_oir_div_x_touchconc | Display-ratified fade: the admitted 15s … | 2 | 30s -0.0140（-2.79） | 0.094 |
| fbi_lead30_x_oir_div_x_touchconc | Stale-display fade: the admitted 30s-lag… | 2 | 30s -0.0148（-2.79） | 0.103 |
| fbi_lead_x_oir_x_ofi_extreme1p5_triple | Extreme-conviction subset of the champio… | 1 | 15s +0.0254（+2.73） | 0.062 |
| touch_conc_zaccel_x_fbi_lead_agree | Reserve-led acceleration of executable q… | 2 | 15s -0.0246（-2.60） | 0.113 |

## 去重

砍 18 个：

- **premium_conc_mismatch_dur_x_stretch**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=10.14 (3h)
- **oir_zvel_1p5sig_extreme_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.18 (4h)
- **fbi_lead_accel_x_oir_x_touchconc_triple**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.46 (2h)
- **fbi_lead_x_touchconc_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=13.88 (2h)
- **fbi_lead_x_oir_x_ofi_triple**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=61.94 (2h)
- **oir_ofi_mismatch_recency_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=2.68 (4h)
- **oir_fbi_zvel_agree_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.56 (4h)
- **triple_disagree_ext_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=21.37 (5h)
- **oir_ofi_mismatch_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=3.68 (3h)
- **oir_ofi_agree_ext_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=7.43 (4h)
- **dev_open_vel_x_oir_x_premium_agree_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=9.02 (3h)
- **oir_fbi_zvel_mismatch_ext_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.69 (5h)
- **oir_ofi_mismatch_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=3.68 (3h)
- **oir_ofi_mismatch_recency_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=2.68 (4h)
- **touchconc_ofi_mismatch_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.58 (4h)
- **premium_conc_agree_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.51 (5h)
- **oir_ofi_mismatch_ext_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=3.80 (3h)
- **touch_conc_zvel_x_oir_x_ofi_triple**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.94 (2h)

观察名单（0.70–0.85，记账不砍）：
- touch_conc_zaccel_x_premium_x_oir x touch_conc_zvel_x_premium_x_oir rho=+0.843
- touchconc_ofi_mismatch_stretch_dur x touchconc_ofi_mismatch_dur rho=+0.842
- fbi_lead_x_oir_x_touchconc_triple x fbi_lead_x_oir_agree rho=+0.842
- triple_disagree_resolved_dur x touchconc_oir_ofi_agree_dur rho=+0.838
- touchconc_ofi_mismatch_ext_dur x touchconc_ofi_mismatch_dur rho=+0.827
- touch_conc_zaccel_x_premium_agree x touch_conc_zvel_x_premium_agree rho=+0.827
- touch_conc_zvel_x_premium_x_oir x premium_vel_x_oir_agree rho=+0.825
- oir_fbi_zvel_mismatch_dur_w_oir_abs x oir_fbi_zvel_mismatch_dur rho=+0.824
- touch_conc_zvel_x_premium_x_oir x touch_conc_zvel_x_premium_agree rho=+0.820
- touch_conc_zvel_x_premium_x_oir x premium_vel_x_oir_x_touchconc_agree rho=+0.815
- triple_odd_touchconc_dur x premium_conc_mismatch_dur rho=+0.815
- touch_conc_zvel_x_premium_x_oir x premium_vel_x_oir_agree_fbi_div rho=+0.808
- triple_odd_touchconc_dur x touchconc_ofi_mismatch_stretch_dur rho=+0.803
- triple_disagree_resolved_dur x touch_conc_asym_zvel_15s rho=+0.800
- touchconc_lead_agree_dur x triple_disagree_dur rho=+0.799
- triple_disagree_resolved_dur x touchconc_ofi_mismatch_dur rho=+0.797
- fbi_lead_x_oir_div_x_ofi15 x fbi_lead30_x_oir_div_x_ofi15 rho=+0.794
- oir_fbi_zvel_mismatch_dur_w_oir_abs x oir_vel_accel_div_15s rho=+0.792
- triple_odd_touchconc_dur x triple_disagree_dur rho=+0.791
- touchconc_ofi_mismatch_ext_dur x touchconc_ofi_mismatch_stretch_dur rho=+0.786
- oir_fbi_zvel_mismatch_dur_w_oir_abs x oir_vel_jerk_div_15s rho=+0.786
- touchconc_ofi_mismatch_ext_dur x triple_odd_touchconc_dur rho=+0.785
- touchconc_oir_ofi_agree_dur x premium_conc_agree_dur rho=+0.776
- touchconc_ofi_mismatch_stretch_dur x premium_conc_mismatch_dur rho=+0.775
- touchconc_ofi_mismatch_ext_dur x triple_disagree_dur rho=+0.775
- range_pos_accel_x_oir_x_premium_div_15s x range_pos_accel_x_oir_x_premium_mom_div_15s rho=+0.773
- touchconc_oir_ofi_agree_dur x touch_conc_asym_zvel_15s rho=+0.767
- touchconc_ofi_mismatch_ext_dur x premium_conc_mismatch_dur rho=+0.766
- touch_conc_zaccel_x_premium_agree x oir_lead_x_premium_div rho=-0.764
- range_pos_vel_x_oir_x_premium_agree_15s x range_pos_vel_oir_agree_15s rho=+0.762
- triple_disagree_resolved_dur x touchconc_ofi_mismatch_stretch_dur rho=+0.759
- touchconc_ofi_mismatch_stretch_dur x touch_conc_asym_zvel_15s rho=+0.759
- range_pos_vel_x_oir_x_premium_agree_15s x range_pos_vel_triple_agree_15s rho=+0.755
- touchconc_lead_agree_dur x premium_conc_agree_dur rho=+0.755
- touch_conc_zaccel_x_premium_agree x touch_conc_zaccel_x_premium_x_oir rho=+0.754
- oir_fbi_zvel_mismatch_dur_w_oir_abs x touch_conc_asym_zvel_15s rho=+0.752
- oir_fbi_zvel_resolved_dur x oir_vel_accel_div_15s rho=+0.751
- oir_fbi_zvel_resolved_dur x oir_vel_jerk_div_15s rho=+0.750
- dev_open_zaccel_x_oir_x_premium_div_15s x dev_open_zaccel_x_oir_agree_15s rho=+0.749
- touch_conc_zaccel_x_premium_x_oir x premium_vel_x_oir_agree rho=+0.749
- touchconc_oir_ofi_agree_dur x touchconc_lead_agree_dur rho=+0.748
- touchconc_ofi_mismatch_stretch_dur x triple_disagree_dur rho=+0.747
- touchconc_ofi_mismatch_ext_dur x touch_conc_asym_zvel_15s rho=+0.746
- touch_conc_zaccel_x_premium_agree x fbi_lead_x_premium_div rho=-0.746
- fbi_lead_x_oir_x_touchconc_triple x fbi_lead_ts_agree_x_oir_agree rho=+0.743
- touchconc_lead_agree_dur x premium_conc_mismatch_dur rho=+0.742
- dev_open_zaccel_x_oir_x_premium_div_15s x range_pos_accel_x_oir_x_premium_div_15s rho=+0.740
- oir_fbi_zvel_mismatch_dur_w_oir_abs x wdi_zvel_extreme_15s rho=+0.740
- triple_odd_touchconc_dur x touchconc_lead_agree_dur rho=+0.737
- touch_conc_zaccel_x_premium_x_oir x premium_vel_x_oir_x_touchconc_agree rho=+0.736
- range_pos_vel_x_oir_x_premium_agree_15s x range_pos_vel_x_touchconc_agree_15s rho=+0.735
- touch_conc_zvel_x_premium_x_oir x premium_vel_x_ofi15_x_oir_double_agree rho=+0.735
- touchconc_ofi_mismatch_ext_dur x premium_conc_agree_dur rho=+0.734
- fbi_lead_x_oir_x_touchconc_triple x fbi_lead_accel_x_oir_agree rho=+0.733
- triple_odd_touchconc_dur x touch_conc_asym_zvel_15s rho=+0.732
- oir_fbi_zvel_mismatch_deep_dur x fullbook_imb_vel_accel_div_15s rho=+0.732
- range_pos_accel_x_oir_x_premium_div_15s x range_pos_accel_x_oir_agree_15s rho=+0.730
- touchconc_ofi_mismatch_ext_dur x touchconc_lead_agree_dur rho=+0.730
- oir_fbi_zvel_mismatch_deep_dur x fullbook_imb_vel15_accel60_div_15s rho=+0.729
- touchconc_ofi_mismatch_ext_dur x triple_disagree_resolved_dur rho=+0.729
- fbi_lead_accel_x_oir_x_ofi_triple x fbi_lead_x_oir_x_ofi_triple rho=+0.726
- touchconc_oir_ofi_agree_dur x premium_conc_mismatch_dur rho=+0.725
- triple_disagree_resolved_dur x oir_vel_accel_div_15s rho=+0.725
- touchconc_ofi_mismatch_stretch_dur x premium_conc_agree_dur rho=+0.724
- triple_disagree_resolved_dur x oir_vel_jerk_div_15s rho=+0.724
- touch_conc_zaccel_x_premium_x_oir x premium_vel_x_oir_agree_fbi_div rho=+0.722
- touchconc_oir_ofi_agree_dur x oir_vel_accel_div_15s rho=+0.720
- touch_conc_zext_x_oir_agree x touch_conc_zext_x_ofi_agree rho=+0.718
- touchconc_oir_ofi_agree_dur x oir_vel_jerk_div_15s rho=+0.718
- oir_fbi_zvel_mismatch_dur_w_oir_abs x oir_vel_accel_div_ts_agree rho=+0.718
- oir_fbi_zvel_resolved_dur x touchconc_oir_ofi_agree_dur rho=+0.717
- touchconc_ofi_mismatch_stretch_dur x touchconc_lead_agree_dur rho=+0.716
- range_pos_accel_x_oir_x_premium_mom_div_15s x range_pos_accel_x_oir_agree_15s rho=+0.715
- triple_disagree_resolved_dur x triple_odd_touchconc_dur rho=+0.713
- fbi_lead_x_oir_div_x_ofi15 x range_pos_vel_x_oir_div_15s rho=+0.709
- fbi_lead_x_oir_div_x_touchconc x fbi_lead30_x_oir_div_x_touchconc rho=+0.708
- fbi_lead_accel_x_oir_x_ofi_triple x fbi_lead_accel_x_oir_agree rho=+0.707
- oir_fbi_zvel_resolved_dur x touch_conc_asym_zvel_15s rho=+0.707
- oir_fbi_zvel_mismatch_dur_w_oir_abs x oir_fbi_zvel_resolved_dur rho=+0.707
- range_pos_vel_x_oir_x_premium_zext_agree_15s x range_pos_accel_x_oir_x_premium_zext_agree_15s rho=+0.705
- touch_conc_zaccel_x_premium_x_oir x touch_conc_zvel_x_premium_agree rho=+0.704
- fbi_lead_x_oir_x_touchconc_triple x fbi_lead_x_oir_x_ofi_x_touchconc_quad rho=+0.703
- fbi_lead30_x_oir_div_x_ofi15 x range_pos_vel_x_oir_div_15s rho=+0.702
- touch_conc_zaccel_x_premium_agree x fbi_lead30_x_premium_div rho=-0.702
- touch_conc_zext_x_oir_agree x premium_div_x_touchconc_extreme rho=-0.701
- touchconc_lead_agree_dur x touch_conc_asym_zvel_15s rho=+0.700

## 死因地图

| 组/模式 | 个数 | 因子 |
|---|---|---|
| R11C/oos_collapse | 1 | touch_conc_zvel_x_fbi_lead30_agree |

- R11A (lag-lineage triple confirmation + weighting): 14/14 pass, 13 admitted. Dedup death (1): fbi_lead_accel_x_oir_x_touchconc_triple rho 0.971 vs library fbi_lead_accel_x_oir_agree -- at the ACCELERATION level the oir leg alone subsumes the touchconc triple (contrast round-10's 30s-lag level, where touchconc beat oir). The fade cells' ofi15 third legs kept their NEGATIVE signs (fbi_lead_x_oir_div_x_ofi15 -0.0910 @15s, fbi_lead30_x_oir_div_x_ofi15 -0.0921 @15s) though weaker than the parents and horizon-shifted to 15s; the touchconc third legs are near-dead (-0.014 / -0.015 with inflated retention). The quad fbi_lead_x_oir_x_ofi_x_touchconc_quad (t 64.26, new project-high) superseded its triple parent (the round-10 61.94-t factor) at rho 0.956. Magnitude-weighted oir_fbi_zvel_mismatch_dur_w_oir_abs (+0.1548, 4 horizons) coexists with its parent at rho 0.824; the deep-extremity gate oir_fbi_zvel_mismatch_dur_x_fbi_extreme1p5 superseded library oir_zvel_1p5sig_extreme_15s at rho 0.998.
- R11B (duration deepening): 14/14 pass, 8 admitted -- the round's largest dedup loss (6 deaths). The surviving signal is the odd-man-out decomposition (triple_odd_oir_dur +0.1026 @60s t 59.4, triple_odd_touchconc_dur +0.0876 @30s, triple_odd_ofi_dur +0.0660, all 3-4 horizons) plus the resolution flips and extremity-weighted touchconc_ofi forms. Dedup deaths: triple_disagree_ext_dur rho 0.913 vs parent (extremity reweight of the aggregate adds nothing); oir_ofi_agree_ext_dur rho 0.909 vs parent; oir_fbi_zvel_mismatch_ext_dur rho 0.876 vs parent; oir_ofi_mismatch_recency_dur killed twice (rho 0.936 vs oir_ofi_mismatch_dur, rho 0.875 vs the ext sibling -- recency weighting subsumed); oir_fbi_zvel_agree_dur rho 0.918 vs its resolution sibling (the flip form is strictly richer); and oir_ofi_mismatch_ext_dur rho 0.854 vs triple_odd_ofi_dur in the first within-round chain -- it had itself just superseded library oir_ofi_mismatch_dur at rho 0.909 in the same record. Pattern: decompositions by WHICH layer carry new information; frequency-to-extremity reweights of the oir_ofi pair carry the same information re-emphasized and die.
- R11C (touch-concentration cluster): 13/14 pass, 13 admitted, ZERO dedup deaths -- first dedup-clean family since R9B. Screen death (1, the round's only): touch_conc_zvel_x_fbi_lead30_agree (oos_collapse -- the 30s-lag deep-lead agree gate cannot confirm a 15s touch pulse out of sample). With the admitted-but-near-dead fbi_lead agree gates (touch_conc_zvel_x_fbi_lead_agree +0.0297, touch_conc_zaccel_x_fbi_lead_agree -0.0246), deep-lead agreement on touch z-kinematics is now dead or near-dead in three consecutive forms. The cluster's live surface: premium-confirmed zvel/zaccel (+0.1769 / +0.1584 @15s, the round's top two), zext agree gates (+0.1476 / +0.1202 / +0.1148), the zaccel double-flow triple that superseded the round-10 champion at rho 0.854, and the two champion-layer regime durations (touchconc_oir_ofi_agree_dur, touchconc_lead_agree_dur, both 5/5 horizons).
- R11D (anchor x premium contrarian port): 14/14 pass, 13 admitted. Dedup death (1): dev_open_vel_x_oir_x_premium_agree_15s rho 0.891 vs library dev_open_vel_x_oir_agree_15s -- the premium agree leg adds nothing over the bare oir gate. All 13 admitted cells are weakly POSITIVE (+0.046 .. +0.115) with inflated retention (9 of 13 above 1.0, max range_pos_vel_x_oir_x_premium_zext_agree_15s at 2.01): round-10's uniformly negative fbi_lead x premium contrarian surface did NOT port to the anchor bases -- without the reserve over-extension semantics the constructions degenerate into weak continuation echoes of the anchor itself, and the premium leg contributes no directional information.

## 经验沉淀

- ODD-MAN-OUT DISSENT DECOMPOSITION IS A NEW SIGNAL SOURCE: decomposing the admitted aggregate triple_disagree_dur by WHICH layer dissents yielded three live cells with distinct interpretations -- triple_odd_oir_dur (+0.1026 @60s, 4 horizons, t 59.4): the resting book alone dissenting against aligned flow + touch is stale quoting left behind, resolution runs WITH flow/touch against the odd layer; triple_odd_touchconc_dur (+0.0876 @30s, 4 horizons): executable touch dissenting alone is committed, costly, therefore informed posture; triple_odd_ofi_dur (+0.0660 @30s, 3 horizons). The decomposition is strictly richer than the aggregate: triple_odd_ofi absorbed the whole oir_ofi_mismatch lineage in a within-round chain (oir_ofi_mismatch_dur -> oir_ofi_mismatch_ext_dur -> triple_odd_ofi_dur). Resolution-flip durations also live (triple_disagree_resolved_dur +0.0891 @30s 5/5 horizons, superseding library premium_conc_agree_dur at rho 0.855; oir_fbi_zvel_resolved_dur +0.0881 @30s 5/5, superseding its own agree twin). Extremity weighting lives ONLY on the touchconc_ofi pair (touchconc_ofi_mismatch_ext_dur +0.1142 @15s, 5/5 horizons, beating the parent's coverage; stretch form +0.0864 @30s) and died by dedup on every oir_ofi / oir_fbi / triple aggregate pair. Rule: decompose durations by WHICH layer (orthogonal information); do NOT reweight them by HOW MUCH (same information re-emphasized -> rho 0.876-0.913 dedup deaths).
- PREMIUM CONFIRMATION MAKES THE TOUCH CLUSTER'S NEW TOP, AND CURVATURE REPLACES THE CHAMPION: touch_conc_zvel_x_premium_x_oir (+0.1769 OOS IC @15s, retention 0.73) and touch_conc_zaccel_x_premium_x_oir (+0.1584, retention 0.76) are the round's top two by the honest ranking -- the premium regime as a confirming gate on touch z-kinematics concentrates the signal further than the double-flow gate did. And touch_conc_zaccel_x_oir_x_ofi_triple (+0.1424 @30s) SUPERSEDED the round-10 champion touch_conc_zvel_x_oir_x_ofi_triple (+0.2061) at rho 0.854 -- exactly at the dedup wall, t 18.58 vs 16.94: the champion lineage has moved from velocity to curvature. The zext agree-gate family is live across legs (zext_x_oir_agree +0.1476 3 horizons, zext_x_ofi_agree +0.1202, zext_x_premium_agree +0.1148). Champion-layer regime durations live at full horizon coverage: touchconc_oir_ofi_agree_dur (+0.0923 @30s, 5/5) and touchconc_lead_agree_dur (+0.0899 @30s, 5/5). Caution: the premium-confirmed touch neighborhood is near-saturated -- the round champion sits at rho 0.843 vs its zaccel sibling, 0.825 vs premium_vel_x_oir_agree, 0.820 vs its own premium-agree parent, 0.815 vs premium_vel_x_oir_x_touchconc_agree; further premium legs there risk dedup.
- QUAD CONFIRMATION REACHED -- AND IMMEDIATELY CONSUMED ITS PARENT: fbi_lead_x_oir_x_ofi_x_touchconc_quad (+0.1160 @15s, t 64.26 -- new project-high OOS t, gate-only per the round-7 rule) superseded fbi_lead_x_oir_x_ofi_triple (the round-10 61.94-t factor) at rho 0.956. The convexity recipe still works but the IC did NOT rise (parent +0.1184 vs quad +0.1160) while coverage dropped: the coverage-vs-conviction trade on the fbi_lead lineage has peaked -- t went up, IC went flat. Elsewhere on the lineage: fbi_lead_accel_x_oir_x_ofi_triple (+0.1122 @30s) admitted, its touchconc sibling dedup-dead (rho 0.971 vs the library oir-agree parent -- at the acceleration level the oir leg subsumes touchconc); fbi_lead_term_structure_x_oir_x_ofi_triple (+0.1484 @15s) -- the ofi third leg on term structure works, staying under the fade-lineage rho wall.
- MAGNITUDE-WEIGHTING AND EXTREMITY GATES ON SLOW LAYERS BOTH LIVE: oir_fbi_zvel_mismatch_dur_w_oir_abs (+0.1548 @15s, 4 horizons, retention 0.78) beats its unweighted parent (+0.1187) and coexists at rho 0.824 -- weighting the velocity-split duration by oir regime MAGNITUDE concentrates it without losing coverage. Extremity GATING also lives at 1.5 sigma on the slow layers (oir_fbi_zvel_mismatch_dur_x_oir_extreme1p5 +0.0962 @15s 3 horizons; x_fbi_extreme1p5 +0.0799, superseding library oir_zvel_1p5sig_extreme_15s at rho 0.998 -- the round-6 pattern holds: 1.5-sigma gates live where 3-sigma dies). The premium extremity cell premium_conc_mismatch_dur_x_stretch was itself superseded at rho 0.998 by touchconc_ofi_mismatch_dur_x_prem_stretch -- near-clones built from different layer pairs.
- THE CONTRARIAN PREMIUM SURFACE IS BASE-SPECIFIC -- THE ANCHOR PORT FAILS: round-10's fbi_lead x premium cells were uniformly NEGATIVE (reserve over-extension -> fade); porting the identical agree/div/mom_div/zext constructions onto the dev_open / range_pos anchor bases yields 13 admissions that are all weakly POSITIVE (+0.046 .. +0.115) with inflated retention (9 of 13 above 1.0, max 2.01). Without the reserve-lead semantics the constructions degenerate into weak continuation echoes of the anchor itself; the premium leg contributes no directional information (dev_open_vel_x_oir_x_premium_agree_15s dedup-killed at rho 0.891 by its own no-premium library parent). Rule: interaction recipes do not port their SIGN semantics across bases; the ret>1 cluster here is IS->OOS divergence on weak-IC cells, not actionable strength.
- FADE THIRD LEGS SPLIT BY LEG QUALITY, AND DEEP-LEAD AGREEMENT ON TOUCH KINEMATICS IS DEAD: the fade cells' ofi15 third legs preserved the designed NEGATIVE sign (fbi_lead_x_oir_div_x_ofi15 -0.0910 @15s, fbi_lead30 version -0.0921) but weakened versus the parents (-0.1099 / -0.1540) and shifted horizon to 15s -- the ofi leg concentrates timing but dilutes the slower fade edge; the touchconc third legs are near-dead (-0.014 / -0.015, inflated retention 1.25 / 1.38). On the touch side, deep-lead agreement gating is now dead or near-dead in three consecutive forms: touch_conc_zvel_x_fbi_lead30_agree (oos_collapse, the round's only screen death), touch_conc_zaccel_x_fbi_lead_agree (-0.0246), touch_conc_zvel_x_fbi_lead_agree (+0.0297) -- a lagged reserve agreement cannot confirm a fast touch pulse. The fade cells remain adjacent to the fbi_lead_oir_zvel_diff watchlist wall (rho 0.817-0.822 from round 10); no new fade pairing should be attempted without checking that wall first.
- R12 DIRECTION: (a) odd-man-out extension -- extremity-weighted odd durations, odd-duration x resolution-flip interactions, premium/wdi as a fourth dissenting layer, odd-of-odd sequences; (b) premium-confirmed touch cluster is near-saturated (champion at rho 0.815-0.843 vs four neighbors) -- extend the zaccel lineage with NON-premium legs (ofi, term structure, jerk/derivative of zaccel) instead of more premium variants; (c) quad lineage -- fbi_lead-accel quad, quad x extremity gate (respecting the peaked convexity: only legs from unused layers); (d) port magnitude-weighting (the w_oir_abs success) onto other admitted durations (touchconc_ofi_mismatch_dur, triple_odd_*); (e) anchor bases -- keep anchor x double-flow cells, DROP all premium legs. AVOID: deep-lead agree gates on touch z-kinematics (dead x3), anchor x premium in any form, frequency->extremity reweights of oir_ofi-pair durations, premium-signed mismatch durations, mismatch break event thresholds, oir_lead x premium agree gates, reordered admitted products (rho 1.0 trap), single fast-flow gates on anchor velocity, ofi30/60 premium gates, ti conditioners, trade-timing bases, spread-conditioned premium, cancel_ratio_60s / order_arrival_60s (NaN on SSE), microprice_dev as anything but a panel-correlation check, book_slope/shape family, fbi_lead60 alone.

## 归档

- library/candidates.json 键 `iter003_round11`；scratch-iter003/：round11_admitted_detail.json、round11_deathmap.json、本报告。服务器副本 /data/factor_lzt/prod/iterations/iter003_round11/。
