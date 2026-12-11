# iter-003 第7轮评估报告（588000，59 列宽表持续迭代）

日期：2026-08-06　批次：iter003_round7
前置：库 114；本轮按经验定向挖 4 个方向。

## 一句话结果

56 个候选 → eval-v2 门槛过 48 → 对 114 因子库 pooled Spearman 去重砍 85 → **入库 17，库总计 131**。

## 批次构成

| 组 | 个数 | 过筛 | 入库 |
|---|---|---|---|
| R7A | 14 | 14 | 8 |
| R7B | 14 | 12 | 3 |
| R7C | 14 | 8 | 1 |
| R7D | 14 | 14 | 5 |

## 入库因子（按最强 OOS |t| 排序）

| 因子 | 含义 | 过几个h | 最强 OOS IC（t） | 面板\|ρ\| |
|---|---|---|---|---|
| oir_zjerk_ts_agree | Timescale-confirmation jerk on the touch… | 4 | 30s +0.0616（+71.77） | 0.236 |
| oir_zjerk_extreme_decay_15s | Recency-decayed touch-imbalance JERK: th… | 5 | 300s +0.0125（+52.97） | 0.156 |
| oir_vel_accel_div_ts_agree | Timescale-confirmation exhaustion on the… | 5 | 15s +0.1816（+20.49） | 0.496 |
| oir_zaccel_3scale_agree | Three-scale consensus acceleration on th… | 3 | 15s +0.1010（+19.86） | 0.325 |
| oir_vel_jerk_div_15s | Touch-rebuild velocity coasting without … | 5 | 15s +0.1730（+16.16） | 0.463 |
| fullbook_imb_vel15_accel60_div_15s | Fast broad-book exhaustion without slow-… | 4 | 15s +0.0856（+12.13） | 0.117 |
| oir_zaccel_1p5sig_gate_15s | Threshold-gated touch-imbalance accelera… | 3 | 15s +0.0594（+11.72） | 0.169 |
| microprice_dev_zjerk_1p5sig_gate_15s | Threshold-gated microprice-pressure JERK… | 3 | 15s +0.0424（+7.20） | 0.133 |
| depth5_imb_vel_accel_div_15s | Visible-stack overextension vs its curva… | 3 | 15s +0.1125（+6.80） | 0.285 |
| fullbook_imb_zvel_ts_agree | Timescale-confirmation velocity on the b… | 2 | 15s +0.0983（+6.56） | 0.279 |
| depth5_imb_zaccel_ts_agree | Timescale-confirmation acceleration on t… | 1 | 15s +0.0647（+6.21） | 0.204 |
| lastgap_zaccel_ts_agree | Timescale-confirmation acceleration on a… | 1 | 15s +0.0172（+4.34） | 0.137 |
| fullbook_imb_zaccel_1p5sig_gate_15s | Threshold-gated full-book imbalance acce… | 3 | 15s +0.0217（+3.70） | 0.03 |
| ofi_30s_zvel_ts_agree | Timescale-confirmation velocity on the i… | 4 | 900s +0.0199（+3.70） | 0.147 |
| ofi_30s_zaccel_ts_agree | Timescale-confirmation acceleration on t… | 3 | 900s +0.0160（+3.55） | 0.076 |
| fullbook_imb_zaccel_3scale_agree | Three-scale consensus acceleration on th… | 1 | 15s +0.0411（+3.22） | 0.167 |
| oir_vel_accel_div_2p5sig_gate_15s | Threshold-gated touch-imbalance exhausti… | 1 | 300s +0.0192（+2.18） | 0.08 |

## 去重

砍 85 个：

- **microprice_dev_vel_accel_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.16 (5h)
- **microprice_dev_zaccel_extreme_decay_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.96 (5h)
- **microprice_dev_vel_accel_div_decay_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.85 (5h)
- **microprice_dev_zsnap_extreme_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=7.27 (3h)
- **microprice_dev_zjerk_extreme_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=13.63 (4h)
- **microprice_dev_vel_accel_div_ts_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=18.31 (5h)
- **microprice_dev_zjerk_flataccel_cond_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=13.17 (4h)
- **microprice_dev_zaccel_ts_agree_decay_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=20.24 (5h)
- **oir_zaccel_ts_agree_decay_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=21.38 (5h)
- **microprice_dev_zvel_ts_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=18.08 (4h)
- **microprice_dev_zaccel_ts_agree_decay_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=20.24 (5h)
- **microprice_dev_zaccel_ts_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=21.29 (5h)
- **fullbook_imb_zaccel_ts_agree_decay_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=3.28 (3h)
- **microprice_dev_zjerk_ts_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=42.17 (3h)
- **oir_vel_accel_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.92 (5h)
- **oir_zjerk_flataccel_cond_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=13.72 (5h)
- **microprice_dev_zjerk_flataccel_cond_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=13.17 (4h)
- **microprice_dev_zaccel_3scale_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.83 (3h)
- **microprice_dev_zaccel_ts_agree_decay_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=20.24 (5h)
- **microprice_dev_zaccel_ts_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=21.29 (5h)
- **microprice_dev_vel_accel_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.16 (5h)
- **fullbook_imb_zjerk_flataccel_cond_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=2.06 (1h)
- **microprice_dev_zjerk_flataccel_cond_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=13.17 (4h)
- **fullbook_imb_vel_accel_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=12.08 (4h)
- **microprice_dev_zjerk_extreme_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=13.63 (4h)
- **oir_vel_accel_div_decay_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.57 (5h)
- **microprice_dev_vel_accel_div_decay_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.85 (5h)
- **oir_vel15_accel60_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.27 (5h)
- **oir_vel15_accel60_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.27 (5h)
- **microprice_dev_vel_accel_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.16 (5h)
- **microprice_dev_vel_accel_div_decay_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.85 (5h)
- **microprice_dev_vel_accel_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.16 (5h)
- **oir_vel_accel_div_decay_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.57 (5h)
- **fullbook_imb_level_vel_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=6.07 (1h)
- **fullbook_imb_vel_jerk_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=12.11 (4h)
- **microprice_dev_vel_accel_div_decay_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.85 (5h)
- **oir_zaccel_extreme_decay_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.47 (5h)
- **oir_zjerk_extreme_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.41 (5h)
- **fullbook_imb_vel_accel_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=12.08 (4h)
- **microprice_dev_zaccel_extreme_decay_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.96 (5h)
- **microprice_dev_zjerk_extreme_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=13.63 (4h)
- **oir_zaccel_extreme_decay_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.47 (5h)
- **fullbook_imb_zaccel_extreme_decay_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=5.98 (4h)
- **oir_accel_vel_div_inv_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.43 (5h)
- **microprice_dev_zaccel_extreme_decay_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.96 (5h)
- **oir_vel15_accel60_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.27 (5h)
- **microprice_dev_zaccel_extreme_decay_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.96 (5h)
- **oir_jerk_vel_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=8.08 (4h)
- **microprice_dev_vel_accel_div_decay_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.85 (5h)
- **fullbook_imb_vel_accel_div_decay_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=11.10 (4h)
- **oir_accel_vel_div_inv_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.43 (5h)
- **microprice_dev_zvel_ts_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=18.08 (4h)
- **oir_zvel_ts_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=19.45 (3h)
- **oir_zjerk_flataccel_cond_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=13.72 (5h)
- **microprice_dev_zvel_ts_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=18.08 (4h)
- **microprice_dev_vel_accel_div_ts_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=18.31 (5h)
- **microprice_dev_zjerk_flataccel_cond_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=13.17 (4h)
- **fullbook_imb_vel_accel_div_decay_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=11.10 (4h)
- **oir_accel_jerk_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=19.05 (5h)
- **oir_accel_vel_div_inv_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.43 (5h)
- **fullbook_imb_vel_accel_div_decay_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=11.10 (4h)
- **oir_jerk_vel_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=8.08 (4h)
- **oir_jerk_vel_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=8.08 (4h)
- **oir_jerk_vel_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=8.08 (4h)
- **oir_jerk_vel_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=8.08 (4h)
- **fullbook_imb_vel_accel_div_ts_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=5.41 (2h)
- **ofi_30s_vel_accel_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=4.72 (4h)
- **depth5_imb_zvel_extreme_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=6.63 (2h)
- **ofi_60s_vel_accel_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=4.04 (2h)
- **microprice_dev_zsnap_extreme_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=7.27 (3h)
- **oir_zsnap_extreme_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=7.38 (3h)
- **oir_zsnap_extreme_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=7.38 (3h)
- **microprice_dev_zsnap_extreme_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=7.27 (3h)
- **microprice_dev_zsnap_extreme_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=7.27 (3h)
- **oir_zsnap_extreme_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=7.38 (3h)
- **oir_zsnap_extreme_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=7.38 (3h)
- **microprice_dev_zsnap_extreme_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=7.27 (3h)
- **oir_zsnap_extreme_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=7.38 (3h)
- **microprice_dev_zsnap_extreme_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=7.27 (3h)
- **oir_jerk_vel_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=8.08 (4h)
- **oir_accel_vel_div_inv_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.43 (5h)
- **oir_zsnap_extreme_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=7.38 (3h)
- **microprice_dev_zsnap_extreme_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=7.27 (3h)
- **oir_zaccel_extreme_decay_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.47 (5h)
- **microprice_dev_zaccel_extreme_decay_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.96 (5h)

观察名单（0.70–0.85，记账不砍）：
- oir_zaccel_extreme_15s x oir_zjerk_extreme_15s rho=+0.847
- wdi_zvel_extreme_15s x oir_vel_accel_div_15s rho=+0.834
- oir_vel_jerk_div_15s x wdi_zvel_extreme_15s rho=+0.831
- oir_vel_accel_div_ts_agree x oir_vel_accel_div_15s rho=+0.830
- ofi_concord_x_spread_z x ofi_persist_x_spread_z rho=+0.826
- oir_zjerk_extreme_decay_15s x oir_zaccel_extreme_15s rho=+0.825
- oir_vel_accel_div_ts_agree x oir_vel_jerk_div_15s rho=+0.823
- fullbook_imb_zaccel_extreme_15s x fullbook_imb_zjerk_extreme_15s rho=+0.817
- oir_zaccel_ts_agree x wdi_zaccel_ts_agree rho=+0.815
- ofi_30s_zvel_ts_agree x ofi_30s_zvel_extreme_15s rho=+0.799
- mid_roll_range_pos_300s x rv_asym_300s rho=+0.794
- conc_imb_z_300s x hidden_bid_support_z_300s rho=-0.792
- ofi_concord_wide_gate x ofi_persist_wide_gate rho=+0.791
- fullbook_imb_zvel_ts_agree x fullbook_imb_vel_accel_div_15s rho=+0.788
- iopv_vel_drift_300s x rv_asym_300s rho=+0.784
- flow_divergence_120s x flow_divergence_300s rho=+0.783
- conc_imb_z_300s x top5_book_div_z_300s rho=+0.778
- oir_vel_jerk_div_15s x oir_z_cross_vel_15s rho=+0.774
- oir_z_cross_vel_15s x oir_vel_accel_div_15s rho=+0.771
- ofi_15s_zaccel_extreme_15s x ofi_15s_zvel_extreme_15s rho=+0.770
- depth5_delta_30s x wdi_mom_30s rho=+0.767
- mid_day_range_pos x dev_from_open_bps rho=+0.767
- oir_zjerk_ts_agree x oir_zaccel_ts_agree rho=+0.765
- oir_z_cross_vel_15s x oir_zcross_x_rvhi rho=+0.763
- flow_divergence_120s x flow_divergence_60s rho=+0.763
- oir_zaccel_3scale_agree x oir_zaccel_ts_agree rho=+0.757
- oir_zaccel_1p5sig_gate_15s x microprice_dev_zjerk_1p5sig_gate_15s rho=+0.750
- fullbook_imb_zvel_ts_agree x fullbook_imb_vel15_accel60_div_15s rho=+0.746
- wdi_z_cross_vel_15s x oir_z_cross_vel_15s rho=+0.740
- wdi_zvel_extreme_15s x depth5_imb_zvel_extreme_15s rho=+0.738
- oir_vel_accel_div_2p5sig_gate_15s x oir_zaccel_2p5sig_extreme_15s rho=+0.734
- div_pos_frac_300s x hidden_imb_pos_frac_300s rho=-0.733
- ofi_30s_zvel_ts_agree x ofi_15s_z_120s rho=+0.731
- oir_vel_jerk_div_15s x oir_zaccel_extreme_15s rho=+0.730
- wdi_zvel_2sig_extreme_15s x wdi_zvel_neg_extreme_15s rho=-0.728
- range_pos_x_spread_z x dev_open_x_spread_z rho=+0.728
- depth5_imb_vel_accel_div_15s x wdi_zvel_extreme_15s rho=+0.727
- wdi_mom_180s x top5_book_div_z_300s rho=+0.726
- fullbook_imb_zaccel_3scale_agree x fullbook_imb_zaccel_ts_agree rho=+0.725
- ofi_concord_15_60 x ofi_sign_persist_60s rho=+0.723
- oir_vel_accel_div_ts_agree x oir_zaccel_ts_agree rho=+0.723
- depth5_imb_vel_accel_div_15s x hidden_bid_support_z_vel_15s rho=-0.721
- ofi_per_depth_z_300s x iopv_vel_z_300s rho=+0.721
- ti60_z_cross_vel_15s x ltns_z_cross_vel_15s rho=+0.721
- oir_zaccel_extreme_15s x oir_vel_accel_div_15s rho=+0.713
- ofi_per_depth_z_300s x slope_gated_ofi_300s rho=+0.713
- log_mid_ret_120s x mid_roll_range_pos_300s rho=+0.710
- oir_vel_accel_div_ts_agree x oir_mom_60s rho=+0.709
- depth5_imb_zvel_extreme_15s x depth5_imb_zaccel_extreme_15s rho=+0.706
- mid_day_range_pos x div_pos_frac_300s rho=-0.703
- oir_vel_accel_div_ts_agree x wdi_zvel_extreme_15s rho=+0.701
- oir_zaccel_extreme_15s x oir_zaccel_ts_agree rho=+0.701

## 死因地图

| 组/模式 | 个数 | 因子 |
|---|---|---|
| R7B/panel_duplicate | 2 | oir_level_vel_div_15s, microprice_dev_level_vel_div_15s |
| R7C/oos_collapse | 5 | ofi_30s_zjerk_extreme_15s, ofi_60s_zjerk_extreme_15s, fullbook_imb_zjerk_ts_agree, oir_zjerk_vel_agree_15s, fullbook_imb_zsnap_extreme_15s |
| R7C/retention_or_sign | 1 | depth5_imb_zjerk_extreme_15s |

- R7A (ts_agree propagation): 14/14 pass the screen; 6 die in dedup (rho>0.85 vs parent ts_agree factors). Base hierarchy confirmed: oir > fullbook/depth5 > microprice (marginal) > lastgap/ofi_30s (weak -- the ofi_30s ts_agree variants survive only at the 900s horizon with IC ~0.02, a different slow regime).
- R7B (division forms): vel_jerk_div LIVE on oir (15s OOS IC +0.173, retention 0.84) and fullbook_imb_vel15_accel60_div admits; level_vel_div DEAD as panel_duplicate on both bases (rho>0.85 vs the library) -- level/velocity carries nothing new; remaining depth5/microprice division variants dedup against their oir counterparts.
- R7C (jerk): only the timescale-confirmed jerk survives (1/14 admitted, oir_zjerk_ts_agree); the extreme/vel-agree jerk forms OOS-collapse on ofi_30s/ofi_60s/fullbook (5 deaths) plus one retention fail on depth5 -- 3rd-derivative extremes are noise without confirmation.
- R7D (decay/gates): the ONLY family with zero screen failures (14/14 pass) -- modifiers of live prototypes are near-safe transforms -- but 9/14 die in dedup (rho>0.85 vs the parent): gates refine amplitude, they do not orthogonalize. 1p5sig gates admit on oir + microprice_dev, consistent with the R6 1.5sig-live/3sig-dead sweep.

## 经验沉淀

- METHODOLOGY CAVEAT: RECORD OOS t-VALUES ARE SELECTION-INFLATED. oir_zjerk_ts_agree t=71.77 (30s) and oir_zjerk_extreme_decay_15s t=52.97 (300s) reproduce EXACTLY under independent recomputation (5 OOS daily ICs 20250924-30: mean +0.0616, std 0.0019, ICIR 32.1), but t = ICIR x sqrt(5) on an n=5-day OOS block, with the best horizon selected by max|OOS t|, inflates low-variance series. The honest summary is OOS IC level + retention: +0.0616 / 0.76 for oir_zjerk_ts_agree -- and its h=15 row actually has a HIGHER OOS IC (+0.0812, t=17.65) than the t-selected 'best' h=30. Henceforth rank candidates by OOS IC level and retention; use OOS t only as the gate.
- TIMESCALE-CONFIRMATION (ts_agree) REMAINS THE RICHEST TEMPLATE: R7A 14/14 screen-pass, 8 admitted. oir_vel_accel_div_ts_agree is the round's IC champion (15s OOS IC +0.1816, t 20.49, retention 0.80, passes all 5 horizons) -- ts_agree amplification applied to the round-6 velocity-exhaustion division form works. oir_zaccel_3scale_agree (15s +0.1010, t 19.86) shows 3-scale sign agreement (15s x 60s x 300s) is a stricter, cleaner confirmation gate than the 2-scale form. Generalization quality decays along the base: oir > fullbook/depth5 > microprice (marginal) > lastgap/ofi_30s (weak).
- JERK (3rd derivative) VERDICT IS SPLIT: the timescale-confirmed jerk is LIVE (oir_zjerk_ts_agree passes 4 horizons 15-120s, max panel corr 0.236 -- genuinely orthogonal to the library), but jerk-extreme gating OOS-COLLAPSES on every non-oir base (5 of 6 R7C screen failures). The 3rd derivative is too noisy to threshold alone; only the confirmed form carries signal.
- DIVISION FAMILY GAINS A SECOND LIVE FORM: oir_vel_jerk_div_15s (vel/(1+|jerk|), 15s OOS IC +0.1730, retention 0.84, t 16.16) joins vel_accel_div as a working exhaustion quotient; fullbook_imb_vel15_accel60_div_15s (+0.0856, t 12.13) also admits. level_vel_div is DEAD -- panel_duplicate on both bases: level/velocity adds no new information.
- 1.5-SIGMA AMPLITUDE GATES STAY LIVE (consistent with the R6 sweep): zaccel/zjerk 1p5sig_gate variants admit on oir (t 11.72) and microprice_dev (t 7.20). R7D is the only family with zero screen failures (14/14 pass) -- modifiers of live prototypes are near-safe transforms -- but 9 of 14 die in dedup (rho>0.85 vs the parent factor): gates refine amplitude, they do not orthogonalize.
- DEDUP IS NOW THE BINDING CONSTRAINT AND STARTED SUPERSEDING LIBRARY FACTORS: 85 kill events over 35 unique candidates; template families emit clones at rho 0.97-0.998 (microprice_dev_vel_accel_div_15s rho=0.998 vs oir_vel_accel_div_15s -- microprice_dev is effectively an oir surrogate, stop template expansion on it). For the first time 4 library factors were superseded in the dedup record by stronger R7 variants at rho>=0.92: oir_vel_accel_div_15s -> oir_vel_jerk_div_15s (rho 0.995), fullbook_imb_vel_accel_div_15s -> vel15_accel60_div (0.971), oir_zjerk_extreme_15s -> its decay variant (0.971), depth5_imb_zvel_extreme_15s -> depth5_imb_vel_accel_div_15s (0.918). candidates.json is append-only, so library_total=131 still counts the 4 superseded; effective distinct count is 127.
- SATURATION SIGNAL + R8 DIRECTION: the watchlist is dense in the rho 0.80-0.85 band INSIDE the oir/wdi velocity-exhaustion cluster (oir_zaccel_extreme x oir_zjerk_extreme 0.847; wdi_zvel_extreme x oir_vel_accel_div 0.834; oir_vel_accel_div_ts_agree x oir_vel_accel_div_15s 0.830) -- further z-derivative/division templating on oir/wdi returns near-clones. Round 8 should prioritize NEW signal sources (premium/IOPV side, trade-arrival/size dynamics, cross-level book interactions) and new bases over more templates on the saturated cluster.

## 归档

- library/candidates.json 键 `iter003_round7`；scratch-iter003/：round7_admitted_detail.json、round7_deathmap.json、本报告。服务器副本 /data/factor_lzt/prod/iterations/iter003_round7/。
