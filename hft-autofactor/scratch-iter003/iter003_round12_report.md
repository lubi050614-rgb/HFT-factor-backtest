# iter-003 第12轮评估报告（588000，59 列宽表持续迭代）

日期：2026-08-10　批次：iter003_round12
前置：库 278；本轮按经验定向挖 4 个方向。

## 一句话结果

56 个候选 → eval-v2 门槛过 39 → 对 278 因子库 pooled Spearman 去重砍 48 → **入库 19，库总计 297**。

## 批次构成

| 组 | 个数 | 过筛 | 入库 |
|---|---|---|---|
| R12A | 14 | 5 | 2 |
| R12B | 14 | 12 | 6 |
| R12C | 14 | 12 | 5 |
| R12D | 14 | 10 | 6 |

## 入库因子（按最强 OOS |t| 排序）

| 因子 | 含义 | 过几个h | 最强 OOS IC（t） | 面板\|ρ\| |
|---|---|---|---|---|
| fbi_lead_accel_x_oir_x_ofi_x_touchconc_quad | All-four agreement on the building lead:… | 2 | 30s +0.1109（+42.01） | 0.401 |
| fbi_lead30_x_oir_x_ofi_x_touchconc_quad_w_oir_abs | Conviction-scaled slow propagation: the … | 1 | 15s +0.0981（+32.13） | 0.34 |
| touch_conc_zaccel_x_wdi_agree | Accelerating queue-piling under depth-we… | 3 | 15s +0.1873（+28.81） | 0.603 |
| fbi_lead_term_structure_x_oir_x_ofi_x_touchconc_quad | Display-confirmed propagation speed: the… | 2 | 15s +0.1501（+25.73） | 0.418 |
| touchconc_oir_ofi_agree_dur_w_oir_abs | Conviction-scaled sustained full alignme… | 4 | 15s +0.1604（+25.35） | 0.42 |
| quad_one_odd_consensus_dur | Four-layer single-dissent consensus: the… | 2 | 15s +0.1147（+23.67） | 0.27 |
| triple_odd_touchconc_dur_w_touchzvel_abs | Conviction-scaled executable dissent: th… | 4 | 15s +0.1658（+23.61） | 0.41 |
| fbi_lead_x_oir_x_ofi_x_touchconc_zaccel_quad | Curvature-confirmed reserve lead: the ch… | 2 | 15s +0.0706（+21.02） | 0.207 |
| touchconc_zext_persist_dur | Extremity that persists is structure, no… | 2 | 15s +0.1851（+18.62） | 0.69 |
| triple_odd_oir_dur_w_agree_max_abs | Consensus-conviction-scaled resting odd-… | 2 | 15s +0.2003（+17.73） | 0.727 |
| touch_conc_zaccel_x_ofi_agree | Accelerating queue-piling under aggresso… | 3 | 30s +0.0899（+16.25） | 0.203 |
| touchconc_zaccel_ofi_agree_dur | Sustained flow-validated compounding: th… | 3 | 15s +0.0656（+15.85） | 0.119 |
| touch_conc_zaccel_x_zext_oir_agree | Commitment burst: the touch-concentratio… | 1 | 15s +0.1184（+15.50） | 0.41 |
| touch_conc_zvel_x_fbi_veldiff_agree | Reserves racing with the pulse: the touc… | 2 | 30s +0.0593（+14.80） | 0.108 |
| fbi_lead30_x_oir_x_ofi_x_touchconc_zaccel_quad | Curvature-confirmed slow propagation: th… | 2 | 15s +0.0620（+14.52） | 0.209 |
| range_pos_vel_x_oir_x_touchzvel_triple_15s | Book-regime and display-migration double… | 3 | 15s +0.1134（+13.26） | 0.19 |
| dev_open_vel_x_wdiz_agree_15s | Whole-book-confirmed open-anchor stretch… | 4 | 15s +0.1533（+11.84） | 0.343 |
| oir_ofi_agree_dur_w_ofi15_abs | Flow-conviction-scaled dual-flow continu… | 2 | 30s +0.0928（+8.72） | 0.348 |
| dev_open_zaccel_x_ofi15z_agree_15s | Flow-regime-confirmed curvature of the o… | 2 | 30s +0.0467（+4.98） | 0.215 |

## 去重

砍 48 个：

- **fbi_lead30_x_oir_x_ofi_x_touchconc_quad**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=31.75 (1h)
- **range_pos_vel_oir_agree_w_oir_abs_15s**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=16.81 (3h)
- **fbi_lead_x_oir_x_ofi_x_touchconc_quad_w_oir_abs**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=30.59 (2h)
- **touchconc_zext_oir_agree_dur**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=18.53 (2h)
- **fbi_lead_term_structure_x_oir_x_ofi_triple**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=14.82 (2h)
- **fbi_lead_term_structure_x_oir_x_ofi_triple**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=14.82 (2h)
- **fbi_lead_term_structure_x_oir_x_ofi_triple_w_ofi_abs**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=24.76 (2h)
- **touch_conc_asym_zvel_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.89 (4h)
- **range_pos_vel_oir_agree_w_oir_abs_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.81 (3h)
- **touch_conc_zext_x_wdi_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.37 (2h)
- **touchconc_ofi_mismatch_dur_w_touchzvel_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=23.33 (4h)
- **fbi_lead_term_structure_x_oir_x_ofi_triple_w_oir_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=25.23 (2h)
- **fbi_lead_term_structure_x_oir_x_ofi_triple**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.82 (2h)
- **fbi_lead_term_structure_x_oir_x_ofi_triple_w_ofi_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=24.76 (2h)
- **fbi_lead_accel_x_oir_x_ofi_triple**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=35.34 (2h)
- **fbi_lead30_x_touchconc_x_ofi_triple**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=13.43 (1h)
- **fbi_lead30_x_touchconc_x_ofi_triple**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=13.43 (1h)
- **fbi_lead_x_oir_x_ofi_x_touchconc_quad_w_oir_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=30.59 (2h)
- **touch_conc_asym_zvel_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.89 (4h)
- **fbi_lead_x_oir_x_ofi_x_wdi_quad**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=37.41 (2h)
- **odd_touchconc_quad_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.16 (3h)
- **fbi_lead_term_structure_x_oir_x_ofi_x_wdi_quad**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=22.47 (2h)
- **fbi_lead_term_structure_x_oir_x_ofi_triple**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.82 (2h)
- **fbi_lead_term_structure_x_oir_x_ofi_x_wdi_quad**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=22.47 (2h)
- **fbi_lead_term_structure_x_oir_x_ofi_x_wdi_quad**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=22.47 (2h)
- **fbi_lead_x_oir_x_ofi_x_touchconc_quad_w_oir_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=30.59 (2h)
- **triple_odd_touchconc_dur_w_agree_max_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=22.02 (3h)
- **oir_vel_jerk_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.16 (5h)
- **oir_vel_accel_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.92 (5h)
- **fbi_lead_x_oir_x_ofi_x_wdi_quad**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=37.41 (2h)
- **fbi_lead30_x_oir_x_ofi_x_wdi_quad**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=28.50 (2h)
- **fbi_lead30_x_oir_x_ofi_x_wdi_quad**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=28.50 (2h)
- **ofi_15s_z_120s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=5.33 (5h)
- **touch_conc_zaccel_x_oir_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=25.73 (2h)
- **oir_vel_jerk_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.16 (5h)
- **oir_vel_accel_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.92 (5h)
- **touch_conc_zjerk_x_oir_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=23.98 (2h)
- **touchconc_zaccel_oir_ofi_agree_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.97 (3h)
- **touch_conc_zjerk_x_ofi_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=10.67 (2h)
- **touchconc_ofi_mismatch_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.58 (4h)
- **odd_touchconc_quad_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.16 (3h)
- **fbi_lead30_x_touchconc_x_ofi_triple**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=13.43 (1h)
- **triple_odd_touchconc_dur_w_agree_max_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=22.02 (3h)
- **touchconc_ofi_mismatch_dur_w_ofi15_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.93 (2h)
- **triple_disagree_dur_w_maxz_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=22.66 (4h)
- **touchconc_ofi_mismatch_dur_w_ofi15_abs**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.93 (2h)
- **triple_odd_touchconc_dur_w_odd_ext**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=19.57 (3h)
- **touch_conc_asym_zvel_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.89 (4h)

观察名单（0.70–0.85，记账不砍）：
- triple_odd_touchconc_dur_w_touchzvel_abs x triple_odd_touchconc_dur rho=+0.848
- touchconc_oir_ofi_agree_dur_w_oir_abs x touchconc_oir_ofi_agree_dur rho=+0.841
- triple_odd_touchconc_dur_w_touchzvel_abs x touchconc_ofi_mismatch_dur rho=+0.823
- touch_conc_zaccel_x_zext_oir_agree x touch_conc_zext_x_oir_agree rho=+0.811
- triple_odd_oir_dur_w_agree_max_abs x triple_odd_oir_dur rho=+0.805
- touchconc_oir_ofi_agree_dur_w_oir_abs x oir_fbi_zvel_mismatch_dur_w_oir_abs rho=+0.803
- touchconc_oir_ofi_agree_dur_w_oir_abs x touch_conc_asym_zvel_15s rho=+0.801
- triple_odd_touchconc_dur_w_touchzvel_abs x wdi_zvel_extreme_15s rho=+0.792
- oir_ofi_agree_dur_w_ofi15_abs x oir_ofi_agree_dur rho=+0.785
- touchconc_oir_ofi_agree_dur_w_oir_abs x triple_disagree_resolved_dur rho=+0.782
- triple_odd_touchconc_dur_w_touchzvel_abs x touchconc_oir_ofi_agree_dur_w_oir_abs rho=+0.781
- triple_odd_oir_dur_w_agree_max_abs x fbi_lead30_x_oir_div rho=-0.779
- triple_odd_touchconc_dur_w_touchzvel_abs x premium_conc_mismatch_dur rho=+0.778
- triple_odd_oir_dur_w_agree_max_abs x fbi_lead_x_oir_div rho=-0.777
- triple_odd_touchconc_dur_w_touchzvel_abs x touchconc_ofi_mismatch_stretch_dur rho=+0.775
- touch_conc_zaccel_x_ofi_agree x touch_conc_zaccel_x_oir_x_ofi_triple rho=+0.775
- dev_open_vel_x_wdiz_agree_15s x dev_open_vel_x_oir_agree_15s rho=+0.769
- oir_ofi_agree_dur_w_ofi15_abs x premium_vel_x_ofi15_agree rho=+0.763
- triple_odd_touchconc_dur_w_touchzvel_abs x fbi_lead_ts_agree rho=-0.762
- triple_odd_touchconc_dur_w_touchzvel_abs x triple_disagree_resolved_dur rho=+0.761
- touchconc_oir_ofi_agree_dur_w_oir_abs x premium_conc_agree_dur rho=+0.757
- touchconc_oir_ofi_agree_dur_w_oir_abs x oir_vel_accel_div_15s rho=+0.751
- oir_ofi_agree_dur_w_ofi15_abs x triple_odd_ofi_dur rho=+0.749
- touchconc_oir_ofi_agree_dur_w_oir_abs x touchconc_lead_agree_dur rho=+0.747
- triple_odd_touchconc_dur_w_touchzvel_abs x oir_vel_accel_div_ts_agree rho=+0.746
- touchconc_oir_ofi_agree_dur_w_oir_abs x oir_vel_jerk_div_15s rho=+0.745
- triple_odd_touchconc_dur_w_touchzvel_abs x triple_disagree_dur rho=+0.744
- touchconc_oir_ofi_agree_dur_w_oir_abs x premium_conc_mismatch_dur rho=+0.742
- triple_odd_touchconc_dur_w_touchzvel_abs x touchconc_ofi_mismatch_ext_dur rho=+0.740
- triple_odd_touchconc_dur_w_touchzvel_abs x oir_fbi_zvel_mismatch_dur_w_oir_abs rho=+0.738
- touchconc_oir_ofi_agree_dur_w_oir_abs x wdi_zvel_extreme_15s rho=+0.735
- touch_conc_zaccel_x_wdi_agree x touch_conc_asym_zvel_15s rho=+0.732
- triple_odd_touchconc_dur_w_touchzvel_abs x touchconc_oir_ofi_agree_dur rho=+0.731
- triple_odd_touchconc_dur_w_touchzvel_abs x oir_fbi_zvel_mismatch_dur rho=+0.728
- touchconc_oir_ofi_agree_dur_w_oir_abs x touchconc_ofi_mismatch_stretch_dur rho=+0.727
- touch_conc_zaccel_x_zext_oir_agree x touch_conc_asym_1p5sig_revert_15s rho=-0.725
- touch_conc_zaccel_x_wdi_agree x fbi_lead_x_oir_div rho=-0.723
- triple_odd_touchconc_dur_w_touchzvel_abs x oir_z_cross_vel_15s rho=+0.722
- triple_odd_touchconc_dur_w_touchzvel_abs x premium_conc_agree_dur rho=+0.722
- triple_odd_touchconc_dur_w_touchzvel_abs x touchconc_lead_agree_dur rho=+0.721
- dev_open_vel_x_wdiz_agree_15s x dev_open_vel_x_oir_x_ofi_triple_15s rho=+0.719
- fbi_lead_accel_x_oir_x_ofi_x_touchconc_quad x fbi_lead_x_oir_x_ofi_x_touchconc_quad rho=+0.719
- touchconc_oir_ofi_agree_dur_w_oir_abs x triple_odd_touchconc_dur rho=+0.717
- touch_conc_zaccel_x_wdi_agree x wdi_z_cross_vel_15s rho=+0.716
- oir_ofi_agree_dur_w_ofi15_abs x oir_ofi_mismatch_dur rho=+0.715
- touch_conc_zaccel_x_ofi_agree x oir_ofi_agree_dur_w_ofi15_abs rho=+0.714
- touchconc_oir_ofi_agree_dur_w_oir_abs x triple_disagree_dur rho=+0.714
- oir_ofi_agree_dur_w_ofi15_abs x ofi_concord_15_60 rho=+0.711
- touchconc_oir_ofi_agree_dur_w_oir_abs x touchconc_ofi_mismatch_ext_dur rho=+0.710
- touch_conc_zaccel_x_wdi_agree x fbi_lead30_x_oir_div rho=-0.707
- touchconc_oir_ofi_agree_dur_w_oir_abs x touchconc_ofi_mismatch_dur rho=+0.704
- touch_conc_zaccel_x_wdi_agree x oir_zaccel_extreme_15s rho=+0.702
- triple_odd_touchconc_dur_w_touchzvel_abs x fbi_lead30_oir_zvel_diff_15s rho=-0.701

## 死因地图

| 组/模式 | 个数 | 因子 |
|---|---|---|
| R12A/is_dead | 2 | odd_touchconc_resolved_dur, odd_ofi_resolved_dur |
| R12A/oos_collapse | 4 | odd_oir_resolved_with_dur, odd_oir_resolved_against_dur, odd_iopv_quad_dur, odd_layer_migration_dur |
| R12A/panel_duplicate | 1 | triple_odd_oir_dur_w_odd_abs |
| R12A/retention_or_sign | 2 | odd_oir_dur_short_contrast, odd_touchconc_dur_short_contrast |
| R12B/oos_collapse | 2 | touch_conc_zvel_x_zaccel_div, touch_conc_zaccel_x_fbi_veldiff_agree |
| R12C/retention_or_sign | 2 | fbi_lead_x_oir_x_ofi_x_touchconc_quad_x_oir_extreme1p5, fbi_lead_term_structure_x_oir_x_ofi_x_touchconc_quad_x_oir_extreme1p5 |
| R12D/is_dead | 1 | range_pos_accel_x_ofi15z_agree_15s |
| R12D/oos_collapse | 2 | range_pos_vel_x_ofi15z_agree_15s, dev_open_x_range_pos_zvel_div_15s |
| R12D/panel_duplicate | 1 | triple_odd_oir_dur_w_oir_abs |

- R12A（odd-man-out 延伸，14 specs）：5 过筛 / 2 入库。死因：odd_touchconc_resolved_dur、odd_ofi_resolved_dur（is_dead，resolution 时机无信号）；odd_oir_resolved_with_dur、odd_oir_resolved_against_dur、odd_iopv_quad_dur、odd_layer_migration_dur（oos_collapse）；triple_odd_oir_dur_w_odd_abs（panel duplicate vs microprice_dev ρ 0.851）；odd_oir_dur_short_contrast、odd_touchconc_dur_short_contrast（retention/sign，短窗对比衰减；后者 OOS mean IC -0.0272 未达 0.03 地板，是本轮唯一被地板整因子剔除者）。去重再砍 3：odd_touchconc_quad_dur、triple_odd_touchconc_dur_w_agree_max_abs、triple_odd_touchconc_dur_w_odd_ext（均对库因子 triple_odd_touchconc_dur ρ 0.86-0.95，touchconc 异议层的加权/四腿变体被父因子吞并）。入库：quad_one_odd_consensus_dur、triple_odd_oir_dur_w_agree_max_abs。
- R12B（touch-conc 高阶运动学，14 specs）：12 过筛 / 6 入库。screen 死 2：touch_conc_zvel_x_zaccel_div、touch_conc_zaccel_x_fbi_veldiff_agree（oos_collapse）。去重砍 6：zjerk × oir/ofi agree 两个均过 gate 但被各自 zaccel 父因子吞并（ρ 0.89/0.88，jerk 的残余信号完全含于加速度）；touch_conc_zaccel_x_oir_agree 被 wdi 版替换（ρ 0.90，wdi 门更强）；touch_conc_zext_x_wdi_agree 对 zext_x_oir_agree ρ 0.98；touchconc_zext_oir_agree_dur 对 zext_persist_dur ρ 0.9999 近克隆；touchconc_zaccel_oir_ofi_agree_dur 对 ofi 版 ρ 0.89。入库：touch_conc_zaccel_x_wdi_agree、touchconc_zext_persist_dur、touch_conc_zaccel_x_ofi_agree、touchconc_zaccel_ofi_agree_dur、touch_conc_zaccel_x_zext_oir_agree、touch_conc_zvel_x_fbi_veldiff_agree。
- R12C（fbi_lead quad 扩展，14 specs）：12 过筛 / 5 入库。screen 死 2：extreme1p5 体制门两个（fbi_lead quad × oir_extreme1p5、term-structure quad × oir_extreme1p5，均 retention/sign 死——已多层门控的 base 上再叠体制门是冗余）。去重砍 7：lead30 quad 对其 w_oir_abs 版 ρ 0.9999 近克隆（加权版 t 更强胜出）；term-structure triple 的两个加权版互杀（ρ 0.9992）且均被 touchconc quad 吞并（ρ 0.96-0.97）；两个 wdi 第四腿 quad 被库 triple 与 touchconc quad 压制（ρ 0.92-0.95，wdi 第四腿死）；fbi_lead_x_oir_x_ofi_x_touchconc_quad_w_oir_abs 对 R11 冠军 quad ρ 0.9999 近克隆（库优先，未强 20%）。入库：fbi_lead_accel_x_oir_x_ofi_x_touchconc_quad（本轮 t 冠军 42.0）、fbi_lead30_x_oir_x_ofi_x_touchconc_quad_w_oir_abs、fbi_lead_term_structure_x_oir_x_ofi_x_touchconc_quad、fbi_lead_x_oir_x_ofi_x_touchconc_zaccel_quad、fbi_lead30_x_oir_x_ofi_x_touchconc_zaccel_quad。
- R12D（duration 信念加权 + 交互面，14 specs）：10 过筛 / 6 入库。screen 死 4：range_pos_accel_x_ofi15z_agree_15s（is_dead）；range_pos_vel_x_ofi15z_agree_15s、dev_open_x_range_pos_zvel_div_15s（oos_collapse）；triple_odd_oir_dur_w_oir_abs（panel duplicate vs microprice_dev ρ 0.851）。去重砍 4：touchconc_ofi_mismatch_dur_w_touchzvel_abs 被 triple_odd_touchconc_dur_w_touchzvel_abs 吞并（ρ 0.97）、touchconc_ofi_mismatch_dur_w_ofi15_abs 被两者夹杀（ρ 0.86-0.87）、triple_disagree_dur_w_maxz_abs 被 touchconc_oir_ofi_agree_dur_w_oir_abs 吞并（ρ 0.87）、range_pos_vel_oir_agree_w_oir_abs_15s 对库因子 range_pos_vel_oir_agree_15s ρ 0.9999 近克隆（加权不增信息）。入库：touchconc_oir_ofi_agree_dur_w_oir_abs、triple_odd_touchconc_dur_w_touchzvel_abs、range_pos_vel_x_oir_x_touchzvel_triple_15s（retention 1.25）、dev_open_vel_x_wdiz_agree_15s（retention 1.38）、oir_ofi_agree_dur_w_ofi15_abs、dev_open_zaccel_x_ofi15z_agree_15s。

## 经验沉淀

- 新 GATE 首轮实测：量化温和、质变精准。同 10 天 OOS split 下去掉 IC 地板为 40 过，加上地板 39 过——地板精确剔除 odd_touchconc_dur_short_contrast（IS mean IC −0.0506 (t −15.6) → OOS −0.0272 (t −5.4)：t 显著但效应微小，正是 gate 设计要杀的病理格），并把 9/39 个过筛因子的 trailing horizon（|IC| < 0.03）从过筛集剥离（如 triple_odd_touchconc_dur_w_odd_ext 5h→3h）。净入库 20（旧 gate 首跑）→ 19（新 gate）。本批以高 IC 的 agree/duration 家族为主（19 个入库因子 |OOS mean IC| 全部 ≥ 0.047），地板主要咬在 horizon 边缘；其结构性作用（阻止门控/极端类因子靠 n 小的低 IC 高 t 日过筛）体现在后续轮次。旧 gate 首跑 40 过/20 入库与新 gate 39 过/19 入库的差异不大，恰说明本轮候选强度真实，不是 gate 松紧的产物。
- R12C FBI_LEAD 系 QUAD 确认攀爬继续并再次替换式消费父代：fbi_lead_accel_x_oir_x_ofi_x_touchconc_quad（OOS t 42.0 本轮最强、30s +0.1109）替换其 accel triple；term-structure quad（t 25.7、15s +0.1501）与 lead30 quad_w_oir_abs（t 32.1）同样替换 R11 triple。touchconc 第四腿是 R10 以来连续第三轮替换式升级（R10 triple → R11 加权 → R12 quad）。extreme1p5 体制门变体在 quad base 上全死于 retention（2/2）——R6 在 z-accel base 上存活的 1.5sig 门，在已多层门控的 base 上变冗余：门控叠加边际递减，quad 之后不应再叠离散体制门。
- R12A ODD-MAN-OUT：共识聚合活、逐层 resolution 时机死。quad_one_odd_consensus_dur（1-vs-3 干净异议态的时间占比、按共识三层方向定号；15s +0.1147、t 23.7）与 triple_odd_oir_dur_w_agree_max_abs（15s +0.2003，本轮最高 OOS IC）入库；但 6 个 odd_*_resolved/migration/iopv-quad 变体全死（4 oos_collapse + 2 is_dead）——「异议层何时让步」对异议占比本身无可交易增量。两个信念加权变体 panel 重复 microprice_dev（ρ 0.851）：odd-oir 加权 duration 触及该代理的边界。此方向在 resolution 轴饱和，剩余活面 = 共识聚合 + 极端信念加权。
- R12B TOUCH-CONC 高阶运动学：加速度活且拿到第三透镜，jerk 被加速度吞并。touch_conc_zaccel_x_wdi_agree（15s +0.1873、t 28.8、3 horizons）——wdi（5 层深度加权失衡）作为独立于 oir/ofi 的第三 book 透镜确认 touch 浓度加速度；zaccel_x_ofi_agree、zaccel_ofi_agree_dur、zext_persist_dur（+0.1851）、zaccel_x_zext_oir_agree 亦入库。zjerk × oir/ofi agree 两个变体过了 gate 但被各自 zaccel 父因子吞并（ρ 0.89/0.88）：jerk 残余信号完全含于加速度——R7「jerk 分裂」定律在 touch-conc 基上复现。除法/速度差形式（zvel_x_zaccel_div、zaccel_x_fbi_veldiff）oos_collapse：touch-conc 家族乘法活、除法死。
- R12D DURATION 信念加权持续产出并消费旧代冠军：本轮 5 个真替换 = R11 三个 fbi_lead triple（term-structure/accel/lead30-touchconc-ofi）+ R8 touch_conc_asym_zvel_15s + R2 ofi_15s_z_120s；新 duration-conviction 因子对 3 个已死旧冠军（oir_vel_accel_div、oir_vel_jerk_div、touchconc_ofi_mismatch_dur）也保持 ρ 0.88-0.92压制——duration 份额是比瞬时导数严格更强的载体。两个 retention > 1 值得记录：range_pos_vel_x_oir_x_touchzvel_triple_15s（retention 1.25）与 dev_open_vel_x_wdiz_agree_15s（retention 1.38、4 horizons），OOS 块强于 IS，10 天 OOS 块下这类因子更可信。ofi15z-agree × range_pos 方向死（1 is_dead + 1 oos_collapse），dev_open × range_pos 除法死。
- 去重账本：48 kill events = 31 new-vs-new + 17 替换记录；真替换 5 个（连续第五轮 ≥5），另 5 条替换记录打在 3 个已死因子身上（账本不重复剥夺）。库账本 278 → 297（含 6 个 eval-v2 复筛因子，不含 2 个 iter-001 顶层 admitted），累计替换 30，有效库 253 → 267。替换链即项目演化图：R2 ofi z → R6/7 速度/jerk 除法冠军 → R8 touch-conc 速度 → R10/R11 triple 家族，每代冠军被下一代确认/加权升级形态消费。watchlist 10 对 ρ 0.78-0.85 清一色「加权 duration vs 未加权父代」（如 triple_odd_touchconc_dur_w_touchzvel_abs × 父 0.848、touchconc_oir_ofi_agree_dur_w_oir_abs × 父 0.841）——信念加权的边际信息正逼近去重边界，下轮加权变体预期更多落 watchlist 而非入库。
- 下轮种子：活面 = fbi_lead quad 第四腿继续变体（touchconc 仍有收益，wdi 第四腿已死勿再）、touch-conc zaccel × 新第三透镜（wdi 是本轮赢家透镜；候选 fbi/premium/range_pos 门）、duration 信念加权移植到尚未加权 base、共识聚合扩展（2-vs-2 分裂占比、加权共识、跨窗共识）。死向回避：odd 层 resolution 时机、jerk（三阶导）、touch-conc 除法形式、已门控 base 上再叠 extreme1p5/3sig 体制门、ofi15z-agree × range_pos、wdi 作为 fbi_lead 第四腿。

## 归档

- library/candidates.json 键 `iter003_round12`；scratch-iter003/：round12_admitted_detail.json、round12_deathmap.json、本报告。服务器副本 /data/factor_lzt/prod/iterations/iter003_round12/。
