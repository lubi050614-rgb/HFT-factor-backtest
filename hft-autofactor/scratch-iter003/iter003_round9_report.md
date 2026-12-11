# iter-003 第9轮评估报告（588000，59 列宽表持续迭代）

日期：2026-08-10　批次：iter003_round9
前置：库 151；本轮按经验定向挖 4 个方向。

## 一句话结果

56 个候选 → eval-v2 门槛过 46 → 对 151 因子库 pooled Spearman 去重砍 12 → **入库 41，库总计 192**。

## 批次构成

| 组 | 个数 | 过筛 | 入库 |
|---|---|---|---|
| R9A | 14 | 10 | 7 |
| R9B | 14 | 14 | 14 |
| R9C | 14 | 11 | 9 |
| R9D | 14 | 11 | 11 |

## 入库因子（按最强 OOS |t| 排序）

| 因子 | 含义 | 过几个h | 最强 OOS IC（t） | 面板\|ρ\| |
|---|---|---|---|---|
| range_pos_vel_triple_agree_15s | Double-confirmed envelope travel: the 15… | 3 | 15s +0.1232（+21.13） | 0.236 |
| fbi_lead30_oir_zvel_diff_15s | Deeper-lag reserve lead: the full-book i… | 5 | 300s -0.0368（-20.94） | 0.403 |
| premium_conc_mismatch_dur | Persistent layer disagreement regime: th… | 4 | 30s +0.0810（+20.39） | 0.267 |
| fbi_lead_ts_agree | The lead regime confirmed across the lag… | 5 | 60s -0.0854（-18.69） | 0.419 |
| fbi_lead_extreme_1p5sig_15s | Only the loudest reserve leads: the 15s … | 3 | 15s -0.0872（-18.56） | 0.334 |
| premium_zaccel_x_oir_agree | Flow-backed premium curvature under the … | 2 | 15s +0.1433（+16.31） | 0.574 |
| premium_vel_x_ofi15_x_oir_double_agree | Double-confirmed premium displacement: z… | 2 | 15s +0.1787（+14.01） | 0.471 |
| dev_open_vel_x_oir_agree_15s | Touch-regime-confirmed open-anchor stret… | 3 | 15s +0.1616（+13.32） | 0.375 |
| premium_x_touchconc_vel_agree | Position plus migration: z_300(iopv_prem… | 3 | 15s +0.0954（+13.20） | 0.338 |
| range_pos_accel_x_oir_agree_15s | Touch-confirmed curvature of envelope tr… | 4 | 30s +0.0929（+12.33） | 0.423 |
| dev_open_zaccel_x_oir_agree_15s | Touch-regime-confirmed curvature of the … | 3 | 30s +0.1137（+11.82） | 0.52 |
| range_pos_vel_3scale_agree | Three-scale consensus envelope travel co… | 3 | 15s +0.0744（+10.95） | 0.25 |
| fbi_lead_x_oir_agree | Reserve lead CONFIRMED by present touch … | 2 | 15s +0.0993（+10.93） | 0.476 |
| premium_div_x_touchconc_extreme | Spoof-driven premium: z_300(iopv_velocit… | 3 | 15s -0.0915（-10.63） | 0.35 |
| iopv_premium_zext_x_touchconc_asym_z | Which way the stacked touch points when … | 3 | 15s +0.0885（+10.62） | 0.315 |
| touch_deep_veldiff_change_15s | Propagation acceleration between layers:… | 5 | 15s +0.0650（+10.19） | 0.201 |
| premium_vel_x_oir_x_touchconc_agree | Fully confirmed premium displacement: z_… | 2 | 15s +0.1890（+10.12） | 0.604 |
| premium_vel_x_oir_agree_fbi_div | Surface confirmation without deep suppor… | 2 | 15s +0.1543（+9.33） | 0.49 |
| premium_div_x_slope_agree | Shape confirms the drift is unsupported:… | 3 | 15s -0.0874（-9.19） | 0.318 |
| oir_lead_fbi_zvel_diff_15s | Touch leading the queue, made explicit i… | 5 | 30s -0.0487（-8.89） | 0.029 |
| premium_momentum_x_oir_agree | Book-backed premium momentum: the 60s si… | 2 | 15s +0.1630（+8.80） | 0.586 |
| premium_vel_x_touchwall_agree | Premium displacement defended by a touch… | 1 | 15s +0.1412（+8.55） | 0.424 |
| premium_vel_x_totalvol_imb_agree | Whole-book backing for the premium drift… | 1 | 15s +0.0662（+8.53） | 0.675 |
| fbi_lead_x_premium_div | Reserves positioned against the premium:… | 3 | 15s -0.1032（-7.26） | 0.376 |
| premium_vel_extreme_1p5sig_x_oir_agree | Extreme flow-backed premium velocity: th… | 2 | 15s +0.0963（+6.86） | 0.303 |
| dev_open_vel_x_oir_div_15s | Unsupported open-anchor stretch -- devia… | 4 | 60s -0.0655（-6.48） | 0.584 |
| range_pos_vel_x_oir_div_15s | Unsupported envelope travel -- price run… | 2 | 15s -0.0899（-5.79） | 0.54 |
| premium_vel_x_fbi_zvel_diff_agree | Premium displacement with executable-tip… | 2 | 15s +0.0840（+5.68） | 0.428 |
| premium_vel_x_fbi_lead_agree | Patient reserves behind the premium drif… | 2 | 15s -0.0541（-4.93） | 0.378 |
| premium_stretch_conc_revert | Display propping a stretched gap decays:… | 3 | 30s +0.0206（+4.74） | 0.057 |
| premium_vel_x_oir_agree_decay | Recency-decayed round champion: the gate… | 1 | 15s +0.0944（+4.53） | 0.491 |
| dev_open_z_x_ti15_agree_15s | Trade-flow-confirmed anchor-stretch regi… | 2 | 15s +0.0336（+3.79） | 0.615 |
| range_pos_vel_decay_x_oir_agree_15s | Decay-weighted confirmed envelope travel… | 1 | 15s +0.0502（+3.75） | 0.516 |
| premium_flow_backing_depth | Backed by reserves, not just display: z_… | 2 | 900s +0.0678（+3.45） | 0.35 |
| premium_vel_x_ti30_agree | Mid-speed aggressor-backed premium displ… | 1 | 15s +0.0437（+3.39） | 0.615 |
| premium_vel_3scale_agree | Three-scale velocity consensus on the pr… | 2 | 900s -0.0180（-3.24） | 0.311 |
| anchor_conflict_dur_60s | Conflict-regime duration: the trailing-6… | 1 | 900s -0.0594（-3.22） | 0.747 |
| deep_zvel_persistence_60s | Patient reserves holding one side: the t… | 1 | 15s +0.0401（+3.03） | 0.303 |
| range_pos_breakout_confirm_15s | Confirmed-vs-false breakout at the ancho… | 2 | 30s +0.0475（+2.97） | 0.111 |
| premium_vel_accel_div_15s | Premium exhaustion quotient: the z of th… | 1 | 15s -0.0216（-2.48） | 0.287 |
| fbi_lead_term_structure_15s | Term structure of the reserve lead: the … | 1 | 900s -0.0052（-2.39） | 0.041 |

## 去重

砍 12 个：

- **range_pos_vel_oir_agree_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=20.54 (3h)
- **premium_vel_x_oir_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=9.73 (2h)
- **touchconc_lead_fbi_zvel_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-7.54 (5h)
- **premium_vel_decay_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=2.01 (1h)
- **iopv_vel_z_300s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=2.67 (1h)
- **premium_vel_decay_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=2.01 (1h)
- **premium_vel_x_ofi60_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=3.92 (1h)
- **premium_vel_x_ofi60_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=3.92 (1h)
- **fbi_lead_oir_zvel_diff_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-18.13 (5h)
- **signed_rv_60s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-2.34 (1h)
- **fbi_lead60_oir_zvel_diff_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-11.57 (5h)
- **premium_vel_x_ofi30_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=6.49 (2h)

观察名单（0.70–0.85，记账不砍）：
- premium_vel_x_ti30_agree x premium_vel_x_ti15_agree rho=+0.842
- premium_vel_3scale_agree x premium_vel_15x60_agree rho=+0.837
- fbi_lead_ts_agree x oir_vel_jerk_div_15s rho=-0.829
- premium_vel_accel_div_15s x premium_vel_15x60_agree rho=+0.827
- fbi_lead_ts_agree x oir_vel_accel_div_15s rho=-0.827
- premium_vel_x_ofi15_x_oir_double_agree x premium_vel_x_oir_agree rho=+0.811
- premium_vel_x_oir_agree_decay x premium_vel_x_oir_agree rho=+0.805
- premium_vel_x_totalvol_imb_agree x iopv_vel_z_300s rho=+0.804
- premium_vel_x_oir_agree_fbi_div x premium_vel_x_oir_agree rho=+0.794
- fbi_lead_ts_agree x touch_conc_asym_zvel_15s rho=-0.790
- premium_vel_accel_div_15s x iopv_prem_z_cross_vel_15s rho=+0.789
- premium_vel_x_oir_agree_decay x premium_vel_x_oir_x_touchconc_agree rho=+0.788
- premium_vel_x_oir_x_touchconc_agree x premium_vel_x_ofi15_x_oir_double_agree rho=+0.779
- premium_vel_x_oir_x_touchconc_agree x premium_vel_x_oir_agree_fbi_div rho=+0.778
- fbi_lead_term_structure_15s x fullbook_imb_zjerk_extreme_15s rho=+0.769
- touch_deep_veldiff_change_15s x oir_fbi_zvel_diff_15s rho=+0.769
- fbi_lead30_oir_zvel_diff_15s x oir_vel_jerk_div_15s rho=-0.767
- fbi_lead30_oir_zvel_diff_15s x oir_vel_accel_div_15s rho=-0.764
- premium_vel_x_ti30_agree x iopv_vel_z_300s rho=+0.763
- premium_vel_x_fbi_zvel_diff_agree x premium_vel_x_oir_agree_fbi_div rho=+0.761
- premium_vel_x_totalvol_imb_agree x fullbook_imb_z_300s rho=+0.754
- dev_open_z_x_ti15_agree_15s x dev_open_z_ofi_agree_15s rho=+0.749
- dev_open_z_x_ti15_agree_15s x mid_roll_range_pos_300s rho=+0.748
- premium_conc_mismatch_dur x touch_conc_asym_zvel_15s rho=+0.745
- premium_vel_x_ti30_agree x premium_vel_x_totalvol_imb_agree rho=+0.736
- fbi_lead_ts_agree x wdi_zvel_extreme_15s rho=-0.730
- fbi_lead30_oir_zvel_diff_15s x touch_conc_asym_zvel_15s rho=-0.729
- premium_div_x_slope_agree x premium_vel_x_oir_div rho=+0.726
- premium_momentum_x_oir_agree x premium_vel_x_oir_agree rho=+0.724
- fbi_lead_ts_agree x oir_z_cross_vel_15s rho=-0.718
- range_pos_vel_x_oir_div_15s x range_pos_vel_ts_agree rho=+0.718
- premium_vel_x_totalvol_imb_agree x premium_vel_x_ofi15_agree rho=+0.715
- touch_deep_veldiff_change_15s x oir_zaccel_extreme_15s rho=+0.710
- premium_vel_x_oir_agree_decay x iopv_vel_z_300s rho=+0.707
- premium_vel_x_ofi15_x_oir_double_agree x premium_vel_x_ofi15_agree rho=+0.707
- oir_lead_fbi_zvel_diff_15s x oir_zjerk_extreme_decay_15s rho=-0.706
- premium_vel_x_fbi_zvel_diff_agree x fbi_lead_x_premium_div rho=-0.706
- premium_momentum_x_oir_agree x premium_vel_x_oir_x_touchconc_agree rho=+0.704
- range_pos_accel_x_oir_agree_15s x dev_open_zaccel_x_oir_agree_15s rho=+0.703
- premium_vel_x_totalvol_imb_agree x premium_vel_x_ti15_agree rho=+0.703
- premium_conc_mismatch_dur x oir_vel_jerk_div_15s rho=+0.701
- premium_conc_mismatch_dur x oir_vel_accel_div_15s rho=+0.701

## 死因地图

| 组/模式 | 个数 | 因子 |
|---|---|---|
| R9A/oos_collapse | 4 | premium_vel_momentum_60s, premium_div_x_ofi15_agree, premium_vel_oir_agree_share_300s, premium_vel_accel_div_60s |
| R9C/oos_collapse | 2 | fbi_lead_x_ofi15_agree, lead_regime_share_300s |
| R9C/retention_or_sign | 1 | fbi_lag_reversal_persist_60s |
| R9D/oos_collapse | 3 | range_pos_vel_x_ofi15_agree_15s, dev_open_vel_x_ofi15_agree_15s, range_pos_vel_x_ti15_agree_15s |

- R9A (premium time-structure): 10/14 pass, 7 admitted. Screen deaths (4, all oos_collapse): premium_vel_momentum_60s UNgated momentum collapses OOS while its oir-agree twin premium_momentum_x_oir_agree admits at +0.163 -- the gate is what carries it; premium_div_x_ofi15_agree (the ofi-conditioned divergence cell collapses while the oir-conditioned agree/diverge pairs thrive); premium_vel_oir_agree_share_300s and premium_vel_accel_div_60s (slow regime share and long-window exhaustion quotient add nothing OOS). Dedup deaths (3): premium_vel_decay_15s rho 0.937 vs library iopv_vel_z_300s -- decay-weighted premium velocity IS raw premium velocity z, the gate contributes nothing; premium_vel_x_ofi60_agree and premium_vel_x_ofi30_agree collapse into the admitted premium_vel_x_ofi15_agree -- 15s is the right ofi speed for premium gating, slower ofi is redundant.
- R9B (premium x touch/cross-level): 14/14 pass, 14/14 ADMIT, zero deaths, zero own dedup kills -- first perfect family, and it superseded TWO library champions in-record (premium_vel_x_oir_agree -> triple gate at rho 0.974; the touch-layer interaction space is strictly stronger than the single-gate parent). One hypothesis falsified: premium_vel_x_oir_agree_fbi_div was designed as a contrarian fade (touch outrunning the deep book = skin-deep confirmation snaps back) but came out POSITIVE (+0.1543 @15s) -- with the oir gate on, intra-book layer divergence is continuation, not reversion.
- R9C (cross-level lag): 11/14 pass, 9 admitted. Screen deaths: fbi_lead_x_ofi15_agree and lead_regime_share_300s oos_collapse (fast-flow confirmation and regime share add nothing on top of the bare lead structure); fbi_lag_reversal_persist_60s retention_or_sign (the negative-lead persistence tail does not hold OOS sign). Dedup deaths (2): touchconc_lead_fbi_zvel_15s killed by oir_lead_fbi_zvel_diff_15s (rho 0.963 -- touch-concentration lag and touch-imbalance lag are the same lead measured twice; deep leads both); fbi_lead60_oir_zvel_diff_15s killed by fbi_lead_ts_agree (rho 0.874 -- the multi-lag agreement gate subsumes the single 60s lag).
- R9D (anchor agree gates): 11/14 pass, 11 admitted, zero dedup deaths -- every survivor is distinct (max panel rho of the batch 0.375 except the 900s-dominant tail). Screen deaths (3, all oos_collapse): range_pos_vel_x_ofi15_agree_15s, dev_open_vel_x_ofi15_agree_15s, range_pos_vel_x_ti15_agree_15s -- single fast-flow (ofi_15s) and trade-imbalance (ti15) gates collapse OOS on anchor VELOCITY; the slow oir regime gate is the right conditioner for anchors (all four oir-gated anchor forms admit: +0.1616 / +0.1504 / +0.1232 / +0.1195).

## 经验沉淀

- PREMIUM x TOUCH-LAYER INTERACTION IS THE RICHEST VEIN YET: R9B is the first perfect family (14/14 pass, 14/14 admit, zero dedup kills of its own). The triple gate premium_vel_x_oir_x_touchconc_agree (+0.1890 @15s, retention 0.73) is the round champion and superseded the round-8 champion premium_vel_x_oir_agree in-record (rho 0.974, higher OOS t); double-flow agreement premium_vel_x_ofi15_x_oir_double_agree +0.1787 matches the R8 champion level on a strict subset; premium_conc_mismatch_dur (+0.1133 @15s, 4 horizons) shows multi-minute layer disagreement is a regime signal that resolves toward the executable layer. Combining the two round-8 sources was strictly more than additive.
- DOUBLE CONFIRMATION CONCENTRATES AND SUPERSEDES: gating an admitted champion with a second INDEPENDENT channel produced strict upgrades -- range_pos_vel_triple_agree_15s (oir x ofi_15s both agreeing) replaced range_pos_vel_oir_agree_15s at rho 0.981 with higher t (21.13 vs 20.54, round's highest) and the confirmed subset carrying the parent's signal; premium_zaccel upgraded 3x by swapping conditioner ofi15 -> oir (+0.049 -> +0.1433). Reusable recipe: take an admitted gated factor, add an independent confirmatory leg, expect a superseding upgrade or a clean dedup death -- cheap convexity.
- THE CROSS-LEVEL LAG SURFACE DEEPENS AND CONCENTRATES: fbi_lead_ts_agree (15s-lag x 60s-lag same-sign agreement, -0.1517 @15s, all 5 horizons, retention 0.88) superseded the round-8 first-lag factor at rho 0.879; the 30s-lag fbi_lead30 is independently alive (-0.1465, 5 horizons); the 60s lag alone dedup-dies into ts_agree; the reversed bases oir_lead_fbi_zvel_diff_15s admits weak but is the most orthogonal factor ever admitted (max panel rho 0.029). Reserve-to-touch propagation takes 15-30s+; multi-lag agreement is the strongest form of the lead signal; deep-book leadership persists.
- CONDITIONER HIERARCHY IS BASE-DEPENDENT: on anchor VELOCITY the slow book-state regime gate (z_300(oir)) is the live conditioner -- all four oir-gated anchor forms admit (+0.1616 dev_open ret 1.21, +0.1504 dev_open zaccel, +0.1232 triple, +0.1195 range_pos accel) while BOTH single fast-flow gates collapse OOS (ofi_15s on both anchors, ti15 on range_pos -- 3 of the round's 9 oos_collapse deaths). On premium, ofi_15s works as a SECOND confirmatory leg but ofi_30s/ofi_60s are redundant with it. ti conditioners keep fading (ti30 premium +0.0437 single-horizon borderline; ti15 anchor dead). Rule: anchors want slow regime conditioners; premium tolerates fast flow only as confirmation.
- PREMIUM TIME-STRUCTURE EXTENDS BEYOND VELOCITY -- WITH SHARP BOUNDARIES: momentum works when gated (premium_momentum_x_oir_agree +0.1630) but dies ungated (OOS collapse); curvature under the oir gate is the strongest premium derivative (+0.1433). Saturation boundaries found: decay-weighted velocity == raw z-velocity (rho 0.937 dedup death), ofi30/60 gates == ofi15 gate, 3-scale premium velocity is watchlist material (-0.0236, 2 horizons). The premium-conditioned tree now holds 30 admitted members across two rounds (21 from this one; 1 superseded in-record) -- harvest, don't re-saturate.
- DEATH PROFILE IMPROVED AND ONE MECHANISM WAS FALSIFIED: first round with ZERO is_dead (all 56 prototypes carried IS signal; deaths are 9 oos_collapse + 1 retention -- design quality is up). Falsification: the intra-book contrarian cell premium_vel_x_oir_agree_fbi_div was designed to fade (touch outrunning deep book = skin-deep confirmation) but came out +0.1543 continuation -- reversion lives in premium-vs-FLOW divergence (R8's div cell), NOT in intra-book layer divergence; with oir agreement, touch-vs-deep mismatch is urgency, not spoofing. Also anchor_conflict_dur_60s superseded library signed_rv_60s (rho 0.875): signed anchor-conflict duration is a better signed-volatility proxy than signed rv itself.
- R10 DIRECTION: (a) double/triple-confirmation upgrades of the REMAINING champions -- fbi_lead_ts_agree x premium gate, fbi_lead x oir x ofi triple, touch_conc_asym_zvel x oir x ofi triple, dev_open_vel x oir x ofi triple (the recipe paid twice this round); (b) mismatch_dur regime forms ported to other layer pairs (oir-vs-ofi mismatch duration, touch-conc-vs-oir mismatch, lead-sign mismatch duration); (c) deep-lead x premium deepening (fbi_lead_x_premium_div admitted -0.1032 -- try lead x premium agree, lead30 x premium divergence); (d) AVOID: decay-weighted premium velocity (== iopv_vel_z_300s), ofi30/60 premium gates (== ofi15), single fast-flow gates on anchor velocity, more ti conditioners, trade-timing bases, spread-conditioned premium, further oir-only z-derivative/division templates. Watchlist: single-horizon tail admits (touchwall +0.1412 1h, oir_agree_decay +0.0944 1h, fbi_lead_term_structure -0.0052 @900s) and sub-threshold pairs (ti30 x ti15 premium rho 0.842, 3scale x 15x60 rho 0.837).

## 归档

- library/candidates.json 键 `iter003_round9`；scratch-iter003/：round9_admitted_detail.json、round9_deathmap.json、本报告。服务器副本 /data/factor_lzt/prod/iterations/iter003_round9/。
