# iter-003 第8轮评估报告（588000，59 列宽表持续迭代）

日期：2026-08-10　批次：iter003_round8
前置：库 131；本轮按经验定向挖 4 个方向。

## 一句话结果

56 个候选 → eval-v2 门槛过 25 → 对 131 因子库 pooled Spearman 去重砍 16 → **入库 20，库总计 151**。

## 批次构成

| 组 | 个数 | 过筛 | 入库 |
|---|---|---|---|
| R8A | 14 | 2 | 2 |
| R8B | 14 | 9 | 9 |
| R8C | 14 | 4 | 3 |
| R8D | 14 | 10 | 6 |

## 入库因子（按最强 OOS |t| 排序）

| 因子 | 含义 | 过几个h | 最强 OOS IC（t） | 面板\|ρ\| |
|---|---|---|---|---|
| range_pos_vel_oir_agree_15s | Confirmed envelope travel: the 15s veloc… | 3 | 15s +0.1263（+20.54） | 0.239 |
| premium_vel_x_oir_div | Unsupported premium drift -- premium vel… | 3 | 15s -0.1330（-20.24） | 0.602 |
| fbi_lead_oir_zvel_diff_15s | Deep support on its way to the touch: th… | 5 | 60s -0.0734（-18.13） | 0.382 |
| touch_conc_asym_zvel_15s | Queue-piling at the executable price, si… | 4 | 15s +0.1739（+16.89） | 0.481 |
| touch_conc_asym_1p5sig_revert_15s | Decay of a stretched touch-concentration… | 3 | 15s -0.1138（-14.80） | 0.306 |
| oir_fbi_zvel_diff_15s | Touch leading the queue, regime-normaliz… | 5 | 15s +0.0967（+9.99） | 0.388 |
| premium_vel_x_ofi15_agree | Fast-flow-backed premium displacement: z… | 2 | 15s +0.0820（+9.81） | 0.535 |
| premium_vel_x_oir_agree | Flow-backed premium displacement: z_300(… | 2 | 15s +0.1903（+9.73） | 0.596 |
| touch_refill_absorb_15s | Refilling under fire -- the queue-holdin… | 1 | 900s +0.0235（+5.74） | 0.066 |
| dev_open_z_ofi_agree_15s | Flow-confirmed anchor-stretch regime: th… | 3 | 15s +0.0642（+5.40） | 0.633 |
| premium_zaccel_ts_agree | Two-scale consensus premium acceleration… | 1 | 15s -0.0237（-5.19） | 0.212 |
| premium_vel_x_ti15_agree | Fast-aggressor-backed premium displaceme… | 1 | 15s +0.0540（+5.15） | 0.565 |
| premium_zaccel_x_ofi15_agree | Flow-backed premium curvature: the 15s z… | 2 | 30s +0.0488（+4.57） | 0.204 |
| premium_vel_ts_agree | Two-scale velocity consensus on the prem… | 1 | 15s +0.0325（+4.26） | 0.522 |
| ltns_zjerk_ts_agree | Timescale-confirmation jerk on the insti… | 1 | 60s +0.0169（+3.73） | 0.114 |
| touch_wall_x_ti_60s | Aggressive flow running into a wall: the… | 1 | 900s +0.0518（+3.06） | 0.108 |
| range_pos_vel_ts_agree | Consensus speed of travel through the an… | 1 | 900s -0.0544（-2.68） | 0.492 |
| premium_vel_15x60_agree | Two-scale velocity consensus on the prem… | 1 | 15s -0.0203（-2.14） | 0.288 |
| ltns_vel_accel_div_15s | Institutional program coasting without f… | 1 | 30s +0.0242（+2.13） | 0.044 |
| premium_flow_zgap_60s | Premium-flow overextension gap: z_300(io… | 1 | 60s -0.0361（-2.10） | 0.243 |

## 去重

砍 16 个：

- **deep_lev_asym_zvel_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-16.10 (4h)
- **touch_deep_veldiff_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.79 (4h)
- **oir_fbi_vel_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.73 (4h)
- **oir_fbi_vel_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.73 (4h)
- **oir_fbi_vel_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.73 (4h)
- **oir_fbi_vel_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.73 (4h)
- **oir_vel_accel_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.92 (5h)
- **oir_vel_jerk_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.16 (5h)
- **oir_vel_accel_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.92 (5h)
- **deep_lev_asym_zvel_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-16.10 (4h)
- **oir_fbi_vel_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.73 (4h)
- **deep_lev_asym_zvel_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-16.10 (4h)
- **oir_vel_accel_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=15.92 (5h)
- **oir_vel_jerk_div_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.16 (5h)
- **dev_open_vel_ts_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-2.44 (1h)
- **touch_conc_asym_vel_z_120s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=11.52 (4h)

观察名单（0.70–0.85，记账不砍）：
- touch_conc_asym_zvel_15s x wdi_zvel_extreme_15s rho=+0.834
- dev_open_z_ofi_agree_15s x ofi_concord_15_60 rho=+0.813
- premium_vel_x_ofi15_agree x iopv_vel_z_300s rho=+0.780
- touch_conc_asym_zvel_15s x oir_z_cross_vel_15s rho=+0.776
- touch_conc_asym_zvel_15s x oir_vel_accel_div_ts_agree rho=+0.760
- fbi_lead_oir_zvel_diff_15s x oir_vel_jerk_div_15s rho=-0.760
- fbi_lead_oir_zvel_diff_15s x oir_vel_accel_div_15s rho=-0.756
- dev_open_z_ofi_agree_15s x mid_roll_range_pos_300s rho=+0.744
- premium_vel_x_ti15_agree x iopv_vel_z_300s rho=+0.735
- premium_zaccel_ts_agree x premium_vel_15x60_agree rho=+0.731
- touch_conc_asym_zvel_15s x oir_zaccel_extreme_15s rho=+0.724
- touch_conc_asym_zvel_15s x fbi_lead_oir_zvel_diff_15s rho=-0.720
- touch_conc_asym_zvel_15s x oir_fbi_zvel_diff_15s rho=+0.709

## 死因地图

| 组/模式 | 个数 | 因子 |
|---|---|---|
| R8A/is_dead | 5 | trade_gap_zvel_extreme_15s, trade_gap_zaccel_ts_agree, trade_gap_vel_accel_div_15s, trade_size_zaccel_extreme_15s, arrival_size_x_zvel_15s |
| R8A/oos_collapse | 4 | trade_gap_z_cross_vel_15s, ntrades_zaccel_ts_agree, ev_per_trade_zvel_15s, ti60_zaccel_ts_agree |
| R8A/retention_or_sign | 3 | ltns_zaccel_ts_agree, ti60_zvel_ts_agree, ti_zregime_agree_15_60 |
| R8B/is_dead | 3 | premium_zext_x_spreadwide, premium_vel_x_spreadnarrow, premium_zext_x_spreadnarrow |
| R8B/oos_collapse | 2 | premium_vel_x_ti60_agree, premium_stale_flow_ext |
| R8C/is_dead | 4 | range_pos_vel_accel_div_15s, dist_high_zvel_ts_agree, gap_ext_vel_ts_agree, gap_prog_z_oir_agree_300s |
| R8C/oos_collapse | 5 | range_pos_zaccel_1p5sig_gate_15s, near_high_fade_vel_60s, range_up_share_300s, range_ext_oir_agree_60s, gap_prog_vel_oir_agree_15s |
| R8C/retention_or_sign | 1 | dev_open_vel_accel_div_15s |
| R8D/is_dead | 2 | touch_conc_vel_x_deeplev_z, slope_extreme_revert_15s |
| R8D/oos_collapse | 1 | touch_bid_absorb_60s |
| R8D/retention_or_sign | 1 | slope_vel_x_conc_vel_15s |

- R8A (trade arrival/size dynamics): 2/14 pass, both marginal large-trade-net-share factors (ltns_vel_accel_div_15s IC +0.024 @30s, ltns_zjerk_ts_agree IC +0.017 @60s -- single-horizon gate-scrapers). The z-derivative/division/ts_agree template trio that mined the oir gold is IS-DEAD on trade-timing series (trade_gap zvel_extreme/zaccel_ts_agree/vel_accel_div, trade_size zaccel_extreme, arrival_size cross); 4 more OOS-collapse (incl. ntrades/ti60 zaccel_ts_agree) and 3 retention fails. Book-rebuild templates do not transfer to trade-arrival processes.
- R8B (conditional premium): 9/14 pass and all 9 ADMIT with ZERO dedup kills -- the premium space is genuinely new (max panel rho 0.60). Deaths: the three spread-conditioned forms (premium_zext_x_spreadwide, premium_vel_x_spreadnarrow, premium_zext_x_spreadnarrow) are IS-DEAD -- spread state is the wrong conditioner, flow (oir/ofi_15s/ti15) is the right one; premium_vel_x_ti60_agree and premium_stale_flow_ext OOS-collapse (slow ti60/stale-flow conditioning adds nothing over the fast flow gates).
- R8C (anchor/position): 4/14 pass, 3 admitted. range_pos_vel_oir_agree_15s is the family star (15s OOS IC +0.1263, t 20.54, retention 1.29, max panel rho 0.239): the agreement gate on VELOCITY resurrects what the round-2 linear product (range_pos-0.5) x flow killed. The gap family is dead (gap_prog/gap_ext: 2 is_dead + 1 oos_collapse + 1 retention) and range-extent/share/near-high variants OOS-collapse -- dev_from_open and range_pos remain the only live anchors. dev_open_vel_ts_agree deduped vs range_pos_vel_ts_agree (rho 0.92).
- R8D (touch-vs-deep concentration / cross-level): 10/14 pass, 6 admitted, 4 die in dedup inside a rho 0.86-0.98 cluster where touch_conc_asym_zvel_15s is the apex (it absorbs touch_deep_veldiff_15s and deep_lev_asym_zvel_15s; the cluster also subsumes the library's oir_vel_accel_div_15s / oir_vel_jerk_div_15s champions at rho 0.92-0.97, and oir_fbi_vel_div_15s dies to both the cluster and the library oir division factors). touch_bid_absorb_60s OOS-collapses, slope_extreme_revert_15s IS-dead, slope_vel_x_conc_vel_15s retention-fails -- slope/shape reversion stays dead; touch-layer concentration carries the family.

## 经验沉淀

- PREMIUM CONDITIONING UNLOCKS THE FIRST GENUINELY NEW SIGNAL SOURCE SINCE ROUND 3: R8B 9/14 admitted with ZERO dedup kills (max panel rho 0.60). premium_vel_x_oir_agree is the round's IC champion (15s OOS IC +0.1903, retention 0.74, t 9.73 -- higher IC level than round-7 champion oir_vel_accel_div_ts_agree +0.1816); its sample-complement premium_vel_x_oir_div (premium velocity AGAINST the book: unsupported displacement snaps back, IC -0.1330, t -20.24, retention 0.73) is the round's strongest reversion factor. Round 3 found unconditional premium 0/8; the unlock is FLOW conditioning (oir/ofi_15s/ti15 agreement gates), which separates demand-backed displacements (continue) from unsupported ones (revert). Spread-conditioned premium forms stay dead (3 IS-dead).
- THE TOUCH LAYER (bid1/ask1-vs-depth5 concentration) SUBSUMES THE OIR VELOCITY-EXHAUSTION CHAMPIONS: touch_conc_asym_zvel_15s (15s OOS IC +0.1739, retention 0.80, 4 horizons pass, max panel rho 0.48) sits atop a rho 0.92-0.98 dedup cluster that absorbed touch_deep_veldiff_15s, deep_lev_asym_zvel_15s, oir_fbi_vel_div_15s AND -- second consecutive round -- superseded two LIBRARY factors in the dedup record: oir_vel_accel_div_15s and oir_vel_jerk_div_15s (rho 0.92-0.97). Queue-piling at the executable price is a more direct urgency measure than the oir velocity quotients; the cross-level structure is not merely additive, it dominates. candidates.json is append-only => library_total 151 still counts the 6 superseded; effective distinct count is 145.
- CROSS-LEVEL TEMPORAL ORDER IS A LIVE, DISTINCT SIGNAL: fbi_lead_oir_zvel_diff_15s (full-book z-velocity 15s AGO minus touch z-velocity NOW -- who-started-first; passes all 5 horizons, best t -18.13 @60s, IC -0.0734) and its contemporaneous sibling oir_fbi_zvel_diff_15s (who-is-faster-now; IC +0.0967, 5 horizons pass) BOTH admit at rho < 0.85 to each other and the library -- lead/lag and contemporaneous divergence are separable signals. First lag-structured cross-level factor in the library.
- TEMPLATE TRANSFER HAS HARD BOUNDARIES: the oir-mined template trio (zvel_extreme / zaccel_ts_agree / vel_accel_div) IS-DEAD on every trade-timing base tried (trade_gap, trade_size, n_trades, event intensity; R8A 12/14 dead, only two marginal ltns survivors at IC ~0.02). The templates ride book-rebuild dynamics; trade-arrival processes at 3s resolution carry no exploitable signal at 15-900s horizons. Stop porting book templates onto trade-timing series.
- AGREEMENT GATES RESURRECT DEAD PRODUCT FORMS -- ON VELOCITY, NOT LEVEL: round 2's (range_pos-0.5) x flow linear product died IS-dead; range_pos_vel_oir_agree_15s (strict sign-agree gate, |oir|-weighted, velocity not level) is alive with retention 1.29 and the round's highest t (20.54). Same pattern on premium: R2's symmetric iopv_vel_x_ofi_z product died, the one-sided agree/diverge partition yields two live factors with opposite economics. Dead-form + agreement-gate + velocity is a reusable resurrection recipe -- but only on live bases: gap/range-extent/near-high derivatives still die (10 of 14 R8C submissions).
- RANKING DISCIPLINE HELD (round-7 rule applied): ranked by OOS IC level + retention, t only as gate. The round's value concentrates in the top 8 (best-horizon |OOS IC| >= 0.07); the tail is watchlist material, not building blocks -- 7 factors scrape in on single horizons with |IC| <= 0.04 (ltns pair, premium_zaccel_ts_agree, premium_vel_15x60_agree, premium_flow_zgap_60s, premium_vel_ts_agree) or pass only at 900s with retention >1.5 but tiny IC (range_pos_vel_ts_agree, touch_wall_x_ti_60s, touch_refill_absorb_15s).
- R9 DIRECTION: (a) premium family is young and richest (9 admitted from 14 tries) -- next: multi-scale/decay/momentum variants of premium velocity, premium x touch-concentration interactions, agree/diverge partition with ofi_30s/60s conditioners; (b) cross-level LAG structure generalizes (the lead factor passed all 5 horizons) -- deeper lags (30/60s), multi-lag term structure, reverse-direction leads; (c) range_pos/dev_open agreement gates have room (oir-agree worked on range_pos; try on dev_from_open velocity); (d) avoid: touch-concentration templating (near-saturated: watchlist touch_conc_asym_zvel x wdi_zvel_extreme rho 0.834), trade-timing bases, spread-conditioned premium, further oir-only z-derivative/division templates.

## 归档

- library/candidates.json 键 `iter003_round8`；scratch-iter003/：round8_admitted_detail.json、round8_deathmap.json、本报告。服务器副本 /data/factor_lzt/prod/iterations/iter003_round8/。
