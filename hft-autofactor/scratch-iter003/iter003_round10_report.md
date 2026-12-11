# iter-003 第10轮评估报告（588000，59 列宽表持续迭代）

日期：2026-08-10　批次：iter003_round10
前置：库 192；本轮按经验定向挖 4 个方向。

## 一句话结果

56 个候选 → eval-v2 门槛过 47 → 对 192 因子库 pooled Spearman 去重砍 15 → **入库 39，库总计 231**。

## 批次构成

| 组 | 个数 | 过筛 | 入库 |
|---|---|---|---|
| R10A | 14 | 13 | 11 |
| R10B | 14 | 14 | 11 |
| R10C | 14 | 10 | 9 |
| R10D | 14 | 10 | 8 |

## 入库因子（按最强 OOS |t| 排序）

| 因子 | 含义 | 过几个h | 最强 OOS IC（t） | 面板\|ρ\| |
|---|---|---|---|---|
| fbi_lead_x_oir_x_ofi_triple | Triple confirmation of the reserve lead:… | 2 | 15s +0.1184（+61.94） | 0.351 |
| fbi_lead_x_oir_div | The fade half of the lead: the 15s deep-… | 3 | 60s -0.1099（-32.67） | 0.728 |
| fbi_lead30_x_oir_div | The fade half of the deeper-lag lead: th… | 2 | 30s -0.1540（-24.60） | 0.739 |
| triple_disagree_dur | Broadest cross-layer dissonance regime: … | 5 | 30s +0.0755（+24.24） | 0.209 |
| premium_momentum_x_oir_x_ofi_triple | Dual-flow-confirmed premium momentum: th… | 2 | 15s +0.1578（+20.40） | 0.436 |
| fbi_lead_accel_x_oir_agree | A lead that is itself building: the 15s … | 2 | 30s +0.1035（+19.28） | 0.524 |
| range_pos_accel_x_oir_x_ofi_triple_15s | Dual-flow-confirmed curvature of envelop… | 3 | 15s +0.1354（+19.24） | 0.331 |
| premium_zaccel_x_oir_x_touchconc_triple | Touch-confirmed premium curvature: the 1… | 2 | 15s +0.1435（+18.17） | 0.581 |
| oir_fbi_zvel_mismatch_dur | Sustained touch-vs-deep velocity split: … | 5 | 15s +0.1187（+17.36） | 0.322 |
| touch_conc_zvel_x_oir_x_ofi_triple | Triple-confirmed queue-piling at the exe… | 2 | 15s +0.2061（+16.94） | 0.533 |
| dev_open_zaccel_x_oir_x_ofi_triple_15s | Dual-flow-confirmed curvature of the ope… | 2 | 15s +0.1543（+16.71） | 0.414 |
| touchconc_ofi_mismatch_dur | Executable migration against the live or… | 4 | 15s +0.1179（+16.58） | 0.333 |
| dev_open_vel_x_oir_x_ofi_triple_15s | Double-confirmed open-anchor stretch vel… | 3 | 15s +0.1496（+15.52） | 0.355 |
| fbi_lead_term_structure_x_oir_agree | Gated propagation-speed signal: the admi… | 3 | 15s +0.1559（+15.47） | 0.592 |
| range_pos_vel_x_touchconc_agree_15s | Touch-layer-confirmed envelope velocity:… | 3 | 15s +0.1210（+15.27） | 0.235 |
| premium_conc_agree_dur | Agree twin of the admitted mismatch fact… | 5 | 15s +0.1157（+14.51） | 0.288 |
| fbi_lead_x_touchconc_agree | Touch-layer confirmation of the reserve … | 2 | 15s +0.0972（+13.88） | 0.429 |
| fbi_lead_x_premium_stretch | Who leads the resolution of a stretched … | 5 | 15s -0.0385（-12.12） | 0.097 |
| fbi_lead30_x_touchconc_agree | Touch-layer confirmation of the deeper-l… | 1 | 15s +0.0813（+11.34） | 0.41 |
| premium_momentum_x_ofi15_agree | Fast-flow-gated premium momentum: the 60… | 2 | 15s +0.0667（+10.67） | 0.485 |
| premium_conc_mismatch_dur_x_stretch | Regime-concentrated form of the admitted… | 3 | 15s +0.0531（+10.14） | 0.114 |
| touch_conc_zvel_x_premium_agree | Premium-regime-confirmed queue-piling: t… | 2 | 15s +0.1259（+9.52） | 0.407 |
| premium_vel_x_touchwall_x_oir_agree | Regime-confirmed touch-wall defense: z_3… | 1 | 15s +0.1456（+9.21） | 0.441 |
| premium_momentum_x_oir_x_touchconc_triple | Touch-confirmed premium momentum: the 60… | 2 | 15s +0.1653（+8.86） | 0.594 |
| fbi_lead_ts_agree_x_premium_div | Maximally unsupported premium: the admit… | 4 | 15s -0.1161（-8.48） | 0.307 |
| oir_ofi_agree_dur | Sustained dual-flow agreement is the con… | 3 | 30s +0.0694（+8.00） | 0.231 |
| fbi_lead30_x_premium_agree | Deep reserves committed half a minute ea… | 2 | 15s -0.0660（-7.29） | 0.367 |
| fbi_lead30_x_premium_stretch | The deeper-lag read on a stretched gap: … | 3 | 15s -0.0504（-7.27） | 0.112 |
| fbi_lead_ts_agree_x_premium_agree | Highest-conviction backed displacement: … | 3 | 15s -0.0810（-7.17） | 0.294 |
| fbi_lead_ts_agree_x_oir_agree | Slow-regime confirmation of the stronges… | 1 | 15s +0.0696（+7.01） | 0.332 |
| fbi_lead30_x_premium_div | Reserves positioned against the premium,… | 2 | 15s -0.1128（-6.54） | 0.309 |
| oir_lead_x_premium_div | Fade the unsupported premium, touch-lead… | 2 | 15s -0.0560（-5.77） | 0.359 |
| fbi_lead_extreme1p5_x_oir_agree | Extreme-regime reserve leads with flow c… | 3 | 30s +0.0254（+3.90） | 0.07 |
| oir_ofi_mismatch_dur | Persistent resting-vs-live disagreement … | 3 | 15s +0.0642（+3.68） | 0.25 |
| fbi_lead_x_premium_momentum_agree | Fast reserves confirming a slow premium … | 2 | 15s -0.0719（-3.56） | 0.303 |
| premium_oir_mismatch_dur_ext | Maximum-conviction fade cell: the premiu… | 1 | 300s -0.0180（-3.29） | 0.055 |
| oir_ofi_mismatch_dur_x_premium_stretch | Flow direction while the gap is stretche… | 1 | 15s +0.0291（+3.01） | 0.113 |
| oir_lead_extreme_1p5sig | Only the loudest touch-led episodes: the… | 1 | 15s -0.0359（-3.00） | 0.045 |
| oir_lead_x_ofi15_agree | Flow-confirmed reversed lead: the admitt… | 1 | 300s +0.0196（+2.40） | 0.259 |

## 去重

砍 15 个：

- **fbi_lead_x_premium_agree**：rho>=0.999 near-identical series; library precedence unless >20% stronger; kill |OOS t|=-4.93 (2h)
- **premium_vel_x_fbi_lead30_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-7.27 (2h)
- **premium_momentum_x_oir_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=8.80 (2h)
- **oir_fbi_zvel_diff_x_premium_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=5.09 (3h)
- **premium_vel_x_touchwall_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=8.55 (1h)
- **premium_zaccel_x_oir_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=16.31 (2h)
- **fbi_lead_ts_agree_x_gap_extreme**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-16.78 (3h)
- **fbi_lead30_x_oir_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=8.99 (1h)
- **dev_open_vel_x_oir_agree_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=13.32 (3h)
- **fbi_lead_ts_agree_x_touchconc**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=6.46 (1h)
- **touchconc_oir_mismatch_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=14.74 (5h)
- **dev_open_vel_x_touchconc_agree_15s**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=9.61 (3h)
- **premium_conc_mismatch_dur**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=20.39 (4h)
- **fbi_lead_x_premium_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-4.93 (2h)
- **premium_vel_x_fbi_lead_agree**：keep higher |OOS t| (rho in [0.85,0.999)); kill |OOS t|=-4.93 (2h)

观察名单（0.70–0.85，记账不砍）：
- fbi_lead_x_touchconc_agree x fbi_lead_x_oir_agree rho=+0.829
- range_pos_vel_x_touchconc_agree_15s x range_pos_vel_oir_agree_15s rho=+0.823
- fbi_lead_ts_agree_x_premium_div x fbi_lead_x_premium_div rho=+0.822
- fbi_lead30_x_oir_div x fbi_lead30_oir_zvel_diff_15s rho=+0.822
- fbi_lead_x_oir_div x fbi_lead_oir_zvel_diff_15s rho=+0.817
- fbi_lead_x_oir_div x fbi_lead30_x_oir_div rho=+0.815
- range_pos_vel_x_touchconc_agree_15s x range_pos_vel_triple_agree_15s rho=+0.811
- touchconc_ofi_mismatch_dur x premium_conc_mismatch_dur rho=+0.794
- touchconc_ofi_mismatch_dur x touch_conc_asym_zvel_15s rho=+0.791
- fbi_lead_x_oir_div x fbi_lead_ts_agree rho=+0.788
- touch_conc_zvel_x_premium_agree x fbi_lead_x_premium_div rho=-0.783
- premium_momentum_x_ofi15_agree x premium_vel_x_ofi15_agree rho=+0.778
- touch_conc_zvel_x_premium_agree x fbi_lead30_x_premium_div rho=-0.774
- dev_open_zaccel_x_oir_x_ofi_triple_15s x dev_open_zaccel_x_oir_agree_15s rho=+0.773
- touch_conc_zvel_x_premium_agree x premium_vel_x_fbi_zvel_diff_agree rho=+0.768
- oir_fbi_zvel_mismatch_dur x touchconc_ofi_mismatch_dur rho=+0.766
- premium_momentum_x_oir_x_ofi_triple x premium_vel_x_ofi15_x_oir_double_agree rho=+0.757
- premium_conc_agree_dur x touch_conc_asym_zvel_15s rho=+0.753
- premium_momentum_x_oir_x_ofi_triple x premium_momentum_x_oir_agree rho=+0.752
- fbi_lead_x_oir_div x oir_z_cross_vel_15s rho=-0.750
- oir_fbi_zvel_mismatch_dur x oir_vel_jerk_div_15s rho=+0.750
- oir_fbi_zvel_mismatch_dur x oir_vel_accel_div_15s rho=+0.749
- range_pos_accel_x_oir_x_ofi_triple_15s x range_pos_accel_x_oir_agree_15s rho=+0.748
- fbi_lead30_x_oir_div x oir_z_cross_vel_15s rho=-0.741
- touch_conc_zvel_x_premium_agree x fbi_lead_ts_agree_x_premium_div rho=-0.740
- fbi_lead30_x_premium_agree x premium_vel_x_fbi_lead_agree rho=+0.740
- fbi_lead_x_premium_momentum_agree x premium_vel_x_fbi_lead_agree rho=+0.733
- range_pos_accel_x_oir_x_ofi_triple_15s x dev_open_zaccel_x_oir_x_ofi_triple_15s rho=+0.729
- premium_momentum_x_oir_x_touchconc_triple x premium_momentum_x_oir_x_ofi_triple rho=+0.726
- fbi_lead_x_oir_div x oir_vel_accel_div_15s rho=-0.725
- fbi_lead30_x_oir_div x oir_vel_accel_div_15s rho=-0.723
- fbi_lead_x_oir_div x oir_vel_jerk_div_15s rho=-0.723
- fbi_lead30_x_premium_agree x fbi_lead_ts_agree_x_premium_agree rho=+0.722
- oir_fbi_zvel_mismatch_dur x touch_conc_asym_zvel_15s rho=+0.722
- fbi_lead30_x_oir_div x oir_vel_jerk_div_15s rho=-0.720
- premium_momentum_x_oir_x_touchconc_triple x premium_vel_x_oir_x_touchconc_agree rho=+0.720
- fbi_lead_ts_agree_x_oir_agree x fbi_lead_x_touchconc_agree rho=+0.720
- touchconc_ofi_mismatch_dur x triple_disagree_dur rho=+0.719
- fbi_lead_ts_agree_x_premium_agree x fbi_lead_ts_agree rho=+0.714
- touchconc_ofi_mismatch_dur x oir_vel_jerk_div_15s rho=+0.713
- touchconc_ofi_mismatch_dur x oir_vel_accel_div_15s rho=+0.712
- premium_momentum_x_ofi15_agree x premium_momentum_x_oir_x_ofi_triple rho=+0.710
- fbi_lead30_x_oir_div x touch_conc_asym_zvel_15s rho=-0.708
- premium_conc_agree_dur x oir_vel_accel_div_15s rho=+0.708
- fbi_lead_x_oir_div x touch_conc_asym_zvel_15s rho=-0.707
- premium_conc_agree_dur x oir_vel_jerk_div_15s rho=+0.707
- touchconc_ofi_mismatch_dur x premium_conc_agree_dur rho=+0.706
- premium_momentum_x_oir_x_touchconc_triple x premium_vel_x_oir_agree rho=+0.705
- triple_disagree_dur x touch_conc_asym_zvel_15s rho=+0.705

## 死因地图

| 组/模式 | 个数 | 因子 |
|---|---|---|
| R10A/retention_or_sign | 1 | premium_zaccel_x_totalvol_imb_agree |
| R10C/oos_collapse | 3 | premium_ofi_mismatch_dur, premium_oir_mismatch_dur, oir_ofi_mismatch_break |
| R10C/retention_or_sign | 1 | oir_ofi_mismatch_dur_vel |
| R10D/is_dead | 1 | oir_lead_x_premium_agree |
| R10D/oos_collapse | 3 | fbi_lead_x_premium_zext_div, fbi_lead_x_premium_conc_mismatch, premium_lead_agree_dur |

- R10A (non-lag champion upgrades): 13/14 pass, 11 admitted. Screen death (1): premium_zaccel_x_totalvol_imb_agree (retention_or_sign) -- the whole-book imbalance lens that is live on premium VELOCITY is too slow to gate a 15s curvature burst; the full-book reserve does not confirm curvature. Dedup deaths (2): oir_fbi_zvel_diff_x_premium_agree rho 0.975 vs library premium_vel_x_fbi_zvel_diff_agree (reordered product, library kept); dev_open_vel_x_touchconc_agree_15s rho 0.890 vs library dev_open_vel_x_oir_agree_15s -- the touchconc single leg is subsumed by the oir lineage, whose own ofi-triple then superseded the parent in the same record.
- R10B (lag-structure upgrades): 14/14 pass -- second consecutive perfect-screen family -- 11 admitted. Dedup deaths (3): fbi_lead_ts_agree_x_touchconc rho 0.908 vs sibling fbi_lead_ts_agree_x_oir_agree (the oir gate subsumes touchconc on ts_agree); fbi_lead_ts_agree_x_gap_extreme rho 0.959 vs library fbi_lead_extreme_1p5sig_15s (library higher max |OOS t|, kept); fbi_lead30_x_oir_agree rho 0.927 vs sibling fbi_lead30_x_touchconc_agree -- at the 30s lag the touchconc leg beats the oir leg. The two fade cells (fbi_lead_x_oir_div, fbi_lead30_x_oir_div) both admitted with their predicted NEGATIVE signs.
- R10C (mismatch/agree durations): 10/14 pass, 9 admitted. Screen deaths (4): premium_ofi_mismatch_dur and premium_oir_mismatch_dur (oos_collapse -- the fast premium layer cannot anchor a slow regime share); oir_ofi_mismatch_break (oos_collapse -- the discrete 0.15-fall event adds nothing OOS beyond the duration level); oir_ofi_mismatch_dur_vel (retention/sign -- the 60s derivative of the share fails IS->OOS while the level admits). Dedup: the admitted three-layer aggregate triple_disagree_dur (5/5 horizons) absorbed touchconc_oir_mismatch_dur (rho 0.901) and the LIBRARY factor premium_conc_mismatch_dur (rho 0.867, superseded in-record) -- the aggregate is strictly broader than either pairwise variant.
- R10D (deep-lead x premium): 10/14 pass, 8 admitted, and every admitted cell is NEGATIVE -- a systematically contrarian surface. Screen deaths (4): oir_lead_x_premium_agree (is_dead -- its agree gate degenerates; the round's only dead); fbi_lead_x_premium_zext_div and fbi_lead_x_premium_conc_mismatch (oos_collapse -- the z-extreme and concentration-mismatch variants do not survive OOS); premium_lead_agree_dur (oos_collapse -- premium cannot lead, round-9 boundary reconfirmed). Dedup deaths (2): fbi_lead_x_premium_agree rho 1.000 vs library premium_vel_x_fbi_lead_agree (commutative clone of an admitted product; that library factor was itself then superseded by fbi_lead_ts_agree_x_premium_agree at rho 0.864); premium_vel_x_fbi_lead30_agree rho 0.981 vs its reordered sibling fbi_lead30_x_premium_agree.

## 经验沉淀

- TRIPLE CONFIRMATION KEEPS CONCENTRATING -- AND PRODUCED THE PROJECT'S NEW STRONGEST FACTOR: touch_conc_zvel_x_oir_x_ofi_triple (+0.2061 OOS IC @15s, retention 0.72) is the highest-IC factor mined to date, overtaking the round-9 champion premium_vel_x_oir_x_touchconc_agree (+0.1890, which stays in-library at rho < 0.85 -- the library now holds BOTH). The recipe is now three rounds old and still paying: take an admitted gated cell, add an INDEPENDENT second leg; gating touch-concentration z-velocity by BOTH z_300(oir) and z_300(ofi_15s) strictly concentrated the parent's signal. R10A applied the recipe across the board and replaced FOUR library parents in-record: premium_momentum_x_oir_agree -> x_touchconc_triple (rho 0.976), premium_zaccel_x_oir_agree -> x_touchconc_triple (rho 0.971), premium_vel_x_touchwall_agree -> x_oir_agree (rho 0.974), dev_open_vel_x_oir_agree_15s -> x_ofi_triple_15s (rho 0.917). New non-replacing members: premium_momentum_x_oir_x_ofi_triple (+0.1578), dev_open_zaccel_x_oir_x_ofi_triple_15s (+0.1543), range_pos_accel_x_oir_x_ofi_triple_15s (+0.1354, retention 0.90, 3 horizons incl. the parent's 900s tail).
- THE FADE HALF OF THE DEEP LEAD IS REAL, AT BOTH LAGS: the explicit complement cells were predicted NEGATIVE and delivered -- fbi_lead_x_oir_div (-0.1099 @60s, 3 horizons) and fbi_lead30_x_oir_div (-0.1540 @30s): reserve-led movement that the sustained touch regime STILL opposes is unbacked positioning whose informational edge inverts. First round where a designed sign-flip validated at two independent lags at once. The agree twins stayed positive: fbi_lead_x_oir_x_ofi_triple (+0.1184, with the project's highest OOS t 61.9 -- treated as gate-only, see lesson 5), fbi_lead30_x_touchconc_agree (+0.0813), fbi_lead_accel_x_oir_agree (+0.1035 -- a BUILDING lead is live beyond the level), fbi_lead_term_structure_x_oir_agree (+0.1559, 3 horizons). Caution: fade-cell watchlist rhos vs fbi_lead_oir_zvel_diff_15s (0.817/0.822) sit just under the 0.85 line -- the div cells are adjacent to the round-9 zvel-diff lineage, and further gating of them risks dedup death.
- MISMATCH-DURATION REGIMES PORT TO SLOW LAYERS ONLY: pairwise mismatch durations built on slow layers live -- oir_fbi_zvel_mismatch_dur (+0.1187 @15s, all 5 horizons, retention 0.82), touchconc_ofi_mismatch_dur (+0.1179, 4 horizons), oir_ofi_mismatch_dur, oir_ofi_agree_dur, premium_conc_agree_dur (5/5 horizons) -- and the three-layer aggregate triple_disagree_dur (+0.0755 @30s, 5/5 horizons) ABSORBED two pairwise variants by dedup (touchconc_oir rho 0.901; library premium_conc rho 0.867) -- the aggregate is strictly broader. But BOTH premium-signed durations collapsed OOS (premium_ofi_ and premium_oir_mismatch_dur), and the event-threshold form oir_ofi_mismatch_break plus the derivative oir_ofi_mismatch_dur_vel also died: premium is a fast flow layer and cannot anchor a multi-minute regime share; regime durations must sit on the slow layers, and the LEVEL carries what the derivative does not.
- THE DEEP-LEAD x PREMIUM SURFACE IS SYSTEMATICALLY CONTRARIAN: every admitted fbi_lead x premium cell is NEGATIVE -- fbi_lead_ts_agree_x_premium_div (-0.1161 @15s, 4 horizons), fbi_lead30_x_premium_div (-0.1128), fbi_lead_ts_agree_x_premium_agree (-0.0810, 3 horizons, superseded library premium_vel_x_fbi_lead_agree at rho 0.864), fbi_lead_x_premium_momentum_agree (-0.0719), fbi_lead30_x_premium_agree (-0.0660), both stretch forms (-0.039 / -0.050), oir_lead_x_premium_div (-0.0560). A reserve lead accompanied by premium motion in ANY form marks over-extension -- AP restoration/creation flow is already assembling against it -- so continuation inverts. This is the largest signed surface found in one round since R9B. premium_lead_agree_dur collapsed OOS (premium cannot lead -- round-9 boundary reconfirmed); oir_lead_x_premium_agree is is_dead (agree gate degenerates).
- RETENTION DISCIPLINE AND THE t-INFLATION RULE HELD: five admitted factors show OOS-stronger-than-IS retention above 1 (dev_open_vel_x_oir_x_ofi_triple_15s 1.12, range_pos_vel_x_touchconc_agree_15s 1.36, oir_lead_extreme_1p5sig 1.42, fbi_lead_x_premium_momentum_agree 1.06, fbi_lead30_x_premium_stretch 1.05). fbi_lead_x_oir_x_ofi_triple's OOS t 61.94 is the highest ever logged, but per the round-7 finding that n=5 walk-forward t inflates under selection, t remains a GATE and ranking stays OOS-IC + retention: by that rule the round champion is touch_conc_zvel_x_oir_x_ofi_triple at +0.2061, not the 61.9-t factor (+0.1184).
- DEATH PROFILE AND THE COMMUTATIVITY TRAP: 9 screen deaths (6 oos_collapse, 2 retention_or_sign, 1 is_dead) vs round-9's 10; R10A lost only premium_zaccel_x_totalvol_imb_agree. Dedup killed 15 over 14 unique names: 6 library supersessions (third consecutive round with 5+) and 9 new-factor kills, two of which are the commutativity trap -- fbi_lead_x_premium_agree is a rho-1.000 clone of library premium_vel_x_fbi_lead_agree (same product, reordered), and premium_vel_x_fbi_lead30_agree lost to its reordered twin at rho 0.981. Rule now hardened: NEVER re-multiply two factors already joined in an admitted product; the dedup matrix catches it but the slot is wasted.
- R11 DIRECTION: (a) triple-confirmation of this round's new cells -- fbi_lead_x_oir_div / fbi_lead30_x_oir_div with an ofi15 or touchconc third leg, oir_fbi_zvel_mismatch_dur x oir-extremity gate, fbi_lead_term_structure_x_oir_agree x ofi leg (respect the 0.85-rho wall on the fade lineage); (b) triple_disagree_dur deepening -- extremity-weighted variants, disagree->agree resolution flips, per-layer signed decompositions; (c) touch-concentration cluster deepening around the new champion -- touch_conc_zvel acceleration, touchconc_zvel_x_premium_agree (+0.1259) with an oir third leg, touchconc_ofi_mismatch_dur x stretch; (d) port the negative premium-interaction recipe onto the anchor bases (dev_open / range_pos x premium div cells). AVOID: premium-signed mismatch durations, mismatch break event thresholds, oir_lead x premium agree gates, whole-book imbalance gates on premium curvature, reordered admitted products (rho 1.0 trap), single fast-flow gates on anchor velocity, ofi30/60 premium gates, ti conditioners, trade-timing bases, spread-conditioned premium, cancel_ratio_60s / order_arrival_60s (NaN on SSE), microprice_dev as anything but a panel-correlation check, book_slope/shape family, fbi_lead60 alone.

## 归档

- library/candidates.json 键 `iter003_round10`；scratch-iter003/：round10_admitted_detail.json、round10_deathmap.json、本报告。服务器副本 /data/factor_lzt/prod/iterations/iter003_round10/。
