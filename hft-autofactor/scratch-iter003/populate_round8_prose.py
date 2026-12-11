"""One-shot: fill prose (trigger/pipeline_run/death_map.notes/lessons) into
candidates.json[iter003_round8]. Run on the server only."""
import json

PATH = "/home/zt_li/hft-autofactor/library/candidates.json"

TRIGGER = (
    "iter-003 round-8: NEW-SIGNAL-SOURCE round seeded by round-7's saturation "
    "finding (oir/wdi z-derivative/division templates now return near-clones). "
    "Four families: R8A trade-arrival/size dynamics (trade_gap / n_trades / "
    "large-trade-net-share / event-intensity bases), R8B conditional premium "
    "(IOPV) structure -- flow-conditioned instead of the round-3-dead "
    "unconditional form, R8C anchored position/range confirmation gates, R8D "
    "touch-vs-deep-book concentration and cross-level interactions. Per user "
    "'continue mining'."
)

PIPELINE_RUN = (
    "476 prototypes in prod registry (56 new; add stage 56 added / 0 skipped / "
    "0 failed); 56 new specs run x 66d (20250701..20250930, k=8 causality "
    "probe, all green); screen 25 pass / 31 fail; pooled-Spearman dedup of 25 "
    "pass_new vs the 131-factor library over 314,053 pooled rows -- 16 kill "
    "events over 7 unique names (5 new candidates + 2 library factors "
    "superseded in the dedup record for the second consecutive round: "
    "oir_vel_accel_div_15s and oir_vel_jerk_div_15s displaced by R8D "
    "touch-layer factors at rho 0.92-0.97). Admitted 20 -> library 151 "
    "(effective distinct 145: append-only library_total still counts the 6 "
    "superseded). Archived via the deterministic `hftaf-explore round` runner."
)

DEATH_NOTES = [
    "R8A (trade arrival/size dynamics): 2/14 pass, both marginal "
    "large-trade-net-share factors (ltns_vel_accel_div_15s IC +0.024 @30s, "
    "ltns_zjerk_ts_agree IC +0.017 @60s -- single-horizon gate-scrapers). The "
    "z-derivative/division/ts_agree template trio that mined the oir gold is "
    "IS-DEAD on trade-timing series (trade_gap zvel_extreme/zaccel_ts_agree/"
    "vel_accel_div, trade_size zaccel_extreme, arrival_size cross); 4 more "
    "OOS-collapse (incl. ntrades/ti60 zaccel_ts_agree) and 3 retention fails. "
    "Book-rebuild templates do not transfer to trade-arrival processes.",
    "R8B (conditional premium): 9/14 pass and all 9 ADMIT with ZERO dedup "
    "kills -- the premium space is genuinely new (max panel rho 0.60). Deaths: "
    "the three spread-conditioned forms (premium_zext_x_spreadwide, "
    "premium_vel_x_spreadnarrow, premium_zext_x_spreadnarrow) are IS-DEAD -- "
    "spread state is the wrong conditioner, flow (oir/ofi_15s/ti15) is the "
    "right one; premium_vel_x_ti60_agree and premium_stale_flow_ext "
    "OOS-collapse (slow ti60/stale-flow conditioning adds nothing over the "
    "fast flow gates).",
    "R8C (anchor/position): 4/14 pass, 3 admitted. range_pos_vel_oir_agree_15s "
    "is the family star (15s OOS IC +0.1263, t 20.54, retention 1.29, max "
    "panel rho 0.239): the agreement gate on VELOCITY resurrects what the "
    "round-2 linear product (range_pos-0.5) x flow killed. The gap family is "
    "dead (gap_prog/gap_ext: 2 is_dead + 1 oos_collapse + 1 retention) and "
    "range-extent/share/near-high variants OOS-collapse -- dev_from_open and "
    "range_pos remain the only live anchors. dev_open_vel_ts_agree deduped vs "
    "range_pos_vel_ts_agree (rho 0.92).",
    "R8D (touch-vs-deep concentration / cross-level): 10/14 pass, 6 admitted, "
    "4 die in dedup inside a rho 0.86-0.98 cluster where "
    "touch_conc_asym_zvel_15s is the apex (it absorbs touch_deep_veldiff_15s "
    "and deep_lev_asym_zvel_15s; the cluster also subsumes the library's "
    "oir_vel_accel_div_15s / oir_vel_jerk_div_15s champions at rho 0.92-0.97, "
    "and oir_fbi_vel_div_15s dies to both the cluster and the library oir "
    "division factors). touch_bid_absorb_60s OOS-collapses, "
    "slope_extreme_revert_15s IS-dead, slope_vel_x_conc_vel_15s retention-"
    "fails -- slope/shape reversion stays dead; touch-layer concentration "
    "carries the family.",
]

LESSONS = [
    "PREMIUM CONDITIONING UNLOCKS THE FIRST GENUINELY NEW SIGNAL SOURCE SINCE "
    "ROUND 3: R8B 9/14 admitted with ZERO dedup kills (max panel rho 0.60). "
    "premium_vel_x_oir_agree is the round's IC champion (15s OOS IC +0.1903, "
    "retention 0.74, t 9.73 -- higher IC level than round-7 champion "
    "oir_vel_accel_div_ts_agree +0.1816); its sample-complement "
    "premium_vel_x_oir_div (premium velocity AGAINST the book: unsupported "
    "displacement snaps back, IC -0.1330, t -20.24, retention 0.73) is the "
    "round's strongest reversion factor. Round 3 found unconditional premium "
    "0/8; the unlock is FLOW conditioning (oir/ofi_15s/ti15 agreement gates), "
    "which separates demand-backed displacements (continue) from unsupported "
    "ones (revert). Spread-conditioned premium forms stay dead (3 IS-dead).",
    "THE TOUCH LAYER (bid1/ask1-vs-depth5 concentration) SUBSUMES THE OIR "
    "VELOCITY-EXHAUSTION CHAMPIONS: touch_conc_asym_zvel_15s (15s OOS IC "
    "+0.1739, retention 0.80, 4 horizons pass, max panel rho 0.48) sits atop "
    "a rho 0.92-0.98 dedup cluster that absorbed touch_deep_veldiff_15s, "
    "deep_lev_asym_zvel_15s, oir_fbi_vel_div_15s AND -- second consecutive "
    "round -- superseded two LIBRARY factors in the dedup record: "
    "oir_vel_accel_div_15s and oir_vel_jerk_div_15s (rho 0.92-0.97). "
    "Queue-piling at the executable price is a more direct urgency measure "
    "than the oir velocity quotients; the cross-level structure is not merely "
    "additive, it dominates. candidates.json is append-only => library_total "
    "151 still counts the 6 superseded; effective distinct count is 145.",
    "CROSS-LEVEL TEMPORAL ORDER IS A LIVE, DISTINCT SIGNAL: "
    "fbi_lead_oir_zvel_diff_15s (full-book z-velocity 15s AGO minus touch "
    "z-velocity NOW -- who-started-first; passes all 5 horizons, best t "
    "-18.13 @60s, IC -0.0734) and its contemporaneous sibling "
    "oir_fbi_zvel_diff_15s (who-is-faster-now; IC +0.0967, 5 horizons pass) "
    "BOTH admit at rho < 0.85 to each other and the library -- lead/lag and "
    "contemporaneous divergence are separable signals. First lag-structured "
    "cross-level factor in the library.",
    "TEMPLATE TRANSFER HAS HARD BOUNDARIES: the oir-mined template trio "
    "(zvel_extreme / zaccel_ts_agree / vel_accel_div) IS-DEAD on every "
    "trade-timing base tried (trade_gap, trade_size, n_trades, event "
    "intensity; R8A 12/14 dead, only two marginal ltns survivors at IC ~0.02). "
    "The templates ride book-rebuild dynamics; trade-arrival processes at 3s "
    "resolution carry no exploitable signal at 15-900s horizons. Stop porting "
    "book templates onto trade-timing series.",
    "AGREEMENT GATES RESURRECT DEAD PRODUCT FORMS -- ON VELOCITY, NOT LEVEL: "
    "round 2's (range_pos-0.5) x flow linear product died IS-dead; "
    "range_pos_vel_oir_agree_15s (strict sign-agree gate, |oir|-weighted, "
    "velocity not level) is alive with retention 1.29 and the round's highest "
    "t (20.54). Same pattern on premium: R2's symmetric iopv_vel_x_ofi_z "
    "product died, the one-sided agree/diverge partition yields two live "
    "factors with opposite economics. Dead-form + agreement-gate + velocity "
    "is a reusable resurrection recipe -- but only on live bases: gap/"
    "range-extent/near-high derivatives still die (10 of 14 R8C submissions).",
    "RANKING DISCIPLINE HELD (round-7 rule applied): ranked by OOS IC level + "
    "retention, t only as gate. The round's value concentrates in the top 8 "
    "(best-horizon |OOS IC| >= 0.07); the tail is watchlist material, not "
    "building blocks -- 7 factors scrape in on single horizons with |IC| <= "
    "0.04 (ltns pair, premium_zaccel_ts_agree, premium_vel_15x60_agree, "
    "premium_flow_zgap_60s, premium_vel_ts_agree) or pass only at 900s with "
    "retention >1.5 but tiny IC (range_pos_vel_ts_agree, touch_wall_x_ti_60s, "
    "touch_refill_absorb_15s).",
    "R9 DIRECTION: (a) premium family is young and richest (9 admitted from "
    "14 tries) -- next: multi-scale/decay/momentum variants of premium "
    "velocity, premium x touch-concentration interactions, agree/diverge "
    "partition with ofi_30s/60s conditioners; (b) cross-level LAG structure "
    "generalizes (the lead factor passed all 5 horizons) -- deeper lags "
    "(30/60s), multi-lag term structure, reverse-direction leads; (c) "
    "range_pos/dev_open agreement gates have room (oir-agree worked on "
    "range_pos; try on dev_from_open velocity); (d) avoid: touch-concentration "
    "templating (near-saturated: watchlist touch_conc_asym_zvel x "
    "wdi_zvel_extreme rho 0.834), trade-timing bases, spread-conditioned "
    "premium, further oir-only z-derivative/division templates.",
]

lib = json.load(open(PATH, encoding="utf-8"))
r8 = lib["iter003_round8"]
assert r8["trigger"] == "" and r8["pipeline_run"] == "" and r8["lessons"] == [], \
    "prose already populated -- refusing to overwrite"
assert r8["death_map"]["notes"] == [], "death notes already populated"
r8["trigger"] = TRIGGER
r8["pipeline_run"] = PIPELINE_RUN
r8["death_map"]["notes"] = DEATH_NOTES
r8["lessons"] = LESSONS
with open(PATH, "w", encoding="utf-8") as f:
    f.write(json.dumps(lib, indent=2, ensure_ascii=False) + "\n")
print("OK: trigger/pipeline_run/%d death notes/%d lessons written" % (len(DEATH_NOTES), len(LESSONS)))
