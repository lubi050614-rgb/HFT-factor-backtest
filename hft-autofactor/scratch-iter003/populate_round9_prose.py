"""One-shot: fill prose (trigger/pipeline_run/death_map.notes/lessons) into
candidates.json[iter003_round9]. Run on the server only."""
import json

PATH = "/home/zt_li/hft-autofactor/library/candidates.json"

TRIGGER = (
    "iter-003 round-9: DEEPENING round seeded by round-8's two new signal "
    "sources (flow-conditioned premium; touch/cross-level structure) and its "
    "first lag-structured factor. Four families: R9A premium velocity "
    "time-structure (momentum / decay / multi-scale agreement / exhaustion "
    "quotients), R9B premium x touch-layer and cross-level interactions "
    "(triple gates, spoof cells, double-confirmed subsets), R9C cross-level "
    "lag deepening (30s/60s lags, multi-lag term structure, reversed leads), "
    "R9D anchor agree-gate extension (range_pos / dev_from_open x "
    "conditioner matrix + divergence conflict cells). Per user 'continue "
    "mining'."
)

PIPELINE_RUN = (
    "532 prototypes in prod registry (56 new; add stage 56 added / 0 skipped "
    "/ 0 failed); 56 new specs run x 66d (20250701..20250930, k=8 causality "
    "probe, all green); screen 46 pass / 10 fail (ZERO is_dead -- first "
    "round where every prototype carried IS signal); pooled-Spearman dedup "
    "of 46 pass_new vs the 151-factor library over 314,053 pooled rows -- "
    "12 kill events over 10 unique names (5 new candidates + 5 library "
    "factors superseded in the dedup record for the THIRD consecutive round, "
    "a single-round record: round-8 champions premium_vel_x_oir_agree and "
    "range_pos_vel_oir_agree_15s, first lag factor fbi_lead_oir_zvel_diff_15s, "
    "plus iopv_vel_z_300s and signed_rv_60s). Admitted 41 -> library 192 "
    "(effective distinct 181: append-only library_total still counts the 11 "
    "cumulative superseded). R9B went 14/14 pass and 14/14 admit -- first "
    "perfect family. Archived via the deterministic `hftaf-explore round` "
    "runner."
)

DEATH_NOTES = [
    "R9A (premium time-structure): 10/14 pass, 7 admitted. Screen deaths (4, "
    "all oos_collapse): premium_vel_momentum_60s UNgated momentum collapses "
    "OOS while its oir-agree twin premium_momentum_x_oir_agree admits at "
    "+0.163 -- the gate is what carries it; premium_div_x_ofi15_agree (the "
    "ofi-conditioned divergence cell collapses while the oir-conditioned "
    "agree/diverge pairs thrive); premium_vel_oir_agree_share_300s and "
    "premium_vel_accel_div_60s (slow regime share and long-window exhaustion "
    "quotient add nothing OOS). Dedup deaths (3): premium_vel_decay_15s "
    "rho 0.937 vs library iopv_vel_z_300s -- decay-weighted premium velocity "
    "IS raw premium velocity z, the gate contributes nothing; "
    "premium_vel_x_ofi60_agree and premium_vel_x_ofi30_agree collapse into "
    "the admitted premium_vel_x_ofi15_agree -- 15s is the right ofi speed "
    "for premium gating, slower ofi is redundant.",
    "R9B (premium x touch/cross-level): 14/14 pass, 14/14 ADMIT, zero "
    "deaths, zero own dedup kills -- first perfect family, and it superseded "
    "TWO library champions in-record (premium_vel_x_oir_agree -> triple gate "
    "at rho 0.974; the touch-layer interaction space is strictly stronger "
    "than the single-gate parent). One hypothesis falsified: "
    "premium_vel_x_oir_agree_fbi_div was designed as a contrarian fade "
    "(touch outrunning the deep book = skin-deep confirmation snaps back) "
    "but came out POSITIVE (+0.1543 @15s) -- with the oir gate on, intra-book "
    "layer divergence is continuation, not reversion.",
    "R9C (cross-level lag): 11/14 pass, 9 admitted. Screen deaths: "
    "fbi_lead_x_ofi15_agree and lead_regime_share_300s oos_collapse (fast-"
    "flow confirmation and regime share add nothing on top of the bare lead "
    "structure); fbi_lag_reversal_persist_60s retention_or_sign (the "
    "negative-lead persistence tail does not hold OOS sign). Dedup deaths "
    "(2): touchconc_lead_fbi_zvel_15s killed by oir_lead_fbi_zvel_diff_15s "
    "(rho 0.963 -- touch-concentration lag and touch-imbalance lag are the "
    "same lead measured twice; deep leads both); fbi_lead60_oir_zvel_diff_15s "
    "killed by fbi_lead_ts_agree (rho 0.874 -- the multi-lag agreement gate "
    "subsumes the single 60s lag).",
    "R9D (anchor agree gates): 11/14 pass, 11 admitted, zero dedup deaths -- "
    "every survivor is distinct (max panel rho of the batch 0.375 except the "
    "900s-dominant tail). Screen deaths (3, all oos_collapse): "
    "range_pos_vel_x_ofi15_agree_15s, dev_open_vel_x_ofi15_agree_15s, "
    "range_pos_vel_x_ti15_agree_15s -- single fast-flow (ofi_15s) and trade-"
    "imbalance (ti15) gates collapse OOS on anchor VELOCITY; the slow oir "
    "regime gate is the right conditioner for anchors (all four oir-gated "
    "anchor forms admit: +0.1616 / +0.1504 / +0.1232 / +0.1195).",
]

LESSONS = [
    "PREMIUM x TOUCH-LAYER INTERACTION IS THE RICHEST VEIN YET: R9B is the "
    "first perfect family (14/14 pass, 14/14 admit, zero dedup kills of its "
    "own). The triple gate premium_vel_x_oir_x_touchconc_agree (+0.1890 "
    "@15s, retention 0.73) is the round champion and superseded the round-8 "
    "champion premium_vel_x_oir_agree in-record (rho 0.974, higher OOS t); "
    "double-flow agreement premium_vel_x_ofi15_x_oir_double_agree +0.1787 "
    "matches the R8 champion level on a strict subset; premium_conc_"
    "mismatch_dur (+0.1133 @15s, 4 horizons) shows multi-minute layer "
    "disagreement is a regime signal that resolves toward the executable "
    "layer. Combining the two round-8 sources was strictly more than "
    "additive.",
    "DOUBLE CONFIRMATION CONCENTRATES AND SUPERSEDES: gating an admitted "
    "champion with a second INDEPENDENT channel produced strict upgrades -- "
    "range_pos_vel_triple_agree_15s (oir x ofi_15s both agreeing) replaced "
    "range_pos_vel_oir_agree_15s at rho 0.981 with higher t (21.13 vs "
    "20.54, round's highest) and the confirmed subset carrying the parent's "
    "signal; premium_zaccel upgraded 3x by swapping conditioner ofi15 -> "
    "oir (+0.049 -> +0.1433). Reusable recipe: take an admitted gated "
    "factor, add an independent confirmatory leg, expect a superseding "
    "upgrade or a clean dedup death -- cheap convexity.",
    "THE CROSS-LEVEL LAG SURFACE DEEPENS AND CONCENTRATES: fbi_lead_ts_"
    "agree (15s-lag x 60s-lag same-sign agreement, -0.1517 @15s, all 5 "
    "horizons, retention 0.88) superseded the round-8 first-lag factor at "
    "rho 0.879; the 30s-lag fbi_lead30 is independently alive (-0.1465, "
    "5 horizons); the 60s lag alone dedup-dies into ts_agree; the reversed "
    "bases oir_lead_fbi_zvel_diff_15s admits weak but is the most "
    "orthogonal factor ever admitted (max panel rho 0.029). Reserve-to-"
    "touch propagation takes 15-30s+; multi-lag agreement is the strongest "
    "form of the lead signal; deep-book leadership persists.",
    "CONDITIONER HIERARCHY IS BASE-DEPENDENT: on anchor VELOCITY the slow "
    "book-state regime gate (z_300(oir)) is the live conditioner -- all "
    "four oir-gated anchor forms admit (+0.1616 dev_open ret 1.21, +0.1504 "
    "dev_open zaccel, +0.1232 triple, +0.1195 range_pos accel) while BOTH "
    "single fast-flow gates collapse OOS (ofi_15s on both anchors, ti15 on "
    "range_pos -- 3 of the round's 9 oos_collapse deaths). On premium, "
    "ofi_15s works as a SECOND confirmatory leg but ofi_30s/ofi_60s are "
    "redundant with it. ti conditioners keep fading (ti30 premium +0.0437 "
    "single-horizon borderline; ti15 anchor dead). Rule: anchors want slow "
    "regime conditioners; premium tolerates fast flow only as confirmation.",
    "PREMIUM TIME-STRUCTURE EXTENDS BEYOND VELOCITY -- WITH SHARP "
    "BOUNDARIES: momentum works when gated (premium_momentum_x_oir_agree "
    "+0.1630) but dies ungated (OOS collapse); curvature under the oir "
    "gate is the strongest premium derivative (+0.1433). Saturation "
    "boundaries found: decay-weighted velocity == raw z-velocity (rho "
    "0.937 dedup death), ofi30/60 gates == ofi15 gate, 3-scale premium "
    "velocity is watchlist material (-0.0236, 2 horizons). The premium-"
    "conditioned tree now holds 30 admitted members across two rounds (21 "
    "from this one; 1 superseded in-record) -- harvest, don't re-saturate.",
    "DEATH PROFILE IMPROVED AND ONE MECHANISM WAS FALSIFIED: first round "
    "with ZERO is_dead (all 56 prototypes carried IS signal; deaths are 9 "
    "oos_collapse + 1 retention -- design quality is up). Falsification: "
    "the intra-book contrarian cell premium_vel_x_oir_agree_fbi_div was "
    "designed to fade (touch outrunning deep book = skin-deep confirmation) "
    "but came out +0.1543 continuation -- reversion lives in premium-vs-"
    "FLOW divergence (R8's div cell), NOT in intra-book layer divergence; "
    "with oir agreement, touch-vs-deep mismatch is urgency, not spoofing. "
    "Also anchor_conflict_dur_60s superseded library signed_rv_60s (rho "
    "0.875): signed anchor-conflict duration is a better signed-volatility "
    "proxy than signed rv itself.",
    "R10 DIRECTION: (a) double/triple-confirmation upgrades of the REMAINING "
    "champions -- fbi_lead_ts_agree x premium gate, fbi_lead x oir x ofi "
    "triple, touch_conc_asym_zvel x oir x ofi triple, dev_open_vel x oir x "
    "ofi triple (the recipe paid twice this round); (b) mismatch_dur regime "
    "forms ported to other layer pairs (oir-vs-ofi mismatch duration, "
    "touch-conc-vs-oir mismatch, lead-sign mismatch duration); (c) deep-"
    "lead x premium deepening (fbi_lead_x_premium_div admitted -0.1032 -- "
    "try lead x premium agree, lead30 x premium divergence); (d) AVOID: "
    "decay-weighted premium velocity (== iopv_vel_z_300s), ofi30/60 premium "
    "gates (== ofi15), single fast-flow gates on anchor velocity, more ti "
    "conditioners, trade-timing bases, spread-conditioned premium, further "
    "oir-only z-derivative/division templates. Watchlist: single-horizon "
    "tail admits (touchwall +0.1412 1h, oir_agree_decay +0.0944 1h, "
    "fbi_lead_term_structure -0.0052 @900s) and sub-threshold pairs "
    "(ti30 x ti15 premium rho 0.842, 3scale x 15x60 rho 0.837).",
]

lib = json.load(open(PATH, encoding="utf-8"))
r9 = lib["iter003_round9"]
assert r9["trigger"] == "" and r9["pipeline_run"] == "" and r9["lessons"] == [], \
    "prose already populated -- refusing to overwrite"
assert r9["death_map"]["notes"] == [], "death notes already populated"
r9["trigger"] = TRIGGER
r9["pipeline_run"] = PIPELINE_RUN
r9["death_map"]["notes"] = DEATH_NOTES
r9["lessons"] = LESSONS
with open(PATH, "w", encoding="utf-8") as f:
    f.write(json.dumps(lib, indent=2, ensure_ascii=False) + "\n")
print("OK: trigger/pipeline_run/%d death notes/%d lessons written" % (len(DEATH_NOTES), len(LESSONS)))
