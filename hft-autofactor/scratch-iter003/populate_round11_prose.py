"""Fill the iter003_round11 prose fields in library/candidates.json.

Guards: the runner-written block must currently have EMPTY prose fields
(trigger / pipeline_run / lessons / death_map.notes). Fills them in place,
writes back as UTF-8, indent=2, trailing newline. Run from repo root with
the server python3.
"""
import json
from pathlib import Path

LIB = Path("library/candidates.json")
KEY = "iter003_round11"

TRIGGER = (
    "iter-003 round-11: DECOMPOSITION-and-confirmation round seeded by "
    "round-10's lessons. Four families: R11A lag-lineage triple "
    "confirmation and weighting (fbi_lead / fbi_lead30 fade cells with "
    "ofi15 and touchconc third legs, fbi_lead_accel ofi triple, "
    "mismatch-duration extremity gates and magnitude weighting, "
    "term-structure ofi leg, quad-confirmation of the fbi_lead champion), "
    "R11B duration deepening around triple_disagree (odd-man-out "
    "per-layer dissent decompositions, resolution-flip forms, "
    "extremity/recency/stretch reweightings of pairwise mismatch "
    "durations), R11C touch-concentration cluster deepening around the "
    "champion (zaccel variants incl. the double-flow triple and premium "
    "confirmation, zext agree gates, premium-confirmed zvel, fbi_lead "
    "agree gates, regime durations on the champion's layers, stretch "
    "interactions), R11D contrarian premium-interaction port onto the "
    "anchor bases (dev_open / range_pos x oir x premium agree / div / "
    "mom_div / zext cells at 15s). Per user 'continue mining'."
)

PIPELINE_RUN = (
    "644 prototypes in prod registry (56 new; add stage 56 added / 0 "
    "skipped / 0 failed); 56 new specs run x 66d (20250701..20250930, k=8 "
    "causality probe, all green); screen 55 pass / 1 fail (oos_collapse) "
    "-- best round-level screen pass rate of the project (55/56); "
    "pooled-Spearman dedup of 55 pass_new vs the 231-factor library over "
    "314,053 pooled rows -- 18 kill events over 16 unique names (8 new "
    "candidates + 8 library factors superseded, fourth consecutive round "
    "with 5+: premium_conc_mismatch_dur_x_stretch, "
    "oir_zvel_1p5sig_extreme_15s, fbi_lead_x_touchconc_agree, "
    "fbi_lead_x_oir_x_ofi_triple, oir_ofi_mismatch_dur, "
    "touchconc_ofi_mismatch_dur, premium_conc_agree_dur, "
    "touch_conc_zvel_x_oir_x_ofi_triple -- the round-10 champion itself). "
    "First within-round supersession chain: oir_ofi_mismatch_dur -> "
    "oir_ofi_mismatch_ext_dur -> triple_odd_ofi_dur. Admitted 47 -> "
    "library 278 (effective distinct 253: append-only library_total still "
    "counts the 25 cumulative superseded). Archived via the deterministic "
    "`hftaf-explore round` runner."
)

DEATH_NOTES = [
    "R11A (lag-lineage triple confirmation + weighting): 14/14 pass, 13 "
    "admitted. Dedup death (1): fbi_lead_accel_x_oir_x_touchconc_triple "
    "rho 0.971 vs library fbi_lead_accel_x_oir_agree -- at the "
    "ACCELERATION level the oir leg alone subsumes the touchconc triple "
    "(contrast round-10's 30s-lag level, where touchconc beat oir). The "
    "fade cells' ofi15 third legs kept their NEGATIVE signs "
    "(fbi_lead_x_oir_div_x_ofi15 -0.0910 @15s, fbi_lead30_x_oir_div_x_ofi15 "
    "-0.0921 @15s) though weaker than the parents and horizon-shifted to "
    "15s; the touchconc third legs are near-dead (-0.014 / -0.015 with "
    "inflated retention). The quad fbi_lead_x_oir_x_ofi_x_touchconc_quad "
    "(t 64.26, new project-high) superseded its triple parent (the "
    "round-10 61.94-t factor) at rho 0.956. Magnitude-weighted "
    "oir_fbi_zvel_mismatch_dur_w_oir_abs (+0.1548, 4 horizons) coexists "
    "with its parent at rho 0.824; the deep-extremity gate "
    "oir_fbi_zvel_mismatch_dur_x_fbi_extreme1p5 superseded library "
    "oir_zvel_1p5sig_extreme_15s at rho 0.998.",
    "R11B (duration deepening): 14/14 pass, 8 admitted -- the round's "
    "largest dedup loss (6 deaths). The surviving signal is the "
    "odd-man-out decomposition (triple_odd_oir_dur +0.1026 @60s t 59.4, "
    "triple_odd_touchconc_dur +0.0876 @30s, triple_odd_ofi_dur +0.0660, "
    "all 3-4 horizons) plus the resolution flips and extremity-weighted "
    "touchconc_ofi forms. Dedup deaths: triple_disagree_ext_dur rho 0.913 "
    "vs parent (extremity reweight of the aggregate adds nothing); "
    "oir_ofi_agree_ext_dur rho 0.909 vs parent; "
    "oir_fbi_zvel_mismatch_ext_dur rho 0.876 vs parent; "
    "oir_ofi_mismatch_recency_dur killed twice (rho 0.936 vs "
    "oir_ofi_mismatch_dur, rho 0.875 vs the ext sibling -- recency "
    "weighting subsumed); oir_fbi_zvel_agree_dur rho 0.918 vs its "
    "resolution sibling (the flip form is strictly richer); and "
    "oir_ofi_mismatch_ext_dur rho 0.854 vs triple_odd_ofi_dur in the "
    "first within-round chain -- it had itself just superseded library "
    "oir_ofi_mismatch_dur at rho 0.909 in the same record. Pattern: "
    "decompositions by WHICH layer carry new information; "
    "frequency-to-extremity reweights of the oir_ofi pair carry the same "
    "information re-emphasized and die.",
    "R11C (touch-concentration cluster): 13/14 pass, 13 admitted, ZERO "
    "dedup deaths -- first dedup-clean family since R9B. Screen death (1, "
    "the round's only): touch_conc_zvel_x_fbi_lead30_agree (oos_collapse "
    "-- the 30s-lag deep-lead agree gate cannot confirm a 15s touch pulse "
    "out of sample). With the admitted-but-near-dead fbi_lead agree gates "
    "(touch_conc_zvel_x_fbi_lead_agree +0.0297, "
    "touch_conc_zaccel_x_fbi_lead_agree -0.0246), deep-lead agreement on "
    "touch z-kinematics is now dead or near-dead in three consecutive "
    "forms. The cluster's live surface: premium-confirmed zvel/zaccel "
    "(+0.1769 / +0.1584 @15s, the round's top two), zext agree gates "
    "(+0.1476 / +0.1202 / +0.1148), the zaccel double-flow triple that "
    "superseded the round-10 champion at rho 0.854, and the two "
    "champion-layer regime durations (touchconc_oir_ofi_agree_dur, "
    "touchconc_lead_agree_dur, both 5/5 horizons).",
    "R11D (anchor x premium contrarian port): 14/14 pass, 13 admitted. "
    "Dedup death (1): dev_open_vel_x_oir_x_premium_agree_15s rho 0.891 vs "
    "library dev_open_vel_x_oir_agree_15s -- the premium agree leg adds "
    "nothing over the bare oir gate. All 13 admitted cells are weakly "
    "POSITIVE (+0.046 .. +0.115) with inflated retention (9 of 13 above "
    "1.0, max range_pos_vel_x_oir_x_premium_zext_agree_15s at 2.01): "
    "round-10's uniformly negative fbi_lead x premium contrarian surface "
    "did NOT port to the anchor bases -- without the reserve "
    "over-extension semantics the constructions degenerate into weak "
    "continuation echoes of the anchor itself, and the premium leg "
    "contributes no directional information.",
]

LESSONS = [
    "ODD-MAN-OUT DISSENT DECOMPOSITION IS A NEW SIGNAL SOURCE: decomposing "
    "the admitted aggregate triple_disagree_dur by WHICH layer dissents "
    "yielded three live cells with distinct interpretations -- "
    "triple_odd_oir_dur (+0.1026 @60s, 4 horizons, t 59.4): the resting "
    "book alone dissenting against aligned flow + touch is stale quoting "
    "left behind, resolution runs WITH flow/touch against the odd layer; "
    "triple_odd_touchconc_dur (+0.0876 @30s, 4 horizons): executable "
    "touch dissenting alone is committed, costly, therefore informed "
    "posture; triple_odd_ofi_dur (+0.0660 @30s, 3 horizons). The "
    "decomposition is strictly richer than the aggregate: triple_odd_ofi "
    "absorbed the whole oir_ofi_mismatch lineage in a within-round chain "
    "(oir_ofi_mismatch_dur -> oir_ofi_mismatch_ext_dur -> "
    "triple_odd_ofi_dur). Resolution-flip durations also live "
    "(triple_disagree_resolved_dur +0.0891 @30s 5/5 horizons, superseding "
    "library premium_conc_agree_dur at rho 0.855; oir_fbi_zvel_resolved_dur "
    "+0.0881 @30s 5/5, superseding its own agree twin). Extremity "
    "weighting lives ONLY on the touchconc_ofi pair "
    "(touchconc_ofi_mismatch_ext_dur +0.1142 @15s, 5/5 horizons, beating "
    "the parent's coverage; stretch form +0.0864 @30s) and died by dedup "
    "on every oir_ofi / oir_fbi / triple aggregate pair. Rule: "
    "decompose durations by WHICH layer (orthogonal information); do NOT "
    "reweight them by HOW MUCH (same information re-emphasized -> rho "
    "0.876-0.913 dedup deaths).",
    "PREMIUM CONFIRMATION MAKES THE TOUCH CLUSTER'S NEW TOP, AND CURVATURE "
    "REPLACES THE CHAMPION: touch_conc_zvel_x_premium_x_oir (+0.1769 OOS "
    "IC @15s, retention 0.73) and touch_conc_zaccel_x_premium_x_oir "
    "(+0.1584, retention 0.76) are the round's top two by the honest "
    "ranking -- the premium regime as a confirming gate on touch "
    "z-kinematics concentrates the signal further than the double-flow "
    "gate did. And touch_conc_zaccel_x_oir_x_ofi_triple (+0.1424 @30s) "
    "SUPERSEDED the round-10 champion touch_conc_zvel_x_oir_x_ofi_triple "
    "(+0.2061) at rho 0.854 -- exactly at the dedup wall, t 18.58 vs "
    "16.94: the champion lineage has moved from velocity to curvature. "
    "The zext agree-gate family is live across legs (zext_x_oir_agree "
    "+0.1476 3 horizons, zext_x_ofi_agree +0.1202, zext_x_premium_agree "
    "+0.1148). Champion-layer regime durations live at full horizon "
    "coverage: touchconc_oir_ofi_agree_dur (+0.0923 @30s, 5/5) and "
    "touchconc_lead_agree_dur (+0.0899 @30s, 5/5). Caution: the "
    "premium-confirmed touch neighborhood is near-saturated -- the round "
    "champion sits at rho 0.843 vs its zaccel sibling, 0.825 vs "
    "premium_vel_x_oir_agree, 0.820 vs its own premium-agree parent, "
    "0.815 vs premium_vel_x_oir_x_touchconc_agree; further premium legs "
    "there risk dedup.",
    "QUAD CONFIRMATION REACHED -- AND IMMEDIATELY CONSUMED ITS PARENT: "
    "fbi_lead_x_oir_x_ofi_x_touchconc_quad (+0.1160 @15s, t 64.26 -- new "
    "project-high OOS t, gate-only per the round-7 rule) superseded "
    "fbi_lead_x_oir_x_ofi_triple (the round-10 61.94-t factor) at rho "
    "0.956. The convexity recipe still works but the IC did NOT rise "
    "(parent +0.1184 vs quad +0.1160) while coverage dropped: the "
    "coverage-vs-conviction trade on the fbi_lead lineage has peaked -- "
    "t went up, IC went flat. Elsewhere on the lineage: "
    "fbi_lead_accel_x_oir_x_ofi_triple (+0.1122 @30s) admitted, its "
    "touchconc sibling dedup-dead (rho 0.971 vs the library oir-agree "
    "parent -- at the acceleration level the oir leg subsumes touchconc); "
    "fbi_lead_term_structure_x_oir_x_ofi_triple (+0.1484 @15s) -- the ofi "
    "third leg on term structure works, staying under the fade-lineage "
    "rho wall.",
    "MAGNITUDE-WEIGHTING AND EXTREMITY GATES ON SLOW LAYERS BOTH LIVE: "
    "oir_fbi_zvel_mismatch_dur_w_oir_abs (+0.1548 @15s, 4 horizons, "
    "retention 0.78) beats its unweighted parent (+0.1187) and coexists "
    "at rho 0.824 -- weighting the velocity-split duration by oir regime "
    "MAGNITUDE concentrates it without losing coverage. Extremity GATING "
    "also lives at 1.5 sigma on the slow layers "
    "(oir_fbi_zvel_mismatch_dur_x_oir_extreme1p5 +0.0962 @15s 3 horizons; "
    "x_fbi_extreme1p5 +0.0799, superseding library "
    "oir_zvel_1p5sig_extreme_15s at rho 0.998 -- the round-6 pattern "
    "holds: 1.5-sigma gates live where 3-sigma dies). The premium "
    "extremity cell premium_conc_mismatch_dur_x_stretch was itself "
    "superseded at rho 0.998 by touchconc_ofi_mismatch_dur_x_prem_stretch "
    "-- near-clones built from different layer pairs.",
    "THE CONTRARIAN PREMIUM SURFACE IS BASE-SPECIFIC -- THE ANCHOR PORT "
    "FAILS: round-10's fbi_lead x premium cells were uniformly NEGATIVE "
    "(reserve over-extension -> fade); porting the identical "
    "agree/div/mom_div/zext constructions onto the dev_open / range_pos "
    "anchor bases yields 13 admissions that are all weakly POSITIVE "
    "(+0.046 .. +0.115) with inflated retention (9 of 13 above 1.0, max "
    "2.01). Without the reserve-lead semantics the constructions "
    "degenerate into weak continuation echoes of the anchor itself; the "
    "premium leg contributes no directional information "
    "(dev_open_vel_x_oir_x_premium_agree_15s dedup-killed at rho 0.891 by "
    "its own no-premium library parent). Rule: interaction recipes do not "
    "port their SIGN semantics across bases; the ret>1 cluster here is "
    "IS->OOS divergence on weak-IC cells, not actionable strength.",
    "FADE THIRD LEGS SPLIT BY LEG QUALITY, AND DEEP-LEAD AGREEMENT ON "
    "TOUCH KINEMATICS IS DEAD: the fade cells' ofi15 third legs preserved "
    "the designed NEGATIVE sign (fbi_lead_x_oir_div_x_ofi15 -0.0910 @15s, "
    "fbi_lead30 version -0.0921) but weakened versus the parents (-0.1099 "
    "/ -0.1540) and shifted horizon to 15s -- the ofi leg concentrates "
    "timing but dilutes the slower fade edge; the touchconc third legs "
    "are near-dead (-0.014 / -0.015, inflated retention 1.25 / 1.38). On "
    "the touch side, deep-lead agreement gating is now dead or near-dead "
    "in three consecutive forms: touch_conc_zvel_x_fbi_lead30_agree "
    "(oos_collapse, the round's only screen death), "
    "touch_conc_zaccel_x_fbi_lead_agree (-0.0246), "
    "touch_conc_zvel_x_fbi_lead_agree (+0.0297) -- a lagged reserve "
    "agreement cannot confirm a fast touch pulse. The fade cells remain "
    "adjacent to the fbi_lead_oir_zvel_diff watchlist wall (rho "
    "0.817-0.822 from round 10); no new fade pairing should be attempted "
    "without checking that wall first.",
    "R12 DIRECTION: (a) odd-man-out extension -- extremity-weighted odd "
    "durations, odd-duration x resolution-flip interactions, premium/wdi "
    "as a fourth dissenting layer, odd-of-odd sequences; (b) "
    "premium-confirmed touch cluster is near-saturated (champion at rho "
    "0.815-0.843 vs four neighbors) -- extend the zaccel lineage with "
    "NON-premium legs (ofi, term structure, jerk/derivative of zaccel) "
    "instead of more premium variants; (c) quad lineage -- "
    "fbi_lead-accel quad, quad x extremity gate (respecting the peaked "
    "convexity: only legs from unused layers); (d) port "
    "magnitude-weighting (the w_oir_abs success) onto other admitted "
    "durations (touchconc_ofi_mismatch_dur, triple_odd_*); (e) anchor "
    "bases -- keep anchor x double-flow cells, DROP all premium legs. "
    "AVOID: deep-lead agree gates on touch z-kinematics (dead x3), "
    "anchor x premium in any form, frequency->extremity reweights of "
    "oir_ofi-pair durations, premium-signed mismatch durations, mismatch "
    "break event thresholds, oir_lead x premium agree gates, reordered "
    "admitted products (rho 1.0 trap), single fast-flow gates on anchor "
    "velocity, ofi30/60 premium gates, ti conditioners, trade-timing "
    "bases, spread-conditioned premium, cancel_ratio_60s / "
    "order_arrival_60s (NaN on SSE), microprice_dev as anything but a "
    "panel-correlation check, book_slope/shape family, fbi_lead60 alone.",
]


def main() -> None:
    lib = json.loads(LIB.read_text(encoding="utf-8"))
    assert KEY in lib, f"{KEY} missing from candidates.json"
    blk = lib[KEY]

    # guards: runner must have left these empty
    assert blk["trigger"] == "", "trigger already filled"
    assert blk["pipeline_run"] == "", "pipeline_run already filled"
    assert blk["lessons"] == [], "lessons already filled"
    assert blk["death_map"]["notes"] == [], "death_map.notes already filled"

    blk["trigger"] = TRIGGER
    blk["pipeline_run"] = PIPELINE_RUN
    blk["death_map"]["notes"] = DEATH_NOTES
    blk["lessons"] = LESSONS

    LIB.write_text(
        json.dumps(lib, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"filled {KEY}: trigger/pipeline_run/{len(DEATH_NOTES)} death notes/"
          f"{len(LESSONS)} lessons -> {LIB}")


if __name__ == "__main__":
    main()
