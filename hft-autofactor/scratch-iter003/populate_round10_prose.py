"""Fill the iter003_round10 prose fields in library/candidates.json.

Guards: the runner-written block must currently have EMPTY prose fields
(trigger / pipeline_run / lessons / death_map.notes). Fills them in place,
writes back as UTF-8, indent=2, trailing newline. Run from repo root with
the server python3.
"""
import json
from pathlib import Path

LIB = Path("library/candidates.json")
KEY = "iter003_round10"

TRIGGER = (
    "iter-003 round-10: CONFIRMATION round seeded by round-9's lessons -- "
    "double/triple-confirmation upgrades of the remaining champions, "
    "mismatch-regime porting, and deep-lead x premium deepening. Four "
    "families: R10A non-lag champion double/triple-confirmation upgrades "
    "(anchor velocity/curvature, premium momentum/zaccel and touch-conc "
    "zvel bases with oir x ofi double-flow gates and touch-concentration "
    "second legs), R10B lag-structure upgrades (fbi_lead/fbi_lead30 gaps x "
    "flow/touch/lag confirmations incl. the explicit fade cells, lead "
    "acceleration, term-structure x oir gate, oir_lead variants), R10C "
    "mismatch/agree-duration regime ports (pairwise cross-layer mismatch "
    "shares, triple-disagree duration, duration velocity, break event), "
    "R10D deep-lead x premium deepening (agree/div twins at 15s and 30s "
    "lags, ts_agree x premium, stretch regimes, reversed-lead x premium, "
    "duration form). Per user 'continue mining'."
)

PIPELINE_RUN = (
    "588 prototypes in prod registry (56 new; add stage 56 added / 0 "
    "skipped / 0 failed); 56 new specs run x 66d (20250701..20250930, k=8 "
    "causality probe, all green); screen 47 pass / 9 fail (6 oos_collapse, "
    "2 retention_or_sign, 1 is_dead); pooled-Spearman dedup of 47 pass_new "
    "vs the 192-factor library over 314,053 pooled rows -- 15 kill events "
    "over 14 unique names (9 new candidates + 6 library factors superseded "
    "in the dedup record for the third consecutive round with 5+: "
    "premium_momentum_x_oir_agree, premium_zaccel_x_oir_agree, "
    "premium_vel_x_touchwall_agree, dev_open_vel_x_oir_agree_15s, "
    "premium_conc_mismatch_dur, premium_vel_x_fbi_lead_agree). Admitted 39 "
    "-> library 231 (effective distinct 214: append-only library_total "
    "still counts the 17 cumulative superseded). R10B went 14/14 "
    "screen-pass -- second consecutive perfect-screen family. Archived via "
    "the deterministic `hftaf-explore round` runner."
)

DEATH_NOTES = [
    "R10A (non-lag champion upgrades): 13/14 pass, 11 admitted. Screen "
    "death (1): premium_zaccel_x_totalvol_imb_agree (retention_or_sign) -- "
    "the whole-book imbalance lens that is live on premium VELOCITY is too "
    "slow to gate a 15s curvature burst; the full-book reserve does not "
    "confirm curvature. Dedup deaths (2): oir_fbi_zvel_diff_x_premium_agree "
    "rho 0.975 vs library premium_vel_x_fbi_zvel_diff_agree (reordered "
    "product, library kept); dev_open_vel_x_touchconc_agree_15s rho 0.890 "
    "vs library dev_open_vel_x_oir_agree_15s -- the touchconc single leg is "
    "subsumed by the oir lineage, whose own ofi-triple then superseded the "
    "parent in the same record.",
    "R10B (lag-structure upgrades): 14/14 pass -- second consecutive "
    "perfect-screen family -- 11 admitted. Dedup deaths (3): "
    "fbi_lead_ts_agree_x_touchconc rho 0.908 vs sibling "
    "fbi_lead_ts_agree_x_oir_agree (the oir gate subsumes touchconc on "
    "ts_agree); fbi_lead_ts_agree_x_gap_extreme rho 0.959 vs library "
    "fbi_lead_extreme_1p5sig_15s (library higher max |OOS t|, kept); "
    "fbi_lead30_x_oir_agree rho 0.927 vs sibling fbi_lead30_x_touchconc_agree "
    "-- at the 30s lag the touchconc leg beats the oir leg. The two fade "
    "cells (fbi_lead_x_oir_div, fbi_lead30_x_oir_div) both admitted with "
    "their predicted NEGATIVE signs.",
    "R10C (mismatch/agree durations): 10/14 pass, 9 admitted. Screen deaths "
    "(4): premium_ofi_mismatch_dur and premium_oir_mismatch_dur "
    "(oos_collapse -- the fast premium layer cannot anchor a slow regime "
    "share); oir_ofi_mismatch_break (oos_collapse -- the discrete 0.15-fall "
    "event adds nothing OOS beyond the duration level); "
    "oir_ofi_mismatch_dur_vel (retention/sign -- the 60s derivative of the "
    "share fails IS->OOS while the level admits). Dedup: the admitted "
    "three-layer aggregate triple_disagree_dur (5/5 horizons) absorbed "
    "touchconc_oir_mismatch_dur (rho 0.901) and the LIBRARY factor "
    "premium_conc_mismatch_dur (rho 0.867, superseded in-record) -- the "
    "aggregate is strictly broader than either pairwise variant.",
    "R10D (deep-lead x premium): 10/14 pass, 8 admitted, and every admitted "
    "cell is NEGATIVE -- a systematically contrarian surface. Screen deaths "
    "(4): oir_lead_x_premium_agree (is_dead -- its agree gate degenerates; "
    "the round's only dead); fbi_lead_x_premium_zext_div and "
    "fbi_lead_x_premium_conc_mismatch (oos_collapse -- the z-extreme and "
    "concentration-mismatch variants do not survive OOS); "
    "premium_lead_agree_dur (oos_collapse -- premium cannot lead, round-9 "
    "boundary reconfirmed). Dedup deaths (2): fbi_lead_x_premium_agree rho "
    "1.000 vs library premium_vel_x_fbi_lead_agree (commutative clone of an "
    "admitted product; that library factor was itself then superseded by "
    "fbi_lead_ts_agree_x_premium_agree at rho 0.864); "
    "premium_vel_x_fbi_lead30_agree rho 0.981 vs its reordered sibling "
    "fbi_lead30_x_premium_agree.",
]

LESSONS = [
    "TRIPLE CONFIRMATION KEEPS CONCENTRATING -- AND PRODUCED THE PROJECT'S "
    "NEW STRONGEST FACTOR: touch_conc_zvel_x_oir_x_ofi_triple (+0.2061 OOS "
    "IC @15s, retention 0.72) is the highest-IC factor mined to date, "
    "overtaking the round-9 champion premium_vel_x_oir_x_touchconc_agree "
    "(+0.1890, which stays in-library at rho < 0.85 -- the library now "
    "holds BOTH). The recipe is now three rounds old and still paying: take "
    "an admitted gated cell, add an INDEPENDENT second leg; gating "
    "touch-concentration z-velocity by BOTH z_300(oir) and z_300(ofi_15s) "
    "strictly concentrated the parent's signal. R10A applied the recipe "
    "across the board and replaced FOUR library parents in-record: "
    "premium_momentum_x_oir_agree -> x_touchconc_triple (rho 0.976), "
    "premium_zaccel_x_oir_agree -> x_touchconc_triple (rho 0.971), "
    "premium_vel_x_touchwall_agree -> x_oir_agree (rho 0.974), "
    "dev_open_vel_x_oir_agree_15s -> x_ofi_triple_15s (rho 0.917). New "
    "non-replacing members: premium_momentum_x_oir_x_ofi_triple (+0.1578), "
    "dev_open_zaccel_x_oir_x_ofi_triple_15s (+0.1543), "
    "range_pos_accel_x_oir_x_ofi_triple_15s (+0.1354, retention 0.90, 3 "
    "horizons incl. the parent's 900s tail).",
    "THE FADE HALF OF THE DEEP LEAD IS REAL, AT BOTH LAGS: the explicit "
    "complement cells were predicted NEGATIVE and delivered -- "
    "fbi_lead_x_oir_div (-0.1099 @60s, 3 horizons) and fbi_lead30_x_oir_div "
    "(-0.1540 @30s): reserve-led movement that the sustained touch regime "
    "STILL opposes is unbacked positioning whose informational edge "
    "inverts. First round where a designed sign-flip validated at two "
    "independent lags at once. The agree twins stayed positive: "
    "fbi_lead_x_oir_x_ofi_triple (+0.1184, with the project's highest OOS "
    "t 61.9 -- treated as gate-only, see lesson 5), fbi_lead30_x_touchconc_agree "
    "(+0.0813), fbi_lead_accel_x_oir_agree (+0.1035 -- a BUILDING lead is "
    "live beyond the level), fbi_lead_term_structure_x_oir_agree (+0.1559, "
    "3 horizons). Caution: fade-cell watchlist rhos vs "
    "fbi_lead_oir_zvel_diff_15s (0.817/0.822) sit just under the 0.85 line "
    "-- the div cells are adjacent to the round-9 zvel-diff lineage, and "
    "further gating of them risks dedup death.",
    "MISMATCH-DURATION REGIMES PORT TO SLOW LAYERS ONLY: pairwise mismatch "
    "durations built on slow layers live -- oir_fbi_zvel_mismatch_dur "
    "(+0.1187 @15s, all 5 horizons, retention 0.82), "
    "touchconc_ofi_mismatch_dur (+0.1179, 4 horizons), oir_ofi_mismatch_dur, "
    "oir_ofi_agree_dur, premium_conc_agree_dur (5/5 horizons) -- and the "
    "three-layer aggregate triple_disagree_dur (+0.0755 @30s, 5/5 horizons) "
    "ABSORBED two pairwise variants by dedup (touchconc_oir rho 0.901; "
    "library premium_conc rho 0.867) -- the aggregate is strictly broader. "
    "But BOTH premium-signed durations collapsed OOS (premium_ofi_ and "
    "premium_oir_mismatch_dur), and the event-threshold form "
    "oir_ofi_mismatch_break plus the derivative oir_ofi_mismatch_dur_vel "
    "also died: premium is a fast flow layer and cannot anchor a "
    "multi-minute regime share; regime durations must sit on the slow "
    "layers, and the LEVEL carries what the derivative does not.",
    "THE DEEP-LEAD x PREMIUM SURFACE IS SYSTEMATICALLY CONTRARIAN: every "
    "admitted fbi_lead x premium cell is NEGATIVE -- "
    "fbi_lead_ts_agree_x_premium_div (-0.1161 @15s, 4 horizons), "
    "fbi_lead30_x_premium_div (-0.1128), fbi_lead_ts_agree_x_premium_agree "
    "(-0.0810, 3 horizons, superseded library premium_vel_x_fbi_lead_agree "
    "at rho 0.864), fbi_lead_x_premium_momentum_agree (-0.0719), "
    "fbi_lead30_x_premium_agree (-0.0660), both stretch forms (-0.039 / "
    "-0.050), oir_lead_x_premium_div (-0.0560). A reserve lead accompanied "
    "by premium motion in ANY form marks over-extension -- AP "
    "restoration/creation flow is already assembling against it -- so "
    "continuation inverts. This is the largest signed surface found in one "
    "round since R9B. premium_lead_agree_dur collapsed OOS (premium cannot "
    "lead -- round-9 boundary reconfirmed); oir_lead_x_premium_agree is "
    "is_dead (agree gate degenerates).",
    "RETENTION DISCIPLINE AND THE t-INFLATION RULE HELD: five admitted "
    "factors show OOS-stronger-than-IS retention above 1 "
    "(dev_open_vel_x_oir_x_ofi_triple_15s 1.12, "
    "range_pos_vel_x_touchconc_agree_15s 1.36, oir_lead_extreme_1p5sig "
    "1.42, fbi_lead_x_premium_momentum_agree 1.06, "
    "fbi_lead30_x_premium_stretch 1.05). fbi_lead_x_oir_x_ofi_triple's OOS "
    "t 61.94 is the highest ever logged, but per the round-7 finding that "
    "n=5 walk-forward t inflates under selection, t remains a GATE and "
    "ranking stays OOS-IC + retention: by that rule the round champion is "
    "touch_conc_zvel_x_oir_x_ofi_triple at +0.2061, not the 61.9-t factor "
    "(+0.1184).",
    "DEATH PROFILE AND THE COMMUTATIVITY TRAP: 9 screen deaths (6 "
    "oos_collapse, 2 retention_or_sign, 1 is_dead) vs round-9's 10; R10A "
    "lost only premium_zaccel_x_totalvol_imb_agree. Dedup killed 15 over 14 "
    "unique names: 6 library supersessions (third consecutive round with "
    "5+) and 9 new-factor kills, two of which are the commutativity trap -- "
    "fbi_lead_x_premium_agree is a rho-1.000 clone of library "
    "premium_vel_x_fbi_lead_agree (same product, reordered), and "
    "premium_vel_x_fbi_lead30_agree lost to its reordered twin at rho "
    "0.981. Rule now hardened: NEVER re-multiply two factors already joined "
    "in an admitted product; the dedup matrix catches it but the slot is "
    "wasted.",
    "R11 DIRECTION: (a) triple-confirmation of this round's new cells -- "
    "fbi_lead_x_oir_div / fbi_lead30_x_oir_div with an ofi15 or touchconc "
    "third leg, oir_fbi_zvel_mismatch_dur x oir-extremity gate, "
    "fbi_lead_term_structure_x_oir_agree x ofi leg (respect the 0.85-rho "
    "wall on the fade lineage); (b) triple_disagree_dur deepening -- "
    "extremity-weighted variants, disagree->agree resolution flips, "
    "per-layer signed decompositions; (c) touch-concentration cluster "
    "deepening around the new champion -- touch_conc_zvel acceleration, "
    "touchconc_zvel_x_premium_agree (+0.1259) with an oir third leg, "
    "touchconc_ofi_mismatch_dur x stretch; (d) port the negative "
    "premium-interaction recipe onto the anchor bases (dev_open / range_pos "
    "x premium div cells). AVOID: premium-signed mismatch durations, "
    "mismatch break event thresholds, oir_lead x premium agree gates, "
    "whole-book imbalance gates on premium curvature, reordered admitted "
    "products (rho 1.0 trap), single fast-flow gates on anchor velocity, "
    "ofi30/60 premium gates, ti conditioners, trade-timing bases, "
    "spread-conditioned premium, cancel_ratio_60s / order_arrival_60s (NaN "
    "on SSE), microprice_dev as anything but a panel-correlation check, "
    "book_slope/shape family, fbi_lead60 alone.",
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
