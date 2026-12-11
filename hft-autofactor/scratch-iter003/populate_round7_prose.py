"""One-shot: fill prose (trigger/pipeline_run/death_map.notes/lessons) into
candidates.json[iter003_round7]. Run on the server only."""
import json

PATH = "/home/zt_li/hft-autofactor/library/candidates.json"

TRIGGER = (
    "iter-003 round-7: propagate round-6's two breakthroughs -- "
    "timescale-confirmation (ts_agree) and the velocity-exhaustion division "
    "form -- across the full base set (R7A/R7B), test jerk (3rd-derivative) "
    "interactions (R7C), and decay / 1.5sig-amplitude-gate modifiers of "
    "live prototypes (R7D). Per user 'continue mining'."
)

PIPELINE_RUN = (
    "417 prototypes in prod registry (361 prior + 56 new); 56 new specs run "
    "x 66d (20250701..20250930, k=8 causality probe, all green); screen 48 "
    "pass / 8 fail; pooled-Spearman dedup of 48 pass_new vs the 114-factor "
    "library over 314,053 pooled rows -- 85 kill events over 35 unique "
    "candidates (first round where 4 library factors are superseded in the "
    "dedup record by stronger R7 variants). Admitted 17 -> library 131. "
    "Archived via the deterministic `hftaf-explore round` runner (first use "
    "of the incremental new-x-library corr, task #160); oir_zjerk_ts_agree "
    "t=71.77 independently recomputed from raw OOS daily ICs and reproduced "
    "exactly."
)

DEATH_NOTES = [
    "R7A (ts_agree propagation): 14/14 pass the screen; 6 die in dedup "
    "(rho>0.85 vs parent ts_agree factors). Base hierarchy confirmed: oir > "
    "fullbook/depth5 > microprice (marginal) > lastgap/ofi_30s (weak -- the "
    "ofi_30s ts_agree variants survive only at the 900s horizon with IC "
    "~0.02, a different slow regime).",
    "R7B (division forms): vel_jerk_div LIVE on oir (15s OOS IC +0.173, "
    "retention 0.84) and fullbook_imb_vel15_accel60_div admits; "
    "level_vel_div DEAD as panel_duplicate on both bases (rho>0.85 vs the "
    "library) -- level/velocity carries nothing new; remaining depth5/"
    "microprice division variants dedup against their oir counterparts.",
    "R7C (jerk): only the timescale-confirmed jerk survives (1/14 admitted, "
    "oir_zjerk_ts_agree); the extreme/vel-agree jerk forms OOS-collapse on "
    "ofi_30s/ofi_60s/fullbook (5 deaths) plus one retention fail on depth5 "
    "-- 3rd-derivative extremes are noise without confirmation.",
    "R7D (decay/gates): the ONLY family with zero screen failures (14/14 "
    "pass) -- modifiers of live prototypes are near-safe transforms -- but "
    "9/14 die in dedup (rho>0.85 vs the parent): gates refine amplitude, "
    "they do not orthogonalize. 1p5sig gates admit on oir + microprice_dev, "
    "consistent with the R6 1.5sig-live/3sig-dead sweep.",
]

LESSONS = [
    "METHODOLOGY CAVEAT: RECORD OOS t-VALUES ARE SELECTION-INFLATED. "
    "oir_zjerk_ts_agree t=71.77 (30s) and oir_zjerk_extreme_decay_15s "
    "t=52.97 (300s) reproduce EXACTLY under independent recomputation (5 "
    "OOS daily ICs 20250924-30: mean +0.0616, std 0.0019, ICIR 32.1), but "
    "t = ICIR x sqrt(5) on an n=5-day OOS block, with the best horizon "
    "selected by max|OOS t|, inflates low-variance series. The honest "
    "summary is OOS IC level + retention: +0.0616 / 0.76 for "
    "oir_zjerk_ts_agree -- and its h=15 row actually has a HIGHER OOS IC "
    "(+0.0812, t=17.65) than the t-selected 'best' h=30. Henceforth rank "
    "candidates by OOS IC level and retention; use OOS t only as the gate.",
    "TIMESCALE-CONFIRMATION (ts_agree) REMAINS THE RICHEST TEMPLATE: R7A "
    "14/14 screen-pass, 8 admitted. oir_vel_accel_div_ts_agree is the "
    "round's IC champion (15s OOS IC +0.1816, t 20.49, retention 0.80, "
    "passes all 5 horizons) -- ts_agree amplification applied to the "
    "round-6 velocity-exhaustion division form works. oir_zaccel_3scale_"
    "agree (15s +0.1010, t 19.86) shows 3-scale sign agreement (15s x 60s "
    "x 300s) is a stricter, cleaner confirmation gate than the 2-scale "
    "form. Generalization quality decays along the base: oir > fullbook/"
    "depth5 > microprice (marginal) > lastgap/ofi_30s (weak).",
    "JERK (3rd derivative) VERDICT IS SPLIT: the timescale-confirmed jerk "
    "is LIVE (oir_zjerk_ts_agree passes 4 horizons 15-120s, max panel corr "
    "0.236 -- genuinely orthogonal to the library), but jerk-extreme gating "
    "OOS-COLLAPSES on every non-oir base (5 of 6 R7C screen failures). The "
    "3rd derivative is too noisy to threshold alone; only the confirmed "
    "form carries signal.",
    "DIVISION FAMILY GAINS A SECOND LIVE FORM: oir_vel_jerk_div_15s "
    "(vel/(1+|jerk|), 15s OOS IC +0.1730, retention 0.84, t 16.16) joins "
    "vel_accel_div as a working exhaustion quotient; fullbook_imb_vel15_"
    "accel60_div_15s (+0.0856, t 12.13) also admits. level_vel_div is "
    "DEAD -- panel_duplicate on both bases: level/velocity adds no new "
    "information.",
    "1.5-SIGMA AMPLITUDE GATES STAY LIVE (consistent with the R6 sweep): "
    "zaccel/zjerk 1p5sig_gate variants admit on oir (t 11.72) and "
    "microprice_dev (t 7.20). R7D is the only family with zero screen "
    "failures (14/14 pass) -- modifiers of live prototypes are near-safe "
    "transforms -- but 9 of 14 die in dedup (rho>0.85 vs the parent "
    "factor): gates refine amplitude, they do not orthogonalize.",
    "DEDUP IS NOW THE BINDING CONSTRAINT AND STARTED SUPERSEDING LIBRARY "
    "FACTORS: 85 kill events over 35 unique candidates; template families "
    "emit clones at rho 0.97-0.998 (microprice_dev_vel_accel_div_15s "
    "rho=0.998 vs oir_vel_accel_div_15s -- microprice_dev is effectively "
    "an oir surrogate, stop template expansion on it). For the first time "
    "4 library factors were superseded in the dedup record by stronger R7 "
    "variants at rho>=0.92: oir_vel_accel_div_15s -> oir_vel_jerk_div_15s "
    "(rho 0.995), fullbook_imb_vel_accel_div_15s -> vel15_accel60_div "
    "(0.971), oir_zjerk_extreme_15s -> its decay variant (0.971), "
    "depth5_imb_zvel_extreme_15s -> depth5_imb_vel_accel_div_15s (0.918). "
    "candidates.json is append-only, so library_total=131 still counts the "
    "4 superseded; effective distinct count is 127.",
    "SATURATION SIGNAL + R8 DIRECTION: the watchlist is dense in the rho "
    "0.80-0.85 band INSIDE the oir/wdi velocity-exhaustion cluster "
    "(oir_zaccel_extreme x oir_zjerk_extreme 0.847; wdi_zvel_extreme x "
    "oir_vel_accel_div 0.834; oir_vel_accel_div_ts_agree x "
    "oir_vel_accel_div_15s 0.830) -- further z-derivative/division "
    "templating on oir/wdi returns near-clones. Round 8 should prioritize "
    "NEW signal sources (premium/IOPV side, trade-arrival/size dynamics, "
    "cross-level book interactions) and new bases over more templates on "
    "the saturated cluster.",
]

lib = json.load(open(PATH, encoding="utf-8"))
r7 = lib["iter003_round7"]
assert r7["trigger"] == "" and r7["pipeline_run"] == "" and r7["lessons"] == [], \
    "prose already populated -- refusing to overwrite"
r7["trigger"] = TRIGGER
r7["pipeline_run"] = PIPELINE_RUN
r7["death_map"]["notes"] = DEATH_NOTES
r7["lessons"] = LESSONS
with open(PATH, "w", encoding="utf-8") as f:
    f.write(json.dumps(lib, indent=2, ensure_ascii=False) + "\n")
print("OK: trigger/pipeline_run/4 death notes/%d lessons written" % len(LESSONS))
