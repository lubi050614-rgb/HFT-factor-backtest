# AlphaPROBE Phase 3 Equal-Budget A/B Empirical Report

- **Universe**: 5 SZ Core ETFs (`159915`, `159352`, `159338`, `159516`, `159845`) — exact universe of `microbench` & `taskbench`.
- **Data**: Real 3s panel (`20260902`–`20260914`, 9 dev days) + Real L3 FIFO `taskbench` probes (`entry_ms=2, ttl_s=1, target_qty=10000`).
- **Split**: `inner_train = 20260902..20260907` (4d), `embargo = 20260908`, `inner_val = 20260909`, `embargo = 20260910`, `dev_test = 20260911, 20260914` (2d).
- **Anti-Leakage Lock**: **Holdout (`20260915`–`20261020`) was NOT touched.**

## Scenario: `predictive_3s_sz5_60s` (278.6s)

# Phase 3 A/B benchmark

Role `predictive` at 60 seconds. **Holdout was NOT touched.**

- Training dates — 20260902, 20260903, 20260904, 20260907
- Inner validation dates — 20260909
- Development test dates (OOS) — 20260911, 20260914
- Training evaluator — `PredictiveEvaluator`. Development evaluator — `PredictiveEvaluator`.
- Equal typed GP budget — 4 rounds × 28 individuals × 4 generations, seed 42, 2 relay epochs
- Warm starts — 3. Admission cap — 2 per round.

| Metric | flat | dag_softmax | dag_top1_cross_pair |
|---|---:|---:|---:|
| Raw evaluations | 448 | 448 | 448 |
| Effective trials | 37.0107 | 30.6379 | 40.52 |
| Effective trials / flat | 1 | 0.827812 | 1.09482 |
| Ledger weight | 253 | 284 | 292 |
| New admissions | 8 | 8 | 8 |
| Yield / 100 effective trials | 21.6154 | 26.1114 | 19.7434 |
| Tombstone skips | 0 | 0 | 0 |
| Cross-round duplicate rate | 0 | 0 | 0.05 |
| DAG max depth | 0 | 2 | 3 |
| DAG edges | 0 | 8 | 12 |
| Pool size | 11 | 11 | 11 |
| Spectral entropy | 0.8371 | 0.8574 | 0.791 |
| Effective rank | 7.44303 | 7.8143 | 6.6641 |
| Mean absolute correlation | 0.270969 | 0.190303 | 0.334507 |
| Max absolute correlation | 0.690174 | 0.763095 | 0.754162 |
| Action masks | 0 | 0 | 0 |
| Mean action Jaccard | 0 | 0 | 0 |
| Max action Jaccard | 0 | 0 | 0 |
| Mean dev OOS quality | 0.583734 | 0.496248 | 0.77923 |
| Median dev OOS quality | 0.622556 | 0.563203 | 0.840659 |
| Best dev OOS quality | 0.993833 | 0.906973 | 1.105 |
| Mean dev IC | 0.12015 | 0.103927 | 0.0937036 |
| Mean dev ICIR | 1.37792 | 1.16538 | 0.938018 |

Pool metrics include warm starts. Duplicate rate counts champions seen in earlier rounds.
Effective trials reflect diversity. Ledger weight includes campaign proposals and reviews.
A dash indicates an unavailable metric. Action overlap is zero with fewer than two masks.


---

## Scenario: `maker_fill_pred_l3_taskbench` (169.4s)

# Phase 3 A/B benchmark

Role `maker_fill_pred` at 60 seconds. **Holdout was NOT touched.**

- Training dates — 20260902, 20260903, 20260904, 20260907
- Inner validation dates — 20260909
- Development test dates (OOS) — 20260911, 20260914
- Training evaluator — `ExternalProbeAdapter`. Development evaluator — `ExternalProbeAdapter`.
- Equal typed GP budget — 4 rounds × 28 individuals × 4 generations, seed 42, 2 relay epochs
- Warm starts — 3. Admission cap — 2 per round.

| Metric | flat | dag_softmax | dag_top1_cross_pair |
|---|---:|---:|---:|
| Raw evaluations | 448 | 448 | 448 |
| Effective trials | 59.2631 | 45.6919 | 51.4515 |
| Effective trials / flat | 1 | 0.771001 | 0.868188 |
| Ledger weight | 272 | 239 | 290 |
| New admissions | 8 | 8 | 8 |
| Yield / 100 effective trials | 13.4991 | 17.5086 | 15.5486 |
| Tombstone skips | 0 | 0 | 0 |
| Cross-round duplicate rate | 0 | 0 | 0 |
| DAG max depth | 0 | 3 | 2 |
| DAG edges | 0 | 8 | 8 |
| Pool size | 11 | 11 | 11 |
| Spectral entropy | 0.9404 | 0.9289 | 0.9314 |
| Effective rank | 9.53511 | 9.27576 | 9.33154 |
| Mean absolute correlation | 0.0830612 | 0.103261 | 0.100717 |
| Max absolute correlation | 0.82477 | 0.756837 | 0.743609 |
| Action masks | 0 | 0 | 0 |
| Mean action Jaccard | 0 | 0 | 0 |
| Max action Jaccard | 0 | 0 | 0 |
| Mean dev OOS quality | 0.0894927 | 0.114841 | 0.109153 |
| Median dev OOS quality | 0.0716193 | 0.0917068 | 0.105775 |
| Best dev OOS quality | 0.215538 | 0.232476 | 0.215538 |
| Mean dev fill AUC | 0.589493 | 0.614841 | 0.609153 |

Pool metrics include warm starts. Duplicate rate counts champions seen in earlier rounds.
Effective trials reflect diversity. Ledger weight includes campaign proposals and reviews.
A dash indicates an unavailable metric. Action overlap is zero with fewer than two masks.


---

## Scenario: `maker_filter_l3_taskbench` (145.0s)

# Phase 3 A/B benchmark

Role `maker_filter` at 60 seconds. **Holdout was NOT touched.**

- Training dates — 20260902, 20260903, 20260904, 20260907
- Inner validation dates — 20260909
- Development test dates (OOS) — 20260911, 20260914
- Training evaluator — `ExternalProbeAdapter`. Development evaluator — `ExternalProbeAdapter`.
- Equal typed GP budget — 4 rounds × 28 individuals × 4 generations, seed 42, 2 relay epochs
- Warm starts — 3. Admission cap — 2 per round.

| Metric | flat | dag_softmax | dag_top1_cross_pair |
|---|---:|---:|---:|
| Raw evaluations | 448 | 448 | 448 |
| Effective trials | 53.2114 | 37.7617 | 52.8013 |
| Effective trials / flat | 1 | 0.709655 | 0.992293 |
| Ledger weight | 242 | 211 | 246 |
| New admissions | 0 | 0 | 1 |
| Yield / 100 effective trials | 0 | 0 | 1.89389 |
| Tombstone skips | 0 | 0 | 0 |
| Cross-round duplicate rate | 0 | 0 | 0 |
| DAG max depth | 0 | 0 | 1 |
| DAG edges | 0 | 0 | 2 |
| Pool size | 3 | 3 | 4 |
| Spectral entropy | 0.9949 | 0.9949 | 0.9897 |
| Effective rank | 2.98324 | 2.98324 | 3.94329 |
| Mean absolute correlation | 0.06717 | 0.06717 | 0.0773495 |
| Max absolute correlation | 0.104112 | 0.104112 | 0.186011 |
| Action masks | 3 | 3 | 4 |
| Mean action Jaccard | 0.24925 | 0.24925 | 0.216658 |
| Max action Jaccard | 0.654793 | 0.654793 | 0.654793 |
| Mean dev OOS quality | -0.00046765 | -0.00046765 | -4.11027e-05 |
| Median dev OOS quality | -0.000183582 | -0.000183582 | 0.000208339 |
| Best dev OOS quality | 0.00060026 | 0.00060026 | 0.00123854 |
| Mean dev quality gain (bps) | -0.000314393 | -0.000314393 | 7.38398e-05 |
| Mean dev delta (bp) | 0.10828 | 0.10828 | 0.108938 |

Pool metrics include warm starts. Duplicate rate counts champions seen in earlier rounds.
Effective trials reflect diversity. Ledger weight includes campaign proposals and reviews.
A dash indicates an unavailable metric. Action overlap is zero with fewer than two masks.


---
