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
