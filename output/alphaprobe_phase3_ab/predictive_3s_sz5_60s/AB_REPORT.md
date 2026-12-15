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
