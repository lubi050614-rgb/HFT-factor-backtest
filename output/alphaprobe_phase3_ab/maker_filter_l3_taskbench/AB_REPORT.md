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
