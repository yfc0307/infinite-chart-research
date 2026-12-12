# Matched music comparison: test

Model estimates are mean ± sample SD across equally weighted training seeds. Fixed empirical references have no training-seed SD.

| Predictor | Accompaniment F1 (%) | Weighted NLL | Anchor pitch accuracy (%) | Count MAE |
|---|---:|---:|---:|---:|
| Conditional empirical, MAP count | 0.000 | 9.229 | 25.263 | 1.631 |
| Conditional empirical, calibrated count | 7.880 | 10.122 | 25.263 | 1.833 |
| Transformer without explicit chart inputs | 43.158 ± 0.212 | 6.014 ± 0.010 | 41.723 ± 0.121 | 0.713 ± 0.005 |
| Transformer with chart structure | 44.590 ± 0.367 | 5.537 ± 0.017 | 50.683 ± 0.113 | 0.687 ± 0.008 |
| LSTM with chart structure | 45.541 ± 0.251 | 5.616 ± 0.012 | 47.349 ± 0.241 | 0.677 ± 0.003 |

## Paired differences

Chart-structure Transformer minus comparator. F1 and accuracy differences use percentage points.

| Comparator | F1 difference | NLL difference | Anchor accuracy difference | Count MAE difference |
|---|---:|---:|---:|---:|
| LSTM with chart structure | -0.951 ± 0.592 | -0.080 ± 0.028 | 3.334 ± 0.329 | 0.010 ± 0.011 |
| Transformer without explicit chart inputs | 1.432 ± 0.191 | -0.478 ± 0.009 | 8.960 ± 0.149 | -0.026 ± 0.004 |
| Conditional empirical, calibrated count | 36.710 ± 0.367 | -4.586 ± 0.017 | 25.420 ± 0.113 | -1.146 ± 0.008 |

The JSON also preserves supporting 95% intervals from 2,000 shared whole-song bootstrap draws. Training-seed SD and song-sampling intervals describe different sources of variation.

The seed replacement was requested independently of seed-67 outcomes. Previously observed validation and test reports for seeds 114514 and 1919810 are reused unchanged. Seed 20261211 remains in archived records and is excluded from the current equally weighted three-seed estimates. Analysis choices were frozen before the new seed-67 test evaluation.
