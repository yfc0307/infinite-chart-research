# Matched music comparison: val

Model estimates are mean ± sample SD across equally weighted training seeds. Fixed empirical references have no training-seed SD.

| Predictor | Accompaniment F1 (%) | Weighted NLL | Anchor pitch accuracy (%) | Count MAE |
|---|---:|---:|---:|---:|
| Conditional empirical, MAP count | 0.000 | 9.083 | 26.499 | 1.692 |
| Conditional empirical, calibrated count | 9.236 | 9.933 | 26.499 | 1.849 |
| Transformer without explicit chart inputs | 44.355 ± 0.146 | 5.899 ± 0.013 | 43.379 ± 0.087 | 0.713 ± 0.008 |
| Transformer with chart structure | 45.772 ± 0.264 | 5.373 ± 0.018 | 52.482 ± 0.160 | 0.687 ± 0.010 |
| LSTM with chart structure | 46.585 ± 0.147 | 5.439 ± 0.018 | 49.957 ± 0.245 | 0.686 ± 0.004 |

## Paired differences

Chart-structure Transformer minus comparator. F1 and accuracy differences use percentage points.

| Comparator | F1 difference | NLL difference | Anchor accuracy difference | Count MAE difference |
|---|---:|---:|---:|---:|
| LSTM with chart structure | -0.812 ± 0.395 | -0.067 ± 0.028 | 2.525 ± 0.328 | 0.002 ± 0.006 |
| Transformer without explicit chart inputs | 1.417 ± 0.177 | -0.527 ± 0.006 | 9.103 ± 0.205 | -0.026 ± 0.001 |
| Conditional empirical, calibrated count | 36.536 ± 0.264 | -4.560 ± 0.018 | 25.984 ± 0.160 | -1.162 ± 0.010 |

The JSON also preserves supporting 95% intervals from 2,000 shared whole-song bootstrap draws. Training-seed SD and song-sampling intervals describe different sources of variation.

The seed replacement was requested independently of seed-67 outcomes. Previously observed validation and test reports for seeds 114514 and 1919810 are reused unchanged. Seed 20261211 remains in archived records and is excluded from the current equally weighted three-seed estimates. Analysis choices were frozen before the new seed-67 test evaluation.
