# Trained LSTM comparison: test

Model cells contain the mean, sample SD across training seeds where available, and the 95% song-bootstrap CI in brackets. Single fitted references have no training-seed SD.

## Model estimates and intervals

| Predictor | Accompaniment F1 (%) | Weighted NLL | Anchor pitch accuracy (%) | Count MAE |
|---|---:|---:|---:|---:|
| Conditional empirical, MAP count | 0.000 [0.000, 0.000] | 9.229 [8.991, 9.475] | 25.263 [22.726, 27.744] | 1.631 [1.472, 1.797] |
| Conditional empirical, calibrated count | 7.880 [6.868, 8.941] | 10.122 [9.858, 10.383] | 25.263 [22.726, 27.744] | 1.833 [1.717, 1.948] |
| Transformer without explicit chart inputs | 43.357 ± 0.133 [41.118, 45.405] | 6.004 ± 0.021 [5.750, 6.262] | 41.773 ± 0.202 [38.877, 44.241] | 0.711 ± 0.005 [0.641, 0.786] |
| Transformer with chart structure | 44.873 ± 0.205 [42.671, 46.898] | 5.527 ± 0.019 [5.283, 5.786] | 50.759 ± 0.147 [47.498, 53.598] | 0.684 ± 0.008 [0.615, 0.759] |
| LSTM with chart structure | 45.516 ± 0.230 [43.194, 47.573] | 5.617 ± 0.012 [5.370, 5.874] | 47.613 ± 0.400 [44.573, 50.239] | 0.678 ± 0.002 [0.611, 0.752] |

## Supplementary references

| Predictor | Accompaniment F1 (%) | Weighted NLL | Anchor pitch accuracy (%) | Count MAE |
|---|---:|---:|---:|---:|
| Global empirical | 0.000 [0.000, 0.000] | 10.024 [9.839, 10.230] | 19.997 [18.189, 21.727] | 1.631 [1.472, 1.797] |
| Empirical historical roles | 0.000 [0.000, 0.000] | 7.687 [7.465, 7.923] | 50.976 [46.696, 54.862] | 1.631 [1.472, 1.797] |
| Historical role-conditioned Transformer | 45.740 [43.564, 47.748] | 4.541 [4.292, 4.805] | 69.940 [65.847, 73.281] | 0.665 [0.596, 0.737] |

## Paired contrasts

Each cell reports chart-structure Transformer minus the comparator, followed by its 95% song-bootstrap CI. F1 and accuracy differences use percentage points. Lower NLL and count MAE are favorable.

| Comparator | F1 difference (pp) | NLL difference | Anchor accuracy difference (pp) | Count MAE difference |
|---|---:|---:|---:|---:|
| LSTM with chart structure | -0.644 [-1.056, -0.192] | -0.091 [-0.117, -0.066] | 3.146 [2.466, 3.850] | 0.006 [-0.008, 0.019] |
| Transformer without explicit chart inputs | 1.516 [1.204, 1.854] | -0.478 [-0.538, -0.423] | 8.986 [8.068, 10.016] | -0.027 [-0.033, -0.021] |
| Conditional empirical, calibrated count | 36.993 [34.373, 39.456] | -4.596 [-4.828, -4.366] | 25.497 [23.378, 27.611] | -1.149 [-1.238, -1.063] |

All intervals use the same paired resamples of whole songs across models and training seeds. Each draw pools event counts before recomputing nonlinear metrics. The intervals describe song-sampling uncertainty conditional on the trained models. Training-seed SD is a separate measure.

The prior Transformer and empirical test results were observed before the LSTM extension. The new LSTM analysis was fixed before its test evaluation. The original song partitions are retained. Historical-role references use transcription-derived side information and are shown separately.

These comparisons concern teacher-forced symbolic prediction. They do not establish listening preference or enjoyment.
