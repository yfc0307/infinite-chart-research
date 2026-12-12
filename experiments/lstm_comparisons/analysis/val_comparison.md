# Trained LSTM comparison: val

Model cells contain the mean, sample SD across training seeds where available, and the 95% song-bootstrap CI in brackets. Single fitted references have no training-seed SD.

## Model estimates and intervals

| Predictor | Accompaniment F1 (%) | Weighted NLL | Anchor pitch accuracy (%) | Count MAE |
|---|---:|---:|---:|---:|
| Conditional empirical, MAP count | 0.000 [0.000, 0.000] | 9.083 [8.852, 9.315] | 26.499 [23.912, 29.180] | 1.692 [1.514, 1.880] |
| Conditional empirical, calibrated count | 9.236 [7.754, 10.782] | 9.933 [9.719, 10.172] | 26.499 [23.912, 29.180] | 1.849 [1.740, 1.960] |
| Transformer without explicit chart inputs | 44.534 ± 0.164 [42.046, 47.122] | 5.889 ± 0.016 [5.636, 6.131] | 43.417 ± 0.151 [40.491, 46.318] | 0.709 ± 0.007 [0.643, 0.776] |
| Transformer with chart structure | 46.069 ± 0.340 [43.584, 48.613] | 5.360 ± 0.018 [5.117, 5.596] | 52.537 ± 0.168 [49.560, 55.388] | 0.683 ± 0.009 [0.617, 0.749] |
| LSTM with chart structure | 46.610 ± 0.167 [44.038, 49.295] | 5.433 ± 0.013 [5.192, 5.669] | 50.164 ± 0.182 [47.305, 52.845] | 0.684 ± 0.005 [0.614, 0.754] |

## Supplementary references

| Predictor | Accompaniment F1 (%) | Weighted NLL | Anchor pitch accuracy (%) | Count MAE |
|---|---:|---:|---:|---:|
| Global empirical | 0.000 [0.000, 0.000] | 9.903 [9.707, 10.107] | 21.228 [19.851, 22.660] | 1.692 [1.514, 1.880] |
| Empirical historical roles | 0.000 [0.000, 0.000] | 7.592 [7.349, 7.838] | 53.703 [49.615, 57.708] | 1.692 [1.514, 1.880] |
| Historical role-conditioned Transformer | 47.149 [44.705, 49.609] | 4.361 [4.124, 4.597] | 72.638 [68.929, 76.109] | 0.652 [0.588, 0.715] |

## Paired contrasts

Each cell reports chart-structure Transformer minus the comparator, followed by its 95% song-bootstrap CI. F1 and accuracy differences use percentage points. Lower NLL and count MAE are favorable.

| Comparator | F1 difference (pp) | NLL difference | Anchor accuracy difference (pp) | Count MAE difference |
|---|---:|---:|---:|---:|
| LSTM with chart structure | -0.541 [-0.962, -0.127] | -0.073 [-0.096, -0.051] | 2.373 [1.884, 2.921] | -0.001 [-0.014, 0.012] |
| Transformer without explicit chart inputs | 1.536 [1.225, 1.852] | -0.528 [-0.611, -0.451] | 9.120 [7.898, 10.231] | -0.026 [-0.033, -0.020] |
| Conditional empirical, calibrated count | 36.833 [34.088, 39.847] | -4.573 [-4.806, -4.376] | 26.038 [24.200, 27.996] | -1.166 [-1.257, -1.085] |

All intervals use the same paired resamples of whole songs across models and training seeds. Each draw pools event counts before recomputing nonlinear metrics. The intervals describe song-sampling uncertainty conditional on the trained models. Training-seed SD is a separate measure.

The prior Transformer and empirical test results were observed before the LSTM extension. The new LSTM analysis was fixed before its test evaluation. The original song partitions are retained. Historical-role references use transcription-derived side information and are shown separately.

These comparisons concern teacher-forced symbolic prediction. They do not establish listening preference or enjoyment.
