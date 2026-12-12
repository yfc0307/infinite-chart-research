# Symbolic music comparison: val

Values are means across three training seeds with sample SD where available. Single fitted references have no seed SD. F1 and accuracy are percentages.

## Primary comparisons

| Predictor | Background F1 (%) | Weighted NLL | Anchor pitch accuracy (%) | Count MAE |
|---|---:|---:|---:|---:|
| Empirical marginal | 0.00 | 9.90 | 21.23 | 1.69 |
| Empirical chart structure | 0.00 | 9.08 | 26.50 | 1.69 |
| Empirical chart structure with calibrated count | 9.24 | 9.93 | 26.50 | 1.85 |
| Transformer without explicit chart inputs | 44.53 ± 0.16 | 5.89 ± 0.02 | 43.42 ± 0.15 | 0.71 ± 0.01 |
| Transformer with chart structure | 46.07 ± 0.34 | 5.36 ± 0.02 | 52.54 ± 0.17 | 0.68 ± 0.01 |

## Historical role side information

| Predictor | Background F1 (%) | Weighted NLL | Anchor pitch accuracy (%) | Count MAE |
|---|---:|---:|---:|---:|
| Empirical historical roles | 0.00 | 7.59 | 53.70 | 1.69 |
| Historical role-conditioned Transformer | 47.15 | 4.36 | 72.64 | 0.65 |

## Paired song-bootstrap differences

Differences are chart-structure Transformer minus the comparator. F1 and accuracy differences use percentage points. Intervals describe song-sampling uncertainty conditional on the trained models.

| Comparator | Metric | Mean difference | 95% song interval |
|---|---|---:|---:|
| Transformer without explicit chart inputs | background pitch onset f1 | 1.536 | [1.225, 1.852] |
| Transformer without explicit chart inputs | weighted nll | -0.528 | [-0.611, -0.451] |
| Transformer without explicit chart inputs | anchor pitch accuracy | 9.120 | [7.898, 10.231] |
| Transformer without explicit chart inputs | background count mae | -0.026 | [-0.033, -0.020] |
| Empirical chart structure | background pitch onset f1 | 46.069 | [43.584, 48.613] |
| Empirical chart structure | weighted nll | -3.723 | [-3.900, -3.567] |
| Empirical chart structure | anchor pitch accuracy | 26.038 | [24.200, 27.996] |
| Empirical chart structure | background count mae | -1.009 | [-1.159, -0.871] |
| Empirical chart structure with calibrated count | background pitch onset f1 | 36.833 | [34.088, 39.847] |
| Empirical chart structure with calibrated count | weighted nll | -4.573 | [-4.806, -4.376] |
| Empirical chart structure with calibrated count | anchor pitch accuracy | 26.038 | [24.200, 27.996] |
| Empirical chart structure with calibrated count | background count mae | -1.166 | [-1.257, -1.085] |

The paired bootstrap uses 2,000 draws of whole songs with replacement and identical draws across conditions and seeds. Each draw reaggregates event counts before recomputing nonlinear micro metrics. Background F1 is primary. Other metrics are secondary diagnostics with nominal intervals.

The empirical MAP references remain separate from the count-calibrated reference. Its nonzero-count logit bias is selected by validation background F1 after base smoothing is fixed by validation NLL.

Both trained variants retain reference previous music, including chart-associated anchor slots. Their difference concerns explicit chart masks and durations. Historical-role rows additionally receive transcription-derived roles. These measurements do not establish listening preference or enjoyment.
