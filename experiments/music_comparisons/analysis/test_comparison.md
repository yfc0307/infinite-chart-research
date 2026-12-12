# Symbolic music comparison: test

Values are means across three training seeds with sample SD where available. Single fitted references have no seed SD. F1 and accuracy are percentages.

## Primary comparisons

| Predictor | Background F1 (%) | Weighted NLL | Anchor pitch accuracy (%) | Count MAE |
|---|---:|---:|---:|---:|
| Empirical marginal | 0.00 | 10.02 | 20.00 | 1.63 |
| Empirical chart structure | 0.00 | 9.23 | 25.26 | 1.63 |
| Empirical chart structure with calibrated count | 7.88 | 10.12 | 25.26 | 1.83 |
| Transformer without explicit chart inputs | 43.36 ± 0.13 | 6.00 ± 0.02 | 41.77 ± 0.20 | 0.71 ± 0.01 |
| Transformer with chart structure | 44.87 ± 0.20 | 5.53 ± 0.02 | 50.76 ± 0.15 | 0.68 ± 0.01 |

## Historical role side information

| Predictor | Background F1 (%) | Weighted NLL | Anchor pitch accuracy (%) | Count MAE |
|---|---:|---:|---:|---:|
| Empirical historical roles | 0.00 | 7.69 | 50.98 | 1.63 |
| Historical role-conditioned Transformer | 45.74 | 4.54 | 69.94 | 0.66 |

## Paired song-bootstrap differences

Differences are chart-structure Transformer minus the comparator. F1 and accuracy differences use percentage points. Intervals describe song-sampling uncertainty conditional on the trained models.

| Comparator | Metric | Mean difference | 95% song interval |
|---|---|---:|---:|
| Transformer without explicit chart inputs | background pitch onset f1 | 1.516 | [1.204, 1.854] |
| Transformer without explicit chart inputs | weighted nll | -0.478 | [-0.538, -0.423] |
| Transformer without explicit chart inputs | anchor pitch accuracy | 8.986 | [8.068, 10.016] |
| Transformer without explicit chart inputs | background count mae | -0.027 | [-0.033, -0.021] |
| Empirical chart structure | background pitch onset f1 | 44.873 | [42.671, 46.898] |
| Empirical chart structure | weighted nll | -3.702 | [-3.919, -3.504] |
| Empirical chart structure | anchor pitch accuracy | 25.497 | [23.378, 27.611] |
| Empirical chart structure | background count mae | -0.947 | [-1.064, -0.836] |
| Empirical chart structure with calibrated count | background pitch onset f1 | 36.993 | [34.373, 39.456] |
| Empirical chart structure with calibrated count | weighted nll | -4.596 | [-4.828, -4.366] |
| Empirical chart structure with calibrated count | anchor pitch accuracy | 25.497 | [23.378, 27.611] |
| Empirical chart structure with calibrated count | background count mae | -1.149 | [-1.238, -1.063] |

The paired bootstrap uses 2,000 draws of whole songs with replacement and identical draws across conditions and seeds. Each draw reaggregates event counts before recomputing nonlinear micro metrics. Background F1 is primary. Other metrics are secondary diagnostics with nominal intervals.

The empirical MAP references remain separate from the count-calibrated reference. Its nonzero-count logit bias is selected by validation background F1 after base smoothing is fixed by validation NLL.

Both trained variants retain reference previous music, including chart-associated anchor slots. Their difference concerns explicit chart masks and durations. Historical-role rows additionally receive transcription-derived roles. These measurements do not establish listening preference or enjoyment.
