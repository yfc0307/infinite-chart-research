# Generator replication: val

Entries are mean ± sample SD across seeds 67, 114514 and 1919810.

| Generator | Metric | Mean ± sample SD |
|---|---|---:|
| chart | loss | 1.166 ± 0.008 |
| chart | mask_accuracy (%) | 65.322 ± 0.098 |
| chart | onset_f1 (%) | 65.111 ± 0.128 |
| chart | duration_accuracy_given_target_onset (%) | 86.453 ± 0.149 |
| music | loss | 4.381 ± 0.003 |
| music | background_pitch_onset.f1 (%) | 46.842 ± 0.221 |
| music | attribute_accuracy_given_reference_presence.anchor.pitch (%) | 72.385 ± 0.058 |
| music | background_count_mae | 0.655 ± 0.009 |

The seed replacement was requested independently of seed-67 outcomes. Previously observed validation and test reports for seeds 114514 and 1919810 are reused unchanged. Seed 20261211 remains in archived records and is excluded from the current equally weighted three-seed estimates. Analysis choices were frozen before the new seed-67 test evaluation.
