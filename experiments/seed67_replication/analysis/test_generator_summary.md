# Generator replication: test

Entries are mean ± sample SD across seeds 67, 114514 and 1919810.

| Generator | Metric | Mean ± sample SD |
|---|---|---:|
| chart | loss | 1.122 ± 0.008 |
| chart | mask_accuracy (%) | 66.803 ± 0.077 |
| chart | onset_f1 (%) | 66.150 ± 0.064 |
| chart | duration_accuracy_given_target_onset (%) | 86.970 ± 0.092 |
| music | loss | 4.551 ± 0.002 |
| music | background_pitch_onset.f1 (%) | 45.356 ± 0.213 |
| music | attribute_accuracy_given_reference_presence.anchor.pitch (%) | 69.910 ± 0.149 |
| music | background_count_mae | 0.666 ± 0.004 |

The seed replacement was requested independently of seed-67 outcomes. Previously observed validation and test reports for seeds 114514 and 1919810 are reused unchanged. Seed 20261211 remains in archived records and is excluded from the current equally weighted three-seed estimates. Analysis choices were frozen before the new seed-67 test evaluation.
