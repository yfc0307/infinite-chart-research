# Generator training-seed replication

Partition: val. Entries are equal-seed mean ± sample SD over three selected checkpoints.

| Generator | Metric | Mean ± sample SD |
|---|---|---:|
| chart | loss | 1.161 ± 0.006 |
| chart | mask_accuracy (%) | 65.434 ± 0.170 |
| chart | onset_f1 (%) | 65.167 ± 0.208 |
| chart | duration_accuracy_given_target_onset (%) | 86.485 ± 0.124 |
| music | loss | 4.373 ± 0.011 |
| music | background_pitch_onset.f1 (%) | 47.014 ± 0.173 |
| music | attribute_accuracy_given_reference_presence.anchor.pitch (%) | 72.481 ± 0.145 |
| music | background_count_mae | 0.651 ± 0.002 |

| Generator | Seed | Selected epoch | Completed epochs | Updates | Training seconds |
|---|---:|---:|---:|---:|---:|
| chart | 20261211 | 12 | 12 | 3156 | 44.954 |
| chart | 114514 | 12 | 12 | 3156 | 43.323 |
| chart | 1919810 | 12 | 12 | 3156 | 42.196 |
| music | 20261211 | 20 | 20 | 5100 | 301.518 |
| music | 114514 | 20 | 20 | 5100 | 141.013 |
| music | 1919810 | 20 | 20 | 5100 | 141.366 |

The seed-20261211 test reports preceded this extension. The two additional seeds were evaluated after protocol and checkpoint selection freezes. The summary measures teacher-forced prediction. Free-generation and runtime measurements retain their previously documented checkpoint scope.
