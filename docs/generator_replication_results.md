# Three-seed generator results

The chart generator and role-conditioned music Transformer each use training seeds 67, 114514 and 1919810. Each seed has equal weight in the reported mean. Standard deviations use the sample formula across three selected checkpoints. The collected cohort and published song assignments are unchanged.

Seed 67 was specified as the replacement before its outcomes were observed. The retained 114514 and 1919810 checkpoints and reports keep their recorded identities. Earlier results remain in the archived experiment records. Architectures, loss definitions, training budgets, optimizer settings and validation selection rules are unchanged. Analysis choices and selected checkpoints were frozen before the new test evaluations. The test partition had been evaluated in earlier experiments.

## Prediction results

All metrics use teacher-forced reference history. Chart duration accuracy uses the reference onset mask. Music anchor accuracy uses matched transcription labels, and accompaniment F1 uses predicted counts and pitch multiplicities. The role-conditioned model receives transcription-derived roles during prediction.

| Metric | Validation mean ± SD | Test mean ± SD |
|---|---:|---:|
| Chart weighted loss | 1.166 ± 0.008 | 1.122 ± 0.008 |
| Chart mask accuracy (%) | 65.32 ± 0.10 | 66.80 ± 0.08 |
| Chart lane-onset F1 (%) | 65.11 ± 0.13 | 66.15 ± 0.06 |
| Chart duration accuracy (%) | 86.45 ± 0.15 | 86.97 ± 0.09 |
| Music weighted NLL | 4.381 ± 0.003 | 4.551 ± 0.002 |
| Music accompaniment F1 (%) | 46.84 ± 0.22 | 45.36 ± 0.21 |
| Music anchor pitch accuracy (%) | 72.38 ± 0.06 | 69.91 ± 0.15 |
| Music accompaniment count MAE | 0.655 ± 0.009 | 0.666 ± 0.004 |

Chart prediction covers 78 validation songs and 77 test songs. Music prediction covers 77 validation songs and 74 test songs. Target counts and metric definitions match across seeds within each condition.

## Training and verification

Every chart run completed 12 epochs and 3,156 updates, selecting epoch 12. Every role-conditioned music run completed 20 epochs and 5,100 updates, selecting epoch 20. The models contain 563,892 and 647,247 parameters, respectively.

| Model | Observed training seconds, mean ± SD |
|---|---:|
| Chart generator | 42.84 ± 0.58 |
| Role-conditioned music Transformer | 141.12 ± 0.22 |

Elapsed time includes optimization, validation and checkpoint verification on the shared development machine. Machine load was not controlled for a timing comparison.

The seed-67 extension also trained the two role-free Transformer conditions and chart-structure LSTM. All fifteen selected checkpoints passed identity and finite-tensor checks. Fresh-process validation exactly reproduced the saved results for all five new models. The LSTM training process reported a native shutdown failure after completing training and saving verified checkpoints. Independent validation and test evaluation exited normally. The execution record preserves each process status.

Independent numerical audits passed 768 validation checks and 746 test checks. Two role-free reports required a missing precision field. Raw reports are preserved, and the added metadata leaves every metric value and literal metric JSON byte unchanged.

The [validation analysis](../experiments/seed67_replication/analysis/val_generator_summary.md) and [test analysis](../experiments/seed67_replication/analysis/test_generator_summary.md) retain detailed metrics and per-seed records. The [music comparison results](comparison_results.md) summarize the matched role-free conditions.

## Generation and input-sensitivity checks

The current generation checks use the selected seed-67 chart and role-conditioned music checkpoints. Sampling seeds 67, 114514 and 1919810 vary streams from that model pair. This sampling variation is separate from variability across trained models.

Twelve model-only scenarios cover 1,088 bars and preserve 11,101 chart anchors with zero symbolic onset error and exact hold endings. All chart constraints and runtime checks pass. Mean note density rises from 1.77 to 8.14 notes per second between control levels 1 and 10. The slowest eight-bar batch takes 0.983 seconds on the measured host.

Both guided comparison arms preserve 2,028 anchors across four 64-bar streams. Their primary accompaniment rate is 5.257 ± 0.037 events per second. Pitch realizations differ under the shared timing and arrangement policy.

The seed-67 validation probe jointly zeros masks, durations and roles while preserving reference history. Weighted loss changes from 4.385 to 7.569. This measures sensitivity to the combined inputs.

The [generation audit](../experiments/seed67_replication/independent_generation_audit.json) independently checks reported counts, identities and arithmetic. The local player retains its separately documented checkpoint configuration. Earlier runtime records remain available.
