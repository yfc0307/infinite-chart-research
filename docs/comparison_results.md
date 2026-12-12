# Music prediction comparisons

The fitted frequency predictors and trained LSTM provide baselines. Removing explicit chart inputs during matched retraining is an ablation. Removing the music model from the shared arrangement pipeline is a component comparison.

## Matched prediction experiment

Both Transformer input conditions use 647,247 parameters, identical prepared targets, reference music history, loss masks and optimizer settings. The chart-structure condition receives the current onset mask and hold durations. The music-history condition omits those explicit inputs. Both conditions omit transcription-derived roles. Previous music retains chart-associated anchor slots and validity.

The LSTM replaces the temporal stack with three unidirectional recurrent layers of hidden width 142 and projects to the shared 128-dimensional heads. Its 648,815 parameters are within 0.25% of the Transformer count. Hidden width was chosen from parameter counts before training. The input stem, heads, chart inputs, objectives and target masks are shared. Recurrent state resets for each 128-frame window.

All three neural conditions use training seeds 67, 114514 and 1919810 with equal weight. Each run completes 20 epochs and 5,100 updates and selects epoch 20 through validation loss. The fixed song assignments, prepared targets, batch size, AdamW settings, learning-rate schedule, gradient clipping and stopping rule are shared. Seed-paired conditions receive the same training-window order. Both architectures use bfloat16 autocast. The installed cuDNN backend emits float16 recurrent outputs before the LSTM projection, as recorded in the run configurations.

Evaluation covers 77 validation songs and 74 test songs. Seed 67 was specified before its outcomes were observed. Retained results for 114514 and 1919810 keep their existing identities. The test partition had been evaluated earlier. New checkpoint selection and analysis choices were frozen before the seed-67 test evaluation.

## Test results

Neural entries report equal-weight means and sample standard deviations across the three training seeds. Fixed empirical references are fitted once. F1 and anchor accuracy are percentages. Attribute accuracy uses reference target presence.

| Predictor | Accompaniment F1 (%) | Weighted NLL | Anchor pitch accuracy (%) | Count MAE |
|---|---:|---:|---:|---:|
| Conditional empirical, MAP count | 0.000 | 9.229 | 25.263 | 1.631 |
| Conditional empirical, calibrated count | 7.880 | 10.122 | 25.263 | 1.833 |
| Transformer without explicit chart inputs | 43.158 ± 0.212 | 6.014 ± 0.010 | 41.723 ± 0.121 | 0.713 ± 0.005 |
| Transformer with chart structure | 44.590 ± 0.367 | 5.537 ± 0.017 | 50.683 ± 0.113 | 0.687 ± 0.008 |
| LSTM with chart structure | 45.541 ± 0.251 | 5.616 ± 0.012 | 47.349 ± 0.241 | 0.677 ± 0.003 |

Explicit chart structure improves accompaniment F1, weighted NLL, anchor pitch accuracy and count MAE over the history condition in all three seed pairs. The LSTM has higher accompaniment F1 in all three pairs, while the chart Transformer has lower NLL and higher anchor accuracy. Count MAE differences between those architectures vary in direction across seeds.

Paired rows give chart-structure Transformer minus comparator. F1 and accuracy differences are percentage points. Each neural difference is computed within its matching seed before calculating the mean and sample SD.

| Comparator | F1 difference | NLL difference | Anchor accuracy difference | Count MAE difference |
|---|---:|---:|---:|---:|
| LSTM with chart structure | -0.951 ± 0.592 | -0.080 ± 0.028 | 3.334 ± 0.329 | 0.010 ± 0.011 |
| Transformer without explicit chart inputs | 1.432 ± 0.191 | -0.478 ± 0.009 | 8.960 ± 0.149 | -0.026 ± 0.004 |
| Conditional empirical, calibrated count | 36.710 ± 0.367 | -4.586 ± 0.017 | 25.420 ± 0.113 | -1.146 ± 0.008 |

The [test analysis](../experiments/seed67_replication/analysis/test_comparison.md) and [validation analysis](../experiments/seed67_replication/analysis/val_comparison.md) contain the complete tables. Independent numerical audits passed 746 test checks and 768 validation checks. All fifteen selected model identities and finite tensors were verified. The LSTM training process reported a native shutdown failure after completing training and saving verified checkpoints. Fresh-process validation reproduced every saved metric, and test evaluation exited normally. Raw process statuses remain in the experiment records.

## Transcription-derived role information

The role-conditioned music Transformer receives roles estimated from transcription pitch and instrument labels. Its separate [three-seed results](generator_replication_results.md) use the same current training seeds. A role-conditioned empirical reference obtains 50.98% anchor pitch accuracy, compared with 25.26% for the role-free empirical reference. The role labels therefore supply substantial information about the pitch targets. These are different input conditions.

## Rules-only component comparison

The rules-only arm replaces learned attribute scores with uniform values and uses a fixed section-and-phase rule for optional counts. Both arms share the chart, phrase guidance, motif memory, style plan, drum patterns, timing adapter, voice limits and renderer. The rules-only music provider makes no model calls.

The comparison uses the seed-67 chart and role-conditioned music checkpoints. Sampling seeds 67, 114514 and 1919810 each generate 64 bars at 150 BPM and difficulty 5. A separate 64-bar Stamina case at 280 BPM checks boundaries. Both arms receive identical source charts, roles and style plans.

All four pairs preserve exact onsets and hold endings for 2,028 anchors. MIDI and waveform checks pass. Across the three primary seeds, both arms produce 5.257 ± 0.037 accompaniment events per second. Their pitch realizations differ under the common timing and arrangement policy. These structural measurements do not establish listening preference.

The [component report](../experiments/seed67_replication/generation/guided.json) records per-condition results and hashes. Generation commands create local listening previews. The repository preserves reports without redistributing generated media.

## Reproduction

The [current reproduction guide](seed67_reproduction.md) separates saved-statistic replay, seed-67 generation, matching-data replication and fresh training on rebuilt datasets. A rebuilt manifest requires fresh training of all three seeds in each compared condition. Existing checkpoints retain their recorded dataset identities. Earlier protocols remain available under their recorded seed sets.
