# Reproducing the current three-seed results

The current prediction summaries use training seeds 67, 114514 and 1919810 with equal weight for five conditions: the chart Transformer, role-conditioned music Transformer, music-history Transformer, chart-structure Transformer and chart-structure LSTM. The replacement seed was fixed before its outcomes were observed. Previously observed results for seeds 114514 and 1919810 are reused with their existing checkpoint and report identities.

The source cohort, song assignments, prepared datasets, architectures, losses, training budgets and validation-selection rules remain fixed. The earlier seed sets and their analysis records remain available in their existing experiment directories. The local-player activation metadata continues to select its packaged seed-20261211 chart and music checkpoints.

## Replay saved predictions

After installing the research environment, run:

```bash
python scripts/replay_seed67_replication.py verify
python scripts/replay_seed67_replication.py summarize --split val
python scripts/replay_seed67_replication.py summarize --split test
```

Verification checks the five new checkpoints, ten retained checkpoints, all prediction reports, training and analysis sources, source snapshots and frozen protocol references. Path-normalized records retain both source and packaged hashes. Original identities are checked against the source hashes, and distributed file bytes are checked against the packaged hashes. Earlier experiment records and local-player assets are checked for changes.

Replay recomputes equal-weight means and sample standard deviations across the three training seeds. It also recomputes seed-paired differences and the supporting song-bootstrap analysis for the role-free comparisons. The bootstrap random seed remains part of the frozen analysis protocol and serves a different purpose from a training seed. Outputs go to `reproduced/seed67_replication`. These commands perform no training, prediction or generation and need no source media or prepared arrays.

The [generator results](generator_replication_results.md), [music comparisons](comparison_results.md) and [package provenance](../experiments/seed67_replication/package_provenance.json) identify the recorded inputs and outputs. Independent audit sources and completed audit reports are included. Those audit sources target the preserved experiment layout. Portable replay verifies the normalized package separately.

## Repeat generation with the seed-67 checkpoints

The generation audit uses the selected seed-67 chart and role-conditioned music checkpoints. Sampling seeds 67, 114514 and 1919810 vary generated streams. These are generation samples from one selected model pair, so their variability is distinct from variability across trained models.

Create a new generation protocol and run the structural, musical-anchor and guided-component checks:

```bash
python -m infinite_chart.seed67_generation freeze --output reproduced/seed67_generation --chart-checkpoint experiments/seed67_replication/chart_seed67/best.pt --music-checkpoint experiments/seed67_replication/music_seed67/best.pt
python -m infinite_chart.seed67_generation chart --output reproduced/seed67_generation
python -m infinite_chart.seed67_generation music --output reproduced/seed67_generation
python -m infinite_chart.seed67_generation guided --output reproduced/seed67_generation
```

These commands use the packaged corpus profile and model weights. They need no source songs. Local outputs include the generated preview media and paired listening page. The repository preserves the reports and hashes without redistributing generated audio, MIDI, chart files or raw sessions.

The validation probe additionally requires the exact prepared music manifest associated with the checkpoint:

```bash
python -m infinite_chart.seed67_generation probe --output reproduced/seed67_generation --data /path/to/matching/music_data --device auto
```

The probe jointly zeros chart masks, durations and transcription-derived roles while retaining reference music history. It measures sensitivity to removing trained inputs. It does not estimate the performance of a separately trained input-free model. The checkpoint-to-manifest check remains active.

## Repeat matching-data training

The frozen `infinite_chart.seed67_replication` runner requires the exact prepared-data identities and the preserved reference layout. It reads the ten retained checkpoints, their configurations and summaries, and the earlier comparison protocols. The analysis additionally pins the retained validation/test reports and fixed empirical references. Small normalized metadata aliases keep the frozen tests runnable in the public package. They do not substitute for the original inputs required by strict experiment identity checks.

With those matching inputs available, use a new output directory:

```bash
python -m infinite_chart.seed67_replication --root reproduced/matching_seed67_replication freeze
python -m infinite_chart.seed67_analysis freeze --root reproduced/matching_seed67_replication
python -m infinite_chart.seed67_replication --root reproduced/matching_seed67_replication suite
python -m infinite_chart.seed67_replication --root reproduced/matching_seed67_replication freeze-selection
python experiments/seed67_replication/evaluation_metadata_supplement.py freeze --root reproduced/matching_seed67_replication
```

The suite trains only the five seed-67 runs through the unchanged training functions. Child protocols register the new seed while retaining the prior objectives, architectures and optimizer settings. All fifteen checkpoint identities are frozen before the new test evaluations. No retained checkpoint is retrained or renamed.

Evaluate validation after selection:

```bash
python -m infinite_chart.seed67_replication --root reproduced/matching_seed67_replication evaluate --condition chart --split val
```

Repeat for `music`, `music_history`, `chart_structure` and `lstm`. The unchanged role-free evaluator omits an outer precision field. The frozen metadata supplement records the verified CUDA bfloat16 policy while preserving the complete raw reports and the literal metric bytes:

```bash
python experiments/seed67_replication/evaluation_metadata_supplement.py enrich --root reproduced/matching_seed67_replication --split val
python -m infinite_chart.seed67_analysis summarize --root reproduced/matching_seed67_replication --split val
```

After validation verification, run the test command for all five conditions, then enrich the two role-free reports and summarize:

```bash
python -m infinite_chart.seed67_replication --root reproduced/matching_seed67_replication evaluate --condition chart --split test --allow-test
```

Repeat for `music`, `music_history`, `chart_structure` and `lstm`, then run:

```bash
python experiments/seed67_replication/evaluation_metadata_supplement.py enrich --root reproduced/matching_seed67_replication --split test --allow-test
python -m infinite_chart.seed67_analysis summarize --root reproduced/matching_seed67_replication --split test --allow-test
```

Configuration and source checks remain active, including recorded precision and recurrent backend details.

## Train all three seeds on rebuilt manifests

The [source preparation guide](source_preparation.md) describes the corpus inputs and fixed assignments. Rebuilding manifests produces new identities. The separate fresh-experiment driver freezes the supplied chart and music manifests, all source bytes, runtime settings and the three current seeds before training. It registers new child protocols for the unchanged Transformer and LSTM training functions. Existing checkpoints and reports are not reused.

```bash
python scripts/fresh_seed67_experiment.py --root reproduced/fresh_seed67 freeze --chart-data prepared/chart_data --music-data prepared/music_data --device auto
python scripts/fresh_seed67_experiment.py --root reproduced/fresh_seed67 suite
python scripts/fresh_seed67_experiment.py --root reproduced/fresh_seed67 freeze-selection
```

The suite trains all fifteen model-seed combinations. A single run can instead be started with `train --condition chart --seed 67`, replacing the condition and seed as needed. The unchanged matched music trainers require the recorded window count and 5,100-update budget. Rebuilding the same cohort should preserve the preparation settings and retained windows. A changed training population requires a separately specified budget.

After all fifteen selected checkpoints are frozen, evaluate each combination:

```bash
python scripts/fresh_seed67_experiment.py --root reproduced/fresh_seed67 evaluate --condition chart --seed 67 --split val
python scripts/fresh_seed67_experiment.py --root reproduced/fresh_seed67 evaluate --condition chart --seed 67 --split test --allow-test
```

Repeat both commands for all five conditions and seeds 67, 114514 and 1919810. Every checkpoint must match its condition's frozen manifest. Evaluation keeps the original chart, music and role-free metric implementations. Fresh reports remain in the new directory and are separate from the recorded-package replay. Each model's prediction summary uses the arithmetic mean and sample SD across its three newly trained seeds. Empirical references used in a fresh matched comparison also require refitting on the same fresh music dataset.

## Earlier experiment protocols

The [earlier generator guide](generator_seed_reproduction.md), [music comparison guide](music_comparison_reproduction.md) and [LSTM guide](lstm_reproduction.md) document their archived seed sets and unchanged replay commands. The current results use the new experiment directory and commands above. `scripts/reproduce.py` continues to verify and exercise the packaged local-player checkpoints under their earlier runtime scope.
