# Reproducing the generator seed replications

This guide documents the archived seed set 20261211, 114514 and 1919810. The [current reproduction guide](seed67_reproduction.md) covers seeds 67, 114514 and 1919810. The commands below preserve the earlier experiment and its recorded identities.

The chart Transformer and role-conditioned music Transformer each use seeds 20261211, 114514 and 1919810 with equal weight. The two additional seeds repeat the training settings and song partitions recorded for each model. The music model receives chart masks, hold durations and transcription-derived roles. These inputs differ from the role-free music comparison conditions.

The package contains four additional selected checkpoints. The two seed 20261211 checkpoints remain at their existing local-player paths. The player runs locally and continues to use those packaged checkpoints.

## Replay the recorded results

Install the research environment, then run:

```bash
python scripts/replay_generator_seed_replication.py verify
python scripts/replay_generator_seed_replication.py summarize --split val
python scripts/replay_generator_seed_replication.py summarize --split test
```

Replay checks the six selected checkpoint identities, frozen source snapshots, training and analysis protocols, reference metadata and prediction reports. The provenance file records both the source and packaged hashes of every normalized record. Frozen references are checked against their source hashes. File integrity is checked against the packaged hashes. The preserved music and LSTM comparison packages are also checked for changes.

The summary command recomputes the arithmetic mean and sample standard deviation across the three saved seed values. It compares the result with the recorded analysis and writes to `reproduced/generator_seed_replications`. Replay requires no source media, prepared arrays, model inference or retraining.

The [recorded results](generator_replication_results.md), [training protocol](../experiments/generator_seed_replications/protocol.json) and [package provenance](../experiments/generator_seed_replications/package_provenance.json) provide the supporting evidence. Seed 20261211 test results had been observed before this replication was specified. The new training and analysis protocols were fixed before the additional test evaluations.

The independent numerical audit recomputes the statistics separately from the production analysis. Its source and completed validation/test reports are included. That audit source targets the preserved experiment layout. The portable replay command verifies the normalized package and its recorded audit identities.

## Repeat training with the matching recorded data

The frozen `infinite_chart.generator_seed_replication` runner requires the exact chart and music manifest identities recorded in its protocol. Its checks also require the matching reference configuration, summary, selected checkpoint and source files at the paths frozen for that experiment. Path-normalized package records support replay. They do not satisfy the unchanged runner's original file-identity checks.

With the preserved reference layout and matching prepared datasets available, create a new experiment directory and freeze its training and analysis plans before training and test evaluation:

```bash
python -m infinite_chart.generator_seed_replication --root reproduced/matching_generator_replications freeze
python -m infinite_chart.generator_seed_analysis freeze --root reproduced/matching_generator_replications
python -m infinite_chart.generator_seed_replication --root reproduced/matching_generator_replications suite
python -m infinite_chart.generator_seed_replication --root reproduced/matching_generator_replications freeze-selection
```

The suite trains seeds 114514 and 1919810 for both models using the unchanged trainers. All six selected checkpoints are fixed by validation loss before the additional test reports are produced. Evaluation of a new selected checkpoint uses:

```bash
python -m infinite_chart.generator_seed_replication --root reproduced/matching_generator_replications evaluate --model chart --seed 114514 --split val
python -m infinite_chart.generator_seed_replication --root reproduced/matching_generator_replications evaluate --model chart --seed 114514 --split test --allow-test
```

Repeat both commands for `chart` and `music` at seeds 114514 and 1919810. The analysis uses the retained seed 20261211 reports with their recorded identities. The strict runner also checks the recorded precision, software version and device metadata, so an environment change can prevent a run from qualifying as a matching replication.

Normalize the retained reports and summarize both partitions after the selected evaluations are complete:

```bash
python -m infinite_chart.generator_seed_analysis normalize-reference --root reproduced/matching_generator_replications
python -m infinite_chart.generator_seed_analysis summarize --root reproduced/matching_generator_replications --split val
python -m infinite_chart.generator_seed_analysis summarize --root reproduced/matching_generator_replications --split test
```

## Train all three seeds on a rebuilt dataset

Follow the [source preparation guide](source_preparation.md) to preserve the song-level train, validation and test assignments. A rebuilt manifest defines a new experiment. Train all three seeds for each condition against that condition's single fixed manifest. Reusing a checkpoint with a different manifest identity fails the evaluation checks.

The following direct trainer commands create new runs in separate directories:

```bash
python -m infinite_chart.train_chart train --data prepared/chart_data --output reproduced/fresh_generators/chart_seed20261211 --seed 20261211 --epochs 12
python -m infinite_chart.train_chart train --data prepared/chart_data --output reproduced/fresh_generators/chart_seed114514 --seed 114514 --epochs 12
python -m infinite_chart.train_chart train --data prepared/chart_data --output reproduced/fresh_generators/chart_seed1919810 --seed 1919810 --epochs 12
python -m infinite_chart.train_music train --data prepared/music_data --output reproduced/fresh_generators/music_seed20261211 --seed 20261211 --epochs 20
python -m infinite_chart.train_music train --data prepared/music_data --output reproduced/fresh_generators/music_seed114514 --seed 114514 --epochs 20
python -m infinite_chart.train_music train --data prepared/music_data --output reproduced/fresh_generators/music_seed1919810 --seed 1919810 --epochs 20
```

The unchanged defaults use batch size 64, learning rate 0.0003, weight decay 0.01, patience four epochs, context 128, model width 128, three layers, four attention heads, feedforward width 384 and dropout 0.1. The trainer selects the lowest validation loss with its recorded improvement threshold. CUDA bfloat16 is used when supported. Configuration files record the effective precision, software and device.

Complete training and preserve all selected `best.pt` hashes before test evaluation. The same prepared manifest must remain unchanged throughout training and evaluation. For example:

```bash
python -m infinite_chart.train_chart evaluate --data prepared/chart_data --checkpoint reproduced/fresh_generators/chart_seed20261211/best.pt --split val --output reproduced/fresh_generators/chart_seed20261211/val.json
python -m infinite_chart.train_chart evaluate --data prepared/chart_data --checkpoint reproduced/fresh_generators/chart_seed20261211/best.pt --split test --output reproduced/fresh_generators/chart_seed20261211/test.json
python -m infinite_chart.train_music evaluate --data prepared/music_data --checkpoint reproduced/fresh_generators/music_seed20261211/best.pt --split val --output reproduced/fresh_generators/music_seed20261211/val.json
python -m infinite_chart.train_music evaluate --data prepared/music_data --checkpoint reproduced/fresh_generators/music_seed20261211/best.pt --split test --output reproduced/fresh_generators/music_seed20261211/test.json
```

Repeat the evaluations for seeds 114514 and 1919810. Summarize each condition using the arithmetic mean and sample SD of its three seed metrics, with divisor two for the sample variance. These fresh reports remain separate from the recorded experiment and its replay provenance. The frozen replication runner retains its exact recorded-data guards.
