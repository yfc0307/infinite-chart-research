# Methods and results

The framework generates charts before music. A causal chart Transformer predicts four-lane onset masks and hold durations from accepted history and requested bar statistics. An output adapter enforces lane occupancy, release gaps, simultaneous-key limits and repeated-lane limits. A separate causal music Transformer predicts chart-linked pitches and additional accompaniment. Every accepted chart onset and hold ending supplies an exact symbolic music anchor.

The browser synthesizes the resulting symbolic score. Musical-role tags used during generation, velocities and the sound palette remain procedural. During training, musical roles and attribute targets are estimated from MuScriptor transcriptions through one-to-one onset association within 75 ms.

The local player applies [phrase-guided arrangement](arrangement_policy.md) around the frozen model. The current `phrase_guided_v2` policy adds [loop music styles and section-based drums](music_styles.md). The training and generation results below describe the `model_only` decoding policy. The earlier `phrase_guided_v1` policy remains available. Each policy update has separate previews and validation records.

## Models

Both Transformers have three layers, width 128, four attention heads, feedforward width 384, dropout 0.1 and context length 128 sixteenth-note steps. The chart model has 563,892 parameters. The music model has 647,247 parameters.

Chart training uses onset-mask cross-entropy and weighted duration cross-entropy. Music training predicts anchor attributes, accompaniment counts and accompaniment attributes. The exact loss definitions are implemented in `src/infinite_chart/chart_model.py` and `src/infinite_chart/music_model.py`.

The chart generator and role-conditioned music Transformer each use seeds 67, 114514 and 1919810 with equal weight in the reported means, batch size 64, AdamW, learning rate 0.0003, weight decay 0.01, gradient clipping at 1.0, 5% warmup and cosine decay. Validation selects chart epoch 12 and music epoch 20 in each of the three runs. Test evaluation follows selection. The recorded GPU is an NVIDIA GeForce RTX 5070 Ti with PyTorch 2.11.0+cu128 and bfloat16 training. Each role-free Transformer input condition and the chart-structure LSTM use seeds 67, 114514 and 1919810 with equal weight in the reported means.

## Data

The source inventory contains 1,067 ranked charts, 794 recordings and 780 songs. The fixed partitions contain 624 training songs, 78 validation songs and 78 test songs. The included `data/beatmap_ids.txt`, `data/charts.jsonl`, `data/recordings.jsonl` and `data/song_splits.json` identify the corpus without redistributing its source media.

The [collection snapshot](data_collection.md) was captured on 23 November 2026. It retains every eligible native four-key difficulty ranked since 1 January 2024, with official and locally recalculated star ratings strictly between 3 and 4 and official chart lengths strictly between 60 and 150 seconds. Of 1,159 API-eligible charts, 92 were excluded for adjacent BPM changes greater than 10%. All 1,067 remaining charts passed source-byte and checksum verification. Full recordings were retained without cropping. Chart timing conversion is a later processing stage.

Chart preparation retains complete 4/4 bars, quantizes to sixteenth notes and rejects quantization collisions. Retained training data contains 842 charts and 65,499 bars. Music preparation removes invalid or duplicate transcription events and excludes segments exceeding a fixed transcription-density threshold. Its training partition contains 823 charts and 63,507 bars. Preparation keeps the fixed song assignments.

## Recorded findings

| Teacher-forced measurement | Validation mean ± SD (%) | Test mean ± SD (%) |
|---|---:|---:|
| Chart lane-onset F1 | 65.11 ± 0.13 | 66.15 ± 0.06 |
| Music accompaniment pitch-onset F1 | 46.84 ± 0.22 | 45.36 ± 0.21 |

The [generator replication summary](generator_replication_results.md) contains all three-seed metrics and verification records.

The chart result supplies reference history and measured source-bar controls. The music result supplies reference music history and observed chart conditions. It compares predicted accompaniment pitch multiplicities per grid step and ignores instrument identity in that F1 score.

For the role-conditioned music checkpoint trained with seed 67, zeroing chart conditions at evaluation increases validation loss from 4.3851 to 7.5686 while keeping reference music history fixed. This probe shows sensitivity to removing inputs that were present during training. It does not measure the performance of a separately trained model without those inputs.

The [input and architecture comparisons](comparison_results.md) fit empirical references and train both Transformer input conditions and a matched chart-structure LSTM over three seeds with transcription-derived roles omitted. The input comparison supports additional predictive information in chart masks and hold durations. The LSTM obtains higher accompaniment F1, while the Transformer obtains lower weighted NLL and higher anchor pitch accuracy. Model estimates and paired differences appear with sample standard deviations across three training seeds in the comparison tables. These measurements concern prediction of estimated transcription targets under reference music history.

The autonomous generation audit uses the chart and music checkpoints trained with seed 67 and covers 1,088 bars and 11,101 chart notes. All chart onsets and hold endings retain their symbolic musical anchors. The chart-only audit also compares a procedural generator and observes increasing note density across difficulty settings 1, 5 and 10. The recorded audit runs use eight bars per section. The local player defaults to sixteen bars per section and includes Stamina mode.

## Interpretation

The experiments establish conditional symbolic prediction and compliance with implemented generation constraints. Source ratings around 3–4 osu!mania stars do not calibrate the player's 1–10 difficulty control. Quantization, bounded holds and transcription estimates limit the available supervision. Musical quality, comfortable play, hardware latency and full-mix acoustic alignment have not been established by these experiments.

The matched input comparison supports additional predictive information in explicit chart masks and hold durations. Both models still receive reference music history, including past anchor slots. The role-conditioned music Transformer uses target-related transcription information and remains a separate diagnostic. A rules-only component comparison preserves the same timing constraints, showing that exact alignment follows from the shared adapter. The architectural comparison favors different models for different prediction metrics. Listening preference remains unmeasured.

Reference JSON files in `experiments/reference` preserve the recorded numerical values. Machine-specific paths are normalized in the packaged copies. `experiments/package_provenance.json` records original and packaged file hashes. Checkpoints retain their original bytes. Rebuilding manifests on another machine changes their provenance hashes, and retrained checkpoints should be evaluated against their own rebuilt manifests.

The [current reproduction guide](seed67_reproduction.md) provides replay and fresh-training commands for the current seed set. The local-player package retains its separately documented seed-20261211 checkpoints and archived runtime checks.
