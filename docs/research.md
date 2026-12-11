# Methods and results

The framework generates charts before music. A causal chart Transformer predicts four-lane onset masks and hold durations from accepted history and requested bar statistics. An output adapter enforces lane occupancy, release gaps, simultaneous-key limits and repeated-lane limits. A separate causal music Transformer predicts chart-linked pitches and additional accompaniment. Every accepted chart onset and hold ending supplies an exact symbolic music anchor.

The browser synthesizes the resulting symbolic score. Musical-role tags used during generation, velocities and the sound palette remain procedural. During training, musical roles and attribute targets are estimated from MuScriptor transcriptions through one-to-one onset association within 75 ms.

The interactive player applies [phrase-guided arrangement](arrangement_policy.md) around the frozen model. The current `phrase_guided_v2` policy adds [loop music styles and section-based drums](music_styles.md). The training and generation results below describe the original `model_only` decoding. The earlier `phrase_guided_v1` policy remains available. Each policy update has separate previews and validation records.

## Models

Both Transformers have three layers, width 128, four attention heads, feedforward width 384, dropout 0.1 and context length 128 sixteenth-note steps. The chart model has 563,892 parameters. The music model has 647,247 parameters.

Chart training uses onset-mask cross-entropy and weighted duration cross-entropy. Music training predicts anchor attributes, accompaniment counts and accompaniment attributes. The exact loss definitions are implemented in `src/infinite_chart/chart_model.py` and `src/infinite_chart/music_model.py`.

Both recorded runs use seed 20261211, batch size 64, AdamW, learning rate 0.0003, weight decay 0.01, gradient clipping at 1.0, 5% warmup and cosine decay. Validation selects chart epoch 12 and music epoch 20. Test evaluation follows selection. The recorded GPU is an NVIDIA GeForce RTX 5070 Ti with PyTorch 2.11.0+cu128 and bfloat16 training.

## Data

The source inventory contains 1,067 ranked charts, 794 recordings and 780 songs. The fixed partitions contain 624 training songs, 78 validation songs and 78 test songs. The included `data/beatmap_ids.txt`, `data/charts.jsonl`, `data/recordings.jsonl` and `data/song_splits.json` identify the corpus without redistributing its source media.

Chart preparation retains complete 4/4 bars, quantizes to sixteenth notes and rejects quantization collisions. Retained training data contains 842 charts and 65,499 bars. Music preparation removes invalid or duplicate transcription events and excludes segments exceeding a fixed transcription-density threshold. Its training partition contains 823 charts and 63,507 bars. Preparation keeps the original song assignments.

## Recorded findings

| Teacher-forced measurement | Validation | Test |
|---|---:|---:|
| Chart lane-onset F1 | 65.38% | 66.37% |
| Music accompaniment pitch-onset F1 | 47.15% | 45.74% |

The chart result supplies reference history and measured source-bar controls. The music result supplies reference music history and observed chart conditions. It compares predicted accompaniment pitch multiplicities per grid step and ignores instrument identity in that F1 score.

Removing chart conditions increases music validation loss from 4.3611 to 8.2035 while keeping reference music history fixed. This establishes dependence on the supplied chart conditions within that prediction task.

The recorded autonomous generation audit covers 1,088 bars and 11,227 chart notes. All chart onsets and hold endings retain their symbolic musical anchors. The chart-only audit also compares a procedural generator and observes increasing note density across difficulty settings 1, 5 and 10. Original audit runs use eight bars per section. The current player defaults to sixteen bars per section and includes Stamina mode.

## Interpretation

The experiments establish conditional symbolic prediction and compliance with implemented generation constraints. Source ratings around 3–4 osu!mania stars do not calibrate the player's 1–10 difficulty control. Quantization, bounded holds and transcription estimates limit the available supervision. The training study has one seed per model. Musical quality, comfortable play, hardware latency and full-mix acoustic alignment have not been established by these experiments.

Reference JSON files in `experiments/reference` preserve the recorded numerical values. Machine-specific paths are normalized in the packaged copies. `experiments/package_provenance.json` records original and packaged file hashes. Checkpoints retain their original bytes. Rebuilding manifests on another machine changes their provenance hashes, and retrained checkpoints should be evaluated against their own rebuilt manifests.
