# Package verification

Source archive CRC checks, BeatmapID and official MD5 comparisons, and retained-chart byte and manifest-hash comparisons are documented in the [data collection record](data_collection.md). These are recorded integrity checks for the source corpus.

## Current seed-67 replacement experiment

The reported training seeds are 67, 114514 and 1919810. Five new seed-67 models and ten retained models contribute equally within their matched conditions. All fifteen selected checkpoints passed identity and finite-tensor checks. Fresh-process validation reproduced all saved metrics for the five new models exactly.

The four Transformer training processes exited normally. The LSTM completed its training budget, selected epoch 20 and saved verified checkpoints before reporting a native shutdown failure. Independent validation and authorized test evaluation exited normally. The execution audit retains all statuses.

The update passed 59 focused public tests. Independent numerical audits passed 768 validation checks and 746 test checks. Portable replay verified the selected checkpoints, prediction reports and preserved records, then reproduced the current means, sample standard deviations, paired contrasts and supporting bootstrap calculations.

Two role-free evaluation reports required an outer precision field. Their raw reports remain available. A frozen runtime supplement supplies CUDA and bfloat16 evidence, and independent checks confirm every metric value and literal metric JSON byte remains unchanged. The earlier failed audit-reader check is preserved with the corrected audit.

All four generation and probe processes exited normally. Independent generation checks verify 1,088 bars, 11,101 chart anchors, exact symbolic timing and the matched guided comparison. The validation probe uses the selected seed-67 music checkpoint.

The saved [music generation report](../experiments/seed67_replication/generation/music.json) contains offline synthesis diagnostics for 768 isolated backbone voices, sampled as 64 voices from each of the twelve scenarios at 24 kHz. All sampled voices have finite sample values and a non-silent signal. Attack delay is measured as the first 1 ms RMS bin reaching 20% of the maximum RMS in the first 50 ms. The maximum recorded delay is 1 ms. These diagnostics concern isolated synthesis and do not measure audibility in a full mixture or browser and device latency.

The [generator results](generator_replication_results.md), [music comparisons](comparison_results.md), [reproduction guide](seed67_reproduction.md) and [package audit](../experiments/seed67_replication/package_verification.json) document the current update. A fresh environment installation and the full earlier runtime suite were not repeated for this update.

## Archived local-player runtime checks

These records use the packaged seed-20261211 local-player checkpoints and retain their recorded scope.

The prepared repository was checked on 11 December 2026 using Python 3.10.20, NumPy 1.26.4 and PyTorch 2.11.0+cu128. Inference used CPU. A fresh dependency installation was not exercised during packaging.

`python scripts/reproduce.py verify` passed checkpoint integrity, packaged reference hashes, corpus identities, song partitions, selected epochs and saved-result consistency checks. The corpus contains 1,067 charts, 794 recordings and 780 songs.

`python scripts/reproduce.py summarize` reconstructed the validation and test table from the saved reports. This operation does not run prediction.

`python scripts/reproduce.py audit --quick` loaded both selected checkpoints and generated eight bars. Structural constraints and symbolic alignment passed.

The complete packaged test suite passed 120 Python tests and 164 subtests in 21.97 seconds. All 21 JavaScript judgement and feedback tests passed. Four Python tests specifically cover the new source-preparation wrapper.

`python scripts/reproduce.py audit` completed both full frozen generation experiments. The chart audit passed structural constraints, ordered difficulty response and measured runtime gates. Its mean note rates matched the saved reference values at every tested difficulty:

| Difficulty | Mean note events per second |
|---|---:|
| 1 | 1.806640625 |
| 5 | 5.074869792 |
| 10 | 8.131510417 |

The music audit passed all twelve conditions and generated 1,088 bars. It preserved all 11,227 chart anchors and produced 9,258 accompaniment events, matching the reference totals. The regenerated preview had zero clipped PCM samples and zero truncated voice samples. Timing throughput is specific to the verification machine.

These checks used the packaged frozen weights. No new training run or full transcription extraction was performed during package verification. Source-data and extraction preflight checks are described in the [source preparation guide](source_preparation.md).
