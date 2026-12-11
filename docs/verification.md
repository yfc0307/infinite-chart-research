# Package verification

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

These checks used the released frozen weights. No new training run or full transcription extraction was performed during package verification. Source-data and extraction preflight checks are described in the [source preparation guide](source_preparation.md).
