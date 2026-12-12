# Reproducing the matched LSTM comparison

This guide documents the archived seed set 20261211, 114514 and 1919810. The [current reproduction guide](seed67_reproduction.md) covers seeds 67, 114514 and 1919810. The commands below preserve the earlier experiment and its recorded identities.

The LSTM comparison replaces the temporal Transformer layers while retaining the shared input stem, prediction heads, targets, masks and losses. A parameter-count search selects hidden width 142 for a three-layer unidirectional LSTM. The resulting model has 648,815 parameters, compared with 647,247 for the Transformer. Every 128-frame window starts with zero recurrent state.

The three selected LSTM checkpoints belong to the architecture comparison. The local player uses its packaged chart generator and role-conditioned music model.

## Replay the saved statistics

After installing the research environment, run:

```bash
python scripts/replay_lstm_comparison.py verify
python scripts/replay_lstm_comparison.py summarize --split val
python scripts/replay_lstm_comparison.py summarize --split test
```

The verifier checks the LSTM package and the preserved prior comparison package. It validates checkpoint, source, protocol and prediction-report identities against their original hashes. The summary command reaggregates saved per-song statistics and repeats the recorded paired bootstrap. It reproduces training-seed means and standard deviations, model confidence intervals and paired-contrast confidence intervals. Numerical interval endpoints appear together with their estimates in the generated tables.

Outputs go to `reproduced/lstm_comparison`. This operation needs no source songs, transcription caches, model inference or retraining. The [recorded analysis](../experiments/lstm_comparisons/analysis/test_comparison.md) and [package provenance](../experiments/lstm_comparisons/package_provenance.json) provide the corresponding evidence.

The manuscript and concise result tables display means with sample standard deviations across three training seeds. The replay commands preserve the frozen supporting analysis, including its confidence intervals.

## Process cleanup

The recorded training completed its checkpoint and epoch checks, then its process ended with native Windows status `0xC0000409`. The [process audit](../experiments/lstm_comparisons/process_exit_audit.json) preserves that status. Independent checkpoint checks and validation replay preceded the new test evaluation. The validation and test processes using explicit cleanup exited successfully.

The packaged runner invokes the unchanged LSTM entry point, collects Python objects, synchronizes CUDA and empties its cache when initialized, then collects objects again. CPU and help commands do not initialize CUDA for cleanup. Original exceptions and native failures propagate. Cleanup errors after successful execution also propagate. The frozen `python -m infinite_chart.lstm_music_comparison` entry point remains available.

## Train and evaluate another matched run

Prediction reruns need the prepared music dataset and a compatible complete prior comparison directory. The dataset identity must match the prior predictors. That directory must contain its original protocols, frozen selection and validation/test reports. The packaged normalized records support replay and should not be substituted for original frozen inputs to the strict experiment runner.

The example below assumes the matching dataset is in `prepared/music_data` and a completed compatible prior experiment is in `reproduced/fresh_music_comparisons`. The [music comparison guide](music_comparison_reproduction.md) explains the original-data requirement for the complete prior runner. A rebuilt manifest requires a new compatible reference experiment. Existing checkpoints and prediction reports must not be relabeled with the rebuilt identity.

Freeze the training and analysis plans before the new LSTM test evaluation:

```bash
python scripts/run_lstm_comparison.py freeze --root reproduced/fresh_lstm_comparison --data prepared/music_data --reference reproduced/fresh_music_comparisons
python -m infinite_chart.lstm_comparison_analysis freeze --root reproduced/fresh_lstm_comparison --reference reproduced/fresh_music_comparisons
python scripts/run_lstm_comparison.py suite --root reproduced/fresh_lstm_comparison --data prepared/music_data --device auto
python scripts/run_lstm_comparison.py freeze-selection --root reproduced/fresh_lstm_comparison --data prepared/music_data
```

The suite trains seeds 20261211, 114514 and 1919810 using the matched epoch limit, update limit, batch size, optimizer schedule and validation-selection rule. Explicit chart roles remain zero. Source snapshots and observed numeric dtypes are recorded with the runs. Use a new output directory for each experiment.

After validation-based selection is fixed, evaluate both partitions:

```bash
python scripts/run_lstm_comparison.py evaluate --root reproduced/fresh_lstm_comparison --data prepared/music_data --split val
python scripts/run_lstm_comparison.py evaluate --root reproduced/fresh_lstm_comparison --data prepared/music_data --split test --allow-test
python -m infinite_chart.lstm_comparison_analysis summarize --root reproduced/fresh_lstm_comparison --reference reproduced/fresh_music_comparisons --split val
python -m infinite_chart.lstm_comparison_analysis summarize --root reproduced/fresh_lstm_comparison --reference reproduced/fresh_music_comparisons --split test
```

The explicit `--allow-test` flag is required for test prediction. Original protocol and source checks remain active. Analysis compares matched song sets and target counts before computing the tables. Confidence intervals describe song-sampling uncertainty conditional on the trained models. Training-seed variability is reported separately.
