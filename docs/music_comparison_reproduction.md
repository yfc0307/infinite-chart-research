# Reproducing the music comparisons

This guide documents the archived seed set 20261211, 114514 and 1919810. The [current reproduction guide](seed67_reproduction.md) covers seeds 67, 114514 and 1919810. The commands below preserve the earlier experiment and its recorded identities.

The [results guide](comparison_results.md) describes the completed prediction and rules-only comparisons. The packaged chart generator and role-conditioned music model remain unchanged. The six role-free Transformer checkpoints and four fitted empirical checkpoints are stored in `experiments/music_comparisons`. They are selected comparison artifacts and are not activated by the player.

## Replay the recorded statistics

The following commands require the installed research environment but no source songs, transcription caches or GPU:

```bash
python scripts/replay_music_comparisons.py verify
python scripts/replay_music_comparisons.py summarize --split val
python scripts/replay_music_comparisons.py summarize --split test
```

Verification checks every packaged comparison file, checkpoint and evaluation source against `experiments/music_comparisons/package_provenance.json`. The wrapper also checks the original frozen-selection identities recorded by the predictions. Summary replay recomputes micro metrics, training-seed means and standard deviations, and all 2,000 paired song-bootstrap draws. It checks the resulting values against the recorded analysis and writes to `reproduced/music_comparisons`.

Replay uses saved per-song prediction statistics. It performs no model inference or training. The [independent audit](../experiments/music_comparisons/independent_audit.json) provides a separate numerical verification of the reported comparisons.

Local paths in three original protocol or report files are normalized in the package. The provenance file records both original and packaged hashes and the changed fields. Test logs retain their initial failures and successful environment-enabled retry, with local path prefixes removed. The original experiment's source checks remain unchanged. The normalized records should not be supplied to those checks as if they were the original frozen files.

## Train fresh comparisons

Prepare the same source cohort following the [source preparation guide](source_preparation.md). Rebuilt manifests have new identities, so use a new experiment directory and new checkpoints. The following example assumes the prepared music data are in `prepared/music_data`:

```bash
python -m infinite_chart.conditioning_comparison freeze --data prepared/music_data --output reproduced/fresh_music_comparisons
python -m infinite_chart.music_comparison_analysis freeze --root reproduced/fresh_music_comparisons
python -m infinite_chart.conditioning_comparison suite --data prepared/music_data --protocol reproduced/fresh_music_comparisons/protocol.json --output reproduced/fresh_music_comparisons --device auto
python -m infinite_chart.empirical_music --data prepared/music_data --output reproduced/fresh_music_comparisons/empirical_verified
python -m infinite_chart.calibrate_empirical_music --data prepared/music_data --empirical reproduced/fresh_music_comparisons/empirical_verified/chart_structure.pt --output reproduced/fresh_music_comparisons/empirical_verified
python scripts/evaluate_fresh_empirical.py freeze --root reproduced/fresh_music_comparisons --data prepared/music_data
```

The neural suite trains both input conditions using seeds 20261211, 114514 and 1919810 with equal weight in the reported means. It selects checkpoints by validation loss. Empirical smoothing and count calibration also use validation only. Both neural conditions omit transcription-derived roles. The chart-structure condition receives masks and hold durations. The history condition retains previous music but removes those explicit fields.

Evaluate each freshly trained neural checkpoint with its own protocol and prepared dataset. This example evaluates one selected run:

```bash
python -m infinite_chart.conditioning_comparison evaluate --data prepared/music_data --protocol reproduced/fresh_music_comparisons/protocol.json --checkpoint reproduced/fresh_music_comparisons/chart_structure_seed20261211/best.pt --split val --output reproduced/fresh_music_comparisons/chart_structure_seed20261211/val_fresh.json
python -m infinite_chart.conditioning_comparison evaluate --data prepared/music_data --protocol reproduced/fresh_music_comparisons/protocol.json --checkpoint reproduced/fresh_music_comparisons/chart_structure_seed20261211/best.pt --split test --allow-test --output reproduced/fresh_music_comparisons/chart_structure_seed20261211/test_fresh.json
```

Repeat these two commands for `chart_structure` and `music_history` at each of the three seeds. Complete all validation-based choices before evaluating test predictions. Each output includes the per-song sufficient statistics and checkpoint, data and protocol hashes.

Evaluate the three primary empirical references through the same prediction evaluator:

```bash
python scripts/evaluate_fresh_empirical.py evaluate --root reproduced/fresh_music_comparisons --data prepared/music_data --split val
python scripts/evaluate_fresh_empirical.py evaluate --root reproduced/fresh_music_comparisons --data prepared/music_data --split test --allow-test
```

This repository-only wrapper freezes and verifies the newly fitted checkpoint, dataset and source identities. It evaluates the marginal, chart-structure and calibrated chart-structure references. It excludes the packaged role-conditioned music model, whose stored dataset hash does not match a rebuilt manifest. These fresh outputs are a new experiment and do not overwrite the recorded results.

## Complete evaluation on matching original data

The complete runner includes the role-conditioned music model. It requires the exact prepared-data identity stored by that checkpoint. A user with that original dataset can first run the training and fitting steps above using its data directory, then use the complete selection and evaluation sequence:

```bash
python -m infinite_chart.evaluate_music_comparisons freeze --root reproduced/fresh_music_comparisons --data /path/to/matching-original-music-data --historical artifacts/music_training/deployed/music_transformer_seed20261211.pt
python -m infinite_chart.evaluate_music_comparisons evaluate --root reproduced/fresh_music_comparisons --data /path/to/matching-original-music-data --split val
python -m infinite_chart.evaluate_music_comparisons evaluate --root reproduced/fresh_music_comparisons --data /path/to/matching-original-music-data --split test
python -m infinite_chart.music_comparison_analysis summarize --root reproduced/fresh_music_comparisons --split val
python -m infinite_chart.music_comparison_analysis summarize --root reproduced/fresh_music_comparisons --split test
```

This sequence freezes all eleven selected predictors before test evaluation. Supplying a rebuilt manifest with the packaged role-conditioned checkpoint will fail the identity check. The fresh per-run route above supports rebuilt data without altering that check.

## Rules-only component comparison

This generation comparison uses the packaged local-player checkpoints and needs no source corpus:

```bash
python -m infinite_chart.compare_rules_only --chart-checkpoint artifacts/chart_training/deployed/chart_transformer_seed20261211_v2.pt --music-checkpoint artifacts/music_training/deployed/music_transformer_seed20261211.pt --output reproduced/rules_only_comparison
python -m infinite_chart.preview_server --directory reproduced/rules_only_comparison --port 8767
```

The command generates three primary 64-bar pairs and a Stamina boundary pair. Both arms share the chart, arrangement rules, style plan, timing adapter and renderer. The rules-only music provider makes no model calls. Local outputs include the paired listening page and media. The package retains the [protocol and measurements](../experiments/rules_only_comparison/report.json) without redistributing generated audio.
