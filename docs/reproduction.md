# Reproduction

Run commands from the repository root. Original songs, chart files and transcription caches are supplied separately. Included checkpoints and the frozen generation audits run on CPU.

## Environment

Use Python 3.10 or 3.11 and create a virtual environment. On Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,ml]"
```

On Linux or macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,ml]"
```

The recorded environment uses Python 3.10.20, NumPy 1.26.4 and PyTorch 2.11.0+cu128. `requirements-reference.txt` records the package versions. Install the appropriate PyTorch build for the available hardware before GPU training. CPU inference needs no CUDA installation. Floating-point kernels and hardware can change sampled outputs and numerical results.

## Verify files and inspect recorded results

```bash
python scripts/reproduce.py verify
python scripts/reproduce.py summarize
```

Verification checks the selected checkpoint hashes, normalized reference-file hashes, corpus identities, song-disjoint assignments, validation-selected epochs and reference generation totals. It also checks chart F1 against saved precision and recall, and music F1 against saved event counts.

The summary command writes `reproduced/prediction_results.csv` and `reproduced/prediction_results.md`. It reconstructs the table from saved reports. It does not rerun model prediction or recreate a missing source dataset.

## Music input and architecture comparisons

The [comparison reproduction guide](music_comparison_reproduction.md) covers the fitted empirical references, three-seed input comparison and rules-only component comparison. Saved-result replay verifies packaged files and recomputes the recorded metrics and song-bootstrap intervals without source data. Fresh training and prediction use separate commands and new output directories.

The [matched LSTM guide](lstm_reproduction.md) covers the recurrent baseline, confidence-interval replay and explicit process cleanup. It retains the recorded experiments and packaged local-player checkpoints.

## Frozen generation experiments

```bash
python scripts/reproduce.py audit --quick
python scripts/reproduce.py audit
```

The quick audit generates eight bars with both frozen models and checks structural constraints and symbolic chart-to-music alignment.

The full command runs the recorded chart audit followed by the recorded music audit. Each contains 1,088 learned-generation bars across twelve conditions. The chart audit also runs matched procedural comparators. Outputs include detailed reports and music exports under `reproduced/`. The recorded settings use eight bars per section, seeds 20261211, 114514 and 1919810, and difficulty levels 1, 5 and 10. Additional conditions cover tempo extremes and a 384-bar stream. Runtime checks describe the machine used for the rerun.

## Prepare source data

The [source preparation guide](source_preparation.md) covers source acquisition, cache rebuilding and optional transcription extraction with the recorded primary and recovery rules.

`data/beatmap_ids.txt` lists the 1,067 ranked charts. The packaged metadata fixes chart identities, recording identities, timing references and song assignments. Supply extracted `.osu` files and their associated recordings. The raw-data route uses FFmpeg's `ffprobe` executable to read recording duration.

Check an extracted corpus before writing prepared data:

```bash
python scripts/prepare_sources.py --source /path/to/extracted-ranked-maps --check-only
```

When transcription caches are available, include their directory:

```bash
python scripts/prepare_sources.py --source /path/to/extracted-ranked-maps --score-dir /path/to/transcription-scores --output prepared
```

An existing cache tree can be supplied directly:

```bash
python scripts/prepare_sources.py --tsfm-root /path/to/cache-root --score-dir /path/to/transcription-scores --check-only
python scripts/prepare_sources.py --tsfm-root /path/to/cache-root --score-dir /path/to/transcription-scores --output prepared
```

The cache root contains `artifacts/processed/charts.jsonl`, `recordings.jsonl`, `split_manifest.json` and the chart caches. The preparation wrapper resolves cache paths against this directory and stages new metadata without changing supplied files. Preparation without `--score-dir` creates chart training data only.

Transcription files are named by recording identity, such as `rec_00331b42dae7db28.npz`. They contain `note_events`, `duration` and JSON `metadata`. Note events use five columns: onset seconds, duration seconds, MIDI pitch, program and drum flag. Metadata identifies the recording and source audio SHA-256 and records successful extraction. Program 128 denotes percussion.

Preparation verifies source identities and fixed split membership. It writes `prepared/chart_data`, optional `prepared/music_data`, a recording index, a training-only profile and a preparation report. Rebuilt dataset manifests have new hashes because their provenance includes local paths. The music preparation records and verifies the actual rebuilt chart-manifest hash. Original reference manifests in `experiments/reference` are audit records, not usable datasets without their source arrays.

## Retrain and evaluate

First perform the short training check in a separate output directory:

```bash
python scripts/reproduce.py train --prepared prepared --output runs/smoke --smoke
```

Train both models with the recorded architecture, seed and optimizer settings:

```bash
python scripts/reproduce.py train --prepared prepared --output runs/reproduction
```

Use `--model chart` or `--model music` to run one stage. Use `--device cpu` for CPU training. Add `--dry-run` to inspect the commands. A new output directory is required so a run cannot overwrite existing results.

The full command trains each stage, selects its checkpoint using validation, evaluates the selected checkpoint on test and runs the music conditioning ablation on validation. Smoke runs do not evaluate test. Detailed configurations, epoch histories and checkpoints are written under `runs/reproduction/chart` and `runs/reproduction/music`.

The evaluator requires the same prepared-manifest hash that was used for its checkpoint. Newly trained checkpoints should be paired with their newly prepared data. The packaged frozen checkpoints support the data-free generation audits above. Recomputing their teacher-forced results requires the exact original prepared manifests and arrays.

To audit newly trained models:

```bash
python -m infinite_chart.evaluate_generator --checkpoint runs/reproduction/chart/best.pt --output reproduced/new_chart_generation.json --long-bars 384 --bars-per-section 8
python -m infinite_chart.evaluate_music --checkpoint runs/reproduction/music/best.pt --chart-checkpoint runs/reproduction/chart/best.pt --output reproduced/new_music_generation.json --long-bars 384 --bars-per-section 8
```

## Tests

```bash
python -m pytest -q
node --test tests/frontend_judgement.test.cjs tests/frontend_player_judgement.test.cjs tests/frontend_feedback.test.cjs
```

Node.js is needed only for the JavaScript tests. The Python suite includes local HTTP checks and synthetic training fixtures. It does not require the ranked corpus.

## Included records

- `experiments/reference/chart`: final chart training history, configuration, validation, test, preparation audit and generation results.
- `experiments/reference/music`: final music training history, configuration, validation, test, conditioning ablation, preparation audit and generation results.
- `experiments/package_provenance.json`: original and packaged hashes for normalized reference files and the profile.
- `artifacts/*_training/deployed`: packaged selected checkpoints.
- `data`: Beatmap IDs, chart and recording metadata, fixed song partitions and training-only generator statistics.

The chart training run with superseded boundary handling is excluded. The package contains the final chart run selected at epoch 12 and the music run selected at epoch 20. No new training run is represented by the package preparation.

The [generator seed replication guide](generator_seed_reproduction.md) covers the three-seed chart generator and role-conditioned music Transformer results. It includes saved-statistic replay and matched training commands.
