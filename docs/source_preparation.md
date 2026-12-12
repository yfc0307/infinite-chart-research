# Preparing external training inputs

Frozen generation checks use the bundled chart and music models. Retraining requires the ranked charts and their associated audio, plus music transcription estimates. Source files are read without modification. Prepared targets are written to a new directory.

## Ranked charts

The [collection guide](data_collection.md) documents the exact search, acquisition checks, eligibility rules and retained cohort. The [portable audit](../experiments/collection_provenance.json) verifies its correspondence with the packaged Beatmap IDs.

Obtain and extract the maps listed in `data/beatmap_ids.txt`, retaining their audio files. The detailed inventory in `data/ranked_charts.jsonl` records source hashes, original ranked timing references, song identities and the fixed train, validation and test assignments. The source corpus has 1,067 charts, 794 audio files and 780 songs. The split seed is 20261202. The legacy `family_` prefix in an identity denotes a song.

Install FFmpeg and ffprobe on `PATH`. From the repository root:

```sh
python scripts/prepare_sources.py --source /path/to/extracted/maps --output prepared_chart
```

This checks the supplied chart and audio bytes, parses native four-key maps, builds bar caches using the packaged timing reference and quantizes chart training segments. It also fits the generation profile using training charts only. Updated downloads can differ from the original source files. Changed identities are reported and rejected.

An existing cache tree can be used instead:

```sh
python scripts/prepare_sources.py --tsfm-root /path/to/source/tree --output prepared_chart
```

That tree must contain `artifacts/processed/charts.jsonl`, `recordings.jsonl`, `split_manifest.json` and chart NPZ files. Relative chart-cache paths are resolved against `artifacts/processed`. This route verifies note contents and packaged metadata. It does not rehash source audio. Add `--check-only` to inspect the inputs without creating outputs.

## Music transcriptions

The score-only adapter uses MuScriptor medium with the original primary extraction and failure-recovery rules. No acoustic embeddings or hidden states are required for this generation study. Install the optional adapter dependencies in the research environment:

```sh
python -m pip install -r requirements-transcription.txt
git clone https://github.com/muscriptor/muscriptor.git external/muscriptor
git -C external/muscriptor checkout 2d8f3289cd65b743fb2aee9ce78131214a744ca4
python -c "open('external/muscriptor/SOURCE_COMMIT', 'w', encoding='utf-8').write('2d8f3289cd65b743fb2aee9ce78131214a744ca4')"
```

Obtain `model.safetensors` and `config.json` from [MuScriptor/muscriptor-medium](https://huggingface.co/MuScriptor/muscriptor-medium/tree/f32236969308476e01fd3aae67357de5feb05a2d), revision `f32236969308476e01fd3aae67357de5feb05a2d`. Keep both files in `external/muscriptor-medium/`. Access and upstream model terms are handled through the model provider. The adapter checks the pinned weights and configuration before use. Installing the full upstream application is unnecessary.

Check the local source, dependencies and model files without loading the model:

```sh
python scripts/extract_transcriptions.py --recordings prepared_chart/sources/artifacts/processed/recordings.jsonl --muscriptor-source external/muscriptor --weights external/muscriptor-medium/model.safetensors --check-only
```

Run extraction with a CUDA-capable PyTorch installation:

```sh
python scripts/extract_transcriptions.py --recordings prepared_chart/sources/artifacts/processed/recordings.jsonl --muscriptor-source external/muscriptor --weights external/muscriptor-medium/model.safetensors --output reproduced/transcriptions --device cuda
```

`--device cpu` is supported and can be slow. `--limit 1` provides a short extraction trial. Repeating the same command resumes compatible completed caches. The process returns a nonzero exit code if selected recordings remain incomplete. Progress and failures are saved in `status.json`, and successful note arrays are in `scores/`.

Primary extraction uses five-second windows, greedy decoding, forced tie preludes, batch size one and strict end-of-sequence checks. Missing-end-of-sequence failures retry with monotone, nonduplicate token constraints at 4,000 and then 8,000 tokens. Note-validation failures retain the primary decoder and permit a bounded removal of negative-duration pairs. Recovery traces retain the original pairs and interventions. Accepted onset times are not moved to chart beats. The wrapper records new extraction fingerprints and does not assert byte-identical reproduction of historical caches.

## Prepare paired targets

After all required scores are complete, build the final training inputs in another new directory:

```sh
python scripts/prepare_sources.py --tsfm-root prepared_chart/sources --score-dir reproduced/transcriptions/scores --output prepared
```

Existing score caches may be supplied directly with `--score-dir`. Each file is named `<recording_id>.npz` and contains `note_events`, a finite float array with columns onset seconds, duration seconds, MIDI pitch, General MIDI program and percussion flag. Program 128 denotes percussion. The file also contains scalar `duration` and JSON scalar `metadata` with `status: "ok"`, the source `audio_sha256` and the recording identity. The wrapper checks these fields and records each cache hash.

The output directory contains:

- `chart_data/`: fixed-grid chart targets and dataset manifest
- `music_data/`: chart-conditioned music targets, association audit and manifest
- `recording_index.jsonl`: verified transcription paths and hashes
- `tsfm_profile.json`: training-only chart statistics
- `sources/artifacts/processed/`: metadata connecting source identities to chart caches
- `preparation.json`: counts, splits and preparation hashes

Source paths and software hashes are recorded in each newly prepared manifest. These change its identity across machines. Training and evaluation retain strict checkpoint-to-manifest matching. Evaluate newly trained checkpoints with their own prepared datasets. The bundled frozen models remain available for autonomous generation checks without the source corpus.
