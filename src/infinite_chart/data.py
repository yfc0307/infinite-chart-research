"""Read-only TSFM audit and training-only chart statistics for Infinite-Chart."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def validate_split_integrity(charts: list[dict], recordings: list[dict], split_manifest: dict) -> None:
    """Reject duplicate identities, missing recordings and cross-split song leakage."""
    if len({c['chart_id'] for c in charts}) != len(charts):
        raise ValueError('Duplicate chart identity')
    if len({r['recording_id'] for r in recordings}) != len(recordings):
        raise ValueError('Duplicate audio identity')
    rec_by_id = {r['recording_id']: r for r in recordings}
    groups = {g['split_group_id']: g for g in split_manifest['groups']}
    if len(groups) != len(split_manifest['groups']):
        raise ValueError('Duplicate song identity in split manifest')
    song_splits: dict[str, str] = {}
    for item in [*recordings, *charts]:
        song = item['split_group_id']
        split = item['split']
        if split not in ('train', 'val', 'test'):
            raise ValueError(f'Unknown split {split}')
        if song in song_splits and song_splits[song] != split:
            raise ValueError(f'Song crosses splits: {song}')
        song_splits[song] = split
        if song not in groups or groups[song]['split'] != split:
            raise ValueError(f'Split manifest mismatch: {song}')
        if item['recording_id'] not in groups[song]['recording_ids']:
            raise ValueError(f'Audio absent from its song: {item["recording_id"]}')
    for chart in charts:
        rec = rec_by_id.get(chart['recording_id'])
        if rec is None:
            raise ValueError(f'Missing audio record: {chart["recording_id"]}')
        if (chart['split'], chart['split_group_id']) != (rec['split'], rec['split_group_id']):
            raise ValueError(f'Chart/audio partition mismatch: {chart["chart_id"]}')
        if chart['chart_id'] not in rec['chart_ids']:
            raise ValueError(f'Chart absent from audio inventory: {chart["chart_id"]}')
    chart_ids = {c['chart_id'] for c in charts}
    if set().union(*(set(r['chart_ids']) for r in recordings)) != chart_ids:
        raise ValueError('Chart and audio inventories differ')


def validate_notes(notes: np.ndarray) -> None:
    if notes.ndim != 2 or notes.shape[1] != 4 or not len(notes) or not np.isfinite(notes).all():
        raise ValueError('Chart notes must be a nonempty finite [N,4] array')
    starts, ends, lanes, kinds = notes.T
    if (np.diff(starts) < 0).any():
        raise ValueError('Chart onsets are unordered')
    if not np.isin(lanes, [0, 1, 2, 3]).all() or not np.isin(kinds, [0, 1]).all():
        raise ValueError('Chart lane/type is invalid')
    if ((kinds == 1) & (ends <= starts)).any() or ((kinds == 0) & (ends != -1)).any():
        raise ValueError('Chart hold/tap duration is invalid')
    for lane in range(4):
        events = notes[lanes == lane]
        if len(events) > 1:
            occupied_until = np.where(events[:-1, 3] == 1, events[:-1, 1], events[:-1, 0])
            if (events[1:, 0] < occupied_until).any() or (np.diff(events[:, 0]) <= 0).any():
                raise ValueError(f'Overlapping chart notes in lane {lane}')


def canonical_notes_hash(notes: np.ndarray) -> str:
    rows = sorted((float(n[0]), float(n[1]), int(n[2]), int(n[3])) for n in notes)
    return hashlib.sha256(json.dumps(rows, separators=(',', ':')).encode()).hexdigest()


def chart_statistics(notes: np.ndarray, timing: np.ndarray, audio_duration: float) -> dict:
    validate_notes(notes)
    if not np.isfinite(audio_duration) or audio_duration <= 0:
        raise ValueError('Invalid audio duration')
    if (timing.ndim != 2 or timing.shape[1] < 3 or not len(timing)
            or not np.isfinite(timing).all() or (timing[:, 1] <= 0).any()
            or (np.diff(timing[:, 0]) <= 0).any()):
        raise ValueError('Invalid reference timing')
    onsets, chord_sizes = np.unique(notes[:, 0], return_counts=True)
    timing_ids = np.maximum(0, np.searchsorted(timing[:, 0], notes[:, 0], side='right') - 1)
    # Measure distance without quantizing or rewriting source events.
    local_beats = (notes[:, 0] - timing[timing_ids, 0]) / timing[timing_ids, 1]
    nearest_sixteenth_error = np.abs(local_beats - np.round(local_beats * 4) / 4)
    return {
        'n_notes': len(notes), 'n_holds': int(np.sum(notes[:, 3] == 1)),
        'note_rate_hz': len(notes) / audio_duration,
        'audio_duration_seconds': audio_duration,
        'lane_counts': np.bincount(notes[:, 2].astype(int), minlength=4).tolist(),
        'chord_onset_fraction': float(np.mean(chord_sizes > 1)),
        'maximum_chord_size': int(chord_sizes.max()),
        'sixteenth_grid_error_beats_p95': float(np.quantile(nearest_sixteenth_error, .95)),
        'distinct_beat_lengths': int(len(np.unique(np.round(timing[:, 1], 6)))),
        'non_four_meter': bool(np.any(timing[:, 2] != 4)),
    }


def training_profile(chart_rows: Iterable[dict]) -> dict:
    """Fit only from train rows, regardless of the order or values in other splits."""
    rows = [r for r in chart_rows if r['split'] == 'train']
    if not rows:
        raise ValueError('A training profile needs at least one training chart')
    counts = np.sum([r['statistics']['lane_counts'] for r in rows], axis=0, dtype=np.int64)
    n_notes = sum(r['statistics']['n_notes'] for r in rows)
    rates = np.asarray([r['statistics']['note_rate_hz'] for r in rows])
    if n_notes <= 0 or int(counts.sum()) != n_notes:
        raise ValueError('Training lane counts do not match note counts')
    return {
        'charts': len(rows), 'songs': len({r['song_id'] for r in rows}),
        'audio_files': len({r['recording_id'] for r in rows}),
        'note_rate_hz': {f'p{p}': float(np.percentile(rates, p)) for p in (10, 50, 90)},
        'hold_ratio': sum(r['statistics']['n_holds'] for r in rows) / n_notes,
        'lane_probabilities': (counts / n_notes).tolist(),
        'mean_chord_onset_fraction': float(np.mean([r['statistics']['chord_onset_fraction'] for r in rows])),
        'mean_sixteenth_grid_error_beats_p95': float(np.mean([r['statistics']['sixteenth_grid_error_beats_p95'] for r in rows])),
        'aggregation': 'Rate percentiles and chord statistics weight training charts equally. Hold and lane proportions pool training notes.',
        'note_rate_definition': 'Note onsets divided by associated full audio duration in seconds',
        'n_notes': n_notes,
    }


def _validate_amt(events: np.ndarray, duration: float) -> None:
    if (events.ndim != 2 or events.shape[1] != 5 or not np.isfinite(events).all()
            or not np.isfinite(duration) or duration <= 0):
        raise ValueError('Malformed transcription cache')
    if len(events):
        onset, length, pitch, program, drum = events.T
        if ((onset < 0).any() or (onset >= duration).any() or (length < 0).any()
                or (onset + length > duration + 1e-4).any()):
            raise ValueError('Transcription time outside recording')
        if ((pitch < 0).any() or (pitch > 127).any() or (pitch != np.floor(pitch)).any()
                or (program < 0).any() or (program > 128).any() or (program != np.floor(program)).any()
                or not np.isin(drum, [0, 1]).all()):
            raise ValueError('Transcription pitch/program/drum value is invalid')


def audit_tsfm(tsfm_root: Path, output: Path) -> dict:
    root = tsfm_root.resolve()
    output = output.resolve()
    paths = {name: root / 'artifacts/processed' / name for name in ('charts.jsonl', 'recordings.jsonl', 'split_manifest.json')}
    charts = read_jsonl(paths['charts.jsonl'])
    recordings = read_jsonl(paths['recordings.jsonl'])
    splits = json.loads(paths['split_manifest.json'].read_text(encoding='utf-8'))
    validate_split_integrity(charts, recordings, splits)
    rec_by_id = {r['recording_id']: r for r in recordings}
    chart_rows = []
    for chart in charts:
        cache = root / 'artifacts/processed/charts' / (chart['chart_id'] + '.npz')
        source = Path(chart['chart_path'])
        if not source.is_file() or file_sha256(source) != chart['chart_sha256']:
            raise ValueError(f'Source chart missing or changed: {chart["chart_id"]}')
        with np.load(cache, allow_pickle=False) as data:
            notes, timing = data['notes'], data['timing_points']
            for name in data.files:
                if not np.isfinite(data[name]).all():
                    raise ValueError(f'Nonfinite chart cache: {chart["chart_id"]}/{name}')
            if len(notes) != chart['n_notes'] or canonical_notes_hash(notes) != chart['content_sha256']:
                raise ValueError(f'Note-content mismatch: {chart["chart_id"]}')
            stats = chart_statistics(notes, timing, float(rec_by_id[chart['recording_id']]['duration_seconds']))
            if len(data['bar_offsets']) != chart['n_bars'] + 1:
                raise ValueError(f'Bar count mismatch: {chart["chart_id"]}')
        chart_rows.append({
            'chart_id': chart['chart_id'], 'recording_id': chart['recording_id'],
            'song_id': chart['split_group_id'], 'split': chart['split'],
            'beatmap_id': chart['metadata']['beatmap_id'], 'star_rating': chart['sr'],
            'cache_path': str(cache), 'cache_sha256': file_sha256(cache),
            'source_chart_path': str(source), 'source_chart_sha256': chart['chart_sha256'],
            'statistics': stats,
        })
    recording_rows = []
    amt_notes = 0
    for rec in recordings:
        audio = Path(rec['audio_path'])
        if not audio.is_file():
            raise ValueError(f'Source audio missing: {rec["recording_id"]}')
        mert = root / 'artifacts/audio/mert-v1-95m' / (rec['recording_id'] + '.npz')
        score = root / 'four_view/artifacts/views_recovery_v2/scores' / (rec['recording_id'] + '.npz')
        with np.load(mert, allow_pickle=False) as data:
            meta = json.loads(str(data['metadata'].item()))
            features, times = data['features'], data['times']
            if (features.ndim != 2 or features.shape != (len(times), 768) or not np.isfinite(features).all()
                    or not np.isfinite(times).all() or (np.diff(times) <= 0).any()):
                raise ValueError(f'Acoustic cache is invalid: {rec["recording_id"]}')
            if meta['audio_sha256'] != rec['audio_sha256'] or meta['recording_id'] != rec['recording_id']:
                raise ValueError(f'Acoustic cache identity mismatch: {rec["recording_id"]}')
        with np.load(score, allow_pickle=False) as data:
            meta = json.loads(str(data['metadata'].item()))
            _validate_amt(data['note_events'], float(data['duration']))
            if meta['audio_sha256'] != rec['audio_sha256'] or meta.get('status') != 'ok':
                raise ValueError(f'Transcription identity/status mismatch: {rec["recording_id"]}')
            n_estimates = len(data['note_events'])
            amt_notes += n_estimates
        recording_rows.append({
            'recording_id': rec['recording_id'], 'song_id': rec['split_group_id'], 'split': rec['split'],
            'audio_path': str(audio), 'recorded_audio_sha256': rec['audio_sha256'],
            'audio_bytes': audio.stat().st_size,
            'audio_hash_check': 'Recorded manifest hash only. Raw audio was checked for existence, not rehashed.',
            'acoustic_cache_path': str(mert), 'acoustic_cache_sha256': file_sha256(mert),
            'transcription_cache_path': str(score), 'transcription_cache_sha256': file_sha256(score),
            'estimated_music_notes': n_estimates,
        })
    profile = {
        'schema_version': 1, 'project': 'Infinite-Chart',
        'source': str(root), 'profile_fit_split': 'train', 'train': training_profile(chart_rows),
        'usage': 'Heuristic generator calibration. No learned chart or music model has been trained.',
        'difficulty_semantics': 'Source star ratings describe ranked charts. Generated intensity is not a calibrated osu!mania star rating.',
        'role_labels': 'No chart-note musical-role labels exist. Transcription pitch/program/drum estimates are unaligned pseudo-labels.',
        'timing_policy': 'Source timestamps remain unchanged. A future fixed-grid training conversion needs a measured quantization policy.',
        'source_counts': {s: {
            'charts': sum(c['split'] == s for c in charts),
            'audio_files': sum(r['split'] == s for r in recordings),
            'songs': len({r['split_group_id'] for r in recordings if r['split'] == s}),
        } for s in ('train', 'val', 'test')},
    }
    manifest = {
        'schema_version': 1, 'project': 'Infinite-Chart', 'status': 'passed',
        'read_only_source_audit': True, 'copied_raw_audio': False, 'copied_raw_charts': False,
        'split_seed': splits['seed'], 'source_counts': profile['source_counts'],
        'source_manifest_hashes': {str(path): file_sha256(path) for path in paths.values()},
        'source_code_hashes': {str(root / name): file_sha256(root / name) for name in (
            'src/music_chart/osu.py', 'src/music_chart/preprocess.py', 'four_view/fourview/amt.py')},
        'label_availability': {
            'chart_note_roles': False, 'loop_sections': False, 'musical_keys': False,
            'transcription': 'MuScriptor estimates. No validated chart-to-instrument alignment.',
            'existing_validation_and_test': 'Already inspected in TSFM research. Preserve split membership and report reuse.',
        },
        'verified_chart_caches': len(chart_rows), 'verified_source_chart_hashes': len(chart_rows),
        'verified_acoustic_caches': len(recording_rows), 'verified_transcription_caches': len(recording_rows),
        'transcribed_music_notes': amt_notes,
        'chart_index': 'chart_index.jsonl', 'recording_index': 'recording_index.jsonl',
        'source_audio_hashes_recomputed': False,
        'notes': 'No original source assets or caches were changed. Training-profile fitting uses train charts only.',
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(profile, indent=2) + '\n', encoding='utf-8')
    for name, rows in [('chart_index.jsonl', chart_rows), ('recording_index.jsonl', recording_rows)]:
        target = output.parent / name
        target.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
    manifest['output_hashes'] = {p.name: file_sha256(p) for p in [output, output.parent / 'chart_index.jsonl', output.parent / 'recording_index.jsonl']}
    (output.parent / 'source_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tsfm-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('data/tsfm_profile.json'))
    args = parser.parse_args()
    report = audit_tsfm(args.tsfm_root, args.output)
    print(json.dumps({k: report[k] for k in ('status', 'source_counts', 'verified_chart_caches', 'verified_acoustic_caches', 'verified_transcription_caches', 'transcribed_music_notes')}, indent=2))


if __name__ == '__main__':
    main()
