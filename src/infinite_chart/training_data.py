"""Quantize ranked chart events into audited song-disjoint training segments."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .data import file_sha256, read_jsonl, validate_notes, validate_split_integrity


GRID = 16
MAX_HOLD_STEPS = 8


def _round_grid(value: float) -> int:
    return int(np.floor(value + .5))


def _percentiles(values: list[float]) -> dict:
    if not values:
        return {"count": 0}
    a = np.asarray(values, dtype=np.float64)
    return {"count": len(a), "signed_mean_ms": float(a.mean()),
            "signed_p05_ms": float(np.quantile(a, .05)),
            "signed_p95_ms": float(np.quantile(a, .95)),
            "absolute_median_ms": float(np.median(np.abs(a))),
            "absolute_p95_ms": float(np.quantile(np.abs(a), .95)),
            "absolute_p99_ms": float(np.quantile(np.abs(a), .99)),
            "absolute_maximum_ms": float(np.max(np.abs(a))),
            "absolute_over_10ms": int(np.count_nonzero(np.abs(a) > 10))}


def _runs(good: np.ndarray, bounds: np.ndarray, beat_ms: np.ndarray) -> list[tuple[int, int]]:
    runs = []
    start = None
    for i in range(len(good)):
        continues = (i > 0 and good[i - 1]
                     and abs(bounds[i, 0] - bounds[i - 1, 1]) < 1e-4
                     and np.isclose(beat_ms[i], beat_ms[i - 1], rtol=1e-9, atol=1e-6))
        if start is not None and (not good[i] or not continues):
            runs.append((start, i))
            start = None
        if good[i] and start is None:
            start = i
    if start is not None:
        runs.append((start, len(good)))
    return runs


def quantize_chart(notes: np.ndarray, bounds: np.ndarray, timing: np.ndarray,
                   features: np.ndarray) -> tuple[list[dict], dict]:
    """Return full 4/4 constant-tempo runs and explicit quantization accounting.

    Array durations describe hold starts only. No onset is merged with another.
    Complete bars implicated in conflicts are excluded, splitting the sequence.
    """
    validate_notes(notes)
    if (bounds.ndim != 2 or bounds.shape[1] != 2 or not len(bounds)
            or not np.isfinite(bounds).all() or np.any(bounds[:, 1] <= bounds[:, 0])
            or np.any(np.diff(bounds[:, 0]) <= 0)):
        raise ValueError("Invalid source bar boundaries")
    if (features.ndim != 2 or features.shape[0] != len(bounds) or features.shape[1] < 5
            or not np.isfinite(features).all()):
        raise ValueError("Invalid source bar features")
    if (timing.ndim != 2 or timing.shape[1] < 3 or not len(timing)
            or not np.isfinite(timing).all() or np.any(timing[:, 1] <= 0)
            or np.any(np.diff(timing[:, 0]) <= 0)):
        raise ValueError("Invalid reference timing")
    timing_indices = np.maximum(0, np.searchsorted(timing[:, 0], bounds[:, 0] + 1e-5, side="right") - 1)
    beat_ms = timing[timing_indices, 1]
    full = (np.isclose(features[:, 0], 1) & np.isclose(features[:, 3], 1, atol=1e-5)
            & (features[:, 4] == 0) & (timing[timing_indices, 2] == 4)
            & np.isclose(bounds[:, 1] - bounds[:, 0], 4 * beat_ms, atol=1e-4, rtol=1e-8))
    internal_changes = np.asarray([
        np.any((timing[:, 0] > start + 1e-5) & (timing[:, 0] < end - 1e-5))
        for start, end in bounds
    ])
    full &= ~internal_changes
    good = full.copy()
    initial_runs = _runs(full, bounds, beat_ms)
    run_for_bar = np.full(len(bounds), -1, np.int64)
    for number, (a, b) in enumerate(initial_runs):
        run_for_bar[a:b] = number
    origins = np.searchsorted(bounds[:, 0], notes[:, 0], side="right") - 1
    if np.any(origins < 0) or np.any(notes[:, 0] >= bounds[origins, 1] + 1e-5):
        raise ValueError("Source note is outside the cached bar coverage")

    reasons: Counter = Counter()
    rejection_by_bar: dict[int, set[str]] = {}

    def reject(bar_ids, reason):
        for bar in bar_ids:
            bar = int(bar)
            if 0 <= bar < len(good) and full[bar]:
                rejection_by_bar.setdefault(bar, set()).add(reason)
                good[bar] = False

    # A segment must not start in a source hold whose onset was excluded.
    holds = notes[notes[:, 3] == 1]
    for a, b in initial_runs:
        active = holds[(holds[:, 0] < bounds[a, 0] - 1e-5) & (holds[:, 1] > bounds[a, 0] + 1e-5)]
        for hold in active:
            affected = range(a, min(b, int(np.searchsorted(bounds[:, 0], hold[1], side="left"))))
            reject(affected, "incoming_hold_from_excluded_region")

    records = []
    onset_errors, release_errors, encoded_release_errors = [], [], []
    for source_index, (note, origin) in enumerate(zip(notes, origins)):
        origin = int(origin)
        if not full[origin]:
            reasons["notes_in_unsupported_bars"] += 1
            continue
        start_ms, end_ms, lane_value, kind = note
        lane = int(lane_value)
        run_a, run_b = initial_runs[run_for_bar[origin]]
        step_ms = beat_ms[origin] / 4
        local_step = _round_grid((start_ms - bounds[origin, 0]) / step_ms)
        q = origin * GRID + local_step
        destination = q // GRID
        quantized_ms = bounds[origin, 0] + local_step * step_ms
        onset_errors.append(float(quantized_ms - start_ms))
        if not run_a <= destination < run_b:
            reasons["onsets_requiring_unavailable_boundary_carry"] += 1
            reject([origin], "unavailable_boundary_carry")
            continue
        carried = destination != origin
        if carried:
            reasons["onsets_carried_to_next_bar"] += 1
        duration = 0
        clipped = False
        raised = False
        release_error = None
        if kind:
            if end_ms > bounds[run_b - 1, 1] + 1e-5:
                reasons["holds_crossing_unsupported_or_tempo_boundary"] += 1
                reject([destination], "hold_crosses_segment_boundary")
                continue
            q_end = origin * GRID + _round_grid((end_ms - bounds[origin, 0]) / step_ms)
            release_error = float(bounds[origin, 0] + (q_end - origin * GRID) * step_ms - end_ms)
            release_errors.append(release_error)
            raw_duration = q_end - q
            duration = max(1, min(MAX_HOLD_STEPS, raw_duration))
            clipped, raised = raw_duration > MAX_HOLD_STEPS, raw_duration < 1
            reasons["hold_durations_capped_before_bar_filter"] += int(clipped)
            reasons["hold_durations_raised_before_bar_filter"] += int(raised)
            if q + duration > run_b * GRID:
                reject([destination], "minimum_hold_crosses_segment_boundary")
                reasons["minimum_holds_crossing_segment_boundary"] += 1
                continue
        records.append({"source_index": source_index, "origin": origin, "bar": destination,
                        "q": q, "duration": duration, "lane": lane,
                        "hold_capped": clipped, "hold_raised": raised,
                        "onset_error_ms": float(quantized_ms - start_ms),
                        "release_error_ms": release_error,
                        "encoded_release_error_ms": float(quantized_ms + duration * step_ms - end_ms) if kind else None})

    # Reject collisions before building masks. Bitwise OR must never merge notes.
    previous = [None] * 4
    for record in sorted(records, key=lambda r: (r["q"], r["lane"], r["source_index"])):
        lane = record["lane"]
        prior = previous[lane]
        if prior is not None and prior["q"] == record["q"]:
            reasons["quantized_same_lane_collision_pairs"] += 1
            reject([prior["bar"], record["bar"]], "quantized_same_lane_collision")
        elif prior is not None and prior["q"] + prior["duration"] > record["q"]:
            reasons["quantized_hold_overlap_pairs"] += 1
            reject([prior["bar"], record["bar"]], "quantized_hold_overlap")
        if prior is None or record["q"] + record["duration"] >= prior["q"] + prior["duration"]:
            previous[lane] = record

    # Do not leave an encoded hold cut in half by a rejected bar. A carried
    # onset belongs to its quantized destination, so dropping an adjacent bar
    # must not recursively discard a chain of otherwise valid boundary notes.
    changed = True
    while changed:
        before = int(good.sum())
        for r in records:
            if not r["duration"]:
                continue
            end_bar = (r["q"] + max(1, r["duration"]) - 1) // GRID
            touched = set(range(r["bar"], end_bar + 1))
            if any(not good[b] for b in touched):
                reject(touched, "event_crosses_rejected_bar")
        changed = int(good.sum()) != before

    masks = np.zeros(len(bounds) * GRID, np.uint8)
    durations = np.zeros((len(bounds) * GRID, 4), np.uint8)
    kept = []
    for r in records:
        if not good[r["bar"]]:
            continue
        if masks[r["q"]] & (1 << r["lane"]):
            raise RuntimeError("A quantization collision survived bar rejection")
        masks[r["q"]] |= 1 << r["lane"]
        durations[r["q"], r["lane"]] = r["duration"]
        kept.append(r)
        if r["encoded_release_error_ms"] is not None:
            encoded_release_errors.append(r["encoded_release_error_ms"])
    for a, b in _runs(good, bounds, beat_ms):
        if np.any(durations[a * GRID:b * GRID] > MAX_HOLD_STEPS):
            raise RuntimeError("Invalid encoded hold length")
    segments = []
    popcount = np.asarray([i.bit_count() for i in range(16)])
    for a, b in _runs(good, bounds, beat_ms):
        m = masks[a * GRID:b * GRID].copy()
        d = durations[a * GRID:b * GRID].copy()
        bar_masks = m.reshape(-1, GRID)
        note_counts = popcount[bar_masks].sum(axis=1)
        onset_groups = (bar_masks != 0).sum(axis=1)
        chord_groups = (popcount[bar_masks] > 1).sum(axis=1)
        hold_starts = (d > 0).reshape(-1, GRID * 4).sum(axis=1)
        controls = np.column_stack((note_counts / GRID,
                                    chord_groups / np.maximum(1, onset_groups),
                                    hold_starts / np.maximum(1, note_counts))).astype(np.float32)
        segments.append({"source_bar_start": a, "source_bar_end": b,
                         "source_start_ms": float(bounds[a, 0]), "source_end_ms": float(bounds[b - 1, 1]),
                         "bpm": float(60000 / beat_ms[a]),
                         "masks": m, "durations": d,
                         "controls": np.repeat(controls, GRID, axis=0),
                         "phase": np.tile(np.arange(GRID, dtype=np.uint8), b - a)})

    all_reasons = Counter(reason for values in rejection_by_bar.values() for reason in values)
    audit = {"source_bars": len(bounds), "eligible_complete_4_4_bars": int(full.sum()),
             "kept_bars": int(good.sum()), "rejected_eligible_bars": int(full.sum() - good.sum()),
             "unsupported_bars": int((~full).sum()), "source_notes": len(notes), "kept_notes": len(kept),
             "dropped_notes": len(notes) - len(kept), "source_holds": int(np.count_nonzero(notes[:, 3])),
             "kept_holds": sum(r["duration"] > 0 for r in kept),
             "kept_holds_capped_to_two_beats": sum(r["hold_capped"] for r in kept),
             "kept_holds_raised_to_one_step": sum(r["hold_raised"] for r in kept),
             "bar_rejection_reasons": dict(all_reasons), "note_quantization_counts": dict(reasons),
             "segments": len(segments),
             "onset_errors_ms": onset_errors, "release_errors_ms": release_errors,
             "kept_onset_errors_ms": [r["onset_error_ms"] for r in kept],
             "kept_release_errors_ms": [r["release_error_ms"] for r in kept if r["release_error_ms"] is not None],
             "encoded_release_errors_ms": encoded_release_errors}
    return segments, audit


def prepare_data(tsfm_root: Path, output: Path) -> dict:
    root, output = tsfm_root.resolve(), output.resolve()
    source = root / "artifacts/processed"
    if output == source or source in output.parents:
        raise ValueError("Training output must not modify the original processed corpus")
    chart_path, recording_path, split_path = [source / n for n in ("charts.jsonl", "recordings.jsonl", "split_manifest.json")]
    charts, recordings = read_jsonl(chart_path), read_jsonl(recording_path)
    split_manifest = json.loads(split_path.read_text(encoding="utf-8"))
    validate_split_integrity(charts, recordings, split_manifest)
    (output / "segments").mkdir(parents=True, exist_ok=True)
    totals = {s: Counter() for s in ("train", "val", "test")}
    error_keys = ("onset_errors_ms", "release_errors_ms", "kept_onset_errors_ms", "kept_release_errors_ms", "encoded_release_errors_ms")
    errors = {s: {k: [] for k in error_keys} for s in totals}
    rejection_reasons = {s: Counter() for s in totals}
    note_counts = {s: Counter() for s in totals}
    segments_manifest, source_caches, chart_audits = [], [], []
    source_constraints = {s: Counter() for s in totals}
    for chart in charts:
        cache_path = Path(chart["chart_cache_path"])
        with np.load(cache_path, allow_pickle=False) as cache:
            raw_notes = cache["notes"]
            segments, audit = quantize_chart(raw_notes, cache["bar_bounds_ms"], cache["timing_points"], cache["bar_features"])
        split = chart["split"]
        counts = totals[split]
        counts["source_charts"] += 1
        counts["charts_with_segments"] += bool(segments)
        for key, value in audit.items():
            if isinstance(value, (int, np.integer)):
                counts[key] += int(value)
        for key in error_keys:
            errors[split][key].extend(audit.pop(key))
        rejection_reasons[split].update(audit["bar_rejection_reasons"])
        note_counts[split].update(audit["note_quantization_counts"])
        source_caches.append({"chart_id": chart["chart_id"], "path": str(cache_path), "sha256": file_sha256(cache_path)})
        chart_audits.append({"chart_id": chart["chart_id"], "song_id": chart["split_group_id"], "split": split, **audit})
        _, chord_sizes = np.unique(raw_notes[:, 0], return_counts=True)
        source_constraints[split]["onset_groups"] += len(chord_sizes)
        source_constraints[split]["onset_groups_over_two_notes"] += int(np.count_nonzero(chord_sizes > 2))
        for lane in range(4):
            lane_notes = raw_notes[raw_notes[:, 2] == lane]
            prior_hold = lane_notes[:-1, 3] == 1
            gap = lane_notes[1:, 0] - lane_notes[:-1, 1]
            source_constraints[split]["hold_successor_pairs"] += int(prior_hold.sum())
            source_constraints[split]["hold_release_gaps_under_120ms"] += int(np.count_nonzero(prior_hold & (gap < 120)))
        for i, segment in enumerate(segments):
            relative = Path("segments") / f"{chart['chart_id']}_{i:04d}.npz"
            path = output / relative
            np.savez_compressed(path, **{k: segment[k] for k in ("masks", "durations", "controls", "phase")})
            segments_manifest.append({"path": relative.as_posix(), "sha256": file_sha256(path),
                                      "split": split, "chart_id": chart["chart_id"], "song_id": chart["split_group_id"],
                                      "recording_id": chart["recording_id"], "steps": len(segment["masks"]),
                                      "bpm": segment["bpm"], "source_star_rating": chart["sr"],
                                      **{k: segment[k] for k in ("source_bar_start", "source_bar_end", "source_start_ms", "source_end_ms")}})
    split_reports = {}
    for split, counts in totals.items():
        selected = [c for c in charts if c["split"] == split]
        sr = [c["sr"] for c in selected]
        split_reports[split] = {**dict(counts), "source_songs": len({c["split_group_id"] for c in selected}),
                                "source_recordings": len({c["recording_id"] for c in selected}),
                                "source_star_rating_range": [min(sr), max(sr)] if sr else None,
                                "error_statistics": {k: _percentiles(v) for k, v in errors[split].items()},
                                "bar_rejection_reasons": dict(rejection_reasons[split]),
                                "note_quantization_counts": dict(note_counts[split]),
                                "source_constraint_mismatch": dict(source_constraints[split])}
    manifest = {
        "schema_version": 1, "project": "Infinite-Chart", "representation": {
            "steps_per_bar": GRID, "beats_per_bar": 4, "subdivisions_per_beat": 4,
            "mask_classes": 16, "hold_duration_classes": 9, "maximum_hold_steps": MAX_HOLD_STEPS,
            "duration_semantics": "Zero is tap or no onset. Values 1 through 8 are held sixteenth-note steps, recorded at the hold start.",
            "controls": ["bar_note_events_including_chord_members_div16", "bar_chord_groups_div_onset_groups", "bar_hold_starts_div_note_events"],
            "control_normalization": "None. Controls repeat for all 16 steps of their bar.",
            "role_labels": "Not present. Musical roles remain procedural.",
        },
        "quantization_policy": {
            "grid": "Nearest sixteenth note on the frozen ranked reference timing grid. Half-step ties round forward.",
            "signed_error": "Quantized time minus original time, in milliseconds. Original source arrays remain unchanged.",
            "bar_selection": "Only complete 4/4 bars without internal timing resets. Segments break at excluded bars, gaps and BPM changes.",
            "boundary_onsets": "An onset rounding to step 16 moves to the next contiguous valid bar at the same tempo. Otherwise its source bar is rejected.",
            "holds": "Nearest-grid releases, then duration is bounded to 1 through 8 steps. Holds crossing unsupported or tempo boundaries cause bar rejection. No encoded hold crosses a resulting segment boundary.",
            "conflicts": "Same-lane onset collisions or overlapping quantized holds reject implicated destination bars. Rejection propagates across encoded crossing holds. A carried onset belongs to its quantized destination. No note merge occurs.",
            "playability": "Source chord sizes and short release gaps are retained. Runtime constraints apply during generation and require separate intervention-rate reporting.",
            "difficulty": "Controls are descriptive chart statistics. Ranked source ratings do not supervise the prototype 1.0 to 10.0 scale.",
        },
        "source_manifest_hashes": {str(p): file_sha256(p) for p in (chart_path, recording_path, split_path)},
        "preprocessing_sha256": file_sha256(Path(__file__)), "split_seed": split_manifest["seed"],
        "splits": split_reports, "segments": segments_manifest, "source_caches": source_caches,
        "chart_audit_file": "chart_audit.jsonl", "source_modified": False,
    }
    (output / "chart_audit.jsonl").write_text("".join(json.dumps(r) + "\n" for r in chart_audits), encoding="utf-8")
    (output / "dataset.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tsfm-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/chart_training/data"))
    args = parser.parse_args()
    result = prepare_data(args.tsfm_root, args.output)
    print(json.dumps({"schema_version": result["schema_version"], "segments": len(result["segments"]),
                      "splits": {s: {k: r[k] for k in ("source_charts", "charts_with_segments", "source_bars", "kept_bars", "source_notes", "kept_notes")}
                                 for s, r in result["splits"].items()}}, indent=2))


if __name__ == "__main__":
    main()
