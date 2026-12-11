"""Prepare chart-conditioned symbolic music targets from frozen AMT estimates.

All chart timestamps and source song partitions remain fixed. Musical attributes
are transcription estimates and register-based role estimates, without velocity
or human semantic supervision.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from .data import _validate_amt, file_sha256, read_jsonl
from .music_schema import (BACKGROUND_SLOTS, DRUM_FAMILY, MAX_MUSIC_DURATION,
                           ROLE_INDEX, ROLE_NAMES, estimated_role, instrument_family)


MATCH_WINDOW_MS = 75.0
MAX_CLEANED_EVENTS_PER_STEP = 32
EXPECTED_CHART_MANIFEST_SHA256 = "5de3bf0a5acaca281438e92e6e8a6f84d35ddadf70aa791f849782f739f494b4"

POLICY = {
    "threshold_selection": "The 75 ms proximity window, 12 background slots and maximum 32 cleaned events per frame were fixed from training-only audits before validation and test conversion.",
    "cleaning": "Remove zero-duration estimates, then exact duplicate positive-duration five-field source rows. Preserve original transcription files.",
    "extreme_segments": "Exclude a whole prepared chart segment if any nearest-sixteenth frame contains more than 32 cleaned onsets. This includes its final boundary frame. Never replace an anomalous frame with silence.",
    "chart_timing": "Copy frozen chart masks, durations and phase exactly. Step time is source_start_ms / 1000 + step * 15 / BPM.",
    "matching": "Greedy closest-pair one-to-one matching within 75 ms between fixed chart onsets and cleaned raw AMT onsets. Sort candidate pairs by absolute distance, chart index and AMT index. Holding chart notes can match melodic estimates only. Match once across all retained segments of each chart.",
    "matching_boundary": "Only AMT onsets inside the half-open union of retained source segments can match anchors. Adjacent segments of the same chart share one matching pool. No AMT event is reused within a chart. Different charts can reuse their recording estimates.",
    "anchor_labels": "Matched AMT pitch, instrument family and estimated duration supervise anchors. Unmatched anchors have role unknown, zero attributes and anchor_valid false. At inference held-anchor duration is overridden by the exact chart hold span.",
    "roles": "Coarse roles derive from estimated MIDI drum pitch, instrument family and pitch register. They are pseudo labels, without human semantic annotations.",
    "background": "Remove all anchor-matched AMT events. Quantize remaining onsets to the nearest sixteenth with half-step ties forward. Carry across bars only inside the same prepared segment. Drop onsets rounding outside the segment and count them.",
    "background_duplicates": "Deduplicate quantized (step, pitch, family), retaining the maximum bounded duration. Remove background duplicates against matched anchors at that step. Preserve chart anchor identity across lanes even when their attributes coincide.",
    "background_slots": "Sort remaining events by (family, pitch, duration). Keep the first 12 per frame and report overflow. Truncation favors earlier instrument families when a frame exceeds capacity.",
    "durations": "Round estimated length to sixteenth steps with half-step ties forward, raise to at least 1, cap at 16, then cap at the segment endpoint. Report every adjustment.",
    "error_interpretation": "Matching distance measures onset proximity. Quantization error measures movement of an estimated event to the fixed grid. Neither measures correctness against performed music.",
    "velocity": "No velocity labels are present in the transcription caches. No velocity targets are invented.",
}


def clean_transcription(events: np.ndarray, duration: float) -> tuple[np.ndarray, dict]:
    """Validate source estimates and return an independently allocated clean view."""
    _validate_amt(events, duration)
    if len(events) and not np.array_equal(events[:, 3] == 128, events[:, 4] == 1):
        raise ValueError("Inconsistent drum program and flag")
    positive = events[events[:, 1] > 0]
    cleaned = np.unique(positive, axis=0)
    return cleaned, {
        "raw_events": int(len(events)),
        "zero_duration_events_removed": int(len(events) - len(positive)),
        "exact_positive_source_duplicates_removed": int(len(positive) - len(cleaned)),
        "cleaned_events": int(len(cleaned)),
        "cleaned_drum_events": int(np.count_nonzero(cleaned[:, 4])),
    }


def segment_indices(events: np.ndarray, segment: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return half-open raw-region membership and nearest local grid indices."""
    start, end = segment["source_start_ms"] / 1000, segment["source_end_ms"] / 1000
    lo, hi = np.searchsorted(events[:, 0], [start, end], side="left")
    indices = np.arange(lo, hi, dtype=np.int64)
    q = np.floor((events[indices, 0].astype(np.float64) - start) / (15 / segment["bpm"]) + .5).astype(np.int64)
    return indices, q


def segment_quality(events: np.ndarray, segment: dict) -> dict:
    indices, q = segment_indices(events, segment)
    _, counts = np.unique(q, return_counts=True)
    maximum = int(counts.max()) if len(counts) else 0
    return {"cleaned_onsets_in_source_region": int(len(indices)),
            "maximum_cleaned_events_in_grid_frame": maximum,
            "cleaned_frames_above_32": int(np.count_nonzero(counts > MAX_CLEANED_EVENTS_PER_STEP)),
            "cleaned_onsets_rounding_outside_segment": int(np.count_nonzero((q < 0) | (q >= segment["steps"]))),
            "excluded": maximum > MAX_CLEANED_EVENTS_PER_STEP}


def closest_matches(times: np.ndarray, held: np.ndarray, events: np.ndarray,
                    eligible: np.ndarray | None = None) -> np.ndarray:
    """Return one AMT index per chart note, or -1 when proximity is unavailable."""
    if eligible is None:
        eligible = np.ones(len(events), dtype=bool)
    if len(times) != len(held) or eligible.shape != (len(events),):
        raise ValueError("Mismatched association array dimensions")
    candidates = []
    window = MATCH_WINDOW_MS / 1000
    for chart_index, time in enumerate(times):
        lo = np.searchsorted(events[:, 0], time - window - 1e-9, side="left")
        hi = np.searchsorted(events[:, 0], time + window + 1e-9, side="right")
        for amt_index in range(lo, hi):
            if eligible[amt_index] and not (held[chart_index] and events[amt_index, 4]):
                candidates.append((abs(float(events[amt_index, 0]) - time), chart_index, amt_index))
    candidates.sort()
    matches = np.full(len(times), -1, dtype=np.int64)
    used = np.zeros(len(events), dtype=bool)
    for _, chart_index, amt_index in candidates:
        if matches[chart_index] < 0 and not used[amt_index]:
            matches[chart_index] = amt_index
            used[amt_index] = True
    return matches


def _duration(length: float, step: float, remaining: int, counts: Counter, prefix: str) -> int:
    remaining = int(remaining)
    rounded = int(np.floor(length / step + .5))
    counts[f"{prefix}_duration_raised_to_one"] += rounded < 1
    counts[f"{prefix}_duration_capped_to_16"] += rounded > MAX_MUSIC_DURATION
    bounded = max(1, min(MAX_MUSIC_DURATION, rounded))
    counts[f"{prefix}_duration_clipped_to_segment_end"] += bounded > remaining
    return min(bounded, remaining)


def _error_statistics(values: np.ndarray) -> dict:
    a = np.asarray(values, np.float64)
    a = a[np.isfinite(a)]
    if not len(a):
        return {"count": 0}
    absolute = np.abs(a)
    return {"count": int(len(a)), "signed_mean_ms": float(a.mean()),
            "absolute_p50_ms": float(np.percentile(absolute, 50)),
            "absolute_p95_ms": float(np.percentile(absolute, 95)),
            "absolute_p99_ms": float(np.percentile(absolute, 99)),
            "absolute_max_ms": float(absolute.max())}


def _nearest_allowed_errors(times: np.ndarray, held: np.ndarray, events: np.ndarray,
                            eligible: np.ndarray) -> np.ndarray:
    errors = np.full(len(times), np.nan)
    for holding in (False, True):
        chart_ids = np.flatnonzero(held == holding)
        pool = events[eligible & ((events[:, 4] == 0) if holding else True), 0].astype(float)
        if not len(pool) or not len(chart_ids):
            continue
        positions = np.searchsorted(pool, times[chart_ids])
        left = pool[np.clip(positions - 1, 0, len(pool) - 1)] - times[chart_ids]
        right = pool[np.clip(positions, 0, len(pool) - 1)] - times[chart_ids]
        errors[chart_ids] = np.where(np.abs(left) <= np.abs(right), left, right) * 1000
    return errors


def build_chart_targets(segments: list[dict], events: np.ndarray) -> tuple[list[dict], dict]:
    """Encode retained segments jointly, preventing AMT reuse across boundaries.

    Each segment includes ``arrays`` with the frozen chart masks, durations and
    phase. The returned diagnostic contains raw association indices and errors.
    """
    eligible = np.zeros(len(events), dtype=bool)
    chart_rows, times, held = [], [], []
    regions = []
    for segment_index, segment in enumerate(segments):
        indices, q = segment_indices(events, segment)
        if np.any(eligible[indices]):
            raise ValueError("Prepared source segments overlap within a chart")
        eligible[indices] = True
        regions.append((indices, q))
        a = segment["arrays"]
        for step, mask in enumerate(a["masks"]):
            for lane in range(4):
                if int(mask) & (1 << lane):
                    chart_rows.append((segment_index, step, lane))
                    times.append(segment["source_start_ms"] / 1000 + step * 15 / segment["bpm"])
                    held.append(a["durations"][step, lane] > 0)
    times = np.asarray(times, np.float64)
    held = np.asarray(held, bool)
    rows = np.asarray(chart_rows, np.int64).reshape(-1, 3)
    matches = closest_matches(times, held, events, eligible)
    used = np.zeros(len(events), dtype=bool)
    used[matches[matches >= 0]] = True
    signed_error = np.full(len(times), np.nan)
    valid = matches >= 0
    signed_error[valid] = (events[matches[valid], 0] - times[valid]) * 1000
    nearest_error = _nearest_allowed_errors(times, held, events, eligible)
    results = []
    for segment_index, (segment, (indices, q)) in enumerate(zip(segments, regions)):
        n, step_seconds = int(segment["steps"]), 15 / segment["bpm"]
        chart = segment["arrays"]
        arrays = {"chart_masks": chart["masks"].copy(), "chart_durations": chart["durations"].copy(),
                  "phase": chart["phase"].copy(), "chart_roles": np.zeros((n, 4), np.uint8),
                  "anchors": np.zeros((n, 4, 3), np.uint8), "anchor_valid": np.zeros((n, 4), bool),
                  "background": np.zeros((n, BACKGROUND_SLOTS, 3), np.uint8),
                  "background_count": np.zeros(n, np.uint8)}
        counts = Counter()
        errors = defaultdict(list)
        counts["cleaned_onsets_in_source_region"] = len(indices)
        counts["cleaned_onsets_rounding_outside_segment"] = int(np.count_nonzero((q < 0) | (q >= n)))
        counts["cleaned_estimated_releases_beyond_segment"] = int(np.count_nonzero(
            events[indices, 0].astype(float) + events[indices, 1].astype(float) > segment["source_end_ms"] / 1000))
        errors["all_cleaned_onset_quantization_ms"].extend(
            (segment["source_start_ms"] / 1000 + q * step_seconds - events[indices, 0]) * 1000)
        anchor_keys = set()
        selected_rows = np.flatnonzero(rows[:, 0] == segment_index)
        for chart_index in selected_rows:
            _, step, lane = rows[chart_index]
            counts["chart_note_events"] += 1
            counts["chart_hold_events"] += int(held[chart_index])
            amt_index = matches[chart_index]
            if amt_index < 0:
                arrays["chart_roles"][step, lane] = ROLE_INDEX["unknown"]
                counts["unmatched_chart_events"] += 1
                counts["unmatched_chart_holds"] += int(held[chart_index])
                errors["unmatched_nearest_allowed_amt_ms"].append(nearest_error[chart_index])
                continue
            event = events[amt_index]
            pitch, family = int(event[2]), instrument_family(int(event[3]), bool(event[4]))
            duration = _duration(float(event[1]), step_seconds, n - step, counts, "anchor")
            arrays["anchors"][step, lane] = [pitch, duration, family]
            arrays["anchor_valid"][step, lane] = True
            role = estimated_role(pitch, family)
            arrays["chart_roles"][step, lane] = role
            counts["matched_chart_events"] += 1
            counts["matched_chart_holds"] += int(held[chart_index])
            counts[f"estimated_role_{ROLE_NAMES[role]}"] += 1
            counts["matched_anchors_from_adjacent_segment"] += int(not (
                segment["source_start_ms"] / 1000 <= event[0] < segment["source_end_ms"] / 1000))
            anchor_keys.add((int(step), pitch, family))
            errors["matched_amt_minus_chart_onset_ms"].append(signed_error[chart_index])
            errors["anchor_encoded_release_minus_amt_release_ms"].append(
                (times[chart_index] + duration * step_seconds - float(event[0]) - float(event[1])) * 1000)
        backgrounds: dict[tuple[int, int, int], int] = {}
        for amt_index, grid_step in zip(indices, q):
            if used[amt_index]:
                counts["source_region_events_used_by_chart_anchors"] += 1
                continue
            counts["unmatched_amt_events_in_source_region"] += 1
            if not 0 <= grid_step < n:
                counts["background_onsets_dropped_outside_grid"] += 1
                continue
            event = events[amt_index]
            pitch, family = int(event[2]), instrument_family(int(event[3]), bool(event[4]))
            duration = _duration(float(event[1]), step_seconds, n - grid_step, counts, "background")
            key = (int(grid_step), pitch, family)
            counts["background_candidates_before_deduplication"] += 1
            if key in anchor_keys:
                counts["background_duplicates_against_anchors_removed"] += 1
                continue
            if key in backgrounds:
                counts["background_quantized_duplicates_merged"] += 1
                backgrounds[key] = max(backgrounds[key], duration)
            else:
                backgrounds[key] = duration
            errors["background_onset_quantization_ms"].append(
                (segment["source_start_ms"] / 1000 + grid_step * step_seconds - event[0]) * 1000)
            errors["background_encoded_release_minus_amt_release_ms"].append(
                (segment["source_start_ms"] / 1000 + (grid_step + duration) * step_seconds
                 - float(event[0]) - float(event[1])) * 1000)
        by_step = defaultdict(list)
        for (grid_step, pitch, family), duration in backgrounds.items():
            by_step[grid_step].append((family, pitch, duration))
        counts["background_events_after_deduplication"] = len(backgrounds)
        for grid_step, frame in by_step.items():
            frame.sort()
            counts["background_frames_above_capacity"] += len(frame) > BACKGROUND_SLOTS
            counts["background_events_dropped_for_capacity"] += max(0, len(frame) - BACKGROUND_SLOTS)
            kept = frame[:BACKGROUND_SLOTS]
            arrays["background_count"][grid_step] = len(kept)
            for slot, (family, pitch, duration) in enumerate(kept):
                arrays["background"][grid_step, slot] = [pitch, duration, family]
                counts[f"background_family_{family}"] += 1
        counts["background_events_retained"] = int(arrays["background_count"].sum())
        counts["music_events_retained"] = counts["background_events_retained"] + counts["matched_chart_events"]
        if counts["chart_note_events"] != counts["matched_chart_events"] + counts["unmatched_chart_events"]:
            raise AssertionError("Chart association accounting mismatch")
        if counts["cleaned_onsets_in_source_region"] != (counts["source_region_events_used_by_chart_anchors"]
                                                       + counts["unmatched_amt_events_in_source_region"]):
            raise AssertionError("AMT association accounting mismatch")
        if counts["unmatched_amt_events_in_source_region"] != sum(counts[k] for k in (
                "background_onsets_dropped_outside_grid", "background_duplicates_against_anchors_removed",
                "background_quantized_duplicates_merged", "background_events_dropped_for_capacity",
                "background_events_retained")):
            raise AssertionError("Background event accounting mismatch")
        results.append({"arrays": arrays, "counts": counts, "errors": dict(errors)})
    diagnostic = {"chart_locations": rows, "chart_times_seconds": times,
                  "chart_is_hold": held, "cleaned_amt_index": matches,
                  "matched_amt_minus_chart_onset_ms": signed_error,
                  "nearest_allowed_amt_minus_chart_onset_ms": nearest_error}
    if int(used.sum()) != int(valid.sum()):
        raise AssertionError("AMT event reused across chart anchors")
    return results, diagnostic


def _load_chart_arrays(path: Path, row: dict) -> dict:
    if file_sha256(path) != row["sha256"]:
        raise ValueError(f"Frozen chart segment changed: {path}")
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k].copy() for k in ("masks", "durations", "phase")}
    n = row["steps"]
    if (n <= 0 or n % 16 or arrays["masks"].shape != (n,) or arrays["durations"].shape != (n, 4)
            or arrays["phase"].shape != (n,) or np.any(arrays["masks"] > 15)
            or np.any(arrays["durations"] > 8)
            or not np.array_equal(arrays["phase"], np.arange(n) % 16)):
        raise ValueError("Malformed frozen chart arrays")
    if not np.isclose(row["source_end_ms"] - row["source_start_ms"], n * 15000 / row["bpm"], atol=1e-4):
        raise ValueError("Frozen chart grid and source bounds disagree")
    present = (arrays["masks"][:, None] & (1 << np.arange(4))) != 0
    if np.any(arrays["durations"][~present]):
        raise ValueError("Chart duration without an onset")
    return arrays


def validate_prepared(manifest: dict, output: Path, chart_manifest: Path) -> dict:
    """Reopen every output, verify hashes and exact inherited chart inputs."""
    source = json.loads(chart_manifest.read_text(encoding="utf-8"))
    by_path = {r["path"]: r for r in source["segments"]}
    song_splits, totals = {}, Counter()
    for row in manifest["segments"]:
        source_row = by_path[row["source_chart_segment_path"]]
        for name in ("split", "song_id", "recording_id", "chart_id", "steps", "bpm"):
            if row[name] != source_row[name]:
                raise ValueError(f"Changed source {name}")
        if row["song_id"] in song_splits and song_splits[row["song_id"]] != row["split"]:
            raise ValueError("Song crosses music dataset partitions")
        song_splits[row["song_id"]] = row["split"]
        path = output / row["path"]
        if file_sha256(path) != row["sha256"]:
            raise ValueError("Prepared music segment hash changed")
        original = _load_chart_arrays(chart_manifest.parent / source_row["path"], source_row)
        with np.load(path, allow_pickle=False) as stored:
            z = {key: stored[key] for key in stored.files}
            n = row["steps"]
            expected = {"chart_masks": (n,), "chart_durations": (n, 4), "chart_roles": (n, 4),
                        "phase": (n,), "anchors": (n, 4, 3), "anchor_valid": (n, 4),
                        "background": (n, BACKGROUND_SLOTS, 3), "background_count": (n,)}
            if set(z) != set(expected):
                raise ValueError("Music dataset fields disagree with contract")
            for key, shape in expected.items():
                if z[key].shape != shape or not np.isfinite(z[key]).all():
                    raise ValueError(f"Invalid music field {key}")
                expected_dtype = np.bool_ if key == "anchor_valid" else np.uint8
                if z[key].dtype != expected_dtype:
                    raise ValueError(f"Invalid music field dtype {key}")
            for key, source_key in (("chart_masks", "masks"), ("chart_durations", "durations"), ("phase", "phase")):
                if not np.array_equal(z[key], original[source_key]):
                    raise ValueError("Chart inputs changed in music preparation")
            present = (z["chart_masks"][:, None] & (1 << np.arange(4))) != 0
            valid = z["anchor_valid"]
            if np.any(valid & ~present) or np.any(z["anchors"][~valid]) or np.any(z["chart_roles"][~present]):
                raise ValueError("Invalid anchor padding or presence")
            if np.any(z["chart_roles"][present & ~valid] != ROLE_INDEX["unknown"]):
                raise ValueError("Unmatched chart roles are not unknown")
            attrs = z["anchors"][valid]
            if len(attrs) and (np.any(attrs[:, 0] > 127) or np.any(attrs[:, 1] < 1)
                               or np.any(attrs[:, 1] > MAX_MUSIC_DURATION) or np.any(attrs[:, 2] > DRUM_FAMILY)):
                raise ValueError("Anchor attributes outside vocabulary")
            if np.any(z["anchors"][:, :, 1][valid] > np.broadcast_to((n - np.arange(n))[:, None], (n, 4))[valid]):
                raise ValueError("Anchor release crosses segment end")
            if np.any(z["anchors"][:, :, 2][valid & (z["chart_durations"] > 0)] == DRUM_FAMILY):
                raise ValueError("Chart hold matched a drum")
            expected_roles = np.asarray([estimated_role(int(p), int(f)) for p, _, f in attrs], np.uint8)
            if not np.array_equal(z["chart_roles"][valid], expected_roles):
                raise ValueError("Anchor roles disagree with estimated attributes")
            if np.any(z["background_count"] > BACKGROUND_SLOTS):
                raise ValueError("Too many background events")
            for step in range(n):
                count = int(z["background_count"][step])
                frame = z["background"][step]
                if np.any(frame[count:]):
                    raise ValueError("Nonzero background padding")
                frame = frame[:count]
                if len(frame) and (np.any(frame[:, 0] > 127) or np.any(frame[:, 1] < 1)
                                   or np.any(frame[:, 1] > min(MAX_MUSIC_DURATION, n - step))
                                   or np.any(frame[:, 2] > DRUM_FAMILY)):
                    raise ValueError("Background attributes outside vocabulary")
                keys = [(int(f), int(p), int(d)) for p, d, f in frame]
                if keys != sorted(keys) or len({(f, p) for f, p, _ in keys}) != count:
                    raise ValueError("Background ordering or deduplication failed")
                anchor_keys = {(int(f), int(p)) for p, _, f in z["anchors"][step][valid[step]]}
                if any((f, p) in anchor_keys for f, p, _ in keys):
                    raise ValueError("Background duplicates an anchor")
            totals["segments_checked"] += 1
            totals["steps_checked"] += n
            totals["anchors_checked"] += int(valid.sum())
    for row in manifest["association_files"]:
        if file_sha256(output / row["path"]) != row["sha256"]:
            raise ValueError("Association audit hash changed")
        with np.load(output / row["path"], allow_pickle=False) as z:
            indices = z["cleaned_amt_index"]
            selected = indices[indices >= 0]
            if len(selected) != len(np.unique(selected)):
                raise ValueError("AMT reused within a chart association audit")
            if np.any(np.abs(z["matched_amt_minus_chart_onset_ms"][indices >= 0]) > MATCH_WINDOW_MS + 1e-5):
                raise ValueError("Association exceeds fixed proximity window")
    return dict(totals)


def prepare_music_data(chart_manifest: Path, recording_index: Path, output: Path,
                       expected_chart_hash: str | None = EXPECTED_CHART_MANIFEST_SHA256) -> dict:
    """Prepare all partitions with a fixed, training-selected policy and audit."""
    chart_manifest, recording_index, output = chart_manifest.resolve(), recording_index.resolve(), output.resolve()
    if (output / "dataset.json").exists():
        raise FileExistsError("A prepared music manifest already exists. Select a new output directory to preserve its frozen identity.")
    source_hash = file_sha256(chart_manifest)
    index_hash = file_sha256(recording_index)
    if expected_chart_hash is not None and source_hash != expected_chart_hash:
        raise ValueError("The chart dataset is not the approved frozen v2 manifest")
    source = json.loads(chart_manifest.read_text(encoding="utf-8"))
    if source.get("schema_version") != 1:
        raise ValueError("Unsupported chart dataset schema")
    recordings = read_jsonl(recording_index)
    by_recording = {r["recording_id"]: r for r in recordings}
    if len(by_recording) != len(recordings):
        raise ValueError("Duplicate recording index identity")
    grouped = defaultdict(list)
    song_splits = {}
    for segment in source["segments"]:
        recording = by_recording[segment["recording_id"]]
        if segment["split"] not in ("train", "val", "test"):
            raise ValueError("Unknown source partition")
        if (segment["split"], segment["song_id"]) != (recording["split"], recording["song_id"]):
            raise ValueError("Chart and recording partition mismatch")
        if segment["song_id"] in song_splits and song_splits[segment["song_id"]] != segment["split"]:
            raise ValueError("Source song crosses partitions")
        song_splits[segment["song_id"]] = segment["split"]
        grouped[segment["recording_id"]].append(segment)
    (output / "segments").mkdir(parents=True, exist_ok=True)
    (output / "associations").mkdir(parents=True, exist_ok=True)
    # Persist the fixed policy before any validation or test conversion.
    policy_path = output / "preparation_policy.json"
    policy_path.write_text(json.dumps(POLICY, indent=2) + "\n", encoding="utf-8")
    manifest = {"schema_version": 1, "kind": "music", "project": "Infinite-Chart",
                "source_chart_manifest": str(chart_manifest), "source_chart_manifest_sha256": source_hash,
                "source_recording_index": str(recording_index), "source_recording_index_sha256": index_hash,
                "source_split_seed": source.get("split_seed"), "source_modified": False,
                "preparation_sha256": file_sha256(Path(__file__)),
                "shared_music_schema_sha256": file_sha256(Path(__file__).with_name("music_schema.py")),
                "policy": POLICY, "policy_sha256": file_sha256(policy_path),
                "representation": {"steps_per_bar": 16, "background_slots": BACKGROUND_SLOTS,
                                   "attribute_order": ["pitch", "duration", "family"],
                                   "maximum_music_duration_steps": MAX_MUSIC_DURATION,
                                   "role_names": list(ROLE_NAMES), "estimated_velocity_available": False},
                "segments": [], "excluded_segments": [], "association_files": [], "source_recordings": []}
    split_counts = {s: Counter() for s in ("train", "val", "test")}
    split_errors = {s: defaultdict(list) for s in split_counts}
    segment_reports = []
    source_hashes = {chart_manifest: source_hash, recording_index: index_hash}
    ordered = sorted(grouped, key=lambda rid: (("train", "val", "test").index(by_recording[rid]["split"]), rid))
    for recording_number, rid in enumerate(ordered):
        recording = by_recording[rid]
        split = recording["split"]
        counters = split_counts[split]
        cache = Path(recording["transcription_cache_path"])
        digest = file_sha256(cache)
        if digest != recording["transcription_cache_sha256"]:
            raise ValueError(f"Transcription cache changed: {rid}")
        source_hashes[cache] = digest
        with np.load(cache, allow_pickle=False) as z:
            raw = z["note_events"].copy()
            duration = float(z["duration"])
            metadata = json.loads(str(z["metadata"]))
        if metadata.get("status") != "ok" or metadata.get("audio_sha256") != recording["recorded_audio_sha256"]:
            raise ValueError(f"Transcription provenance mismatch: {rid}")
        if metadata.get("recording_id", rid) != rid:
            raise ValueError("Transcription recording identity mismatch")
        cleaned, cleaning = clean_transcription(raw, duration)
        raw = raw[np.argsort(raw[:, 0], kind="stable")]
        rec_report = {"recording_id": rid, "song_id": recording["song_id"], "split": split,
                      "path": str(cache), "sha256": digest, "duration_seconds": duration, **cleaning}
        manifest["source_recordings"].append(rec_report)
        for key, value in cleaning.items():
            counters[f"unique_recording_{key}"] += value
        counters["unique_recordings_read"] += 1
        counters["unique_recording_duration_seconds"] += duration
        charts = defaultdict(list)
        source_union = np.zeros(len(cleaned), bool)
        retained_union = np.zeros(len(cleaned), bool)
        for row in sorted(grouped[rid], key=lambda r: (r["chart_id"], r["source_start_ms"])):
            segment = dict(row)
            segment["arrays"] = _load_chart_arrays(chart_manifest.parent / row["path"], row)
            source_hashes[chart_manifest.parent / row["path"]] = row["sha256"]
            counters["source_prepared_segments"] += 1
            counters["source_prepared_steps"] += row["steps"]
            indices, _ = segment_indices(cleaned, row)
            source_union[indices] = True
            quality = segment_quality(cleaned, row)
            raw_indices, _ = segment_indices(raw, row)
            quality["raw_onsets_in_source_region"] = int(len(raw_indices))
            if quality["excluded"]:
                counters["segments_excluded_for_extreme_amt"] += 1
                counters["steps_excluded_for_extreme_amt"] += row["steps"]
                counters["cleaned_onsets_in_excluded_segment_regions"] += len(indices)
                manifest["excluded_segments"].append({**row, **quality, "reason": "cleaned_amt_frame_above_32_events"})
                continue
            retained_union[indices] = True
            segment["quality"] = quality
            charts[row["chart_id"]].append(segment)
        rec_report["cleaned_onsets_outside_all_source_chart_regions"] = int(np.count_nonzero(~source_union))
        rec_report["cleaned_onsets_outside_all_retained_chart_regions"] = int(np.count_nonzero(~retained_union))
        counters["unique_cleaned_onsets_outside_all_source_chart_regions"] += rec_report["cleaned_onsets_outside_all_source_chart_regions"]
        counters["unique_cleaned_onsets_outside_all_retained_chart_regions"] += rec_report["cleaned_onsets_outside_all_retained_chart_regions"]
        for chart_id, segments in sorted(charts.items()):
            targets, associations = build_chart_targets(segments, cleaned)
            assoc_path = output / "associations" / f"{chart_id}.npz"
            np.savez_compressed(assoc_path, **associations)
            manifest["association_files"].append({"chart_id": chart_id, "recording_id": rid, "split": split,
                                                   "path": assoc_path.relative_to(output).as_posix(),
                                                   "sha256": file_sha256(assoc_path),
                                                   "source_segment_paths": [r["path"] for r in segments],
                                                   "amt_index_semantics": "Row index in cleaned source events after zero-duration removal and np.unique(axis=0)."})
            counters["cleaned_onsets_outside_this_chart_retained_regions"] += len(cleaned) - sum(
                result["counts"]["cleaned_onsets_in_source_region"] for result in targets)
            for segment, result in zip(segments, targets):
                path = output / "segments" / Path(segment["path"]).name
                np.savez_compressed(path, **result["arrays"])
                entry = {k: segment[k] for k in ("split", "song_id", "chart_id", "recording_id", "steps", "bpm",
                                                 "source_bar_start", "source_bar_end", "source_start_ms", "source_end_ms", "source_star_rating")}
                entry.update(path=path.relative_to(output).as_posix(), sha256=file_sha256(path),
                             source_chart_segment_path=segment["path"], source_chart_segment_sha256=segment["sha256"])
                manifest["segments"].append(entry)
                counters.update(result["counts"])
                counters["segments"] += 1
                counters["steps"] += segment["steps"]
                for name, values in result["errors"].items():
                    split_errors[split][name].append(np.asarray(values, np.float64))
                segment_reports.append({**entry, "quality": segment["quality"], "counts": dict(result["counts"]),
                                        "error_statistics": {name: _error_statistics(values) for name, values in result["errors"].items()}})
        if (recording_number + 1) % 25 == 0 or recording_number + 1 == len(ordered):
            print(json.dumps({"recordings_processed": recording_number + 1, "recordings_total": len(ordered),
                              "segments_written": len(manifest["segments"]), "split": split}), flush=True)
    manifest["splits"] = {}
    for split, counts in split_counts.items():
        rows = [r for r in manifest["segments"] if r["split"] == split]
        source_rows = [r for r in source["segments"] if r["split"] == split]
        summary = dict(counts)
        summary.update(charts=len({r["chart_id"] for r in rows}), songs=len({r["song_id"] for r in rows}),
                       recordings=len({r["recording_id"] for r in rows}),
                       source_charts=len({r["chart_id"] for r in source_rows}),
                       source_songs=len({r["song_id"] for r in source_rows}),
                       source_recordings=len({r["recording_id"] for r in source_rows}),
                       chart_anchor_match_fraction=counts["matched_chart_events"] / max(1, counts["chart_note_events"]),
                       chart_hold_match_fraction=counts["matched_chart_holds"] / max(1, counts["chart_hold_events"]),
                       retained_step_fraction=counts["steps"] / max(1, counts["source_prepared_steps"]),
                       background_capacity_drop_fraction=counts["background_events_dropped_for_capacity"] / max(1, counts["background_events_after_deduplication"]))
        summary["error_statistics"] = {name: _error_statistics(np.concatenate(values))
                                       for name, values in split_errors[split].items() if values}
        manifest["splits"][split] = summary
    report_path = output / "segment_audit.jsonl"
    report_path.write_text("".join(json.dumps(r) + "\n" for r in segment_reports), encoding="utf-8")
    manifest["segment_audit"] = {"path": report_path.name, "sha256": file_sha256(report_path)}
    manifest["audit_counting"] = {
        "unique_recording": "Each available source recording is counted once within its split. Outside-region counts use the union of all chart regions for that recording.",
        "paired": "Other counts pool chart-conditioned segments. Multiple chart variants can reuse the same source music. Association coverage uses individual chart notes including chord members.",
        "duration_adjustments": "Adjustments count candidate event encodings before background deduplication and capacity filtering. Multiple adjustment reasons can apply to one event.",
        "association_sign": "AMT onset minus fixed chart onset. Unmatched nearest-distance statistics ignore event consumption and remain diagnostic only.",
        "quantization_sign": "Grid time minus AMT time. All-cleaned onset errors include boundary events. Background error statistics include candidate events surviving anchor-duplicate removal, before duplicate merges and truncation.",
    }
    manifest["validation"] = validate_prepared(manifest, output, chart_manifest)
    for path, digest in source_hashes.items():
        if file_sha256(path) != digest:
            raise ValueError(f"Read-only source changed during preparation: {path}")
    manifest["validation"]["source_files_rehashed_unchanged"] = len(source_hashes)
    temporary = output / "dataset.json.pending"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output / "dataset.json")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chart-manifest", type=Path, default=Path("artifacts/chart_training/data/dataset.json"))
    parser.add_argument("--recording-index", type=Path, default=Path("data/recording_index.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/music_training/data"))
    args = parser.parse_args()
    report = prepare_music_data(args.chart_manifest, args.recording_index, args.output)
    print(json.dumps({"manifest": str(args.output.resolve() / "dataset.json"),
                      "sha256": file_sha256(args.output / "dataset.json"),
                      "segments": len(report["segments"]), "validation": report["validation"]}), flush=True)


if __name__ == "__main__":
    main()
