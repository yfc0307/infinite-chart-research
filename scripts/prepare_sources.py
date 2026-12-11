"""Prepare training inputs from supplied ranked maps or existing source caches.

The released identities, source hashes, timing references and song splits are
fixed. Source files remain read-only. Every output belongs to a new directory.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from infinite_chart.data import (
    _validate_amt, canonical_notes_hash, chart_statistics, file_sha256,
    read_jsonl, training_profile, validate_split_integrity,
)
from infinite_chart.training_data import prepare_data
from _osu_source import encode_chart, make_bars, note_content_hash, parse_osu


def canonical_song(value: str) -> str:
    """Normalize the public spelling without changing the identity suffix."""
    return "family_" + value.removeprefix("song_").removeprefix("family_")


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows), encoding="utf-8")


def selection() -> tuple[list[dict], dict]:
    rows = read_jsonl(ROOT / "data/ranked_charts.jsonl")
    split = json.loads((ROOT / "data/split_manifest.json").read_text(encoding="utf-8"))
    if len({row["chart_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate released chart identity")
    return rows, split


def read_existing(tsfm_root: Path, expected: list[dict]) -> tuple[list[dict], list[dict]]:
    processed = tsfm_root / "artifacts/processed"
    charts = read_jsonl(processed / "charts.jsonl")
    records = read_jsonl(processed / "recordings.jsonl")
    splits = json.loads((processed / "split_manifest.json").read_text(encoding="utf-8"))
    validate_split_integrity(charts, records, splits)
    required = {row["chart_id"]: row for row in expected}
    if {row["chart_id"] for row in charts} != set(required):
        raise ValueError("The supplied cache tree does not contain the exact released chart set")
    required_audio = {row["audio_file_id"]: row for row in expected}
    if {row["recording_id"] for row in records} != set(required_audio):
        raise ValueError("The supplied cache tree does not contain the exact released audio identities")
    for record in records:
        original = required_audio[record["recording_id"]]
        if (record["audio_sha256"] != original["audio_sha256"]
                or record["split"] != original["split"]
                or canonical_song(record["split_group_id"]) != canonical_song(original["song_id"])
                or abs(float(record["duration_seconds"]) - original["duration_seconds"]) > 1e-5):
            raise ValueError(f"Released recording identity or split differs: {record['recording_id']}")
        record["split_group_id"] = canonical_song(record["split_group_id"])
    for chart in charts:
        original = required[chart["chart_id"]]
        if (chart["recording_id"] != original["audio_file_id"]
                or chart["split"] != original["split"]
                or canonical_song(chart["split_group_id"]) != canonical_song(original["song_id"])
                or chart["chart_sha256"] != original["chart_sha256"]
                or chart["content_sha256"] != original["content_sha256"]
                or chart["metadata"]["beatmap_id"] != original["beatmap_id"]):
            raise ValueError(f"Released chart identity or split differs: {chart['chart_id']}")
        cache = Path(chart["chart_cache_path"])
        if not cache.is_absolute():
            cache = processed / cache
        if not cache.is_file():
            raise FileNotFoundError(f"Chart cache missing: {cache}")
        chart["chart_cache_path"] = str(cache.resolve())
        chart["split_group_id"] = canonical_song(chart["split_group_id"])
    return charts, records


def raw_charts(source: Path, expected: list[dict], processed: Path | None,
               ffprobe: str | None) -> tuple[list[dict], list[dict]]:
    by_beatmap = {row["beatmap_id"]: row for row in expected}
    found, audio_hashes = {}, {}
    for path in sorted(source.rglob("*.osu")):
        try:
            chart = parse_osu(path)
        except (ValueError, UnicodeError):
            continue
        bid = chart.metadata["beatmap_id"]
        if bid not in by_beatmap:
            continue
        original = by_beatmap[bid]
        if file_sha256(path) != original["chart_sha256"]:
            continue
        audio = (path.parent / chart.audio_filename.replace("\\", "/")).resolve()
        if not audio.is_file() or source not in audio.parents:
            raise ValueError(f"Missing or escaping audio reference for BeatmapID {bid}")
        if audio not in audio_hashes:
            audio_hashes[audio] = file_sha256(audio)
        if audio_hashes[audio] != original["audio_sha256"] or note_content_hash(chart.notes) != original["content_sha256"]:
            raise ValueError(f"Source audio or parsed notes differ for BeatmapID {bid}")
        found.setdefault(bid, (chart, audio, original))
    missing = sorted(set(by_beatmap) - set(found))
    if missing:
        raise ValueError(f"{len(missing)} released charts are missing or have changed bytes. First IDs: {missing[:20]}")
    probe = ffprobe or shutil.which("ffprobe")
    if probe is None:
        raise FileNotFoundError("ffprobe is needed to verify source audio durations. Install FFmpeg or supply --ffprobe.")
    grouped = defaultdict(list)
    for row in found.values():
        grouped[row[2]["audio_file_id"]].append(row)
    charts, records = [], []
    if processed is not None:
        (processed / "charts").mkdir(parents=True)
    for rid, entries in sorted(grouped.items()):
        entries.sort(key=lambda value: value[0].metadata["beatmap_id"])
        ref_id = entries[0][2]["reference_beatmap_id"]
        refs = [row for row in entries if row[0].metadata["beatmap_id"] == ref_id]
        if len(refs) != 1:
            raise ValueError(f"Missing ranked timing reference for {rid}")
        reference, audio, original = refs[0]
        timing = reference.timing_points
        bars = make_bars(timing, min(c.notes[0].start_ms for c, _, _ in entries), max(c.last_event_ms for c, _, _ in entries))
        result = subprocess.run([str(probe), "-v", "error", "-show_entries", "format=duration", "-of", "json", str(audio)],
                                check=True, capture_output=True, text=True)
        duration = float(json.loads(result.stdout)["format"]["duration"])
        if not math.isfinite(duration) or abs(duration - original["duration_seconds"]) > 1e-5:
            raise ValueError(f"Source audio duration differs for {rid}")
        ids = []
        for chart, _, row in entries:
            arrays = encode_chart(chart, bars, timing)
            if (len(arrays["bar_features"]), len(arrays["event_masks"]), len(chart.notes)) != (row["n_bars"], row["n_events"], row["n_notes"]):
                raise ValueError(f"Prepared feature counts differ for {row['chart_id']}")
            cache = processed / "charts" / (row["chart_id"] + ".npz") if processed is not None else None
            if cache is not None:
                np.savez_compressed(cache, **arrays)
            ids.append(row["chart_id"])
            charts.append({"chart_id": row["chart_id"], "recording_id": rid,
                           "split_group_id": canonical_song(row["song_id"]), "split": row["split"],
                           "chart_cache_path": str(cache) if cache else None, "chart_path": str(chart.path),
                           "audio_path": str(audio), "metadata": chart.metadata, "sr": row["sr"],
                           "chart_sha256": row["chart_sha256"], "content_sha256": row["content_sha256"],
                           "n_bars": row["n_bars"], "n_events": row["n_events"], "n_notes": row["n_notes"],
                           "_check_statistics": chart_statistics(arrays["notes"], arrays["timing_points"], duration)})
        records.append({"recording_id": rid, "split_group_id": canonical_song(original["song_id"]),
                        "split": original["split"], "audio_path": str(audio), "audio_sha256": original["audio_sha256"],
                        "duration_seconds": duration, "chart_ids": ids,
                        "reference_chart_id": original["reference_chart_id"], "reference_beatmap_id": ref_id,
                        "reference_chart_sha256": original["reference_chart_sha256"]})
    return charts, records


def inspect_charts(charts: list[dict], records: list[dict]) -> list[dict]:
    recordings = {row["recording_id"]: row for row in records}
    rows = []
    for chart in charts:
        statistics = chart.pop("_check_statistics", None)
        if statistics is None:
            with np.load(chart["chart_cache_path"], allow_pickle=False) as cache:
                required = {"notes", "timing_points", "bar_bounds_ms", "bar_features", "bar_offsets", "event_masks"}
                if not required <= set(cache.files) or not all(np.isfinite(cache[name]).all() for name in cache.files):
                    raise ValueError(f"Invalid chart cache arrays: {chart['chart_id']}")
                if canonical_notes_hash(cache["notes"]) != chart["content_sha256"]:
                    raise ValueError(f"Chart note contents differ: {chart['chart_id']}")
                if (len(cache["notes"]), len(cache["bar_features"]), len(cache["event_masks"])) != (chart["n_notes"], chart["n_bars"], chart["n_events"]):
                    raise ValueError(f"Chart feature counts differ: {chart['chart_id']}")
                statistics = chart_statistics(cache["notes"], cache["timing_points"], recordings[chart["recording_id"]]["duration_seconds"])
        rows.append({"chart_id": chart["chart_id"], "song_id": chart["split_group_id"],
                     "recording_id": chart["recording_id"], "split": chart["split"], "statistics": statistics})
    return rows


def score_index(records: list[dict], score_dir: Path) -> list[dict]:
    rows = []
    for record in records:
        path = score_dir / (record["recording_id"] + ".npz")
        if not path.is_file():
            raise FileNotFoundError(f"MuScriptor score cache missing: {path}")
        with np.load(path, allow_pickle=False) as cache:
            duration = float(cache["duration"])
            metadata = json.loads(str(cache["metadata"].item()))
            _validate_amt(cache["note_events"], duration)
            if metadata.get("status") != "ok" or metadata.get("audio_sha256") != record["audio_sha256"]:
                raise ValueError(f"Transcription source identity/status differs: {record['recording_id']}")
            if metadata.get("recording_id", record["recording_id"]) != record["recording_id"]:
                raise ValueError(f"Transcription recording identity differs: {record['recording_id']}")
            # Cache duration follows decoded samples, not the container duration.
            count = len(cache["note_events"])
        rows.append({"recording_id": record["recording_id"], "song_id": record["split_group_id"],
                     "split": record["split"], "recorded_audio_sha256": record["audio_sha256"],
                     "transcription_cache_path": str(path.resolve()), "transcription_cache_sha256": file_sha256(path),
                     "estimated_music_notes": count})
    return rows


def run(args) -> dict:
    expected, splits = selection()
    source = (args.tsfm_root or args.source).resolve()
    if not source.is_dir():
        raise FileNotFoundError(source)
    output = args.output.resolve()
    if not args.check_only:
        if output.exists():
            raise FileExistsError("Choose a new output directory to preserve prior preparation")
        protected = source / "artifacts/processed" if args.tsfm_root else source
        if output == protected or protected in output.parents or output in protected.parents:
            raise ValueError("Source and output must be separate directory trees")
        if args.score_dir:
            score_source = args.score_dir.resolve()
            if output == score_source or score_source in output.parents or output in score_source.parents:
                raise ValueError("Transcription source and output must be separate directory trees")
    processed = None if args.check_only else output / "sources/artifacts/processed"
    if args.tsfm_root:
        charts, records = read_existing(source, expected)
    else:
        charts, records = raw_charts(source, expected, processed, args.ffprobe)
    validate_split_integrity(charts, records, splits)
    rows = inspect_charts(charts, records)
    scores = args.score_dir.resolve() if args.score_dir else None
    recording_rows = score_index(records, scores) if scores else None
    report = {"status": "checked", "source_mode": "existing_caches" if args.tsfm_root else "raw_ranked_maps",
              "source_writes": False, "check_only": args.check_only, "new_split": False,
              "charts": len(charts), "recordings": len(records), "songs": len(splits["groups"]),
              "raw_audio_rehashed": args.source is not None,
              "score_caches_checked": len(recording_rows) if recording_rows else 0,
              "selection_sha256": file_sha256(ROOT / "data/ranked_charts.jsonl"),
              "split_manifest_sha256": file_sha256(ROOT / "data/split_manifest.json"),
              "splits": {split: {"charts": sum(c["split"] == split for c in charts),
                                  "recordings": sum(r["split"] == split for r in records)} for split in ("train", "val", "test")}}
    if args.check_only:
        return report
    processed.mkdir(parents=True, exist_ok=True)
    write_rows(processed / "charts.jsonl", sorted(charts, key=lambda r: r["chart_id"]))
    write_rows(processed / "recordings.jsonl", sorted(records, key=lambda r: r["recording_id"]))
    write_json(processed / "split_manifest.json", splits)
    profile = {"schema_version": 1, "project": "Infinite-Chart", "profile_fit_split": "train",
               "train": training_profile(rows), "source_selection_sha256": report["selection_sha256"]}
    write_json(output / "tsfm_profile.json", profile)
    manifest = prepare_data(output / "sources", output / "chart_data")
    report["chart_preparation"] = {"path": "chart_data/dataset.json", "sha256": file_sha256(output / "chart_data/dataset.json"),
                                   "segments": len(manifest["segments"]), "splits": manifest["splits"]}
    if recording_rows is not None:
        from infinite_chart.music_training_data import prepare_music_data
        write_rows(output / "recording_index.jsonl", recording_rows)
        music = prepare_music_data(output / "chart_data/dataset.json", output / "recording_index.jsonl", output / "music_data",
                                   expected_chart_hash=report["chart_preparation"]["sha256"])
        report["music_preparation"] = {"path": "music_data/dataset.json", "sha256": file_sha256(output / "music_data/dataset.json"),
                                       "segments": len(music["segments"]), "splits": music["splits"]}
    report["status"] = "prepared"
    report["manifest_identity"] = "New preparation hashes record local provenance. Use newly trained checkpoints with these manifests."
    write_json(output / "preparation.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tsfm-root", type=Path, help="Existing source tree containing artifacts/processed")
    source.add_argument("--source", type=Path, help="Extracted ranked .osu maps and their audio files")
    parser.add_argument("--score-dir", type=Path, help="Optional directory containing verified MuScriptor <recording_id>.npz scores")
    parser.add_argument("--output", type=Path, default=ROOT / "prepared")
    parser.add_argument("--check-only", action="store_true", help="Read and validate all supplied sources without writing outputs")
    parser.add_argument("--ffprobe", help="Path to ffprobe, only needed with --source")
    args = parser.parse_args()
    report = run(args)
    print(json.dumps({key: value for key, value in report.items() if key not in ("chart_preparation", "music_preparation")}, indent=2))
    if not args.check_only:
        print(f"Wrote preparation report: {args.output.resolve() / 'preparation.json'}")


if __name__ == "__main__":
    main()
