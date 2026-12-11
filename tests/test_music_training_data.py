"""Music pseudo-label preparation, chart timing and provenance regressions."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from infinite_chart.data import file_sha256
from infinite_chart.music_training_data import (build_chart_targets, clean_transcription,
                                                 closest_matches, prepare_music_data,
                                                 segment_quality, validate_prepared)


def segment(notes=(), start=0.0, steps=16, bpm=120.0, name="part"):
    masks = np.zeros(steps, np.uint8)
    durations = np.zeros((steps, 4), np.uint8)
    for step, lane, length in notes:
        masks[step] |= 1 << lane
        durations[step, lane] = length
    return {"path": f"segments/{name}.npz", "steps": steps, "bpm": bpm,
            "source_start_ms": start * 1000, "source_end_ms": (start + steps * 15 / bpm) * 1000,
            "source_bar_start": 0, "source_bar_end": steps // 16, "source_star_rating": 3.5,
            "arrays": {"masks": masks, "durations": durations,
                       "phase": (np.arange(steps) % 16).astype(np.uint8)}}


def events(rows):
    return np.asarray(rows, np.float64).reshape(-1, 5)


class MusicTargetTests(unittest.TestCase):
    def test_cleaning_preserves_source_and_rejects_inconsistent_drums(self):
        raw = events([[.1, 0, 50, 0, 0], [.2, .1, 60, 0, 0], [.2, .1, 60, 0, 0], [.3, .1, 38, 128, 1]])
        before = raw.copy()
        cleaned, audit = clean_transcription(raw, 2)
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(audit["zero_duration_events_removed"], 1)
        self.assertEqual(audit["exact_positive_source_duplicates_removed"], 1)
        np.testing.assert_array_equal(raw, before)
        with self.assertRaisesRegex(ValueError, "drum program"):
            clean_transcription(events([[.1, .1, 38, 0, 1]]), 2)

    def test_closest_pair_is_one_to_one_and_holds_require_melody(self):
        raw = events([[.010, .1, 36, 128, 1], [.020, .1, 60, 0, 0], [.200, .1, 62, 0, 0]])
        matches = closest_matches(np.asarray([0, 0, .125]), np.asarray([False, True, False]), raw)
        np.testing.assert_array_equal(matches, [0, 1, 2])
        self.assertEqual(len(set(matches)), 3)
        self.assertEqual(closest_matches(np.asarray([0]), np.asarray([True]), raw[:1])[0], -1)

    def test_unknown_anchors_are_masked_and_chart_inputs_are_exact(self):
        source = segment([(0, 0, 0), (8, 2, 4)])
        result, _ = build_chart_targets([source], events([[0, .1, 36, 128, 1]]))
        a = result[0]["arrays"]
        np.testing.assert_array_equal(a["chart_masks"], source["arrays"]["masks"])
        np.testing.assert_array_equal(a["chart_durations"], source["arrays"]["durations"])
        self.assertEqual(a["chart_roles"][0, 0], 1)
        self.assertTrue(a["anchor_valid"][0, 0])
        self.assertEqual(a["chart_roles"][8, 2], 7)
        self.assertFalse(a["anchor_valid"][8, 2])
        self.assertFalse(a["anchors"][8, 2].any())
        self.assertEqual(int(a["background_count"].sum()), 0)

    def test_global_matching_never_reuses_an_event_across_segment_boundary(self):
        first = segment([(15, 0, 0)], name="first")
        second = segment([(0, 1, 0)], start=2, name="second")
        outputs, audit = build_chart_targets([first, second], events([[1.94, .1, 60, 0, 0]]))
        self.assertEqual(sum(int(r["arrays"]["anchor_valid"].sum()) for r in outputs), 1)
        np.testing.assert_array_equal(audit["cleaned_amt_index"], [-1, 0])
        self.assertEqual(outputs[1]["counts"]["matched_anchors_from_adjacent_segment"], 1)
        self.assertEqual(sum(int(r["arrays"]["background_count"].sum()) for r in outputs), 0)

    def test_duplicate_backgrounds_merge_and_anchor_duplicate_is_removed(self):
        source = segment([(0, 0, 0)])
        raw = events([[0, .1, 60, 0, 0], [.01, .2, 60, 0, 0],
                      [.02, .2, 62, 0, 0], [.03, .4, 62, 0, 0]])
        result, _ = build_chart_targets([source], raw)
        a, counts = result[0]["arrays"], result[0]["counts"]
        self.assertEqual(a["background_count"][0], 1)
        np.testing.assert_array_equal(a["background"][0, 0], [62, 3, 0])
        self.assertEqual(counts["background_duplicates_against_anchors_removed"], 1)
        self.assertEqual(counts["background_quantized_duplicates_merged"], 1)

    def test_background_canonical_slots_and_overflow_accounting(self):
        raw = events([[.5, .1, p, 8 if p % 2 else 0, 0] for p in range(50, 64)])
        result, _ = build_chart_targets([segment()], raw)
        a, counts = result[0]["arrays"], result[0]["counts"]
        self.assertEqual(a["background_count"][4], 12)
        self.assertEqual(counts["background_events_dropped_for_capacity"], 2)
        self.assertEqual(counts["background_events_retained"], 12)
        self.assertEqual(a["background"][4, 0, 0], 50)
        self.assertEqual(a["background"][4, 7, 0], 51)
        self.assertFalse(a["background"][0].any())

    def test_bar_carry_endpoint_drop_and_duration_adjustments(self):
        raw = events([[.5, 4, 50, 0, 0], [1.99, .1, 60, 0, 0], [3.875, .5, 62, 0, 0], [3.99, .1, 64, 0, 0]])
        result, _ = build_chart_targets([segment(steps=32)], raw)
        a, counts = result[0]["arrays"], result[0]["counts"]
        self.assertEqual(a["background_count"][16], 1)
        self.assertEqual(a["background"][4, 0, 1], 16)
        self.assertEqual(a["background"][31, 0, 1], 1)
        self.assertEqual(counts["background_onsets_dropped_outside_grid"], 1)
        self.assertEqual(counts["background_duration_capped_to_16"], 1)
        self.assertEqual(counts["background_duration_clipped_to_segment_end"], 1)

    def test_extreme_frames_exclude_whole_segment_including_boundary(self):
        raw = events([[1.99, .001, p, 0, 0] for p in range(33)])
        audit = segment_quality(raw, segment())
        self.assertTrue(audit["excluded"])
        self.assertEqual(audit["cleaned_onsets_rounding_outside_segment"], 33)
        self.assertEqual(audit["maximum_cleaned_events_in_grid_frame"], 33)
        self.assertFalse(segment_quality(raw[:32], segment())["excluded"])


class MusicManifestTests(unittest.TestCase):
    def test_end_to_end_split_inheritance_hashes_and_source_integrity(self):
        temporary_root = Path(__file__).resolve().parents[1] / "artifacts/test_tmp"
        temporary_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as directory:
            root = Path(directory)
            source_dir = root / "source"
            (source_dir / "segments").mkdir(parents=True)
            rows, recordings, before = [], [], {}
            for i, split in enumerate(("train", "val", "test")):
                s = segment([(0, i, 0)], name=f"chart_{i}")
                chart_path = source_dir / s["path"]
                np.savez_compressed(chart_path, **s.pop("arrays"))
                s.update(sha256=file_sha256(chart_path), split=split, chart_id=f"chart_{i}",
                         recording_id=f"rec_{i}", song_id=f"song_{i}")
                rows.append(s)
                before[chart_path] = file_sha256(chart_path)
                amt_path = source_dir / f"rec_{i}.npz"
                raw = events([[0, .1, 60, 0, 0], [.5, .1, 48, 32, 0], [2.5, .1, 60, 0, 0]])
                np.savez_compressed(amt_path, note_events=raw, duration=3.0,
                                    metadata=json.dumps({"status": "ok", "audio_sha256": f"hash_{i}", "recording_id": f"rec_{i}"}))
                before[amt_path] = file_sha256(amt_path)
                recordings.append({"recording_id": f"rec_{i}", "song_id": f"song_{i}", "split": split,
                                   "transcription_cache_path": str(amt_path), "transcription_cache_sha256": before[amt_path],
                                   "recorded_audio_sha256": f"hash_{i}"})
            chart_manifest = source_dir / "dataset.json"
            chart_manifest.write_text(json.dumps({"schema_version": 1, "split_seed": 42, "segments": rows}), encoding="utf-8")
            index = source_dir / "recording_index.jsonl"
            index.write_text("".join(json.dumps(r) + "\n" for r in recordings), encoding="utf-8")
            output = root / "music"
            report = prepare_music_data(chart_manifest, index, output, expected_chart_hash=None)
            self.assertEqual(report["kind"], "music")
            self.assertEqual(report["schema_version"], 1)
            self.assertEqual(report["source_split_seed"], 42)
            self.assertEqual(report["validation"]["segments_checked"], 3)
            self.assertEqual(report["source_chart_manifest_sha256"], file_sha256(chart_manifest))
            for split in ("train", "val", "test"):
                self.assertEqual(report["splits"][split]["chart_anchor_match_fraction"], 1)
                self.assertEqual(report["splits"][split]["unique_cleaned_onsets_outside_all_retained_chart_regions"], 1)
            for path, digest in before.items():
                self.assertEqual(file_sha256(path), digest)
            validate_prepared(report, output, chart_manifest)
            with self.assertRaises(FileExistsError):
                prepare_music_data(chart_manifest, index, output, expected_chart_hash=None)
            recordings[0]["split"] = "test"
            index.write_text("".join(json.dumps(r) + "\n" for r in recordings), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "partition mismatch"):
                prepare_music_data(chart_manifest, index, root / "bad", expected_chart_hash=None)


if __name__ == "__main__":
    unittest.main()
