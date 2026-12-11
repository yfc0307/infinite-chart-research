"""Source timing, split and quantization regressions for chart training."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from infinite_chart.data import file_sha256
from infinite_chart.training_data import prepare_data, quantize_chart


def fixture(notes, bounds=None, timing=None, meters=None):
    bounds = np.asarray(bounds if bounds is not None else [[0, 2000], [2000, 4000]], dtype=float)
    timing = np.asarray(timing if timing is not None else [[0, 500, 4, 0]], dtype=float)
    features = np.zeros((len(bounds), 8), np.float32)
    meters = meters if meters is not None else [4] * len(bounds)
    for i, meter in enumerate(meters):
        k = max(0, np.searchsorted(timing[:, 0], bounds[i, 0], side="right") - 1)
        features[i, 0] = meter / 4
        features[i, 3] = (bounds[i, 1] - bounds[i, 0]) / timing[k, 1] / 4
        features[i, 4] = not np.isclose(features[i, 3], meter / 4)
    return np.asarray(notes, dtype=float), bounds, timing, features


class QuantizationTests(unittest.TestCase):
    def test_fractional_boundary_timestamp_carries_without_clamping(self):
        source = fixture([[1999.6, -1, 2, 0], [2500, -1, 1, 0]])
        before = source[0].copy()
        segments, audit = quantize_chart(*source)
        self.assertEqual(len(segments), 1)
        masks = segments[0]["masks"]
        self.assertEqual(masks[15], 0)
        self.assertEqual(masks[16], 4)
        self.assertEqual(audit["kept_notes"], 2)
        self.assertEqual(audit["note_quantization_counts"]["onsets_carried_to_next_bar"], 1)
        np.testing.assert_array_equal(before, source[0])

    def test_unavailable_boundary_carry_rejects_the_source_bar(self):
        segments, audit = quantize_chart(*fixture([[1999.6, -1, 2, 0]], bounds=[[0, 2000]]))
        self.assertEqual(segments, [])
        self.assertEqual(audit["bar_rejection_reasons"]["unavailable_boundary_carry"], 1)
        self.assertEqual(audit["dropped_notes"], 1)

    def test_rejected_bar_does_not_remove_a_chain_of_valid_boundary_carries(self):
        segments, audit = quantize_chart(*fixture([[500, -1, 0, 0], [1999.6, -1, 1, 0], [3999.6, -1, 2, 0]]))
        self.assertEqual([(s["source_bar_start"], s["source_bar_end"]) for s in segments], [(0, 1)])
        self.assertEqual(audit["kept_notes"], 1)
        # A conflicting prior bar does not invalidate a correctly quantized
        # onset at the beginning of the next bar.
        segments, audit = quantize_chart(*fixture([[125, -1, 0, 0], [180, -1, 0, 0], [1999.6, -1, 1, 0]]))
        self.assertEqual(segments[0]["source_bar_start"], 1)
        self.assertEqual(segments[0]["masks"][0], 2)
        self.assertEqual(audit["kept_notes"], 1)

    def test_holds_cross_bars_and_duration_caps_are_explicit(self):
        segments, audit = quantize_chart(*fixture([[0, 2000, 0, 1], [500, 520, 1, 1], [1500, 2500, 2, 1]]))
        d = segments[0]["durations"]
        self.assertEqual(d[0, 0], 8)
        self.assertEqual(d[4, 1], 1)
        self.assertEqual(d[12, 2], 8)
        self.assertEqual(audit["kept_holds_capped_to_two_beats"], 1)
        self.assertEqual(audit["kept_holds_raised_to_one_step"], 1)
        self.assertEqual(audit["kept_holds"], 3)
        self.assertEqual(segments[0]["controls"][0, 0], 3 / 16)

    def test_mixed_meter_and_tempo_changes_break_segments(self):
        segments, audit = quantize_chart(*fixture(
            [[500, -1, 0, 0], [2500, -1, 0, 0], [3900, -1, 1, 0]],
            bounds=[[0, 2000], [2000, 3500], [3500, 5100]],
            timing=[[0, 500, 4, 0], [2000, 500, 3, 0], [3500, 400, 4, 0]], meters=[4, 3, 4]))
        self.assertEqual([(s["source_bar_start"], s["source_bar_end"]) for s in segments], [(0, 1), (2, 3)])
        self.assertEqual([s["bpm"] for s in segments], [120, 150])
        self.assertEqual(audit["unsupported_bars"], 1)
        self.assertEqual(audit["kept_notes"], 2)
        adjacent, _ = quantize_chart(*fixture([[500, -1, 0, 0], [2400, -1, 1, 0]],
                                              bounds=[[0, 2000], [2000, 3600]],
                                              timing=[[0, 500, 4, 0], [2000, 400, 4, 0]]))
        self.assertEqual(len(adjacent), 2)

    def test_internal_timing_reset_is_not_treated_as_an_ordinary_bar(self):
        segments, audit = quantize_chart(*fixture([[500, -1, 0, 0], [2500, -1, 1, 0]],
                                                 timing=[[0, 500, 4, 0], [1000, 500, 4, 0]]))
        self.assertEqual(audit["unsupported_bars"], 1)
        self.assertEqual(segments[0]["source_bar_start"], 1)

    def test_quantization_collision_rejects_a_bar_without_merging(self):
        segments, audit = quantize_chart(*fixture([[125, -1, 0, 0], [180, -1, 0, 0], [2250, -1, 1, 0]]))
        self.assertEqual(audit["note_quantization_counts"]["quantized_same_lane_collision_pairs"], 1)
        self.assertEqual(audit["kept_notes"], 1)
        self.assertEqual(segments[0]["source_bar_start"], 1)
        self.assertEqual(int(segments[0]["masks"][2]), 2)

    def test_bar_rejection_does_not_cut_a_hold_into_orphan_fragments(self):
        segments, audit = quantize_chart(*fixture(
            [[1750, 2250, 0, 1], [2100, -1, 1, 0], [2140, -1, 1, 0], [4500, -1, 2, 0]],
            bounds=[[0, 2000], [2000, 4000], [4000, 6000]]))
        self.assertEqual([(s["source_bar_start"], s["source_bar_end"]) for s in segments], [(2, 3)])
        self.assertEqual(audit["kept_notes"], 1)
        self.assertGreater(audit["bar_rejection_reasons"]["event_crosses_rejected_bar"], 0)

    def test_controls_count_chord_members_and_source_constraints_remain_labels(self):
        segments, audit = quantize_chart(*fixture([[0, -1, 0, 0], [0, -1, 1, 0], [0, -1, 2, 0],
                                                 [500, 750, 3, 1], [750, -1, 3, 0]]))
        self.assertEqual(audit["kept_notes"], 5)
        self.assertEqual(segments[0]["masks"][0], 7)
        np.testing.assert_allclose(segments[0]["controls"][0], [5 / 16, 1 / 3, 1 / 5])
        np.testing.assert_array_equal(segments[0]["phase"], np.tile(np.arange(16), 2))


class ManifestTests(unittest.TestCase):
    def test_split_membership_source_integrity_and_segment_hashes(self):
        temporary_root = Path(__file__).resolve().parents[1] / "artifacts/test_tmp"
        temporary_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as directory:
            root = Path(directory)
            source = root / "artifacts/processed"
            source.mkdir(parents=True)
            charts, recordings, groups = [], [], []
            original_hashes = {}
            for i, split in enumerate(("train", "val", "test")):
                cid, rid, sid = f"chart_{i}", f"rec_{i}", f"song_{i}"
                data = fixture([[500, -1, i, 0]])
                cache = source / f"{cid}.npz"
                np.savez_compressed(cache, notes=data[0], bar_bounds_ms=data[1], timing_points=data[2], bar_features=data[3])
                original_hashes[cache] = file_sha256(cache)
                charts.append({"chart_id": cid, "recording_id": rid, "split_group_id": sid, "split": split,
                               "chart_cache_path": str(cache), "sr": 3.5})
                recordings.append({"recording_id": rid, "split_group_id": sid, "split": split, "chart_ids": [cid]})
                groups.append({"split_group_id": sid, "split": split, "recording_ids": [rid]})
            for filename, rows in (("charts.jsonl", charts), ("recordings.jsonl", recordings)):
                (source / filename).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            (source / "split_manifest.json").write_text(json.dumps({"seed": 20261202, "groups": groups}), encoding="utf-8")
            output = root / "training_output"
            report = prepare_data(root, output)
            self.assertEqual({s["split"] for s in report["segments"]}, {"train", "val", "test"})
            for segment in report["segments"]:
                self.assertEqual(segment["sha256"], file_sha256(output / segment["path"]))
                chart = next(c for c in charts if c["chart_id"] == segment["chart_id"])
                self.assertEqual(segment["song_id"], chart["split_group_id"])
                self.assertEqual(segment["split"], chart["split"])
            for path, digest in original_hashes.items():
                self.assertEqual(file_sha256(path), digest)
            self.assertFalse(report["source_modified"])


if __name__ == "__main__":
    unittest.main()
