"""Portable source loading preserves identities and refuses altered inputs."""
from argparse import Namespace
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_sources as preparation
from _osu_source import Chart, Note, TimingPoint, encode_chart, make_bars


def sources(tmp_path, monkeypatch):
    source = tmp_path / "source"
    processed = source / "artifacts/processed"
    (processed / "charts").mkdir(parents=True)
    scores = tmp_path / "scores"
    scores.mkdir()
    release = tmp_path / "release/data"
    release.mkdir(parents=True)
    expected, charts, records, groups = [], [], [], []
    for i, split in enumerate(("train", "val", "test")):
        cid, rid, sid = f"chart_{i}", f"rec_{i}", f"family_{i}"
        timing = [TimingPoint(0, 500)]
        notes = [Note(500, -1, i, 0), Note(2500, -1, i, 0)]
        model = Chart(Path("unused.osu"), "unused.wav", {"beatmap_id": i + 1}, notes, timing, 14)
        arrays = encode_chart(model, make_bars(timing, 0, 3500), timing)
        np.savez_compressed(processed / "charts" / (cid + ".npz"), **arrays)
        digest = preparation.canonical_notes_hash(arrays["notes"])
        row = {"chart_id": cid, "recording_id": rid, "split_group_id": sid, "split": split,
               "chart_cache_path": f"charts/{cid}.npz", "chart_sha256": f"chart_hash_{i}",
               "content_sha256": digest, "metadata": {"beatmap_id": i + 1}, "sr": 3.5,
               "n_notes": 2, "n_bars": len(arrays["bar_features"]), "n_events": len(arrays["event_masks"])}
        charts.append(row)
        records.append({"recording_id": rid, "split_group_id": sid, "split": split,
                        "chart_ids": [cid], "audio_sha256": f"audio_hash_{i}", "duration_seconds": 4.})
        groups.append({"split_group_id": sid, "split": split, "recording_ids": [rid]})
        expected.append({"chart_id": cid, "audio_file_id": rid, "song_id": sid, "split": split,
                         "audio_sha256": f"audio_hash_{i}", "chart_sha256": f"chart_hash_{i}",
                         "content_sha256": digest, "beatmap_id": i + 1, "duration_seconds": 4.})
        np.savez_compressed(scores / (rid + ".npz"),
            note_events=np.asarray([[.5, .125, 60, 0, 0], [2.5, .125, 60, 0, 0]], np.float32),
            duration=np.asarray(4., np.float64),
            metadata=np.asarray(json.dumps({"status": "ok", "recording_id": rid, "audio_sha256": f"audio_hash_{i}"})))
    split_manifest = {"schema_version": 1, "seed": 20261202, "groups": groups}
    preparation.write_rows(processed / "charts.jsonl", charts)
    preparation.write_rows(processed / "recordings.jsonl", records)
    preparation.write_json(processed / "split_manifest.json", split_manifest)
    preparation.write_rows(release / "ranked_charts.jsonl", expected)
    preparation.write_json(release / "split_manifest.json", split_manifest)
    monkeypatch.setattr(preparation, "ROOT", release.parent)
    return source, scores


def args(source, scores, output, check_only=False):
    return Namespace(tsfm_root=source, source=None, score_dir=scores, output=output, check_only=check_only, ffprobe=None)


def test_full_portable_preparation_keeps_splits_and_sources(tmp_path, monkeypatch):
    source, scores = sources(tmp_path, monkeypatch)
    original = {p: preparation.file_sha256(p) for parent in (source, scores) for p in parent.rglob("*") if p.is_file()}
    output = tmp_path / "prepared"
    result = preparation.run(args(source, scores, output))
    assert result["status"] == "prepared"
    assert result["music_preparation"]["segments"] == 3
    assert set(result["music_preparation"]["splits"]) == {"train", "val", "test"}
    music = json.loads((output / "music_data/dataset.json").read_text())
    assert music["source_chart_manifest_sha256"] == preparation.file_sha256(output / "chart_data/dataset.json")
    assert all(preparation.file_sha256(path) == digest for path, digest in original.items())
    with pytest.raises(FileExistsError):
        preparation.run(args(source, scores, output))


def test_check_only_creates_no_outputs(tmp_path, monkeypatch):
    source, scores = sources(tmp_path, monkeypatch)
    output = tmp_path / "unused"
    result = preparation.run(args(source, scores, output, True))
    assert result["charts"] == result["score_caches_checked"] == 3
    assert not output.exists()


def test_changed_chart_or_score_identity_is_rejected(tmp_path, monkeypatch):
    source, scores = sources(tmp_path, monkeypatch)
    path = source / "artifacts/processed/charts/chart_0.npz"
    with np.load(path, allow_pickle=False) as cache:
        arrays = {key: cache[key].copy() for key in cache.files}
    arrays["notes"][0, 2] = 3
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="Chart note contents differ"):
        preparation.run(args(source, scores, tmp_path / "unused", True))
    records = preparation.read_jsonl(source / "artifacts/processed/recordings.jsonl")
    np.savez_compressed(scores / "rec_0.npz", note_events=np.empty((0, 5)), duration=4.,
                        metadata=json.dumps({"status": "ok", "recording_id": "rec_0", "audio_sha256": "wrong"}))
    with pytest.raises(ValueError, match="source identity"):
        preparation.score_index(records, scores)


def test_output_cannot_overwrite_source_cache_tree(tmp_path, monkeypatch):
    source, scores = sources(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="separate directory"):
        preparation.run(args(source, scores, source / "artifacts/processed/new"))
