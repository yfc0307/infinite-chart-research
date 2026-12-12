"""Check portable replay identity gates without loading model checkpoints."""
import importlib.util
from pathlib import Path

import pytest


PATH = Path(__file__).resolve().parents[1] / "scripts/replay_generator_seed_replication.py"
SPEC = importlib.util.spec_from_file_location("generator_seed_replay", PATH)
replay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(replay)


@pytest.fixture
def record_fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "REPOSITORY", tmp_path)
    path = tmp_path / "experiments/replications/protocol.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"path": "prepared/chart_data", "value": 0.25}\n', encoding="utf-8")
    record = {"packaged": path.relative_to(tmp_path).as_posix(),
              "packaged_sha256": replay.digest(path), "source_sha256": "a" * 64,
              "changes": "paths or log references normalized"}
    provenance = {"files": [record], "source_sha256": {}, "preserved_files_sha256": {}}
    return path, record, provenance


def test_normalized_file_retains_its_original_identity(record_fixture):
    path, record, provenance = record_fixture
    records = replay.verify_file_records(provenance)
    replay.source_identity(records, path, record["source_sha256"])
    with pytest.raises(ValueError, match="Original frozen identity differs"):
        replay.source_identity(records, path, record["packaged_sha256"])


def test_changed_packaged_report_fails_before_replay(record_fixture):
    path, _, provenance = record_fixture
    path.write_text('{"value": 0.5}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Packaged file changed"):
        replay.verify_file_records(provenance)


def test_unchanged_file_requires_equal_hashes(record_fixture):
    _, record, provenance = record_fixture
    record["changes"] = "none"
    with pytest.raises(ValueError, match="unequal source and package hashes"):
        replay.verify_file_records(provenance)


def test_prior_records_remain_in_integrity_check(record_fixture):
    path, _, provenance = record_fixture
    provenance["preserved_files_sha256"][path.relative_to(replay.REPOSITORY).as_posix()] = "b" * 64
    with pytest.raises(ValueError, match="Frozen or preserved file changed"):
        replay.verify_file_records(provenance)


def test_duplicate_provenance_is_rejected(record_fixture):
    _, record, provenance = record_fixture
    provenance["files"].append(dict(record))
    with pytest.raises(ValueError, match="Duplicate package provenance"):
        replay.verify_file_records(provenance)


def test_paths_cannot_escape_package(record_fixture):
    _, record, provenance = record_fixture
    record["packaged"] = "../outside.json"
    with pytest.raises(ValueError, match="outside the repository"):
        replay.verify_file_records(provenance)


@pytest.mark.parametrize("folder", ["experiments/replications", "experiments/music_comparisons", "artifacts", "src", "scripts", "tests"])
def test_replay_does_not_overwrite_frozen_records(record_fixture, folder):
    root = replay.REPOSITORY / "experiments/replications"
    with pytest.raises(ValueError, match="outside frozen package records"):
        replay.replay(root, "test", replay.REPOSITORY / folder)


def test_numerically_changed_summary_is_rejected():
    with pytest.raises(ValueError, match="Replayed value differs"):
        replay.equivalent({"sample_sd": 0.5}, {"sample_sd": 0.25})
