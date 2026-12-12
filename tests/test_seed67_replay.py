"""Check package identity boundaries for the seed-67 replication replay."""
import importlib.util
import hashlib
from pathlib import Path

import pytest


PATH = Path(__file__).resolve().parents[1] / "scripts/replay_seed67_replication.py"
SPEC = importlib.util.spec_from_file_location("seed67_replay", PATH)
replay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(replay)


@pytest.fixture
def records(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "REPOSITORY", tmp_path)
    path = tmp_path / "experiments/seed67_replication/protocol.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"path": "prepared/chart_data", "seeds": [67, 114514, 1919810]}\n', encoding="utf-8")
    row = {"packaged": path.relative_to(tmp_path).as_posix(), "source_sha256": "a" * 64,
           "packaged_sha256": replay.digest(path), "changes": "paths or log references normalized"}
    provenance = {"files": [row], "reference_files": [], "source_sha256": {},
                  "preserved_files_sha256": {}, "reference_package_provenance_sha256": {}}
    return path, row, provenance


def test_frozen_references_use_original_hash_after_path_normalization(records):
    path, row, provenance = records
    index = replay.verify_file_records(provenance)
    replay.source_identity(index, path, row["source_sha256"])
    with pytest.raises(ValueError, match="Original frozen identity differs"):
        replay.source_identity(index, path, row["packaged_sha256"])


def test_changed_packaged_report_is_rejected(records):
    path, _, provenance = records
    path.write_text('{"seeds": [20261211, 114514, 1919810]}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Packaged file changed"):
        replay.verify_file_records(provenance)


def test_unchanged_artifact_requires_equal_hashes(records):
    _, row, provenance = records
    row["changes"] = "none"
    with pytest.raises(ValueError, match="unequal source and package hashes"):
        replay.verify_file_records(provenance)


def test_duplicate_checkpoint_alias_can_share_identical_byte_identity(records):
    path, row, provenance = records
    provenance["reference_files"].append({**row, "source": "another/checkpoint/path"})
    assert len(replay.verify_file_records(provenance)) == 1


def test_conflicting_original_identities_are_rejected(records):
    _, row, provenance = records
    provenance["reference_files"].append({**row, "source_sha256": "b" * 64})
    with pytest.raises(ValueError, match="Conflicting package provenance"):
        replay.verify_file_records(provenance)


@pytest.mark.parametrize("field", ["preserved_files_sha256", "reference_package_provenance_sha256"])
def test_prior_package_and_player_integrity_remain_required(records, field):
    path, _, provenance = records
    provenance[field][path.relative_to(replay.REPOSITORY).as_posix()] = "b" * 64
    with pytest.raises(ValueError, match="Frozen or preserved file changed"):
        replay.verify_file_records(provenance)


def test_package_paths_cannot_escape_repository(records):
    _, row, provenance = records
    row["packaged"] = "../outside.json"
    with pytest.raises(ValueError, match="outside the repository"):
        replay.verify_file_records(provenance)


@pytest.mark.parametrize("folder", ["experiments/seed67_replication", "experiments/generator_seed_replications", "artifacts", "src", "scripts", "tests"])
def test_replay_cannot_overwrite_frozen_package(records, folder):
    with pytest.raises(ValueError, match="outside frozen records"):
        replay.replay(replay.REPOSITORY / "experiments/seed67_replication", "test", replay.REPOSITORY / folder)


def test_changed_replayed_statistic_is_rejected():
    with pytest.raises(ValueError, match="Replayed value differs"):
        replay.equivalent({"sample_sd": 0.1}, {"sample_sd": 0.2})


def test_literal_metric_digest_preserves_windows_newlines(tmp_path):
    literal = b'{\r\n    "loss": 1.25,\r\n    "counts": [1, 2]\r\n  }'
    path = tmp_path / "report.json"
    path.write_bytes(b'{\r\n  "metrics": ' + literal + b',\r\n  "seed": 67\r\n}\r\n')
    assert replay.metrics_literal_digest(path) == hashlib.sha256(literal).hexdigest()


def test_equal_metric_values_do_not_hide_changed_literal_bytes(tmp_path):
    raw = tmp_path / "raw.json"
    changed = tmp_path / "changed.json"
    raw.write_bytes(b'{"metrics": {\r\n  "loss": 1.25\r\n}}')
    changed.write_bytes(raw.read_bytes().replace(b'\r\n', b'\n'))
    assert replay.read(raw) == replay.read(changed)
    assert replay.metrics_literal_digest(raw) != replay.metrics_literal_digest(changed)
