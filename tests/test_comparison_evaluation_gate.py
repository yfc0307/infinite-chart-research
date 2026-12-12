"""Selection/provenance failures must precede any held-out data loading."""
from pathlib import Path
import json
import tempfile

import pytest
import torch

from infinite_chart import evaluate_music_comparisons as gate
from infinite_chart.conditioning_comparison import freeze_protocol as freeze_training
from infinite_chart.music_comparison_analysis import freeze_protocol as freeze_analysis
from infinite_chart.music_model import MusicModelConfig, MusicTransformer


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def workspace():
    base = Path(__file__).resolve().parents[1] / "artifacts/test_tmp"
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as folder:
        root = Path(folder) / "comparison"
        data = Path(folder) / "data"
        write_json(data / "dataset.json", {})
        freeze_training(data, root)
        freeze_analysis(root)
        write_json(root / "empirical_verified/selection.json", {
            "protocol": {"dataset_sha256": gate.file_sha256(data / "dataset.json")},
            "test_evaluated": False, "models": {}})
        yield root, data


@pytest.fixture
def forbid_dataset_load(monkeypatch):
    calls = []

    def forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("Held-out dataset must not load before the selection gate passes")

    monkeypatch.setattr(gate, "MusicWindowDataset", forbidden)
    yield calls
    assert not calls


def first_neural_run(root, data):
    config = MusicModelConfig(d_model=8, n_layers=1, n_heads=2, feedforward=16, context_steps=4)
    model = MusicTransformer(config)
    folder = root / "chart_structure_seed20261211"
    folder.mkdir()
    payload = {"model_kind": "music_conditioning_comparison", "variant": "chart_structure",
               "seed": 20261211, "protocol_sha256": gate.file_sha256(root / "protocol.json"),
               "dataset_sha256": gate.file_sha256(data / "dataset.json"),
               "model_config": vars(config), "model_state": model.state_dict()}
    checkpoint = folder / "best.pt"
    torch.save(payload, checkpoint)
    summary = {"state": "complete", "test_evaluated": False, "smoke": False,
               "variant": payload["variant"], "seed": payload["seed"],
               "protocol_sha256": payload["protocol_sha256"], "dataset_sha256": payload["dataset_sha256"],
               "checkpoint_sha256": {"best.pt": gate.file_sha256(checkpoint)}, "best_epoch": 1}
    write_json(folder / "summary.json", summary)
    return folder, payload, summary


@pytest.mark.parametrize("field,value", [("variant", "music_history"), ("seed", 114514),
                                        ("protocol_sha256", "0" * 64)])
def test_neural_summary_identity_mismatch_cannot_freeze(workspace, forbid_dataset_load, field, value):
    root, data = workspace
    folder, _, summary = first_neural_run(root, data)
    summary[field] = value
    write_json(folder / "summary.json", summary)
    with pytest.raises(ValueError, match="run labels or protocol"):
        gate.freeze_selection(root, data, root / "unused_historical.pt")
    assert not (root / "selected_before_test.json").exists()


@pytest.mark.parametrize("field,value", [("variant", "music_history"), ("seed", 114514),
                                        ("protocol_sha256", "0" * 64)])
def test_neural_checkpoint_identity_mismatch_cannot_freeze(workspace, forbid_dataset_load, field, value):
    root, data = workspace
    folder, payload, summary = first_neural_run(root, data)
    payload[field] = value
    torch.save(payload, folder / "best.pt")
    summary["checkpoint_sha256"]["best.pt"] = gate.file_sha256(folder / "best.pt")
    write_json(folder / "summary.json", summary)
    with pytest.raises(ValueError, match="Checkpoint metadata differs"):
        gate.freeze_selection(root, data, root / "unused_historical.pt")
    assert not (root / "selected_before_test.json").exists()


def test_neural_checkpoint_hash_mismatch_cannot_freeze(workspace, forbid_dataset_load):
    root, data = workspace
    folder, _, _ = first_neural_run(root, data)
    with (folder / "best.pt").open("ab") as handle:
        handle.write(b"modified")
    with pytest.raises(ValueError, match="Selected checkpoint changed"):
        gate.freeze_selection(root, data, root / "unused_historical.pt")
    assert not (root / "selected_before_test.json").exists()


def synthetic_selection(root, data):
    for name in ("empirical_verified/protocol.json", "empirical_verified/calibration_protocol.json",
                 "empirical_verified/calibration.json"):
        write_json(root / name, {})
    checkpoint = root / "empirical_verified/reference.pt"
    checkpoint.write_bytes(b"frozen checkpoint bytes")
    result = {"dataset_sha256": gate.file_sha256(data / "dataset.json"),
              "source_sha256": {name: gate.file_sha256(Path(gate.__file__).parent / name) for name in gate.SOURCES},
              "selected": [{"kind": "empirical", "name": "reference", "checkpoint": "empirical_verified/reference.pt",
                            "sha256": gate.file_sha256(checkpoint)}]}
    for key, name in (("training_protocol_sha256", "protocol.json"),
                      ("analysis_protocol_sha256", "analysis_protocol.json"),
                      ("empirical_protocol_sha256", "empirical_verified/protocol.json"),
                      ("empirical_selection_sha256", "empirical_verified/selection.json"),
                      ("calibration_protocol_sha256", "empirical_verified/calibration_protocol.json"),
                      ("calibration_selection_sha256", "empirical_verified/calibration.json")):
        result[key] = gate.file_sha256(root / name)
    write_json(root / "selected_before_test.json", result)
    return result


def test_missing_freeze_blocks_test_dataset_loading(workspace, forbid_dataset_load):
    root, data = workspace
    with pytest.raises(FileNotFoundError):
        gate.evaluate_suite(root, data, "test", device="cpu")


def test_modified_frozen_checkpoint_blocks_test_dataset_loading(workspace, forbid_dataset_load):
    root, data = workspace
    synthetic_selection(root, data)
    (root / "empirical_verified/reference.pt").write_bytes(b"changed checkpoint bytes")
    with pytest.raises(ValueError, match="Frozen checkpoint changed"):
        gate.evaluate_suite(root, data, "test", device="cpu")


def test_modified_frozen_protocol_blocks_test_dataset_loading(workspace, forbid_dataset_load):
    root, data = workspace
    synthetic_selection(root, data)
    write_json(root / "protocol.json", {"changed": True})
    with pytest.raises(ValueError, match="Frozen protocol changed"):
        gate.evaluate_suite(root, data, "test", device="cpu")


def test_modified_dataset_manifest_blocks_test_dataset_loading(workspace, forbid_dataset_load):
    root, data = workspace
    synthetic_selection(root, data)
    write_json(data / "dataset.json", {"changed": True})
    with pytest.raises(ValueError, match="Dataset changed"):
        gate.evaluate_suite(root, data, "test", device="cpu")
