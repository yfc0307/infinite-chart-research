"""Fresh-data registration cannot reuse mismatched checkpoint identities."""
import importlib.util
from pathlib import Path

import pytest


PATH = Path(__file__).resolve().parents[1] / "scripts/fresh_seed67_experiment.py"
SPEC = importlib.util.spec_from_file_location("fresh_seed67_experiment", PATH)
fresh = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fresh)


@pytest.fixture
def experiment(tmp_path):
    datasets = {}
    for kind in ("chart", "music"):
        folder = tmp_path / (kind + "_data")
        folder.mkdir()
        (folder / "dataset.json").write_text('{"fixture": "' + kind + '"}\n', encoding="utf-8")
        datasets[kind] = folder
    root = tmp_path / "experiment"
    protocol = fresh.freeze(root, datasets["chart"], datasets["music"], device="cpu", float32=True)
    return root, datasets, protocol


def test_new_manifests_register_all_three_seeds_without_changing_legacy_constants(experiment):
    root, datasets, protocol = experiment
    assert protocol["seeds"] == [67, 114514, 1919810]
    assert fresh.conditioning.DEFAULT_SEEDS == (20261211, 114514, 1919810)
    for kind in ("chart", "music"):
        assert protocol["datasets"][kind]["sha256"] == fresh.file_sha256(datasets[kind] / "dataset.json")
    for kind in ("conditioning", "lstm"):
        assert fresh.read_json(root / kind / "protocol.json")["seeds"] == [67, 114514, 1919810]
        assert fresh.read_json(root / "templates" / kind / "protocol.json")["seeds"] == [20261211, 114514, 1919810]


@pytest.mark.parametrize("condition", fresh.CONDITIONS)
def test_every_fresh_condition_accepts_seed67_under_its_registered_manifest(experiment, condition):
    root, datasets, protocol = experiment
    arguments = fresh.training_arguments(protocol, root, condition, 67)
    assert arguments.seed == 67
    assert arguments.data == datasets["chart" if condition == "chart" else "music"]
    assert not arguments.smoke
    assert arguments.output.name == f"{condition}_seed67"


def test_fresh_driver_rejects_an_unregistered_seed(experiment):
    root, _, protocol = experiment
    with pytest.raises(ValueError, match="Unregistered"):
        fresh.training_arguments(protocol, root, "chart", 20261211)


def test_changing_a_rebuilt_manifest_fails_before_training(experiment):
    root, datasets, _ = experiment
    (datasets["music"] / "dataset.json").write_text('{"changed": true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Frozen datasets identity changed"):
        fresh.verify(root)


def test_selection_rejects_a_run_from_a_different_manifest(experiment):
    root, _, _ = experiment
    run = root / "chart_seed67"
    fresh.atomic_json(run / "config.json", {"seed": 67, "dataset_sha256": "different"})
    fresh.atomic_json(run / "summary.json", {})
    with pytest.raises(ValueError, match="different seed or dataset"):
        fresh.freeze_selection(root)


def test_fresh_test_gate_precedes_filesystem_access(tmp_path, monkeypatch):
    monkeypatch.setattr(fresh, "verify", lambda *_: pytest.fail("Read before explicit test gate"))
    with pytest.raises(ValueError, match="allow-test"):
        fresh.evaluate_one(tmp_path, "chart", 67, "test")


def test_evaluation_requires_all_fifteen_selected_runs(experiment):
    root, _, _ = experiment
    fresh.atomic_json(root / "selected_before_test.json", {"seeds": list(fresh.SEEDS), "models": {},
                      "protocol_sha256": fresh.file_sha256(root / "protocol.json")})
    with pytest.raises(ValueError, match="All fifteen registered selections"):
        fresh.evaluate_one(root, "chart", 67, "val")


def test_fresh_protocol_cannot_overwrite_an_existing_experiment(experiment):
    root, datasets, _ = experiment
    with pytest.raises(FileExistsError, match="new empty"):
        fresh.freeze(root, datasets["chart"], datasets["music"])
