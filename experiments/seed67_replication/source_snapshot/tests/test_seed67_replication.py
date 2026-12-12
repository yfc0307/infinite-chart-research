"""Seed replacement leaves data, objectives and training implementation fixed."""
import ast
from copy import deepcopy
import inspect
from pathlib import Path

import pytest

from infinite_chart import seed67_replication as replication


def protocol_stub():
    references = {}
    for condition in replication.CONDITIONS:
        path = replication.retained_run(replication.PROJECT, condition, 114514)
        references[condition] = {"settings": replication.read_json(path / "config.json")}
    return {"references": references, "datasets": {"music": {"path": str(replication.PROJECT / "artifacts/music_training/data/dataset.json")}}}


@pytest.mark.parametrize("condition", ["chart", "music"])
def test_chart_and_role_conditioned_arguments_only_change_seed_and_output(tmp_path, condition):
    protocol = protocol_stub()
    args = vars(replication.make_arguments(protocol, tmp_path, condition))
    source = protocol["references"][condition]["settings"]
    for key in replication.TRAIN_ARGUMENTS:
        if key in ("seed", "output"):
            continue
        assert args[key] == (Path(source[key]) if key == "data" else source[key])
    assert args["seed"] == 67


@pytest.mark.parametrize("condition", ["music_history", "chart_structure", "lstm"])
def test_role_free_trainers_receive_seed67_and_exact_runtime_controls(tmp_path, condition):
    args = replication.make_arguments(protocol_stub(), tmp_path, condition)
    assert (args.seed, args.threads, args.float32, args.smoke, args.device) == (67, 4, False, False, "auto")
    assert args.output.name == f"{condition}_seed67"
    assert args.data == replication.PROJECT / "artifacts/music_training/data"
    if condition == "lstm":
        assert args.root == tmp_path / "lstm"
    else:
        assert args.variant == condition and args.protocol == tmp_path / "conditioning/protocol.json"


def test_adapted_protocol_changes_only_seed_registration_and_disclosure():
    source = replication.read_json(replication.PROJECT / "artifacts/lstm_comparison_20261211/protocol.json")
    before = deepcopy(source)
    adapted = replication.adapted_protocol(source)
    assert source == before
    allowed = {"seeds", "created_utc", "seed_policy", "prior_test_observed", "test_evaluated"}
    assert all(adapted[key] == value for key, value in source.items() if key not in allowed)
    assert adapted["seeds"] == [67]
    assert adapted["parameter_match"]["chosen"]["hidden_size"] == 142


def test_test_gate_precedes_selection_and_data_access(tmp_path, monkeypatch):
    monkeypatch.setattr(replication, "verify_selection", lambda *_: pytest.fail("Read before test gate"))
    with pytest.raises(ValueError, match="allow-test"):
        replication.evaluate_one(tmp_path, "chart", "test")


@pytest.mark.parametrize("trainer,dataset_name", [
    (replication.train_chart.train, "ChartWindowDataset"),
    (replication.train_music.train, "MusicWindowDataset"),
    (replication.conditioning.train_comparison, "MusicWindowDataset"),
    (replication.lstm.train_lstm, "MusicWindowDataset"),
])
def test_all_reused_trainers_only_construct_train_and_val(trainer, dataset_name):
    tree = ast.parse(inspect.getsource(trainer))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == dataset_name]
    assert {ast.literal_eval(node.args[1]) for node in calls} == {"train", "val"}


def test_unregistered_condition_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unregistered"):
        replication.make_arguments(protocol_stub(), tmp_path, "unplanned")


def test_all_conditions_report_the_same_equal_weight_seed_set():
    assert replication.SEEDS == (67, 114514, 1919810)
    assert len(replication.CONDITIONS) == 5
    for condition in replication.CONDITIONS:
        for seed in (114514, 1919810):
            source = replication.read_json(replication.retained_run(replication.PROJECT, condition, seed) / "config.json")
            assert source["seed"] == seed
            expected = replication.EXPECTED_DATA["chart" if condition == "chart" else "music"]
            assert source["dataset_sha256"] == expected
