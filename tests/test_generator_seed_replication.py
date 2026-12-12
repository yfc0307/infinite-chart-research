"""Selection gates and exact reuse of the two frozen training functions."""
import ast
from copy import deepcopy
import inspect
from pathlib import Path

import pytest
import torch

from infinite_chart import generator_seed_replication as replication


def reference(kind="chart"):
    return replication.read_json(replication.PROJECT / replication.REFERENCE_RUNS[kind] / "config.json")


@pytest.mark.parametrize("kind", ["chart", "music"])
@pytest.mark.parametrize("seed", replication.NEW_SEEDS)
def test_training_arguments_retain_every_reference_setting(tmp_path, kind, seed):
    source = reference(kind)
    args = replication.make_training_args(source, tmp_path / "run", seed)
    for key in replication.TRAIN_ARGUMENTS:
        if key in ("seed", "output"):
            continue
        expected = Path(source[key]) if key == "data" else source[key]
        assert getattr(args, key) == expected
    assert args.seed == seed
    assert args.output == tmp_path / "run"
    assert args.epochs == (12 if kind == "chart" else 20)
    assert source["steps_per_epoch"] == (263 if kind == "chart" else 255)
    assert source["parameter_count"] == (563892 if kind == "chart" else 647247)


def test_smoke_preserves_full_run_namespace_except_its_flag(tmp_path):
    full = vars(replication.make_training_args(reference(), tmp_path, 114514))
    smoke = vars(replication.make_training_args(reference(), tmp_path, 114514, True))
    assert {key for key in full if full[key] != smoke[key]} == {"smoke"}
    assert smoke["smoke_steps"] == 10


def test_retained_seed_cannot_be_retrained_or_reevaluated(tmp_path):
    with pytest.raises(ValueError, match="additional seeds"):
        replication.make_training_args(reference(), tmp_path, 20261211)
    with pytest.raises(ValueError, match="existing prediction records"):
        replication.evaluate_run(tmp_path, "chart", 20261211, "val")


def test_test_gate_precedes_all_filesystem_and_dataset_access(tmp_path, monkeypatch):
    monkeypatch.setattr(replication, "verify_protocol", lambda *_: pytest.fail("Protocol or data read before test gate"))
    with pytest.raises(ValueError, match="allow-test"):
        replication.evaluate_run(tmp_path, "music", 114514, "test")


@pytest.mark.parametrize("trainer,dataset_name", [(replication.train_chart, "ChartWindowDataset"),
                                                (replication.train_music, "MusicWindowDataset")])
def test_reused_training_function_constructs_only_train_and_validation(trainer, dataset_name):
    tree = ast.parse(inspect.getsource(trainer.train))
    dataset_calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Name) and node.func.id == dataset_name]
    assert {ast.literal_eval(node.args[1]) for node in dataset_calls} == {"train", "val"}
    assert not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                   and node.func.id == "evaluate_checkpoint" for node in ast.walk(tree))


def test_finite_audit_traverses_nested_optimizer_states():
    values = {"model": {"weight": torch.ones(3, 4)}, "optimizer": [{"step": torch.tensor(2)}, (torch.zeros(4),)]}
    assert replication.finite_tensors(values) == {"tensors": 3, "elements": 17}
    values["optimizer"][1][0][2] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite checkpoint tensor"):
        replication.finite_tensors(values)


def test_frozen_identity_detects_changed_bytes(tmp_path):
    path = tmp_path / "source.py"
    path.write_text("a = 1\n")
    record = replication.identity(path)
    replication.check_identity(record)
    path.write_text("a = 2\n")
    with pytest.raises(ValueError, match="Frozen file changed"):
        replication.check_identity(record)


@pytest.mark.parametrize("kind", ["chart", "music"])
def test_wrapper_delegates_directly_without_changing_algorithm(tmp_path, monkeypatch, kind):
    source = reference(kind)
    protocol = {"references": {kind: {"settings": source}}}
    monkeypatch.setattr(replication, "verify_protocol", lambda *_: protocol)
    monkeypatch.setattr(replication, "file_sha256", lambda *_: "fixed")
    monkeypatch.setattr(replication.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(replication, "audit_checkpoints", lambda *_: {"passed": True})
    called = []

    def unchanged_train(args):
        called.append(args)
        settings = deepcopy(source)
        settings.update({key: str(value.resolve()) if isinstance(value, Path) else value for key, value in vars(args).items()})
        replication.atomic_json(args.output / "config.json", settings)
        return {"test_evaluated": False, "best_checkpoint_reload_verified": True}

    trainer = replication.train_chart if kind == "chart" else replication.train_music
    monkeypatch.setattr(trainer, "train", unchanged_train)
    replication.run_training(tmp_path, kind, 114514)
    assert len(called) == 1
    assert called[0].data == Path(source["data"])
    assert called[0].seed == 114514
    audit = replication.read_json(tmp_path / f"{kind}_seed114514/replication_audit.json")
    assert audit["passed"] and not audit["test_evaluated"]


def test_selection_requires_frozen_analysis(tmp_path, monkeypatch):
    monkeypatch.setattr(replication, "verify_protocol", lambda *_: {})
    with pytest.raises(ValueError, match="analysis protocol"):
        replication.freeze_selection(tmp_path)


def test_cleanup_leaves_cpu_commands_without_cuda_initialization(monkeypatch):
    calls = []
    monkeypatch.setattr(replication.gc, "collect", lambda: calls.append("gc"))
    monkeypatch.setattr(replication.torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(replication.torch.cuda, "synchronize", lambda: pytest.fail("CPU path initialized CUDA"))
    replication.cleanup_cuda()
    assert calls == ["gc", "gc"]


def test_cleanup_orders_gpu_release_explicitly(monkeypatch):
    calls = []
    monkeypatch.setattr(replication.gc, "collect", lambda: calls.append("gc"))
    monkeypatch.setattr(replication.torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(replication.torch.cuda, "synchronize", lambda: calls.append("sync"))
    monkeypatch.setattr(replication.torch.cuda, "empty_cache", lambda: calls.append("empty"))
    replication.cleanup_cuda()
    assert calls == ["gc", "sync", "empty", "gc"]
