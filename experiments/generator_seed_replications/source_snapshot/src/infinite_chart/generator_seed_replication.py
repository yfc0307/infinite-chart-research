"""Replicate chart and role-conditioned music training with frozen settings."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import platform
import sys

import numpy as np
import torch

from . import train_chart, train_music
from .chart_model import file_sha256
from .train_chart import atomic_json, utc_now

SEEDS = (20261211, 114514, 1919810)
NEW_SEEDS = SEEDS[1:]
PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = PROJECT / "artifacts/generator_seed_replication_20261211"
REFERENCE_RUNS = {
    "chart": "artifacts/chart_training/run_seed20261211_v2",
    "music": "artifacts/music_training/run_seed20261211",
}
EXPECTED_DATA = {
    "chart": "5de3bf0a5acaca281438e92e6e8a6f84d35ddadf70aa791f849782f739f494b4",
    "music": "a26a6a737ce485dff3bb31f922bd1c4b925a819f203099ce2efc2755b166436e",
}
TRAIN_ARGUMENTS = (
    "command", "data", "output", "resume", "seed", "epochs", "batch_size",
    "lr", "weight_decay", "patience", "context", "d_model", "layers", "heads",
    "feedforward", "dropout", "device", "threads", "float32", "smoke", "smoke_steps",
)
SOURCES = (
    "src/infinite_chart/__init__.py", "src/infinite_chart/chart_model.py",
    "src/infinite_chart/music_model.py", "src/infinite_chart/music_schema.py",
    "src/infinite_chart/train_chart.py", "src/infinite_chart/train_music.py",
    "src/infinite_chart/generator_seed_replication.py",
    "tests/test_generator_seed_replication.py",
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def identity(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": file_sha256(path)}


def check_identity(record: dict) -> None:
    path = Path(record["path"])
    if not path.is_file() or file_sha256(path) != record["sha256"]:
        raise ValueError(f"Frozen file changed: {path}")


def make_training_args(reference: dict, output: Path, seed: int,
                       smoke: bool = False) -> argparse.Namespace:
    if seed not in NEW_SEEDS:
        raise ValueError("Only the two additional seeds may be trained by this runner")
    settings = {key: reference[key] for key in TRAIN_ARGUMENTS}
    settings.update(data=Path(reference["data"]), output=Path(output), seed=seed,
                    resume=None, smoke=smoke)
    return argparse.Namespace(**settings)


def freeze_protocol(root: Path, project: Path = PROJECT) -> dict:
    root, project = root.resolve(), project.resolve()
    if (root / "protocol.json").exists():
        raise FileExistsError("A training protocol already exists")
    references = {}
    for kind, relative in REFERENCE_RUNS.items():
        run = project / relative
        config = read_json(run / "config.json")
        if config["seed"] != SEEDS[0] or config["smoke"] or config["resume"]:
            raise ValueError("Reference must be the complete fixed-settings seed run")
        manifest = Path(config["data"]) / "dataset.json"
        if file_sha256(manifest) != EXPECTED_DATA[kind] or config["dataset_sha256"] != EXPECTED_DATA[kind]:
            raise ValueError("Prepared data do not match the reference identity")
        references[kind] = {
            "config": identity(run / "config.json"), "settings": config,
            "dataset": identity(manifest), "checkpoint": identity(run / "best.pt"),
            "summary": identity(run / "summary.json"),
        }
    source_records = {name: identity(project / name) for name in SOURCES}
    protocol = {
        "schema_version": 1, "created_utc": utc_now(), "seeds": list(SEEDS),
        "new_training_seeds": list(NEW_SEEDS), "equal_seed_weight": True,
        "references": references, "source_files": source_records,
        "training_implementation": "Unmodified train_chart.train and train_music.train",
        "changed_training_arguments": ["seed", "output"],
        "smoke_scope": "Separate ten-update pipeline checks, never selected as full runs",
        "selection": "Minimum validation loss, improvement 0.00001, patience four epochs",
        "test_policy": "All six selected checkpoints and analysis frozen before new test evaluation",
        "prior_test_observed": True,
        "prior_test_disclosure": "Seed 20261211 test results were observed before this replication was specified",
        "music_input_condition": "Observed chart masks, durations and transcription-derived roles",
        "data_access": "Freeze reads manifests and reference metadata only. Trainers load train and validation arrays only.",
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "numpy": np.__version__},
    }
    root.mkdir(parents=True, exist_ok=True)
    for name, record in source_records.items():
        snapshot = root / "source_snapshot" / name
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(Path(record["path"]).read_bytes())
        if file_sha256(snapshot) != record["sha256"]:
            raise RuntimeError("Source snapshot mismatch")
    atomic_json(root / "protocol.json", protocol)
    return protocol


def verify_protocol(root: Path) -> dict:
    protocol = read_json(root / "protocol.json")
    if protocol["seeds"] != list(SEEDS) or protocol["new_training_seeds"] != list(NEW_SEEDS):
        raise ValueError("Seed protocol changed")
    for record in protocol["source_files"].values():
        check_identity(record)
    for name, record in protocol["source_files"].items():
        if file_sha256(root / "source_snapshot" / name) != record["sha256"]:
            raise ValueError("Frozen source snapshot changed")
    for reference in protocol["references"].values():
        for key in ("config", "dataset", "checkpoint", "summary"):
            check_identity(reference[key])
        if read_json(Path(reference["config"]["path"])) != reference["settings"]:
            raise ValueError("Embedded reference configuration differs")
    return protocol


def finite_tensors(value, prefix: str = "") -> dict:
    counts = {"tensors": 0, "elements": 0}
    if isinstance(value, torch.Tensor):
        if (value.is_floating_point() or value.is_complex()) and not bool(torch.isfinite(value).all()):
            raise ValueError(f"Nonfinite checkpoint tensor: {prefix}")
        return {"tensors": 1, "elements": value.numel()}
    entries = value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, (list, tuple)) else []
    for name, child in entries:
        result = finite_tensors(child, f"{prefix}/{name}")
        for key in counts:
            counts[key] += result[key]
    return counts


def audit_checkpoints(run: Path) -> dict:
    records = {}
    for name in ("best.pt", "latest.pt"):
        saved = torch.load(run / name, map_location="cpu", weights_only=False)
        records[name] = {"sha256": file_sha256(run / name),
                         "model": finite_tensors(saved["model_state"], "model"),
                         "optimizer": finite_tensors(saved["optimizer_state"], "optimizer"),
                         "epoch": saved["epoch"], "global_step": saved["global_step"]}
    result = {"passed": True, "created_utc": utc_now(), "checkpoints": records}
    atomic_json(run / "finite_checkpoint_audit.json", result)
    return result


def run_training(root: Path, kind: str, seed: int, smoke: bool = False) -> dict:
    protocol = verify_protocol(root)
    if kind not in REFERENCE_RUNS:
        raise ValueError("Unknown model condition")
    reference = protocol["references"][kind]["settings"]
    parent = root / "smoke" if smoke else root
    output = parent / f"{kind}_seed{seed}"
    args = make_training_args(reference, output, seed, smoke)
    trainer = train_chart if kind == "chart" else train_music
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    atomic_json(output / "invocation.json", {
        "model": kind, "seed": seed, "created_utc": utc_now(),
        "protocol_sha256": file_sha256(root / "protocol.json"),
        "training_function": f"{trainer.__name__}.train", "smoke": smoke,
    })
    try:
        result = trainer.train(args)
        verify_protocol(root)
        actual = read_json(output / "config.json")
        expected = vars(args)
        for key in TRAIN_ARGUMENTS:
            value = str(expected[key].resolve()) if isinstance(expected[key], Path) else expected[key]
            if actual[key] != value:
                raise ValueError(f"Training argument mismatch: {key}")
        for key in ("model_config", "dataset_sha256", "train_windows", "val_windows", "parameter_count", "precision", "torch_version", "device_name"):
            if actual[key] != reference[key]:
                raise ValueError(f"Reference setting mismatch: {key}")
        expected_steps = min(reference["steps_per_epoch"], reference["smoke_steps"]) if smoke else reference["steps_per_epoch"]
        if actual["steps_per_epoch"] != expected_steps or actual["effective_epochs"] != (1 if smoke else reference["epochs"]):
            raise ValueError("Training-window count or epoch budget differs from the reference")
        if result["test_evaluated"] or not result["best_checkpoint_reload_verified"]:
            raise ValueError("Training did not preserve the validation-only selection contract")
        audit_checkpoints(output)
        atomic_json(output / "replication_audit.json", {
            "passed": True, "model": kind, "seed": seed, "smoke": smoke,
            "unchanged_training_arguments": [key for key in TRAIN_ARGUMENTS if key not in ("seed", "output", "smoke")],
            "reference_settings_verified": True, "test_evaluated": False,
            "protocol_sha256": file_sha256(root / "protocol.json"), "created_utc": utc_now(),
        })
        return result
    except BaseException as error:
        atomic_json(output / "wrapper_failure.json", {"error": repr(error), "created_utc": utc_now()})
        raise


def freeze_selection(root: Path) -> dict:
    protocol = verify_protocol(root)
    target = root / "selected_before_test.json"
    if target.exists():
        raise FileExistsError("Selection has already been frozen")
    analysis_path = root / "analysis_protocol.json"
    if not analysis_path.is_file():
        raise ValueError("The analysis protocol must be frozen first")
    models = {}
    for kind in REFERENCE_RUNS:
        entries = []
        for seed in SEEDS:
            run = Path(protocol["references"][kind]["config"]["path"]).parent if seed == SEEDS[0] else root / f"{kind}_seed{seed}"
            config, summary = read_json(run / "config.json"), read_json(run / "summary.json")
            if summary["state"] != "complete" or summary["smoke"] or summary["test_evaluated"]:
                raise ValueError("A run has not completed validation-only training")
            if config["seed"] != seed or summary["dataset_sha256"] != EXPECTED_DATA[kind]:
                raise ValueError("Selected run identity differs")
            if seed != SEEDS[0] and not read_json(run / "replication_audit.json")["passed"]:
                raise ValueError("Replication audit did not pass")
            checkpoint_hash = file_sha256(run / "best.pt")
            if summary["checkpoint_sha256"]["best.pt"] != checkpoint_hash:
                raise ValueError("Selected checkpoint differs from its summary")
            entries.append({"seed": seed, "checkpoint": str((run / "best.pt").resolve()),
                            "checkpoint_sha256": checkpoint_hash,
                            "config_path": str((run / "config.json").resolve()), "config_sha256": file_sha256(run / "config.json"),
                            "summary_path": str((run / "summary.json").resolve()), "summary_sha256": file_sha256(run / "summary.json"),
                            "dataset_sha256": summary["dataset_sha256"], "best_epoch": summary["best_epoch"],
                            "global_step": summary["global_step"]})
        models[kind] = {"runs": entries}
    result = {"schema_version": 1, "created_utc": utc_now(), "models": models,
              "protocol_sha256": file_sha256(root / "protocol.json"),
              "analysis_protocol_sha256": file_sha256(analysis_path),
              "source_hashes": {name: value["sha256"] for name, value in protocol["source_files"].items()},
              "prior_test_observed": True, "new_test_evaluated": False, "equal_seed_weight": True}
    atomic_json(target, result)
    return result


def evaluate_run(root: Path, kind: str, seed: int, split: str, allow_test: bool = False) -> dict:
    if split not in ("val", "test") or (split == "test" and not allow_test):
        raise ValueError("Test evaluation requires explicit --allow-test authorization")
    if seed not in NEW_SEEDS:
        raise ValueError("The retained seed uses its existing prediction records")
    protocol = verify_protocol(root)
    selected = read_json(root / "selected_before_test.json")
    if selected["protocol_sha256"] != file_sha256(root / "protocol.json") or selected["analysis_protocol_sha256"] != file_sha256(root / "analysis_protocol.json"):
        raise ValueError("Training or analysis protocol changed after selection")
    entry = next(item for item in selected["models"][kind]["runs"] if item["seed"] == seed)
    for name in ("checkpoint", "config", "summary"):
        path_key = name if name == "checkpoint" else name + "_path"
        if file_sha256(Path(entry[path_key])) != entry[name + "_sha256"]:
            raise ValueError(f"Selected {name} changed")
    reference = protocol["references"][kind]["settings"]
    output = root / f"{kind}_seed{seed}" / f"{split}.json"
    if output.exists():
        raise FileExistsError("Prediction report already exists")
    args = argparse.Namespace(data=Path(reference["data"]), checkpoint=Path(entry["checkpoint"]),
                              split=split, output=output, batch_size=reference["batch_size"],
                              device=reference["device"], threads=reference["threads"])
    evaluator = train_chart if kind == "chart" else train_music
    result = evaluator.evaluate_checkpoint(args)
    result.update(model=kind, seed=seed, selection_sha256=file_sha256(root / "selected_before_test.json"),
                  protocol_sha256=selected["protocol_sha256"], analysis_protocol_sha256=selected["analysis_protocol_sha256"])
    verify_protocol(root)
    atomic_json(output, result)
    return result


def cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    training = sub.add_parser("train")
    training.add_argument("--model", choices=tuple(REFERENCE_RUNS), required=True)
    training.add_argument("--seed", type=int, choices=NEW_SEEDS, required=True)
    training.add_argument("--smoke", action="store_true")
    sub.add_parser("suite")
    sub.add_parser("freeze-selection")
    evaluator = sub.add_parser("evaluate")
    evaluator.add_argument("--model", choices=tuple(REFERENCE_RUNS), required=True)
    evaluator.add_argument("--seed", type=int, choices=NEW_SEEDS, required=True)
    evaluator.add_argument("--split", choices=("val", "test"), required=True)
    evaluator.add_argument("--allow-test", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "freeze":
            freeze_protocol(args.root)
        elif args.command == "train":
            run_training(args.root, args.model, args.seed, args.smoke)
        elif args.command == "suite":
            for kind in REFERENCE_RUNS:
                for seed in NEW_SEEDS:
                    run_training(args.root, kind, seed)
                    cleanup_cuda()
        elif args.command == "freeze-selection":
            freeze_selection(args.root)
        else:
            evaluate_run(args.root, args.model, args.seed, args.split, args.allow_test)
    finally:
        active_error = sys.exc_info()[1]
        try:
            cleanup_cuda()
        except BaseException as cleanup_error:
            if active_error is None:
                raise
            print(f"CUDA cleanup also failed: {cleanup_error!r}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
