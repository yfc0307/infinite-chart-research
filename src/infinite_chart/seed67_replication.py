"""User-selected seed replacement with unchanged data and training algorithms."""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

from . import conditioning_comparison as conditioning
from . import lstm_music_comparison as lstm
from . import train_chart, train_music
from .chart_model import file_sha256
from .generator_seed_replication import (EXPECTED_DATA, PROJECT, TRAIN_ARGUMENTS,
    atomic_json, audit_checkpoints, check_identity, cleanup_cuda, finite_tensors,
    identity, read_json, utc_now)

SEEDS = (67, 114514, 1919810)
CONDITIONS = ("chart", "music", "music_history", "chart_structure", "lstm")
DEFAULT_ROOT = PROJECT / "artifacts/seed67_replication_20261211"
RETAINED_ROOTS = {
    "chart": "artifacts/generator_seed_replication_20261211",
    "music": "artifacts/generator_seed_replication_20261211",
    "music_history": "artifacts/conditioning_comparison_20261211",
    "chart_structure": "artifacts/conditioning_comparison_20261211",
    "lstm": "artifacts/lstm_comparison_20261211",
}
SOURCES = (
    "src/infinite_chart/__init__.py", "src/infinite_chart/chart_model.py",
    "src/infinite_chart/music_model.py", "src/infinite_chart/music_schema.py",
    "src/infinite_chart/train_chart.py", "src/infinite_chart/train_music.py",
    "src/infinite_chart/conditioning_comparison.py", "src/infinite_chart/lstm_music_comparison.py",
    "src/infinite_chart/generator_seed_replication.py", "src/infinite_chart/seed67_replication.py",
    "tests/test_seed67_replication.py",
)


def retained_run(project: Path, condition: str, seed: int) -> Path:
    return project / RETAINED_ROOTS[condition] / f"{condition}_seed{seed}"


def adapted_protocol(reference: dict) -> dict:
    """Change only replicate registration and timestamp in a copied protocol."""
    result = deepcopy(reference)
    result.update(seeds=[67], created_utc=utc_now(), test_evaluated=False,
                  seed_policy="Seed 67 replaces 20261211 at the user's request before its outcomes are observed",
                  prior_test_observed=True)
    return result


def freeze_protocol(root: Path, project: Path = PROJECT) -> dict:
    root, project = root.resolve(), project.resolve()
    if (root / "protocol.json").exists():
        raise FileExistsError("Seed replacement protocol already exists")
    references = {}
    for condition in CONDITIONS:
        runs = []
        for seed in SEEDS[1:]:
            path = retained_run(project, condition, seed)
            config = read_json(path / "config.json")
            summary = read_json(path / "summary.json")
            expected_data = EXPECTED_DATA["chart" if condition == "chart" else "music"]
            if config["seed"] != seed or config["dataset_sha256"] != expected_data:
                raise ValueError("Retained replicate identity differs")
            if summary["state"] != "complete" or summary["smoke"]:
                raise ValueError("Retained replicate is incomplete")
            runs.append({"seed": seed, "config": identity(path / "config.json"),
                         "summary": identity(path / "summary.json"),
                         "checkpoint": identity(path / "best.pt")})
        references[condition] = {"runs": runs, "settings": read_json(Path(runs[0]["config"]["path"]))}
    datasets = {}
    for kind in ("chart", "music"):
        path = Path(references[kind]["settings"]["data"]) / "dataset.json"
        if file_sha256(path) != EXPECTED_DATA[kind]:
            raise ValueError("Prepared dataset changed")
        datasets[kind] = identity(path)
    prior_conditioning = project / "artifacts/conditioning_comparison_20261211/protocol.json"
    prior_lstm = project / "artifacts/lstm_comparison_20261211/protocol.json"
    music_data = Path(datasets["music"]["path"]).parent
    conditioning.verify_protocol(music_data, prior_conditioning)
    lstm.verify_protocol(prior_lstm.parent, music_data)
    child_conditioning = adapted_protocol(read_json(prior_conditioning))
    child_lstm = adapted_protocol(read_json(prior_lstm))
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(root / "conditioning/protocol.json", child_conditioning)
    child_lstm["reference_training_protocol_sha256"] = file_sha256(root / "conditioning/protocol.json")
    atomic_json(root / "lstm/protocol.json", child_lstm)
    for name, digest in child_lstm["source_sha256"].items():
        target = root / "lstm/source_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((project / "src/infinite_chart" / name).read_bytes())
        if file_sha256(target) != digest:
            raise ValueError("LSTM snapshot differs")
    source_files = {name: identity(project / name) for name in SOURCES}
    for name, record in source_files.items():
        target = root / "source_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(Path(record["path"]).read_bytes())
    protocol = {
        "schema_version": 1, "created_utc": utc_now(), "seeds": list(SEEDS), "new_seed": 67,
        "conditions": list(CONDITIONS), "equal_seed_weight": True,
        "seed_selection": "User requested replacing seed 20261211 with 67 before seed-67 outcomes existed",
        "prior_test_observed": True, "test_evaluated": False,
        "data_policy": "Existing source cohort, data-split seed 20261202, prepared arrays and song assignments are unchanged",
        "training_policy": "Unmodified train_chart.train, train_music.train, train_comparison and train_lstm functions",
        "selection": "Validation loss only with unchanged improvement threshold and patience",
        "test_policy": "Freeze all 15 selected identities and analysis before seed-67 test prediction, then require explicit authorization",
        "datasets": datasets, "references": references, "source_files": source_files,
        "prior_protocols": {"conditioning": identity(prior_conditioning), "lstm": identity(prior_lstm)},
        "child_protocols": {"conditioning": identity(root / "conditioning/protocol.json"),
                            "lstm": identity(root / "lstm/protocol.json")},
        "environment": {"torch": torch.__version__, "threads": 4, "device": "auto", "float32": False},
    }
    atomic_json(root / "protocol.json", protocol)
    return protocol


def verify_protocol(root: Path) -> dict:
    protocol = read_json(root / "protocol.json")
    if protocol["seeds"] != list(SEEDS) or protocol["new_seed"] != 67 or protocol["conditions"] != list(CONDITIONS):
        raise ValueError("Seed or condition registration changed")
    for group in ("source_files", "datasets", "prior_protocols", "child_protocols"):
        for record in protocol[group].values():
            check_identity(record)
    for name, record in protocol["source_files"].items():
        if file_sha256(root / "source_snapshot" / name) != record["sha256"]:
            raise ValueError("Source snapshot changed")
    for condition, reference in protocol["references"].items():
        for run in reference["runs"]:
            for name in ("config", "summary", "checkpoint"):
                check_identity(run[name])
        if read_json(Path(reference["runs"][0]["config"]["path"])) != reference["settings"]:
            raise ValueError(f"Embedded reference settings changed for {condition}")
    data = Path(protocol["datasets"]["music"]["path"]).parent
    conditioning.verify_protocol(data, root / "conditioning/protocol.json")
    lstm.verify_protocol(root / "lstm", data)
    return protocol


def make_arguments(protocol: dict, root: Path, condition: str, smoke: bool = False) -> argparse.Namespace:
    if condition not in CONDITIONS:
        raise ValueError("Unregistered condition")
    output = (root / "smoke" if smoke else root) / f"{condition}_seed67"
    if condition in ("chart", "music"):
        settings = {name: protocol["references"][condition]["settings"][name] for name in TRAIN_ARGUMENTS}
        settings.update(seed=67, output=output, data=Path(settings["data"]), resume=None, smoke=smoke)
    else:
        settings = {"seed": 67, "output": output, "data": Path(protocol["datasets"]["music"]["path"]).parent,
                    "device": "auto", "threads": 4, "float32": False, "smoke": smoke, "smoke_steps": 10}
        if condition == "lstm":
            settings["root"] = root / "lstm"
        else:
            settings.update(variant=condition, protocol=root / "conditioning/protocol.json")
    return argparse.Namespace(**settings)


def train_one(root: Path, condition: str, smoke: bool = False) -> dict:
    protocol = verify_protocol(root)
    args = make_arguments(protocol, root, condition, smoke)
    if (args.output / "latest.pt").exists():
        raise FileExistsError("Run exists")
    trainer = {"chart": train_chart.train, "music": train_music.train,
               "music_history": conditioning.train_comparison,
               "chart_structure": conditioning.train_comparison, "lstm": lstm.train_lstm}[condition]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    atomic_json(args.output / "invocation.json", {"condition": condition, "seed": 67,
                "protocol_sha256": file_sha256(root / "protocol.json"),
                "trainer": f"{trainer.__module__}.{trainer.__name__}", "smoke": smoke, "created_utc": utc_now()})
    result = trainer(args)
    verify_protocol(root)
    actual = read_json(args.output / "config.json")
    reference = protocol["references"][condition]["settings"]
    fields = ("model_config", "dataset_sha256", "train_windows", "val_windows", "parameter_count",
              "precision", "torch_version", "device_name", "batch_size", "lr", "weight_decay", "epochs", "patience")
    for name in fields:
        if actual[name] != reference[name]:
            raise ValueError(f"Configuration differs for {condition}: {name}")
    steps = min(reference["steps_per_epoch"], 10) if smoke else reference["steps_per_epoch"]
    if actual["seed"] != 67 or actual["steps_per_epoch"] != steps or actual["effective_epochs"] != (1 if smoke else reference["epochs"]):
        raise ValueError("Seed or training budget differs")
    if condition == "lstm" and actual["observed_temporal_dtypes"] != reference["observed_temporal_dtypes"]:
        raise ValueError("Observed recurrent precision differs from the frozen comparison")
    if result["test_evaluated"] or not result.get("best_checkpoint_reload_verified", result.get("checkpoint_reload_verified", False)):
        raise ValueError("Training selection contract failed")
    audit_checkpoints(args.output)
    atomic_json(args.output / "replication_audit.json", {"passed": True, "created_utc": utc_now(),
                "condition": condition, "seed": 67, "smoke": smoke, "reference_settings_verified": list(fields),
                "unchanged_trainer": True, "test_evaluated": False})
    return result


def freeze_selection(root: Path) -> dict:
    protocol = verify_protocol(root)
    target = root / "selected_before_test.json"
    if target.exists():
        raise FileExistsError("Selection already frozen")
    analysis_path = root / "analysis_protocol.json"
    if not analysis_path.is_file():
        raise ValueError("Analysis must be frozen first")
    models, finite = {}, []
    for condition in CONDITIONS:
        entries = []
        for seed in SEEDS:
            run = root / f"{condition}_seed67" if seed == 67 else Path(next(x for x in protocol["references"][condition]["runs"] if x["seed"] == seed)["config"]["path"]).parent
            config, summary = read_json(run / "config.json"), read_json(run / "summary.json")
            if summary["state"] != "complete" or summary["smoke"] or summary["test_evaluated"] or config["seed"] != seed:
                raise ValueError("Selected run is incomplete or differs")
            if seed == 67 and not read_json(run / "replication_audit.json")["passed"]:
                raise ValueError("Replication audit failed")
            digest = file_sha256(run / "best.pt")
            if digest != summary["checkpoint_sha256"]["best.pt"]:
                raise ValueError("Checkpoint differs from its completion record")
            saved = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
            finite.append({"condition": condition, "seed": seed, "checkpoint_sha256": digest,
                           "model": finite_tensors(saved["model_state"]),
                           "optimizer": finite_tensors(saved["optimizer_state"])})
            entries.append({"seed": seed, "checkpoint": str((run / "best.pt").resolve()), "checkpoint_sha256": digest,
                            "config_path": str((run / "config.json").resolve()), "config_sha256": file_sha256(run / "config.json"),
                            "summary_path": str((run / "summary.json").resolve()), "summary_sha256": file_sha256(run / "summary.json"),
                            "dataset_sha256": summary["dataset_sha256"], "best_epoch": summary["best_epoch"],
                            "global_step": summary["global_step"]})
        models[condition] = {"runs": entries}
    selected = {"schema_version": 1, "created_utc": utc_now(), "seeds": list(SEEDS), "models": models,
                "protocol_sha256": file_sha256(root / "protocol.json"),
                "analysis_protocol_sha256": file_sha256(analysis_path),
                "equal_seed_weight": True, "prior_test_observed": True, "new_test_evaluated": False}
    atomic_json(root / "selected_finite_audit.json", {"passed": True, "records": finite, "created_utc": utc_now()})
    atomic_json(target, selected)
    return selected


def verify_selection(root: Path) -> tuple[dict, dict]:
    protocol = verify_protocol(root)
    selected = read_json(root / "selected_before_test.json")
    if selected["protocol_sha256"] != file_sha256(root / "protocol.json") or selected["analysis_protocol_sha256"] != file_sha256(root / "analysis_protocol.json"):
        raise ValueError("Training or analysis protocol changed")
    for condition in CONDITIONS:
        if [entry["seed"] for entry in selected["models"][condition]["runs"]] != list(SEEDS):
            raise ValueError("Selected seeds differ")
        for entry in selected["models"][condition]["runs"]:
            for name in ("checkpoint", "config", "summary"):
                key = name if name == "checkpoint" else name + "_path"
                if file_sha256(Path(entry[key])) != entry[name + "_sha256"]:
                    raise ValueError("Selected identity changed")
    return protocol, selected


def evaluate_one(root: Path, condition: str, split: str, allow_test: bool = False) -> dict:
    if split not in ("val", "test") or (split == "test" and not allow_test):
        raise ValueError("Test evaluation requires explicit --allow-test")
    protocol, selected = verify_selection(root)
    entry = selected["models"][condition]["runs"][0]
    data_kind = "chart" if condition == "chart" else "music"
    data = Path(protocol["datasets"][data_kind]["path"]).parent
    output = root / f"{condition}_seed67" / f"{split}.json"
    if output.exists():
        raise FileExistsError("Evaluation report exists")
    args = argparse.Namespace(data=data, checkpoint=Path(entry["checkpoint"]), split=split,
                              output=output, batch_size=64, device="auto", threads=4,
                              allow_test=allow_test, protocol=root / "conditioning/protocol.json")
    if condition in ("chart", "music"):
        result = (train_chart if condition == "chart" else train_music).evaluate_checkpoint(args)
    elif condition in conditioning.VARIANTS:
        result = conditioning.evaluate_checkpoint(args)
    else:
        device = train_chart.selected_device("auto")
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision("high")
        source = lstm.MusicWindowDataset(data, split, 128)
        loader = DataLoader(source, batch_size=64, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
        model, checkpoint = lstm.load_lstm_checkpoint(Path(entry["checkpoint"]), device)
        if checkpoint["dataset_sha256"] != entry["dataset_sha256"] or checkpoint["seed"] != 67:
            raise ValueError("LSTM checkpoint identity differs")
        amp = device.type == "cuda" and torch.cuda.is_bf16_supported() and checkpoint["settings"]["precision"] == "bfloat16"
        metrics = conditioning.evaluate_comparison(model, loader, device, amp, "chart_structure")
        result = {"kind": "lstm", "variant": "chart_structure", "epoch": checkpoint["epoch"],
                  "split": split, "metrics": metrics, "dataset_sha256": source.manifest_sha256,
                  "checkpoint_sha256": entry["checkpoint_sha256"], "precision": "bfloat16" if amp else "float32",
                  "used_for_selection": False, "created_utc": utc_now()}
    if "protocol_sha256" in result:
        result["training_protocol_sha256"] = result["protocol_sha256"]
    result.update(model=condition, seed=67, protocol_sha256=selected["protocol_sha256"],
                  selection_sha256=file_sha256(root / "selected_before_test.json"),
                  analysis_protocol_sha256=selected["analysis_protocol_sha256"], updated_utc=utc_now())
    verify_selection(root)
    atomic_json(output, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    training = sub.add_parser("train")
    training.add_argument("--condition", choices=CONDITIONS, required=True)
    training.add_argument("--smoke", action="store_true")
    sub.add_parser("suite")
    sub.add_parser("freeze-selection")
    evaluator = sub.add_parser("evaluate")
    evaluator.add_argument("--condition", choices=CONDITIONS, required=True)
    evaluator.add_argument("--split", choices=("val", "test"), required=True)
    evaluator.add_argument("--allow-test", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "freeze":
            freeze_protocol(args.root)
        elif args.command == "train":
            train_one(args.root, args.condition, args.smoke)
        elif args.command == "suite":
            for condition in CONDITIONS:
                train_one(args.root, condition)
                cleanup_cuda()
        elif args.command == "freeze-selection":
            freeze_selection(args.root)
        else:
            evaluate_one(args.root, args.condition, args.split, args.allow_test)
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
