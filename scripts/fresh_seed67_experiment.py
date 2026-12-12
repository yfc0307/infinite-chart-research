"""Train and evaluate a separate five-model experiment on rebuilt manifests."""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import shutil
import sys

import torch
from torch.utils.data import DataLoader

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))

from infinite_chart import conditioning_comparison as conditioning
from infinite_chart import lstm_music_comparison as lstm
from infinite_chart import train_chart, train_music
from infinite_chart.chart_model import file_sha256
from infinite_chart.generator_seed_replication import audit_checkpoints, cleanup_cuda, read_json
from infinite_chart.train_chart import atomic_json, utc_now

SEEDS = (67, 114514, 1919810)
CONDITIONS = ("chart", "music", "music_history", "chart_structure", "lstm")
SOURCES = ("chart_model.py", "music_model.py", "music_schema.py", "train_chart.py", "train_music.py",
           "conditioning_comparison.py", "lstm_music_comparison.py", "generator_seed_replication.py")


def identity(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": file_sha256(path)}


def registered_protocol(template):
    result = deepcopy(template)
    result.update(seeds=list(SEEDS), created_utc=utc_now(), test_evaluated=False,
                  seed_policy="All three registered seeds are trained on the same newly frozen manifest")
    return result


def freeze(root, chart_data, music_data, device="auto", threads=4, float32=False):
    root = Path(root).resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Use a new empty experiment directory")
    datasets = {kind: identity(Path(folder) / "dataset.json") for kind, folder in (("chart", chart_data), ("music", music_data))}
    # Unchanged builders provide source-checked metadata templates. No training
    # occurs under their legacy seed lists. New child records register SEEDS.
    template_conditioning = conditioning.freeze_protocol(Path(music_data), root / "templates/conditioning")
    template_lstm = lstm.freeze_protocol(root / "templates/lstm", Path(music_data), root / "templates/conditioning")
    atomic_json(root / "conditioning/protocol.json", registered_protocol(template_conditioning))
    child_lstm = registered_protocol(template_lstm)
    child_lstm["reference_training_protocol_sha256"] = file_sha256(root / "conditioning/protocol.json")
    atomic_json(root / "lstm/protocol.json", child_lstm)
    shutil.copytree(root / "templates/lstm/source_snapshot", root / "lstm/source_snapshot")
    sources = {f"src/infinite_chart/{name}": identity(REPOSITORY / "src/infinite_chart" / name) for name in SOURCES}
    sources["scripts/fresh_seed67_experiment.py"] = identity(__file__)
    for relative, record in sources.items():
        target = root / "source_snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(record["path"], target)
    protocol = {"schema_version": 1, "created_utc": utc_now(), "seeds": list(SEEDS), "conditions": list(CONDITIONS),
                "datasets": datasets, "source_files": sources, "runtime": {"device": device, "threads": threads, "float32": float32},
                "children": {kind: identity(root / kind / "protocol.json") for kind in ("conditioning", "lstm")},
                "template_purpose": "Unchanged builders supply metadata templates. Only the new child protocols register trained runs.",
                "scope": "A new complete experiment on the supplied manifests. No retained checkpoints or reports are reused.",
                "selection": "Validation loss within each run, followed by freezing all fifteen selected checkpoint identities before test evaluation",
                "equal_seed_weight": True, "test_evaluated": False}
    atomic_json(root / "protocol.json", protocol)
    verify(root)
    return protocol


def verify(root):
    root = Path(root)
    protocol = read_json(root / "protocol.json")
    if protocol["seeds"] != list(SEEDS) or protocol["conditions"] != list(CONDITIONS):
        raise ValueError("Fresh experiment registration changed")
    for group in ("datasets", "source_files", "children"):
        for record in protocol[group].values():
            if file_sha256(Path(record["path"])) != record["sha256"]:
                raise ValueError(f"Frozen {group} identity changed")
    for relative, record in protocol["source_files"].items():
        if file_sha256(root / "source_snapshot" / relative) != record["sha256"]:
            raise ValueError("Fresh source snapshot changed")
    data = Path(protocol["datasets"]["music"]["path"]).parent
    conditioning.verify_protocol(data, root / "conditioning/protocol.json")
    lstm.verify_protocol(root / "lstm", data)
    for kind in ("conditioning", "lstm"):
        if read_json(root / kind / "protocol.json")["seeds"] != list(SEEDS):
            raise ValueError("Child seed registration changed")
    return protocol


def training_arguments(protocol, root, condition, seed):
    if condition not in CONDITIONS or seed not in SEEDS:
        raise ValueError("Unregistered condition or seed")
    kind = "chart" if condition == "chart" else "music"
    settings = {"seed": seed, "output": Path(root) / f"{condition}_seed{seed}",
                "data": Path(protocol["datasets"][kind]["path"]).parent,
                **protocol["runtime"], "smoke": False, "smoke_steps": 10}
    if condition in ("chart", "music"):
        settings.update(command="train", resume=None, epochs=12 if condition == "chart" else 20,
                        batch_size=64, lr=.0003, weight_decay=.01, patience=4, context=128,
                        d_model=128, layers=3, heads=4, feedforward=384, dropout=.1)
    elif condition == "lstm":
        settings["root"] = Path(root) / "lstm"
    else:
        settings.update(variant=condition, protocol=Path(root) / "conditioning/protocol.json")
    return argparse.Namespace(**settings)


def train_one(root, condition, seed):
    protocol = verify(root)
    args = training_arguments(protocol, root, condition, seed)
    if args.output.exists():
        raise FileExistsError("A fresh training run already exists")
    trainer = {"chart": train_chart.train, "music": train_music.train, "music_history": conditioning.train_comparison,
               "chart_structure": conditioning.train_comparison, "lstm": lstm.train_lstm}[condition]
    result = trainer(args)
    verify(root)
    if result["test_evaluated"] or not result.get("best_checkpoint_reload_verified", result.get("checkpoint_reload_verified", False)):
        raise ValueError("Training did not complete validation-only selection")
    audit_checkpoints(args.output)
    return result


def freeze_selection(root):
    root = Path(root)
    protocol = verify(root)
    target = root / "selected_before_test.json"
    if target.exists():
        raise FileExistsError("Fresh checkpoint selection is already frozen")
    models = {}
    for condition in CONDITIONS:
        rows = []
        for seed in SEEDS:
            run = root / f"{condition}_seed{seed}"
            config, summary = read_json(run / "config.json"), read_json(run / "summary.json")
            kind = "chart" if condition == "chart" else "music"
            if config["seed"] != seed or config["dataset_sha256"] != protocol["datasets"][kind]["sha256"]:
                raise ValueError("A fresh run has a different seed or dataset")
            if summary["state"] != "complete" or summary["smoke"] or summary["test_evaluated"]:
                raise ValueError("All fifteen fresh runs must complete before selection")
            if file_sha256(run / "best.pt") != summary["checkpoint_sha256"]["best.pt"]:
                raise ValueError("Selected checkpoint differs from its completion record")
            if not read_json(run / "finite_checkpoint_audit.json")["passed"]:
                raise ValueError("Selected checkpoint audit did not pass")
            rows.append({"seed": seed, "best_epoch": summary["best_epoch"], "dataset_sha256": config["dataset_sha256"],
                         **{name: identity(run / filename) for name, filename in
                            (("checkpoint", "best.pt"), ("config", "config.json"), ("summary", "summary.json"))}})
        models[condition] = rows
    atomic_json(target, {"created_utc": utc_now(), "seeds": list(SEEDS), "models": models,
                        "protocol_sha256": file_sha256(root / "protocol.json"), "test_evaluated": False})


def evaluate_one(root, condition, seed, split, allow_test=False):
    if split == "test" and not allow_test:
        raise ValueError("Test evaluation requires explicit --allow-test")
    root = Path(root)
    protocol = verify(root)
    selection = read_json(root / "selected_before_test.json")
    if selection["protocol_sha256"] != file_sha256(root / "protocol.json"):
        raise ValueError("Fresh protocol changed after selection")
    if selection["seeds"] != list(SEEDS) or set(selection["models"]) != set(CONDITIONS):
        raise ValueError("All fifteen registered selections are required")
    for selected_condition, rows in selection["models"].items():
        if [row["seed"] for row in rows] != list(SEEDS):
            raise ValueError("All fifteen registered selections are required")
        kind = "chart" if selected_condition == "chart" else "music"
        for row in rows:
            if row["dataset_sha256"] != protocol["datasets"][kind]["sha256"]:
                raise ValueError("Selected fresh dataset differs")
            for name in ("checkpoint", "config", "summary"):
                if file_sha256(Path(row[name]["path"])) != row[name]["sha256"]:
                    raise ValueError("A selected fresh artifact changed")
    entry = next(row for row in selection["models"][condition] if row["seed"] == seed)
    output = root / f"{condition}_seed{seed}" / f"{split}.json"
    if output.exists():
        raise FileExistsError("A fresh prediction report already exists")
    kind = "chart" if condition == "chart" else "music"
    args = argparse.Namespace(data=Path(protocol["datasets"][kind]["path"]).parent,
        checkpoint=Path(entry["checkpoint"]["path"]), split=split, output=output, batch_size=64,
        device=protocol["runtime"]["device"], threads=protocol["runtime"]["threads"], allow_test=allow_test,
        protocol=root / "conditioning/protocol.json")
    if condition in ("chart", "music"):
        result = (train_chart if condition == "chart" else train_music).evaluate_checkpoint(args)
    elif condition in conditioning.VARIANTS:
        result = conditioning.evaluate_checkpoint(args)
        device = train_chart.selected_device(args.device)
        config = read_json(Path(entry["config"]["path"]))
        amp = device.type == "cuda" and torch.cuda.is_bf16_supported() and config["precision"] == "bfloat16"
        result["precision"] = "bfloat16" if amp else "float32"
    else:
        device = train_chart.selected_device(args.device)
        torch.set_num_threads(args.threads)
        torch.set_float32_matmul_precision("high")
        model, checkpoint = lstm.load_lstm_checkpoint(args.checkpoint, device)
        dataset = lstm.MusicWindowDataset(args.data, split, model.config.context_steps)
        if dataset.manifest_sha256 != entry["dataset_sha256"] or checkpoint["dataset_sha256"] != dataset.manifest_sha256 or checkpoint["seed"] != seed:
            raise ValueError("Fresh LSTM checkpoint and data identities differ")
        loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
        amp = device.type == "cuda" and torch.cuda.is_bf16_supported() and checkpoint["settings"]["precision"] == "bfloat16"
        result = {"split": split, "epoch": checkpoint["epoch"], "variant": "chart_structure", "precision": "bfloat16" if amp else "float32",
                  "dataset_sha256": dataset.manifest_sha256, "checkpoint_sha256": entry["checkpoint"]["sha256"],
                  "metrics": conditioning.evaluate_comparison(model, loader, device, amp, "chart_structure"), "used_for_selection": False}
    result.update(model=condition, seed=seed, updated_utc=utc_now(), fresh_experiment_protocol_sha256=selection["protocol_sha256"],
                  selection_sha256=file_sha256(root / "selected_before_test.json"))
    verify(root)
    atomic_json(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    freezing = sub.add_parser("freeze")
    freezing.add_argument("--chart-data", type=Path, required=True)
    freezing.add_argument("--music-data", type=Path, required=True)
    freezing.add_argument("--device", default="auto")
    freezing.add_argument("--threads", type=int, default=4)
    freezing.add_argument("--float32", action="store_true")
    sub.add_parser("suite")
    sub.add_parser("freeze-selection")
    for name in ("train", "evaluate"):
        command = sub.add_parser(name)
        command.add_argument("--condition", choices=CONDITIONS, required=True)
        command.add_argument("--seed", type=int, choices=SEEDS, required=True)
        if name == "evaluate":
            command.add_argument("--split", choices=("val", "test"), required=True)
            command.add_argument("--allow-test", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "freeze":
            freeze(args.root, args.chart_data, args.music_data, args.device, args.threads, args.float32)
        elif args.command == "train":
            train_one(args.root, args.condition, args.seed)
        elif args.command == "suite":
            for condition in CONDITIONS:
                for seed in SEEDS:
                    train_one(args.root, condition, seed)
                    cleanup_cuda()
        elif args.command == "freeze-selection":
            freeze_selection(args.root)
        else:
            evaluate_one(args.root, args.condition, args.seed, args.split, args.allow_test)
    except BaseException:
        try:
            cleanup_cuda()
        except BaseException as error:
            print(f"Cleanup also failed: {error!r}", file=sys.stderr)
        raise
    else:
        cleanup_cuda()


if __name__ == "__main__":
    main()
