"""Freeze selected predictors, then evaluate the matched comparison suite."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .chart_model import file_sha256
from .calibrate_empirical_music import load_calibrated
from .conditioning_comparison import (DEFAULT_SEEDS, VARIANTS, evaluate_comparison,
                                      load_comparison_checkpoint, verify_protocol)
from .empirical_music import MODES, load_empirical
from .music_model import MusicWindowDataset, load_music_checkpoint
from .music_comparison_analysis import verify_protocol as verify_analysis_protocol
from .train_chart import atomic_json, selected_device, utc_now


DEFAULT_ROOT = Path("artifacts/conditioning_comparison_20261211")
DEFAULT_DATA = Path("artifacts/music_training/data")
DEFAULT_HISTORICAL = Path("artifacts/music_training/deployed/music_transformer_seed20261211.pt")
SOURCES = ("evaluate_music_comparisons.py", "conditioning_comparison.py", "empirical_music.py",
           "calibrate_empirical_music.py",
           "music_comparison_analysis.py", "music_model.py", "music_schema.py", "chart_model.py",
           "train_music.py", "train_chart.py")


def freeze_selection(root, data, historical):
    """No test examples or scores are accessed by this operation."""
    root, data, historical = Path(root), Path(data), Path(historical)
    verify_protocol(data, root / "protocol.json")
    analysis = verify_analysis_protocol(root)
    empirical = json.loads((root / "empirical_verified/selection.json").read_text(encoding="utf-8"))
    dataset_sha = file_sha256(data / "dataset.json")
    training_protocol_sha = file_sha256(root / "protocol.json")
    if empirical["protocol"]["dataset_sha256"] != dataset_sha or empirical["test_evaluated"]:
        raise ValueError("Empirical selection provenance differs")
    selected = []
    for seed in DEFAULT_SEEDS:
        for variant in VARIANTS:
            folder = root / f"{variant}_seed{seed}"
            summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            if summary["state"] != "complete" or summary["test_evaluated"] or summary.get("smoke"):
                raise ValueError(f"Incomplete or inappropriate selected run: {folder.name}")
            if summary["dataset_sha256"] != dataset_sha:
                raise ValueError("Neural comparison datasets differ")
            if (summary["variant"] != variant or summary["seed"] != seed
                    or summary["protocol_sha256"] != training_protocol_sha):
                raise ValueError("Neural run labels or protocol differ from their expected identity")
            checkpoint = folder / "best.pt"
            if file_sha256(checkpoint) != summary["checkpoint_sha256"]["best.pt"]:
                raise ValueError("Selected checkpoint changed")
            _, payload = load_comparison_checkpoint(checkpoint)
            if (payload["variant"] != variant or payload["seed"] != seed
                    or payload["protocol_sha256"] != training_protocol_sha
                    or payload["dataset_sha256"] != dataset_sha):
                raise ValueError("Checkpoint metadata differs from selected run identity")
            selected.append({"name": folder.name, "kind": "neural", "variant": variant, "seed": seed,
                             "checkpoint": str(checkpoint.relative_to(root)).replace("\\", "/"),
                             "sha256": file_sha256(checkpoint), "selected_epoch": summary["best_epoch"]})
    for mode in MODES:
        checkpoint = root / "empirical_verified" / empirical["models"][mode]["checkpoint"]
        if file_sha256(checkpoint) != empirical["models"][mode]["sha256"]:
            raise ValueError("Selected empirical distribution changed")
        selected.append({"name": mode, "kind": "empirical", "variant": mode,
                         "checkpoint": str(checkpoint.relative_to(root)).replace("\\", "/"),
                         "sha256": file_sha256(checkpoint),
                         "strength": empirical["models"][mode]["selected_strength"]})
    calibration = json.loads((root / "empirical_verified/calibration.json").read_text(encoding="utf-8"))
    calibrated_path = root / "empirical_verified" / calibration["checkpoint"]
    if (calibration["test_evaluated"] or calibration["protocol"]["dataset_sha256"] != dataset_sha
            or file_sha256(calibrated_path) != calibration["sha256"]):
        raise ValueError("Calibrated baseline selection differs")
    selected.append({"name": "chart_structure_calibrated", "kind": "calibrated_empirical",
                     "variant": "chart_structure", "checkpoint": str(calibrated_path.relative_to(root)).replace("\\", "/"),
                     "sha256": calibration["sha256"], "count_bias": calibration["selected_bias"]})
    # The original model is a separate, information-rich historical comparison.
    selected.append({"name": "historical_roles", "kind": "historical", "variant": "historical_roles",
                     "checkpoint": str(historical.resolve()), "sha256": file_sha256(historical)})
    result = {"kind": "music_comparison_selected_before_test", "created_utc": utc_now(),
              "dataset_sha256": dataset_sha, "selection_scope": "validation only",
              "preexisting_test_results_disclosed": True, "new_test_evaluation_started": False,
              "training_protocol_sha256": file_sha256(root / "protocol.json"),
              "analysis_protocol_sha256": file_sha256(root / "analysis_protocol.json"),
              "empirical_protocol_sha256": file_sha256(root / "empirical_verified/protocol.json"),
              "empirical_selection_sha256": file_sha256(root / "empirical_verified/selection.json"),
              "calibration_protocol_sha256": file_sha256(root / "empirical_verified/calibration_protocol.json"),
              "calibration_selection_sha256": file_sha256(root / "empirical_verified/calibration.json"),
              "source_sha256": {name: file_sha256(Path(__file__).parent / name) for name in SOURCES},
              "selected": selected, "analysis_protocol": analysis}
    target = root / "selected_before_test.json"
    if target.exists():
        raise ValueError("Selection is already frozen. It cannot be overwritten")
    atomic_json(target, result)
    return result


def verify_selection(root, data):
    root, data = Path(root), Path(data)
    result = json.loads((root / "selected_before_test.json").read_text(encoding="utf-8"))
    verify_analysis_protocol(root)
    if result["dataset_sha256"] != file_sha256(data / "dataset.json"):
        raise ValueError("Dataset changed after selection freeze")
    for name, digest in result["source_sha256"].items():
        if file_sha256(Path(__file__).parent / name) != digest:
            raise ValueError(f"Evaluation code changed after freeze: {name}")
    for key, relative in (("training_protocol_sha256", "protocol.json"),
                          ("analysis_protocol_sha256", "analysis_protocol.json"),
                          ("empirical_protocol_sha256", "empirical_verified/protocol.json"),
                          ("empirical_selection_sha256", "empirical_verified/selection.json"),
                          ("calibration_protocol_sha256", "empirical_verified/calibration_protocol.json"),
                          ("calibration_selection_sha256", "empirical_verified/calibration.json")):
        if result[key] != file_sha256(root / relative):
            raise ValueError(f"Frozen protocol changed: {relative}")
    for item in result["selected"]:
        checkpoint = Path(item["checkpoint"]) if item["kind"] == "historical" else root / item["checkpoint"]
        if file_sha256(checkpoint) != item["sha256"]:
            raise ValueError(f"Frozen checkpoint changed: {item['name']}")
    return result


def evaluate_suite(root, data, split, device="auto", threads=4):
    root, data = Path(root), Path(data)
    frozen = verify_selection(root, data)
    torch.set_num_threads(threads)
    torch.set_float32_matmul_precision("high")
    device = selected_device(device)
    source = MusicWindowDataset(data, split, 128, stride=128)
    loader = DataLoader(source, batch_size=64, shuffle=False, num_workers=0,
                        pin_memory=device.type == "cuda")
    expected_songs = 74 if split == "test" else 77
    results = []
    for item in frozen["selected"]:
        checkpoint_path = Path(item["checkpoint"]) if item["kind"] == "historical" else root / item["checkpoint"]
        if item["kind"] == "neural":
            target = root / item["name"] / f"{split}.json"
            model, checkpoint = load_comparison_checkpoint(checkpoint_path, device)
            variant = item["variant"]
            if (checkpoint["variant"] != item["variant"] or checkpoint["seed"] != item["seed"]
                    or checkpoint["protocol_sha256"] != frozen["training_protocol_sha256"]):
                raise ValueError("Loaded neural checkpoint identity differs from frozen selection")
        elif item["kind"] == "empirical":
            target = root / "empirical_verified" / f"{item['name']}_{split}.json"
            model, checkpoint = load_empirical(checkpoint_path, device)
            variant = "historical_roles" if item["variant"] == "historical_roles" else "chart_structure"
        elif item["kind"] == "calibrated_empirical":
            target = root / "empirical_verified" / f"{item['name']}_{split}.json"
            model, checkpoint = load_calibrated(checkpoint_path, device)
            variant = "chart_structure"
        else:
            target = root / f"historical_roles_{split}.json"
            model, checkpoint = load_music_checkpoint(checkpoint_path, device)
            variant = "historical_roles"
        if checkpoint["dataset_sha256"] != frozen["dataset_sha256"]:
            raise ValueError("Predictor and data identities differ")
        freeze_hash = file_sha256(root / "selected_before_test.json")
        if target.exists():
            previous = json.loads(target.read_text(encoding="utf-8"))
            if previous.get("selection_sha256") != freeze_hash or previous["checkpoint_sha256"] != item["sha256"]:
                raise ValueError("Existing evaluation differs from frozen selection")
            results.append({"name": item["name"], "kind": item["kind"], "report": str(target.relative_to(root))})
            continue
        amp = (device.type == "cuda" and torch.cuda.is_bf16_supported()
               and item["kind"] in ("neural", "historical")
               and checkpoint.get("settings", {}).get("precision") == "bfloat16")
        metrics = evaluate_comparison(model, loader, device, amp=amp, variant=variant)
        if metrics["songs"] != expected_songs or metrics["limited_batches"] is not None:
            raise ValueError("Evaluation did not cover the complete retained split")
        result = {"kind": item["kind"], "name": item["name"], "variant": item["variant"],
                  "split": split, "seed": item.get("seed"), "checkpoint_sha256": item["sha256"],
                  "dataset_sha256": frozen["dataset_sha256"], "selection_sha256": freeze_hash,
                  "created_utc": utc_now(), "used_for_selection": False,
                  "precision": "bfloat16" if amp else "float32", "metrics": metrics}
        atomic_json(target, result)
        results.append({"name": item["name"], "kind": item["kind"], "report": str(target.relative_to(root))})
        atomic_json(root / f"evaluation_{split}_status.json", {"complete": False, "completed": results,
                                                               "updated_utc": utc_now()})
        print(json.dumps({"kind": item["kind"], "name": item["name"], "split": split,
                          "loss": metrics["loss"], "background_f1": metrics["background_pitch_onset"]["f1"]}), flush=True)
        del model
    verify_selection(root, data)
    atomic_json(root / f"evaluation_{split}_status.json", {"complete": True, "completed": results,
                                                           "updated_utc": utc_now()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "evaluate"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--historical", type=Path, default=DEFAULT_HISTORICAL)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.command == "freeze":
        result = freeze_selection(args.root, args.data, args.historical)
        print(json.dumps({"selected_predictors": len(result["selected"]), "test_data_accessed": False}))
    else:
        evaluate_suite(args.root, args.data, args.split, args.device, args.threads)


if __name__ == "__main__":
    main()
