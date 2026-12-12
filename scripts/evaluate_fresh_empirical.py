"""Freeze and evaluate empirical predictors fitted to a rebuilt music dataset."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))

from infinite_chart.calibrate_empirical_music import load_calibrated
from infinite_chart.conditioning_comparison import evaluate_comparison
from infinite_chart.empirical_music import load_empirical
from infinite_chart.music_model import MusicWindowDataset
from infinite_chart.train_chart import selected_device

NAMES = ("unconditional", "chart_structure", "chart_structure_calibrated")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def freeze(root, data):
    output = root / "fresh_empirical"
    if (output / "selection.json").exists():
        raise ValueError("A fresh empirical selection already exists")
    empirical = root / "empirical_verified"
    fitting = read(empirical / "selection.json")
    calibration = read(empirical / "calibration.json")
    dataset_hash = digest(data / "dataset.json")
    if fitting["test_evaluated"] or calibration["test_evaluated"]:
        raise ValueError("Selection records must precede test evaluation")
    source_hashes = {}
    for protocol in (fitting["protocol"], calibration["protocol"]):
        if protocol["dataset_sha256"] != dataset_hash:
            raise ValueError("Empirical selection and rebuilt dataset identities differ")
        for name, expected in protocol["source_sha256"].items():
            relative = f"src/infinite_chart/{name}"
            if digest(REPOSITORY / relative) != expected:
                raise ValueError(f"Source changed since empirical fitting: {name}")
            source_hashes[relative] = expected
    source_hashes["scripts/evaluate_fresh_empirical.py"] = digest(Path(__file__))
    selected = []
    for name in NAMES:
        expected = calibration["sha256"] if name.endswith("_calibrated") else fitting["models"][name]["sha256"]
        relative = f"empirical_verified/{name}.pt"
        if digest(root / relative) != expected:
            raise ValueError(f"Selected empirical checkpoint changed: {name}")
        selected.append({"name": name, "checkpoint": relative, "sha256": expected})
    result = {"schema_version": 1, "dataset_sha256": dataset_hash, "selected": selected,
              "source_sha256": source_hashes,
              "selection_files": {name: digest(empirical / name) for name in
                                  ("protocol.json", "selection.json", "calibration_protocol.json", "calibration.json")},
              "created_utc": datetime.now(timezone.utc).isoformat(),
              "test_accessed_during_freeze": False,
              "scope": "Fresh primary empirical references. The original historical model is not included."}
    save(output / "selection.json", result)
    return result


def verify(root, data):
    result = read(root / "fresh_empirical/selection.json")
    if digest(data / "dataset.json") != result["dataset_sha256"]:
        raise ValueError("Prepared dataset changed after empirical selection")
    for relative, expected in result["source_sha256"].items():
        if digest(REPOSITORY / relative) != expected:
            raise ValueError(f"Evaluation source changed: {relative}")
    for name, expected in result["selection_files"].items():
        if digest(root / "empirical_verified" / name) != expected:
            raise ValueError(f"Empirical selection record changed: {name}")
    for item in result["selected"]:
        if digest(root / item["checkpoint"]) != item["sha256"]:
            raise ValueError(f"Selected checkpoint changed: {item['name']}")
    return result


def evaluate(root, data, split, device, threads, allow_test):
    if split == "test" and not allow_test:
        raise ValueError("Test evaluation requires --allow-test after all selections are frozen")
    frozen = verify(root, data)
    selection_hash = digest(root / "fresh_empirical/selection.json")
    torch.set_num_threads(threads)
    device = selected_device(device)
    dataset = MusicWindowDataset(data, split, 128, stride=128)
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
    results = []
    for item in frozen["selected"]:
        target = root / "fresh_empirical" / f"{item['name']}_{split}.json"
        if target.exists():
            raise ValueError(f"Evaluation output already exists: {target.name}")
        load = load_calibrated if item["name"].endswith("_calibrated") else load_empirical
        model, checkpoint = load(root / item["checkpoint"], device)
        if checkpoint["dataset_sha256"] != frozen["dataset_sha256"]:
            raise ValueError("Selected checkpoint and prepared dataset identities differ")
        metrics = evaluate_comparison(model, loader, device, amp=False, variant="chart_structure")
        if metrics["limited_batches"] is not None or metrics["songs"] < 1:
            raise ValueError("Empirical evaluation did not cover the complete split")
        verify(root, data)
        result = {"name": item["name"], "split": split, "metrics": metrics,
                  "checkpoint_sha256": item["sha256"], "dataset_sha256": frozen["dataset_sha256"],
                  "selection_sha256": selection_hash, "used_for_selection": False,
                  "created_utc": datetime.now(timezone.utc).isoformat()}
        save(target, result)
        results.append({"name": item["name"], "songs": metrics["songs"], "report": str(target)})
        del model
    return {"status": "passed", "split": split, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "evaluate"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--allow-test", action="store_true")
    args = parser.parse_args()
    if args.command == "freeze":
        result = freeze(args.root, args.data)
        print(json.dumps({"status": "frozen", "predictors": len(result["selected"]), "test_accessed": False}))
    else:
        print(json.dumps(evaluate(args.root, args.data, args.split, args.device, args.threads, args.allow_test), indent=2))


if __name__ == "__main__":
    main()
