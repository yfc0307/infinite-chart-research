"""Verify LSTM artifacts and replay model intervals from saved song statistics."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))

from infinite_chart import lstm_comparison_analysis as analysis
from replay_music_comparisons import (
    assert_equivalent, confined, digest, read, verify as verify_prior)


def verify(root, reference):
    root, reference = confined(root), confined(reference)
    prior_verification, prior_records, prior_selection = verify_prior(reference)
    provenance = read(root / "package_provenance.json")
    if digest(reference / "package_provenance.json") != provenance["reference_package_provenance_sha256"]:
        raise ValueError("The prior package provenance changed after LSTM packaging")
    records = {}
    for record in provenance["files"]:
        path = confined(REPOSITORY / record["packaged"])
        if digest(path) != record["packaged_sha256"]:
            raise ValueError(f"Packaged LSTM file changed: {record['packaged']}")
        if record["changes"] == "none" and record["source_sha256"] != record["packaged_sha256"]:
            raise ValueError("Unchanged LSTM artifact has unequal source and package hashes")
        records[path] = record
    for relative, expected in provenance["source_sha256"].items():
        if digest(confined(REPOSITORY / relative)) != expected:
            raise ValueError(f"LSTM source changed: {relative}")
    selected = read(root / "selected_before_test.json")
    training = read(root / "protocol.json")
    protocol = read(root / "analysis_protocol.json")
    if len(selected["selected"]) != 3 or [item["seed"] for item in selected["selected"]] != list(analysis.SEEDS):
        raise ValueError("LSTM selected seeds differ from the three planned runs")
    for field, path in (("training_protocol_sha256", root / "protocol.json"),
                        ("analysis_protocol_sha256", root / "analysis_protocol.json")):
        if selected[field] != records[path]["source_sha256"]:
            raise ValueError("Selected LSTM protocol identity differs from its original source")
    if not (selected["dataset_sha256"] == training["dataset_sha256"]
            == protocol["dataset_sha256"] == prior_selection["dataset_sha256"]):
        raise ValueError("LSTM and prior predictors use different prepared datasets")
    if training["reference_training_protocol_sha256"] != prior_records[reference / "protocol.json"]["source_sha256"]:
        raise ValueError("Prior training protocol differs from the LSTM reference")
    for name, expected in training["source_sha256"].items():
        if digest(root / "source_snapshot" / name) != expected:
            raise ValueError(f"Frozen LSTM source snapshot differs: {name}")
    for name, expected in selected["source_sha256"].items():
        if digest(REPOSITORY / "src/infinite_chart" / name) != expected:
            raise ValueError(f"Selected LSTM source identity differs: {name}")
    for item in selected["selected"]:
        if digest(confined(root / item["checkpoint"])) != item["sha256"]:
            raise ValueError(f"Selected LSTM checkpoint changed: {item['name']}")

    # Reconstruct expected settings with original reference hashes from the
    # package provenance. Original experiment verification remains unchanged.
    expected = analysis.protocol_body(reference)
    expected["prior_selection_sha256"] = prior_records[reference / "selected_before_test.json"]["source_sha256"]
    expected["prior_analysis_protocol_sha256"] = prior_records[reference / "analysis_protocol.json"]["source_sha256"]
    for inventories in expected["reference_reports"].values():
        for entries in inventories.values():
            for entry in entries:
                entry["sha256"] = prior_records[reference / entry["path"]]["source_sha256"]
    if {key: value for key, value in protocol.items() if key != "created_utc"} != expected:
        raise ValueError("LSTM analysis settings or original reference identities differ")
    result = {
        "status": "passed", "lstm_files_verified": len(records),
        "lstm_checkpoints_verified": 3,
        "prior_predictors_verified": prior_verification["selected_predictors"],
        "original_lstm_selection_sha256": records[root / "selected_before_test.json"]["source_sha256"],
        "packaged_lstm_selection_sha256": digest(root / "selected_before_test.json"),
        "prior_original_selection_sha256": prior_verification["original_selection_sha256"],
        "scope": "Packaged artifact integrity and original frozen identities. No prediction or training is performed.",
    }
    return result, records, prior_records, protocol


def replay(root, reference, split, output):
    root, reference, output = confined(root), confined(reference), Path(output).resolve()
    if any(output == folder or output.is_relative_to(folder) for folder in (root, reference)):
        raise ValueError("Replay output must be outside the recorded experiment directories")
    verification, records, prior_records, protocol = verify(root, reference)
    inventories = protocol["reference_reports"][split]
    conditions, inputs = {}, []
    for condition in (*analysis.PRIMARY_ROWS, *analysis.SUPPLEMENTARY_ROWS):
        if condition == "lstm_structure":
            entries = [{"path": f"lstm_seed{seed}/{split}.json"} for seed in analysis.SEEDS]
            folder, area = root, "lstm"
            record_index = records
            expected_selection = verification["original_lstm_selection_sha256"]
        elif condition in inventories:
            entries = inventories[condition]
            folder, area = reference, "reference"
            record_index = prior_records
            expected_selection = verification["prior_original_selection_sha256"]
        else:
            continue
        conditions[condition] = []
        for index, entry in enumerate(entries):
            path = folder / entry["path"]
            if path not in record_index:
                raise ValueError("A replay input lacks package provenance")
            if "sha256" in entry and entry["sha256"] != record_index[path]["source_sha256"]:
                raise ValueError("A prior prediction report differs from the frozen reference")
            seed = analysis.SEEDS[index] if condition in ("neural_history", "neural_structure", "lstm_structure") else None
            report = analysis._load_report(path, split, seed, expected_selection, protocol["dataset_sha256"])
            conditions[condition].append(report["metrics"]["per_song"])
            inputs.append({"condition": condition, "area": area, "path": entry["path"],
                           "source_sha256": record_index[path]["source_sha256"],
                           "packaged_sha256": digest(path), "seed": seed})
    songs = analysis.validate_matched_song_statistics(conditions, protocol["expected_song_counts"][split])
    bootstrap = analysis.bootstrap_statistics(conditions)
    rows = []
    for condition, replicates in conditions.items():
        points = [analysis.metric_values(analysis.summed_stats(replicate)) for replicate in replicates]
        values = {}
        for metric in analysis.METRICS:
            array = np.array([point[metric] for point in points], dtype=np.float64)
            values[metric] = {"mean": float(array.mean()),
                              "sample_sd": float(array.std(ddof=1)) if len(array) > 1 else None,
                              "song_bootstrap_ci95": bootstrap["model_intervals"][condition][metric],
                              "replicate_values": array.tolist()}
        rows.append({"condition": condition, "label": analysis.LABELS[condition],
                     "scope": "primary" if condition in analysis.PRIMARY_ROWS else "supplementary",
                     "replicates": len(replicates), "seeds": list(analysis.SEEDS) if len(replicates) == 3 else [],
                     "metrics": values})
    bootstrap.pop("model_intervals")
    recorded = read(root / "analysis" / f"{split}_comparison.json")
    assert_equivalent(rows, recorded["rows"], "rows")
    assert_equivalent(bootstrap, recorded["bootstrap"], "bootstrap")
    if songs != recorded["song_ids"]:
        raise ValueError("Replayed song identities differ")
    result = {"split": split, "songs": len(songs), "song_ids": songs,
              "rows": rows, "bootstrap": bootstrap, "input_files": inputs,
              "verification": verification, "predictions_recomputed": False,
              "recorded_metrics_and_intervals_match": True,
              "created_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "Reaggregates stored prediction statistics and repeats row and contrast bootstraps. No source media or model inference is used."}
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{split}_comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / f"{split}_comparison.md").write_text(analysis.markdown_table(result), encoding="utf-8")
    return {"status": "passed", "split": split, "songs": len(songs),
            "metrics_and_intervals_match": True, "output": str(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "summarize"))
    parser.add_argument("--root", type=Path, default=REPOSITORY / "experiments/lstm_comparisons")
    parser.add_argument("--reference", type=Path, default=REPOSITORY / "experiments/music_comparisons")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--output", type=Path, default=REPOSITORY / "reproduced/lstm_comparison")
    args = parser.parse_args()
    result = verify(args.root, args.reference)[0] if args.command == "verify" else replay(args.root, args.reference, args.split, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
