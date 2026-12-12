"""Verify packaged comparison records and replay saved prediction statistics."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))

from infinite_chart import music_comparison_analysis as analysis


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def confined(path):
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(REPOSITORY):
        raise ValueError("Package path lies outside the repository")
    return resolved


def verify(root):
    root = confined(root)
    provenance = read(root / "package_provenance.json")
    records = {}
    for record in provenance["files"]:
        path = confined(REPOSITORY / record["packaged"])
        if digest(path) != record["packaged_sha256"]:
            raise ValueError(f"Packaged file changed: {record['packaged']}")
        if record["changes"] == "none" and record["source_sha256"] != record["packaged_sha256"]:
            raise ValueError("An unchanged file has different source and package hashes")
        records[path] = record
    for relative, expected in provenance["source_sha256"].items():
        if digest(confined(REPOSITORY / relative)) != expected:
            raise ValueError(f"Comparison source changed: {relative}")
    selection_path = root / "selected_before_test.json"
    if selection_path not in records:
        raise ValueError("Frozen selection is absent from package provenance")
    selection = read(selection_path)
    checks = (
        ("training_protocol_sha256", "protocol.json"),
        ("analysis_protocol_sha256", "analysis_protocol.json"),
        ("empirical_protocol_sha256", "empirical_verified/protocol.json"),
        ("empirical_selection_sha256", "empirical_verified/selection.json"),
        ("calibration_protocol_sha256", "empirical_verified/calibration_protocol.json"),
        ("calibration_selection_sha256", "empirical_verified/calibration.json"),
    )
    for key, relative in checks:
        if selection[key] != records[root / relative]["source_sha256"]:
            raise ValueError(f"Original frozen hash differs: {relative}")
    for item in selection["selected"]:
        base = REPOSITORY if item["kind"] == "historical" else root
        checkpoint = confined(base / item["checkpoint"])
        if digest(checkpoint) != item["sha256"]:
            raise ValueError(f"Selected checkpoint changed: {item['name']}")
    analysis.verify_protocol(root)
    report = {
        "status": "passed",
        "verified_files": len(records),
        "selected_predictors": len(selection["selected"]),
        "original_selection_sha256": records[selection_path]["source_sha256"],
        "packaged_selection_sha256": digest(selection_path),
        "scope": "Packaged-file integrity and original frozen-selection references. No model prediction or training is performed.",
    }
    return report, records, selection


def assert_equivalent(actual, expected, location="result"):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"Replay fields differ at {location}")
        for key in expected:
            assert_equivalent(actual[key], expected[key], f"{location}.{key}")
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError(f"Replay length differs at {location}")
        for index, value in enumerate(expected):
            assert_equivalent(actual[index], value, f"{location}[{index}]")
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if not np.isclose(actual, expected, rtol=1e-10, atol=1e-12):
            raise ValueError(f"Replayed value differs at {location}")
    elif actual != expected:
        raise ValueError(f"Replayed value differs at {location}")


def replay(root, split, output):
    root, output = confined(root), Path(output).resolve()
    if output == root or output.is_relative_to(root):
        raise ValueError("Replay outputs must be outside the packaged experiment records")
    verification, records, selection = verify(root)
    protocol = analysis.verify_protocol(root)
    conditions, input_files = {}, []
    for name, paths in analysis._report_paths(root, split).items():
        conditions[name] = []
        for index, path in enumerate(paths):
            if path not in records:
                raise ValueError(f"Evaluation report lacks package provenance: {path.name}")
            payload = read(path)
            if payload["split"] != split or payload["dataset_sha256"] != selection["dataset_sha256"]:
                raise ValueError("Evaluation split or dataset differs from the frozen selection")
            if payload["selection_sha256"] != verification["original_selection_sha256"]:
                raise ValueError("Evaluation report refers to another original selection")
            if name.startswith("neural_") and payload["seed"] != analysis.SEEDS[index]:
                raise ValueError("Neural training-seed order differs")
            metrics = payload["metrics"]
            analysis._check_stored_aggregate(metrics, metrics["per_song"])
            conditions[name].append(metrics["per_song"])
            input_files.append({"condition": name, "seed": payload.get("seed"),
                                "path": path.relative_to(root).as_posix(),
                                "source_sha256": records[path]["source_sha256"],
                                "packaged_sha256": digest(path)})
    song_ids = analysis.validate_matched_song_statistics(conditions, protocol["expected_song_counts"][split])
    rows = []
    for name, replicates in conditions.items():
        values = [analysis.metric_values(analysis.summed_stats(replicate)) for replicate in replicates]
        metrics = {}
        for metric in analysis.METRICS:
            scores = np.array([value[metric] for value in values], dtype=np.float64)
            metrics[metric] = {"mean": float(scores.mean()),
                               "sample_sd": float(scores.std(ddof=1)) if len(scores) > 1 else None,
                               "replicate_values": scores.tolist()}
        rows.append({"condition": name, "label": analysis.ROW_NAMES[name],
                     "scope": "primary" if name in analysis.PRIMARY_ROWS else "privileged",
                     "replicates": len(replicates),
                     "seeds": list(analysis.SEEDS) if name.startswith("neural_") else [],
                     "metrics": metrics})
    bootstrap = analysis.paired_bootstrap(conditions, protocol["contrasts"])
    reference = read(root / "analysis" / f"{split}_comparison.json")
    assert_equivalent(rows, reference["rows"], "rows")
    assert_equivalent(bootstrap, reference["bootstrap"], "bootstrap")
    if song_ids != reference["song_ids"]:
        raise ValueError("Replayed song identities differ from the recorded analysis")
    result = {"split": split, "songs": len(song_ids), "song_ids": song_ids,
              "rows": rows, "bootstrap": bootstrap, "input_files": input_files,
              "replayed_from_saved_predictions": True, "predictions_recomputed": False,
              "recorded_metrics_and_intervals_match": True, "verification": verification,
              "created_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "Reaggregates saved song statistics and repeats the recorded bootstrap. No source media, model inference or training is used."}
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{split}_comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / f"{split}_comparison.md").write_text(analysis.markdown_table(result), encoding="utf-8")
    return {"status": "passed", "split": split, "songs": len(song_ids),
            "metrics_and_intervals_match": True, "output": str(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "summarize"))
    parser.add_argument("--root", type=Path, default=REPOSITORY / "experiments/music_comparisons")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--output", type=Path, default=REPOSITORY / "reproduced/music_comparisons")
    args = parser.parse_args()
    result = verify(args.root)[0] if args.command == "verify" else replay(args.root, args.split, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
