"""Verify generator replications and replay equal-seed means and sample SDs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys


REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))

from infinite_chart import generator_seed_analysis as analysis


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def confined(path):
    path = Path(path).resolve()
    if not path.is_relative_to(REPOSITORY):
        raise ValueError("Package path lies outside the repository")
    return path


def equivalent(actual, expected, location="result"):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"Replay fields differ at {location}")
        for key in expected:
            equivalent(actual[key], expected[key], f"{location}.{key}")
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError(f"Replay lengths differ at {location}")
        for index, value in enumerate(expected):
            equivalent(actual[index], value, f"{location}[{index}]")
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError(f"Replayed value differs at {location}")
    elif actual != expected:
        raise ValueError(f"Replayed value differs at {location}")


def verify_file_records(provenance):
    records = {}
    for record in provenance["files"]:
        path = confined(REPOSITORY / record["packaged"])
        if path in records:
            raise ValueError("Duplicate package provenance path")
        if digest(path) != record["packaged_sha256"]:
            raise ValueError(f"Packaged file changed: {record['packaged']}")
        if record["changes"] == "none" and record["source_sha256"] != record["packaged_sha256"]:
            raise ValueError("Unchanged file has unequal source and package hashes")
        records[path] = record
    for field in ("source_sha256", "preserved_files_sha256"):
        for relative, expected in provenance[field].items():
            if digest(confined(REPOSITORY / relative)) != expected:
                raise ValueError(f"Frozen or preserved file changed: {relative}")
    return records


def source_identity(records, path, expected):
    path = confined(path)
    if path not in records:
        raise ValueError(f"Frozen reference lacks package provenance: {path.name}")
    if records[path]["source_sha256"] != expected:
        raise ValueError(f"Original frozen identity differs: {path.name}")


def verify(root):
    root = confined(root)
    provenance = read(root / "package_provenance.json")
    records = verify_file_records(provenance)
    training = read(root / "protocol.json")
    protocol = read(root / "analysis_protocol.json")
    selected = read(root / "selected_before_test.json")
    for value in (training, protocol):
        if value["seeds"] != list(analysis.SEEDS):
            raise ValueError("Frozen seed order differs")
    if not training["equal_seed_weight"] or not selected["equal_seed_weight"]:
        raise ValueError("Selected training replicates must have equal weight")
    if training["new_training_seeds"] != list(analysis.SEEDS[1:]) or protocol["models"] != list(analysis.MODELS):
        raise ValueError("Frozen model or additional-seed scope differs")
    if protocol["primary_metrics"] != {key: list(value) for key, value in analysis.PRIMARY.items()}:
        raise ValueError("Analysis metric definitions differ")
    if protocol["music_loss_weights"] != analysis.LOSS_WEIGHTS or not protocol["aggregation"]["no_seed_selection"]:
        raise ValueError("Analysis weighting or selection differs")
    for key, name in (("protocol_sha256", "protocol.json"), ("analysis_protocol_sha256", "analysis_protocol.json")):
        source_identity(records, root / name, selected[key])
    for relative, identity in training["source_files"].items():
        expected = identity["sha256"]
        if digest(confined(REPOSITORY / relative)) != expected or digest(root / "source_snapshot" / relative) != expected:
            raise ValueError(f"Frozen training source or snapshot differs: {relative}")
        if selected["source_hashes"].get(relative) != expected:
            raise ValueError("Selected training source identity differs")
    for name, expected in protocol["source_hashes"].items():
        if digest(REPOSITORY / "src/infinite_chart" / name) != expected:
            raise ValueError(f"Frozen analysis source differs: {name}")
    entries = {}
    for model in analysis.MODELS:
        reference = training["references"][model]
        analytic_reference = protocol["references"][model]
        dataset = reference["dataset"]["sha256"]
        if dataset != reference["settings"]["dataset_sha256"] or dataset != analytic_reference["dataset_sha256"]:
            raise ValueError("Reference prepared dataset identities differ")
        for key in ("config", "summary", "checkpoint"):
            source_identity(records, REPOSITORY / reference[key]["path"], reference[key]["sha256"])
        if read(REPOSITORY / reference["config"]["path"]) != reference["settings"]:
            raise ValueError("Embedded reference configuration differs")
        for name, identity in analytic_reference["files"].items():
            if name == "dataset_manifest.json":
                if identity["sha256"] != dataset:
                    raise ValueError("Omitted reference manifest has a different frozen identity")
            else:
                source_identity(records, REPOSITORY / identity["path"], identity["sha256"])
        runs = selected["models"][model]["runs"]
        if [entry["seed"] for entry in runs] != list(analysis.SEEDS):
            raise ValueError("Selection must contain each fixed seed once in frozen order")
        for entry in runs:
            if entry["dataset_sha256"] != dataset:
                raise ValueError("Selected checkpoint dataset differs")
            for path_key, hash_key in (("checkpoint", "checkpoint_sha256"), ("config_path", "config_sha256"),
                                       ("summary_path", "summary_sha256")):
                source_identity(records, REPOSITORY / entry[path_key], entry[hash_key])
            config = read(REPOSITORY / entry["config_path"])
            summary = read(REPOSITORY / entry["summary_path"])
            if {key: config[key] for key in analysis.CONFIG_KEYS} != analytic_reference["matched_configuration"]:
                raise ValueError("Selected training settings differ across seeds")
            if config["seed"] != entry["seed"] or config["dataset_sha256"] != dataset:
                raise ValueError("Selected configuration seed or dataset differs")
            if (summary["state"] != "complete" or summary["smoke"] or summary["test_evaluated"]
                    or summary["best_epoch"] != entry["best_epoch"]
                    or summary["checkpoint_sha256"]["best.pt"] != entry["checkpoint_sha256"]):
                raise ValueError("Selected training completion or checkpoint differs")
            if entry["seed"] == analysis.SEEDS[0] and entry["checkpoint_sha256"] != reference["checkpoint"]["sha256"]:
                raise ValueError("Retained selected checkpoint differs from its reference")
            entries[model, entry["seed"]] = entry
    identities = {"protocol_sha256": selected["protocol_sha256"],
                  "analysis_protocol_sha256": selected["analysis_protocol_sha256"],
                  "selection_sha256": records[root / "selected_before_test.json"]["source_sha256"]}
    report_count = 0
    for split in ("val", "test"):
        audit = read(root / f"independent_{split}_audit.json")
        if not audit["passed"] or audit["failures"] or audit["split"] != split:
            raise ValueError("The recorded independent audit did not pass")
        source_identity(records, root / "independent_numerical_audit.py", audit["audit_script_sha256"])
        source_identity(records, root / "analysis" / f"{split}_summary.json", audit["summary_sha256"])
        source_identity(records, root / "analysis" / f"{split}_summary.md", audit["markdown_sha256"])
        for model in analysis.MODELS:
            reports = []
            for seed in analysis.SEEDS:
                path = root / f"{model}_seed{seed}" / f"{split}.json"
                if path not in records:
                    raise ValueError("Evaluation report lacks package provenance")
                report, entry = read(path), entries[model, seed]
                if any(report.get(key) != value for key, value in identities.items()):
                    raise ValueError("Evaluation report refers to a different original frozen selection")
                if (report["model"] != model or report["seed"] != seed or report["split"] != split
                        or report["dataset_sha256"] != entry["dataset_sha256"]
                        or report["checkpoint_sha256"] != entry["checkpoint_sha256"]
                        or report["epoch"] != entry["best_epoch"]):
                    raise ValueError("Evaluation labels or selected checkpoint differ")
                if seed == analysis.SEEDS[0]:
                    name, field = ("summary.json", "best_validation") if split == "val" else ("test.json", "metrics")
                    identity = protocol["references"][model]["files"][name]
                    if (report["metrics"] != read(REPOSITORY / identity["path"])[field]
                            or report.get("source_report_sha256") != identity["sha256"]
                            or report.get("source_field") != field or not report.get("reused_without_evaluation")):
                        raise ValueError("Retained metrics differ from their original report")
                elif datetime.fromisoformat(report["updated_utc"]) < datetime.fromisoformat(selected["created_utc"]):
                    raise ValueError("A new evaluation predates selected-checkpoint freeze")
                reports.append(report)
                report_count += 1
            reference = protocol["references"][model]
            analysis.aggregate_reports(model, reports, reference["targets"][split], reference["scope"])
    result = {"status": "passed", "verified_files": len(records), "selected_checkpoints": len(entries),
              "evaluation_reports": report_count, "independent_audits": 2, "prior_records_preserved": True,
              "original_identities": identities,
              "packaged_selection_sha256": digest(root / "selected_before_test.json"),
              "scope": "Packaged integrity and original frozen identity references. Prepared datasets are identified by their frozen hashes and are not redistributed. No training or prediction is performed."}
    return result, records, protocol, entries


def replay(root, split, output):
    root, output = confined(root), Path(output).resolve()
    frozen = (root, REPOSITORY / "experiments", REPOSITORY / "artifacts", REPOSITORY / "src", REPOSITORY / "scripts", REPOSITORY / "tests")
    if any(output == path or output.is_relative_to(path) for path in frozen):
        raise ValueError("Replay output must be outside frozen package records and source directories")
    verification, records, protocol, entries = verify(root)
    rows, inputs = {}, []
    for model in analysis.MODELS:
        reports, training = [], []
        for seed in analysis.SEEDS:
            path = root / f"{model}_seed{seed}" / f"{split}.json"
            entry = entries[model, seed]
            config = read(REPOSITORY / entry["config_path"])
            summary = read(REPOSITORY / entry["summary_path"])
            run = {key: summary[key] for key in ("best_epoch", "epochs_completed", "global_step", "elapsed_seconds", "parameter_count", "precision")}
            run.update(seed=seed, checkpoint_sha256=entry["checkpoint_sha256"],
                       selected_updates=entry["best_epoch"] * config["steps_per_epoch"],
                       steps_per_epoch=config["steps_per_epoch"], device=summary["device"],
                       config_sha256=entry["config_sha256"], summary_sha256=entry["summary_sha256"])
            training.append(run)
            reports.append(read(path))
            inputs.append({"path": path.relative_to(root).as_posix(), "source_sha256": records[path]["source_sha256"],
                           "packaged_sha256": digest(path)})
        reference = protocol["references"][model]
        row = analysis.aggregate_reports(model, reports, reference["targets"][split], reference["scope"])
        row["training_runs"] = training
        row["training_statistics"] = {key: analysis.mean_sd(item[key] for item in training)
                                      for key in ("epochs_completed", "best_epoch", "global_step", "selected_updates", "elapsed_seconds")}
        rows[model] = row
    recorded = read(root / "analysis" / f"{split}_summary.json")
    equivalent(rows, recorded["rows"], "rows")
    equivalent(verification["original_identities"], recorded["identities"], "identities")
    equivalent(protocol["aggregation"], recorded["aggregation"], "aggregation")
    for item in recorded["input_reports"]:
        source_identity(records, root / item["path"], item["sha256"])
    result = {"split": split, "seeds": list(analysis.SEEDS), "rows": rows, "input_reports": inputs,
              "aggregation": protocol["aggregation"], "verification": verification,
              "created_utc": datetime.now(timezone.utc).isoformat(), "predictions_recomputed": False,
              "recorded_means_and_sample_sds_match": True}
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{split}_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / f"{split}_summary.md").write_text(analysis.markdown_table(result), encoding="utf-8")
    return {"status": "passed", "split": split, "selected_checkpoints": 6,
            "means_and_sample_sds_match": True, "output": str(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "summarize"))
    parser.add_argument("--root", type=Path, default=REPOSITORY / "experiments/generator_seed_replications")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--output", type=Path, default=REPOSITORY / "reproduced/generator_seed_replications")
    args = parser.parse_args()
    result = verify(args.root)[0] if args.command == "verify" else replay(args.root, args.split, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
