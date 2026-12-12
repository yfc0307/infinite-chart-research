"""Frozen, equally weighted seed summaries for the two trained generators."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics


SEEDS = (20261211, 114514, 1919810)
MODELS = ("chart", "music")
DEFAULT_ROOT = Path("artifacts/generator_seed_replication_20261211")
REFERENCES = {
    "chart": "artifacts/chart_training/run_seed20261211_v2",
    "music": "artifacts/music_training/run_seed20261211",
}
CONFIG_KEYS = ("epochs", "batch_size", "lr", "weight_decay", "patience", "context",
               "d_model", "layers", "heads", "feedforward", "dropout", "float32",
               "smoke", "model_config", "dataset_sha256", "train_windows", "val_windows",
               "parameter_count", "precision", "effective_epochs", "steps_per_epoch")
LOSS_WEIGHTS = {"count": 1., "anchor_pitch": 1., "anchor_duration": .3,
                "anchor_family": .3, "background_pitch": 1.,
                "background_duration": .3, "background_family": .3}
TARGET_KEYS = {
    "chart": ("steps", "note_onsets", "songs"),
    "music": ("steps", "songs", "anchor_labels", "chart_onsets", "anchor_label_coverage",
              "background_labels", "component_counts"),
}
SCOPE_KEYS = {
    "chart": ("scope", "duration_conditioning", "limited_batches"),
    "music": ("scope", "chart_conditions", "history_conditioning", "attribute_conditioning",
              "pitch_onset_scope", "anchor_scope", "limited_batches"),
}
PRIMARY = {
    "chart": ("loss", "mask_accuracy", "onset_f1", "duration_accuracy_given_target_onset"),
    "music": ("loss", "background_pitch_onset.f1",
              "attribute_accuracy_given_reference_presence.anchor.pitch", "background_count_mae"),
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def project_root():
    return Path(__file__).resolve().parents[2]


def resolve_path(value, project=None):
    path = Path(value)
    return path if path.is_absolute() else (project or project_root()) / path


def source_hashes():
    folder = Path(__file__).parent
    return {name: sha256(folder / name) for name in (
        "generator_seed_analysis.py", "train_chart.py", "train_music.py", "chart_model.py",
        "music_model.py", "music_schema.py")}


def flatten_numeric(value, prefix=""):
    result = {}
    for key, item in value.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(item, dict):
            result.update(flatten_numeric(item, name))
        elif isinstance(item, (int, float)) and not isinstance(item, bool):
            if not math.isfinite(item):
                raise ValueError(f"Nonfinite metric: {name}")
            result[name] = float(item)
    return result


def mean_sd(values):
    values = list(values)
    if len(values) != len(SEEDS) or not all(math.isfinite(x) for x in values):
        raise ValueError("Exactly three finite seed values are required")
    return {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values),
            "replicate_values": values}


def target_counts(model, metrics):
    return {name: metrics[name] for name in TARGET_KEYS[model]}


def metric_scope(model, metrics):
    return {name: metrics[name] for name in SCOPE_KEYS[model]}


def check_metric_consistency(model, metrics):
    if metrics["limited_batches"] is not None:
        raise ValueError("A full-split evaluation is required")
    flatten_numeric(metrics)
    if model == "chart":
        expected_loss = metrics["mask_nll"] + .5 * metrics["duration_nll"]
        precision, recall = metrics["onset_precision"], metrics["onset_recall"]
        expected_f1 = 2 * precision * recall / max(1e-12, precision + recall)
        if not math.isclose(metrics["onset_f1"], expected_f1, abs_tol=1e-12):
            raise ValueError("Chart F1 is inconsistent with precision and recall")
    else:
        expected_loss = sum(LOSS_WEIGHTS[k] * metrics["components_nll"][k] for k in LOSS_WEIGHTS)
        for name in ("background_presence", "background_pitch_onset"):
            scores = metrics[name]
            tp, fp, fn = (scores[k] for k in ("true_positive", "false_positive", "false_negative"))
            expected = {"precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
                        "f1": 2 * tp / max(1, 2 * tp + fp + fn)}
            for key, value in expected.items():
                if not math.isclose(scores[key], value, abs_tol=1e-12):
                    raise ValueError(f"Music {name}.{key} is inconsistent with detection counts")
        onset = metrics["background_pitch_onset"]
        if onset["true_positive"] + onset["false_negative"] != metrics["background_labels"]:
            raise ValueError("Music pitch target count differs")
        if onset["true_positive"] + onset["false_positive"] != metrics["predicted_background_notes"]:
            raise ValueError("Music prediction count differs")
        if metrics["component_counts"]["count"] != metrics["steps"]:
            raise ValueError("Music frame denominator differs")
        for group in ("anchor", "background"):
            if any(metrics["component_counts"][f"{group}_{a}"] != metrics[f"{group}_labels"]
                   for a in ("pitch", "duration", "family")):
                raise ValueError("Music attribute denominators differ")
    if not math.isclose(metrics["loss"], expected_loss, abs_tol=1e-12):
        raise ValueError("Loss differs from the fixed weighted component definition")


def protocol_body(project=None):
    project = project or project_root()
    references = {}
    for model, folder in REFERENCES.items():
        paths = {name: f"{folder}/{name}" for name in ("config.json", "summary.json", "test.json", "best.pt", "dataset_manifest.json")}
        config = read_json(project / paths["config.json"])
        summary = read_json(project / paths["summary.json"])
        test = read_json(project / paths["test.json"])
        references[model] = {
            "files": {name: {"path": path, "sha256": sha256(project / path)} for name, path in paths.items()},
            "dataset_sha256": config["dataset_sha256"],
            "matched_configuration": {key: config[key] for key in CONFIG_KEYS},
            "targets": {"val": target_counts(model, summary["best_validation"]),
                        "test": target_counts(model, test["metrics"])},
            "scope": metric_scope(model, test["metrics"]),
        }
    return {
        "schema_version": 1, "seeds": list(SEEDS), "models": list(MODELS),
        "purpose": "Training-seed replication of chart and role-conditioned music generators",
        "prior_20261211_test_already_observed": True, "new_seed_test_used_for_design": False,
        "disclosure": "The seed-20261211 test reports were observed before this extension. Analysis choices are fixed before evaluating the two additional seeds. All three selected replicates receive equal weight.",
        "aggregation": {"unit": "selected training replicate", "weight": "one third for every seed",
                        "mean": "arithmetic mean of each existing full-split metric",
                        "sample_sd": "sample standard deviation across three seeds with ddof=1",
                        "confidence_intervals": "not requested for this extension",
                        "checkpoint_selection": "minimum validation loss within each fixed training run",
                        "no_seed_selection": True},
        "metric_definitions": {
            "chart.loss": "Mask cross entropy per valid step plus 0.5 times duration cross entropy per target lane onset.",
            "chart.mask_accuracy": "Correct 4-lane onset masks divided by valid steps.",
            "chart.onset_f1": "Lane-onset micro F1 across all valid steps and four lanes.",
            "chart.duration_accuracy_given_target_onset": "Correct duration classes divided by reference lane onsets, with the reference current onset mask supplied.",
            "music.loss": "Weighted sum of component cross entropies normalized by their scored-label counts.",
            "music.background_pitch_onset.f1": "Micro F1 for accompaniment pitch multiplicities per step, using predicted accompaniment counts.",
            "music.attribute_accuracy_given_reference_presence.anchor.pitch": "Correct matched anchor pitches divided by matched anchor labels, conditional on reference presence.",
            "other_metrics": "Retain the unchanged evaluator definitions, including component NLLs, song-macro loss, detection precision and recall, attribute accuracy and duration/count MAE.",
        },
        "music_loss_weights": dict(LOSS_WEIGHTS), "primary_metrics": PRIMARY,
        "references": references, "source_hashes": source_hashes(),
        "scope": "Teacher-forced prediction on the fixed prepared partitions. Chart and music use different retained target subsets, matched across seeds within each model. No new free-generation, zero-input probe, runtime or enjoyment measurement is included.",
    }


def freeze(root, project=None):
    root = Path(root)
    path = root / "analysis_protocol.json"
    if path.exists():
        return verify_protocol(root, project)
    for model in MODELS:
        for seed in SEEDS[1:]:
            if (root / f"{model}_seed{seed}" / "test.json").exists():
                raise ValueError("New test report exists before analysis freeze")
    body = protocol_body(project)
    body["created_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(path, body)
    return body


def verify_protocol(root, project=None):
    saved = read_json(Path(root) / "analysis_protocol.json")
    expected = protocol_body(project)
    if {k: v for k, v in saved.items() if k != "created_utc"} != expected:
        # JSON turns tuples into lists, so compare canonical encodings.
        actual = {k: v for k, v in saved.items() if k != "created_utc"}
        if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError("Frozen analysis protocol, source or reference identity changed")
    return saved


def selection_entries(root, protocol, project=None):
    root, project = Path(root), project or project_root()
    selected = read_json(root / "selected_before_test.json")
    if selected["analysis_protocol_sha256"] != sha256(root / "analysis_protocol.json"):
        raise ValueError("Selection pins a different analysis protocol")
    if selected["protocol_sha256"] != sha256(root / "protocol.json"):
        raise ValueError("Training protocol changed after selection")
    entries = {}
    for model in MODELS:
        runs = selected["models"][model]["runs"]
        if sorted(item["seed"] for item in runs) != sorted(SEEDS):
            raise ValueError("Selection must contain exactly the three fixed seeds")
        for entry in runs:
            if entry["dataset_sha256"] != protocol["references"][model]["dataset_sha256"]:
                raise ValueError("Selected dataset differs from the frozen dataset")
            if entry["seed"] == SEEDS[0] and entry["checkpoint_sha256"] != protocol["references"][model]["files"]["best.pt"]["sha256"]:
                raise ValueError("The retained checkpoint differs from its frozen reference")
            for path_key, hash_key in (("checkpoint", "checkpoint_sha256"), ("config_path", "config_sha256"), ("summary_path", "summary_sha256")):
                if sha256(resolve_path(entry[path_key], project)) != entry[hash_key]:
                    raise ValueError(f"Selected {path_key} changed")
            entries[model, entry["seed"]] = entry
    return selected, entries


def normalize_reference(root, project=None):
    root, project = Path(root), project or project_root()
    protocol = verify_protocol(root, project)
    _, entries = selection_entries(root, protocol, project)
    for model in MODELS:
        files = protocol["references"][model]["files"]
        summary = read_json(project / files["summary.json"]["path"])
        for split in ("val", "test"):
            source = files["summary.json" if split == "val" else "test.json"]
            metrics = summary["best_validation"] if split == "val" else read_json(project / source["path"])["metrics"]
            value = {"model": model, "seed": SEEDS[0], "split": split,
                     "epoch": summary["best_epoch"], "checkpoint": entries[model, SEEDS[0]]["checkpoint"],
                     "checkpoint_sha256": entries[model, SEEDS[0]]["checkpoint_sha256"],
                     "dataset_sha256": summary["dataset_sha256"], "metrics": metrics,
                     "protocol_sha256": sha256(root / "protocol.json"),
                     "selection_sha256": sha256(root / "selected_before_test.json"),
                     "analysis_protocol_sha256": sha256(root / "analysis_protocol.json"),
                     "source_report": source["path"], "source_report_sha256": source["sha256"],
                     "source_field": "best_validation" if split == "val" else "metrics",
                     "reused_without_evaluation": True, "prior_20261211_test_already_observed": True,
                     "used_for_checkpoint_selection": split == "val",
                     "updated_utc": datetime.now(timezone.utc).isoformat()}
            destination = root / f"{model}_seed{SEEDS[0]}" / f"{split}.json"
            if destination.exists():
                existing = read_json(destination)
                if {k: v for k, v in existing.items() if k != "updated_utc"} != {k: v for k, v in value.items() if k != "updated_utc"}:
                    raise ValueError("A normalized reference report already exists with different content")
            else:
                write_json(destination, value)


def aggregate_reports(model, reports, expected_targets=None, expected_scope=None):
    by_seed = {report["seed"]: report for report in reports}
    if len(reports) != 3 or set(by_seed) != set(SEEDS):
        raise ValueError("Exactly one report for each fixed seed is required")
    if any(report["model"] != model for report in reports):
        raise ValueError("Report model identity differs")
    if len({report["split"] for report in reports}) != 1 or len({report["dataset_sha256"] for report in reports}) != 1:
        raise ValueError("Reports mix splits or datasets")
    ordered = [by_seed[seed] for seed in SEEDS]
    expected_targets = expected_targets or target_counts(model, ordered[0]["metrics"])
    expected_scope = expected_scope or metric_scope(model, ordered[0]["metrics"])
    numeric = []
    for report in ordered:
        metrics = report["metrics"]
        check_metric_consistency(model, metrics)
        if target_counts(model, metrics) != expected_targets:
            raise ValueError("Target denominators differ across seeds")
        if metric_scope(model, metrics) != expected_scope:
            raise ValueError("Evaluation definitions differ across seeds")
        numeric.append(flatten_numeric(metrics))
    if any(set(item) != set(numeric[0]) for item in numeric):
        raise ValueError("Numeric metric schemas differ across seeds")
    denominator_keys = set(flatten_numeric(expected_targets))
    performance = {key: mean_sd(item[key] for item in numeric) for key in numeric[0]
                   if key not in denominator_keys and key != "seconds"}
    return {"seeds": list(SEEDS), "replicate_count": 3, "targets": expected_targets,
            "scope": expected_scope, "metrics": performance,
            "evaluation_seconds": mean_sd(item["seconds"] for item in numeric)}


def markdown_table(result):
    lines = ["# Generator training-seed replication", "", f"Partition: {result['split']}. Entries are equal-seed mean ± sample SD over three selected checkpoints.", "",
             "| Generator | Metric | Mean ± sample SD |", "|---|---|---:|"]
    for model in MODELS:
        for metric in PRIMARY[model]:
            item = result["rows"][model]["metrics"][metric]
            scale = 100 if ("accuracy" in metric or metric.endswith(".f1") or metric == "onset_f1" or metric.endswith(".pitch")) else 1
            label = metric + (" (%)" if scale == 100 else "")
            lines.append(f"| {model} | {label} | {item['mean'] * scale:.3f} ± {item['sample_sd'] * scale:.3f} |")
    lines += ["", "| Generator | Seed | Selected epoch | Completed epochs | Updates | Training seconds |", "|---|---:|---:|---:|---:|---:|"]
    for model in MODELS:
        for row in result["rows"][model]["training_runs"]:
            lines.append(f"| {model} | {row['seed']} | {row['best_epoch']} | {row['epochs_completed']} | {row['global_step']} | {row['elapsed_seconds']:.3f} |")
    lines += ["", "The seed-20261211 test reports preceded this extension. The two additional seeds were evaluated after protocol and checkpoint selection freezes. The summary measures teacher-forced prediction. Free-generation and runtime measurements retain their previously documented checkpoint scope.", ""]
    return "\n".join(lines)


def summarize(root, split, project=None):
    root, project = Path(root), project or project_root()
    protocol = verify_protocol(root, project)
    selected, entries = selection_entries(root, protocol, project)
    identities = {"protocol_sha256": sha256(root / "protocol.json"), "selection_sha256": sha256(root / "selected_before_test.json"),
                  "analysis_protocol_sha256": sha256(root / "analysis_protocol.json")}
    result = {"schema_version": 1, "split": split, "seeds": list(SEEDS), "rows": {}, "input_reports": [],
              "identities": identities, "aggregation": protocol["aggregation"],
              "prior_20261211_test_already_observed": True, "created_utc": datetime.now(timezone.utc).isoformat()}
    for model in MODELS:
        reports, training = [], []
        for seed in SEEDS:
            path = root / f"{model}_seed{seed}" / f"{split}.json"
            report, entry = read_json(path), entries[model, seed]
            if any(report.get(key) != value for key, value in identities.items()):
                raise ValueError("Evaluation report identity differs from frozen selections")
            if report["model"] != model or report["seed"] != seed or report["split"] != split:
                raise ValueError("Report labels differ from its assigned path")
            if report["checkpoint_sha256"] != entry["checkpoint_sha256"] or report["epoch"] != entry["best_epoch"]:
                raise ValueError("Evaluation used a different selected checkpoint")
            if seed == SEEDS[0]:
                source = protocol["references"][model]["files"]["summary.json" if split == "val" else "test.json"]
                expected_metrics = read_json(project / source["path"])["best_validation" if split == "val" else "metrics"]
                if report["metrics"] != expected_metrics or report.get("source_report_sha256") != source["sha256"]:
                    raise ValueError("The retained report differs from its frozen metric record")
            elif datetime.fromisoformat(report["updated_utc"]) < datetime.fromisoformat(selected["created_utc"]):
                raise ValueError("A new evaluation report predates checkpoint selection")
            config = read_json(resolve_path(entry["config_path"], project))
            summary = read_json(resolve_path(entry["summary_path"], project))
            if {key: config[key] for key in CONFIG_KEYS} != protocol["references"][model]["matched_configuration"]:
                raise ValueError("Replicate training settings differ")
            if config["seed"] != seed or config["dataset_sha256"] != report["dataset_sha256"]:
                raise ValueError("Replicate seed or dataset identity differs")
            if summary["state"] != "complete" or summary["best_epoch"] != entry["best_epoch"]:
                raise ValueError("Training completion or selected epoch differs")
            row = {key: summary[key] for key in ("best_epoch", "epochs_completed", "global_step", "elapsed_seconds", "parameter_count", "precision")}
            row.update(seed=seed, checkpoint_sha256=entry["checkpoint_sha256"],
                       selected_updates=entry["best_epoch"] * config["steps_per_epoch"],
                       steps_per_epoch=config["steps_per_epoch"], device=summary["device"],
                       config_sha256=entry["config_sha256"], summary_sha256=entry["summary_sha256"])
            training.append(row)
            reports.append(report)
            result["input_reports"].append({"path": path.relative_to(root).as_posix(), "sha256": sha256(path)})
        reference = protocol["references"][model]
        row = aggregate_reports(model, reports, reference["targets"][split], reference["scope"])
        row["training_runs"] = training
        row["training_statistics"] = {key: mean_sd(item[key] for item in training)
                                      for key in ("epochs_completed", "best_epoch", "global_step", "selected_updates", "elapsed_seconds")}
        result["rows"][model] = row
    destination = root / "analysis" / f"{split}_summary.json"
    write_json(destination, result)
    destination.with_suffix(".md").write_text(markdown_table(result), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "normalize-reference", "summarize"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.root)
    elif args.command == "normalize-reference":
        normalize_reference(args.root)
    else:
        summarize(args.root, args.split)
    print(json.dumps({"command": args.command, "root": str(args.root), "split": args.split, "state": "complete"}))


if __name__ == "__main__":
    main()
