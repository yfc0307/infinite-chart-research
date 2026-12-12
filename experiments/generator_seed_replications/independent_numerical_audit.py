"""Independently verify three-seed generator summaries using saved reports only."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path


SEEDS = (20261211, 114514, 1919810)
TARGETS = {
    "chart": ("steps", "note_onsets", "songs"),
    "music": ("steps", "songs", "anchor_labels", "chart_onsets", "anchor_label_coverage",
              "background_labels", "component_counts"),
}
PRIMARY = {
    "chart": ("loss", "mask_accuracy", "onset_f1", "duration_accuracy_given_target_onset"),
    "music": ("loss", "background_pitch_onset.f1",
              "attribute_accuracy_given_reference_presence.anchor.pitch", "background_count_mae"),
}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def flatten(value, prefix=""):
    result = {}
    for name, item in value.items():
        key = prefix + name
        if isinstance(item, dict):
            result.update(flatten(item, key + "."))
        elif isinstance(item, (int, float)) and not isinstance(item, bool):
            result[key] = item
    return result


def arithmetic(values):
    mean = math.fsum(values) / len(values)
    return mean, math.sqrt(math.fsum((x - mean) ** 2 for x in values) / (len(values) - 1))


def self_test():
    mean, sd = arithmetic([.2, .5, .8])
    assert abs(mean - .5) < 1e-15 and abs(sd - .3) < 1e-15
    mean, sd = arithmetic([4., 4., 4.])
    assert mean == 4. and sd == 0.


def audit(root, split, allow_test=False):
    if split == "test" and not allow_test:
        raise ValueError("New test audit requires explicit --allow-test authorization")
    root = Path(root).resolve()
    project = root.parents[1]
    checks, failures, evidence, errors = [], [], [], []

    def check(name, passed, detail=None):
        checks.append(name)
        if not passed:
            failures.append({"check": name, "detail": detail})

    def check_hash(path, expected, name):
        actual = digest(path)
        check(name, actual == expected)
        try:
            portable = Path(path).resolve().relative_to(project).as_posix()
        except ValueError:
            portable = Path(path).name
        evidence.append({"path": portable, "sha256": actual})

    def compare_stat(saved, values, name):
        mean, sd = arithmetic(values)
        check(name + ".values", saved["replicate_values"] == values)
        for field, expected in (("mean", mean), ("sample_sd", sd)):
            error = abs(saved[field] - expected)
            errors.append(error)
            check(name + "." + field, error < 1e-12, {"expected": expected, "stored": saved[field]})

    protocol = load(root / "analysis_protocol.json")
    selection = load(root / "selected_before_test.json")
    result = load(root / "analysis" / f"{split}_summary.json")
    markdown = (root / "analysis" / f"{split}_summary.md").read_text(encoding="utf-8")
    check("analysis seeds", protocol["seeds"] == list(SEEDS))
    check("result seeds", result["seeds"] == list(SEEDS))
    check("prior test disclosure", protocol["prior_20261211_test_already_observed"] is True)
    check("equal weights", protocol["aggregation"]["weight"] == "one third for every seed")
    check("no seed selection", protocol["aggregation"]["no_seed_selection"] is True)
    check("freeze order", datetime.fromisoformat(protocol["created_utc"]) <= datetime.fromisoformat(selection["created_utc"]))
    check_hash(root / "analysis_protocol.json", selection["analysis_protocol_sha256"], "analysis protocol pin")
    check_hash(root / "protocol.json", selection["protocol_sha256"], "training protocol pin")
    for name, expected in protocol["source_hashes"].items():
        check_hash(project / "src" / "infinite_chart" / name, expected, "analysis dependency " + name)
    for name, expected in selection["source_hashes"].items():
        check_hash(project / name, expected, "training dependency " + name)
    source_training = load(root / "protocol.json")
    for kind in ("chart", "music"):
        for name, item in protocol["references"][kind]["files"].items():
            check_hash(project / item["path"], item["sha256"], f"retained {kind} {name}")
        for name, item in source_training["references"][kind].items():
            if isinstance(item, dict) and "path" in item and "sha256" in item:
                check_hash(Path(item["path"]), item["sha256"], f"prepared identity {kind} {name}")

    reported_inputs = {x["path"]: x["sha256"] for x in result["input_reports"]}
    check("input inventory count", len(reported_inputs) == 6)
    for model in ("chart", "music"):
        entries = {x["seed"]: x for x in selection["models"][model]["runs"]}
        check(model + " selected seeds", set(entries) == set(SEEDS))
        flat_reports, training, presence_target_counts = [], [], []
        reference = protocol["references"][model]
        stored = result["rows"][model]
        expected_targets = reference["targets"][split]
        check(model + " fixed targets", stored["targets"] == expected_targets)
        check(model + " fixed scope", stored["scope"] == reference["scope"])
        for index, seed in enumerate(SEEDS):
            relative = f"{model}_seed{seed}/{split}.json"
            path, entry = root / relative, entries[seed]
            report = load(path)
            check_hash(path, reported_inputs[relative], relative + " input hash")
            check(relative + " labels", (report["seed"], report["model"], report["split"]) == (seed, model, split))
            check(relative + " dataset", report["dataset_sha256"] == reference["dataset_sha256"])
            for name in ("protocol", "analysis_protocol"):
                check(relative + " " + name, report[name + "_sha256"] == digest(root / (name + ".json")))
            check(relative + " selection", report["selection_sha256"] == digest(root / "selected_before_test.json"))
            check(relative + " checkpoint identity", report["checkpoint_sha256"] == entry["checkpoint_sha256"])
            check(relative + " selected epoch", report["epoch"] == entry["best_epoch"])
            for path_key, hash_key in (("checkpoint", "checkpoint_sha256"), ("config_path", "config_sha256"), ("summary_path", "summary_sha256")):
                selected_path = Path(entry[path_key])
                if not selected_path.is_absolute():
                    selected_path = project / selected_path
                check_hash(selected_path, entry[hash_key], relative + " " + path_key)
            config, summary = load(entry["config_path"]), load(entry["summary_path"])
            check(relative + " matched configuration", {k: config[k] for k in reference["matched_configuration"]} == reference["matched_configuration"])
            check(relative + " completed", summary["state"] == "complete" and not summary["smoke"])
            check(relative + " target counts", {k: report["metrics"][k] for k in TARGETS[model]} == expected_targets)
            check(relative + " scope", {k: report["metrics"][k] for k in reference["scope"]} == reference["scope"])
            metrics = report["metrics"]
            if model == "chart":
                check(relative + " weighted loss", abs(metrics["loss"] - metrics["mask_nll"] - .5 * metrics["duration_nll"]) < 1e-12)
                p, r = metrics["onset_precision"], metrics["onset_recall"]
                check(relative + " F1 definition", abs(metrics["onset_f1"] - 2 * p * r / max(1e-12, p + r)) < 1e-12)
            else:
                weights = {"count": 1., "anchor_pitch": 1., "anchor_duration": .3, "anchor_family": .3,
                           "background_pitch": 1., "background_duration": .3, "background_family": .3}
                check(relative + " weighted loss", abs(metrics["loss"] - math.fsum(weights[k] * metrics["components_nll"][k] for k in weights)) < 1e-12)
                for family in ("background_presence", "background_pitch_onset"):
                    scores = metrics[family]
                    tp, fp, fn = (scores[k] for k in ("true_positive", "false_positive", "false_negative"))
                    derived = {"precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn), "f1": 2 * tp / max(1, 2 * tp + fp + fn)}
                    check(relative + " " + family + " definition", all(abs(scores[k] - v) < 1e-12 for k, v in derived.items()))
                    if family == "background_presence":
                        presence_target_counts.append(tp + fn)
                    else:
                        check(relative + " pitch denominator", tp + fn == metrics["background_labels"])
                        check(relative + " predicted pitch count", tp + fp == metrics["predicted_background_notes"])
            if seed == SEEDS[0]:
                source = reference["files"]["summary.json" if split == "val" else "test.json"]
                prior = load(project / source["path"])["best_validation" if split == "val" else "metrics"]
                check(relative + " exact retained metrics", report["metrics"] == prior)
                check(relative + " retained provenance", report["source_report_sha256"] == source["sha256"])
            else:
                check(relative + " evaluation after selection", datetime.fromisoformat(report["updated_utc"]) >= datetime.fromisoformat(selection["created_utc"]))
            if split == "val":
                prediction = {k: v for k, v in flatten(report["metrics"]).items() if k != "seconds"}
                saved = {k: v for k, v in flatten(summary["best_validation"]).items() if k != "seconds"}
                check(relative + " selected validation replay", prediction == saved)
            flat_reports.append(flatten(report["metrics"]))
            training.append(summary)
            actual_training = stored["training_runs"][index]
            check(relative + " training row seed", actual_training["seed"] == seed)
            for name in ("best_epoch", "epochs_completed", "global_step", "elapsed_seconds", "parameter_count", "precision"):
                check(relative + " training metadata " + name, actual_training[name] == summary[name])
            check(relative + " selected update count", actual_training["selected_updates"] == entry["best_epoch"] * config["steps_per_epoch"])
        skip = set(flatten(expected_targets)) | {"seconds"}
        if model == "music":
            check("music presence target count across seeds", len(set(presence_target_counts)) == 1)
        metric_names = set(flat_reports[0]) - skip
        check(model + " all metric names", metric_names == set(stored["metrics"]))
        for name in metric_names:
            compare_stat(stored["metrics"][name], [x[name] for x in flat_reports], model + "." + name)
        compare_stat(stored["evaluation_seconds"], [x["seconds"] for x in flat_reports], model + ".evaluation_seconds")
        for name in ("epochs_completed", "best_epoch", "global_step", "elapsed_seconds"):
            compare_stat(stored["training_statistics"][name], [x[name] for x in training], model + ".training." + name)
        selected_updates = [entry["best_epoch"] * reference["matched_configuration"]["steps_per_epoch"]
                            for entry in (entries[seed] for seed in SEEDS)]
        compare_stat(stored["training_statistics"]["selected_updates"], selected_updates, model + ".training.selected_updates")
        for name in PRIMARY[model]:
            mean, sd = arithmetic([x[name] for x in flat_reports])
            scale = 100 if ("accuracy" in name or name.endswith(".f1") or name == "onset_f1" or name.endswith(".pitch")) else 1
            label = name + (" (%)" if scale == 100 else "")
            line = f"| {model} | {label} | {mean * scale:.3f} ± {sd * scale:.3f} |"
            check(model + " markdown " + name, line in markdown)
        for seed, summary in zip(SEEDS, training):
            line = f"| {model} | {seed} | {summary['best_epoch']} | {summary['epochs_completed']} | {summary['global_step']} | {summary['elapsed_seconds']:.3f} |"
            check(model + " markdown training " + str(seed), line in markdown)
    audit_result = {"passed": not failures, "split": split, "checks": len(checks), "failures": failures,
                    "maximum_numeric_error": max(errors, default=0.), "method": "Independent standard-library arithmetic. Equal means use math.fsum and SD uses the n-1 denominator. No production analysis functions are imported.",
                    "audit_script_sha256": digest(__file__), "sources_and_reports": evidence,
                    "summary_sha256": digest(root / "analysis" / f"{split}_summary.json"),
                    "markdown_sha256": digest(root / "analysis" / f"{split}_summary.md")}
    destination = root / f"independent_{split}_audit.json"
    destination.write_text(json.dumps(audit_result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if failures:
        raise RuntimeError(json.dumps(failures, indent=2))
    return audit_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    self_test()
    if args.self_test:
        print("Independent arithmetic self-test passed")
    else:
        result = audit(args.root, args.split, args.allow_test)
        print(json.dumps({k: result[k] for k in ("passed", "split", "checks", "maximum_numeric_error")}))


if __name__ == "__main__":
    main()
