"""Analyze the requested seed set while preserving every previous experiment."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from . import generator_seed_analysis as generator
from .lstm_comparison_analysis import bootstrap_statistics, CONTRASTS, LABELS
from .music_comparison_analysis import (
    METRICS, _check_stored_aggregate, metric_values, summed_stats,
    validate_matched_song_statistics)


SEEDS = (67, 114514, 1919810)
MODELS = ("chart", "music", "music_history", "chart_structure", "lstm")
DEFAULT_ROOT = Path("artifacts/seed67_replication_20261211")
RETAINED_ROOTS = {
    "chart": "artifacts/generator_seed_replication_20261211",
    "music": "artifacts/generator_seed_replication_20261211",
    "music_history": "artifacts/conditioning_comparison_20261211",
    "chart_structure": "artifacts/conditioning_comparison_20261211",
    "lstm": "artifacts/lstm_comparison_20261211",
}
ROW_MODEL = {"neural_history": "music_history", "neural_structure": "chart_structure", "lstm_structure": "lstm"}
PRIMARY_ROWS = ("empirical_structure", "empirical_structure_calibrated", "neural_history", "neural_structure", "lstm_structure")
EMPIRICAL_FILES = {
    "empirical_structure": "artifacts/conditioning_comparison_20261211/empirical_verified/chart_structure_{split}.json",
    "empirical_structure_calibrated": "artifacts/conditioning_comparison_20261211/empirical_verified/chart_structure_calibrated_{split}.json",
}
MATCHED_KEYS = ("epochs", "batch_size", "lr", "weight_decay", "patience", "max_optimizer_steps",
                "gradient_clip", "warmup_fraction", "minimum_lr_fraction", "selection_min_delta",
                "model_config", "variant", "dataset_sha256", "train_windows", "val_windows",
                "parameter_count", "precision", "effective_epochs", "steps_per_epoch", "loss_weights", "smoke")
DISCLOSURE = "The seed replacement was requested independently of seed-67 outcomes. Previously observed validation and test reports for seeds 114514 and 1919810 are reused unchanged. Seed 20261211 remains in archived records and is excluded from the current equally weighted three-seed estimates. Analysis choices were frozen before the new seed-67 test evaluation."


sha256 = generator.sha256
read_json = generator.read_json
write_json = generator.write_json
mean_sd = generator.mean_sd


def project_root():
    return Path(__file__).resolve().parents[2]


def source_hashes():
    folder = Path(__file__).parent
    return {name: sha256(folder / name) for name in (
        "seed67_analysis.py", "generator_seed_analysis.py", "lstm_comparison_analysis.py",
        "music_comparison_analysis.py", "conditioning_comparison.py", "lstm_music_comparison.py",
        "train_chart.py", "train_music.py", "chart_model.py", "music_model.py", "music_schema.py")}


def record(path, project):
    path = Path(path)
    return {"path": path.as_posix(), "sha256": sha256(project / path)}


def settings(model, config):
    keys = generator.CONFIG_KEYS if model in ("chart", "music") else MATCHED_KEYS
    values = {key: config[key] for key in keys}
    if model == "music":
        values["loss_weights"] = config["loss_weights"]
    if model == "lstm":
        values.update(hidden_size=config["hidden_size"], cudnn_enabled=config["cudnn_enabled"],
                      observed_temporal_dtypes=config["observed_temporal_dtypes"])
    return values


def protocol_body(project=None):
    project = project or project_root()
    retained, model_settings, datasets = {}, {}, {}
    for model in MODELS:
        retained[model] = {}
        for seed in SEEDS[1:]:
            folder = Path(RETAINED_ROOTS[model]) / f"{model}_seed{seed}"
            files = {name: record(folder / name, project) for name in ("best.pt", "config.json", "summary.json", "val.json", "test.json")}
            config = read_json(project / files["config.json"]["path"])
            if config["seed"] != seed:
                raise ValueError("A retained run has a different seed")
            current = settings(model, config)
            if model in model_settings and current != model_settings[model]:
                raise ValueError("Retained runs use different training settings")
            model_settings[model] = current
            datasets[model] = config["dataset_sha256"]
            retained[model][str(seed)] = files
    empirical = {split: {name: record(path.format(split=split), project) for name, path in EMPIRICAL_FILES.items()}
                 for split in ("val", "test")}
    archive_paths = [
        "artifacts/generator_seed_replication_20261211/analysis_protocol.json",
        "artifacts/generator_seed_replication_20261211/selected_before_test.json",
        "artifacts/conditioning_comparison_20261211/selected_before_test.json",
        "artifacts/lstm_comparison_20261211/analysis_protocol.json",
        "artifacts/lstm_comparison_20261211/selected_before_test.json",
    ]
    archive_paths += [f"artifacts/generator_seed_replication_20261211/analysis/{split}_summary.json" for split in ("val", "test")]
    archive_paths += [f"artifacts/lstm_comparison_20261211/analysis/{split}_comparison.json" for split in ("val", "test")]
    return {
        "schema_version": 1, "seeds": list(SEEDS), "models": list(MODELS),
        "seed_replacement_requested_independently_of_new_outcome": True,
        "prior_test_results_already_observed": True, "seed67_test_used_for_design": False,
        "disclosure": DISCLOSURE, "split_policy": "Retain the exact existing song assignments and prepared datasets.",
        "datasets": datasets, "matched_settings": model_settings, "retained_runs": retained,
        "fixed_empirical_reports": empirical, "prior_archive_records": [record(path, project) for path in archive_paths],
        "aggregation": {"unit": "selected training replicate", "equal_weights": [1 / 3] * 3,
                        "mean": "arithmetic mean", "sample_sd": "sample standard deviation with ddof=1",
                        "selection": "Validation-loss checkpoint selection within each fixed run. No seed is selected by performance."},
        "generator_metrics": "Retain all unchanged chart and role-conditioned music evaluator metrics and target denominators. Chart duration accuracy is conditional on target onsets. Music attributes are conditional on reference presence.",
        "comparison_metrics": list(METRICS), "primary_rows": list(PRIMARY_ROWS), "contrasts": list(CONTRASTS),
        "comparison_bootstrap": {"draws": 2000, "seed": 20261211, "rng": "NumPy default_rng PCG64",
                                 "sampling_unit": "whole song", "expected_song_counts": {"val": 77, "test": 74},
                                 "shared_resamples": True, "quantiles": [.025, .975], "quantile_method": "linear",
                                 "method": "Sum per-song sufficient statistics, recompute nonlinear metrics for each seed, then average three fixed seed replicates or paired differences.",
                                 "scope": "Supporting reproducibility records. Song-sampling uncertainty is conditional on the trained models. Manuscript estimates use mean and training-seed sample SD."},
        "interpretation": "Teacher-forced symbolic prediction. These results do not establish listening preference or enjoyment. Free-generation and zero-input probes are separate measurements.",
        "source_sha256": source_hashes(),
    }


def freeze_protocol(root, project=None):
    root = Path(root)
    target = root / "analysis_protocol.json"
    if target.exists():
        return verify_protocol(root, project)
    if any((root / f"{model}_seed67" / "test.json").exists() for model in MODELS):
        raise ValueError("Seed-67 test report exists before analysis freeze")
    body = protocol_body(project)
    body["created_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(target, body)
    return body


def verify_protocol(root, project=None):
    saved = read_json(Path(root) / "analysis_protocol.json")
    actual = {key: value for key, value in saved.items() if key != "created_utc"}
    if json.dumps(actual, sort_keys=True) != json.dumps(protocol_body(project), sort_keys=True):
        raise ValueError("Frozen analysis sources, retained reports or settings changed")
    return saved


def aggregate_generator(model, reports):
    if len(reports) != 3 or sorted(report["seed"] for report in reports) != sorted(SEEDS):
        raise ValueError("One report for each requested seed is required")
    if any(report.get("model", model) != model for report in reports):
        raise ValueError("Generator labels differ")
    if len({report["split"] for report in reports}) != 1 or len({report["dataset_sha256"] for report in reports}) != 1:
        raise ValueError("Generator reports mix splits or datasets")
    ordered = [{report["seed"]: report for report in reports}[seed] for seed in SEEDS]
    targets = generator.target_counts(model, ordered[0]["metrics"])
    scope = generator.metric_scope(model, ordered[0]["metrics"])
    numeric = []
    for report in ordered:
        metric = report["metrics"]
        generator.check_metric_consistency(model, metric)
        if generator.target_counts(model, metric) != targets or generator.metric_scope(model, metric) != scope:
            raise ValueError("Generator target counts or definitions differ")
        numeric.append(generator.flatten_numeric(metric))
    if any(set(values) != set(numeric[0]) for values in numeric):
        raise ValueError("Generator metric schemas differ")
    excluded = set(generator.flatten_numeric(targets)) | {"seconds"}
    return {"seeds": list(SEEDS), "replicate_count": 3, "targets": targets, "scope": scope,
            "metrics": {name: mean_sd(values[name] for values in numeric) for name in numeric[0] if name not in excluded},
            "evaluation_seconds": mean_sd(values["seconds"] for values in numeric)}


def aggregate_comparison(reports, expected_songs=None, draws=2000, bootstrap_seed=20261211):
    conditions = {}
    for condition in PRIMARY_ROWS:
        current = reports[condition]
        if condition in ROW_MODEL:
            if len(current) != 3 or sorted(item["seed"] for item in current) != sorted(SEEDS):
                raise ValueError("Comparison requires exactly the requested seed pairing")
            current = [{item["seed"]: item for item in current}[seed] for seed in SEEDS]
        elif len(current) != 1 or current[0]["seed"] is not None:
            raise ValueError("Empirical references must remain single fitted models")
        conditions[condition] = []
        for report in current:
            if report["metrics"].get("limited_batches") is not None:
                raise ValueError("Comparison requires complete split evaluation")
            _check_stored_aggregate(report["metrics"], report["metrics"]["per_song"])
            conditions[condition].append(report["metrics"]["per_song"])
    flattened = [item for items in reports.values() for item in items]
    if len({item["split"] for item in flattened}) != 1 or len({item["dataset_sha256"] for item in flattened}) != 1:
        raise ValueError("Comparison reports mix splits or datasets")
    songs = validate_matched_song_statistics(conditions, expected_songs)
    bootstrap = bootstrap_statistics(conditions, draws=draws, seed=bootstrap_seed)
    rows = []
    for condition in PRIMARY_ROWS:
        points = [metric_values(summed_stats(values)) for values in conditions[condition]]
        scores = {}
        for metric in METRICS:
            array = np.asarray([point[metric] for point in points], dtype=np.float64)
            scores[metric] = {"mean": float(array.mean()), "sample_sd": float(array.std(ddof=1)) if len(array) == 3 else None,
                              "replicate_values": array.tolist(), "song_bootstrap_ci95": bootstrap["model_intervals"][condition][metric]}
        rows.append({"condition": condition, "label": LABELS[condition], "scope": "primary", "replicates": len(points),
                     "seeds": list(SEEDS) if len(points) == 3 else [], "metrics": scores})
    bootstrap.pop("model_intervals")
    return {"rows": rows, "bootstrap": bootstrap, "songs": len(songs), "song_ids": songs,
            "target_identity_verified": True, "dataset_sha256": flattened[0]["dataset_sha256"]}


def _resolve(path, project):
    path = Path(path)
    return path if path.is_absolute() else project / path


def selected_runs(root, protocol, project):
    selected = read_json(root / "selected_before_test.json")
    if selected["analysis_protocol_sha256"] != sha256(root / "analysis_protocol.json") or selected["protocol_sha256"] != sha256(root / "protocol.json"):
        raise ValueError("Selected protocol identity differs")
    if datetime.fromisoformat(selected["created_utc"]) < datetime.fromisoformat(protocol["created_utc"]):
        raise ValueError("Selection predates analysis freeze")
    entries = {}
    for model in MODELS:
        runs = selected["models"][model]["runs"]
        if sorted(item["seed"] for item in runs) != sorted(SEEDS):
            raise ValueError("Selected seeds differ")
        for entry in runs:
            if entry["dataset_sha256"] != protocol["datasets"][model]:
                raise ValueError("Selected dataset differs")
            for path_key, hash_key in (("checkpoint", "checkpoint_sha256"), ("config_path", "config_sha256"), ("summary_path", "summary_sha256")):
                if sha256(_resolve(entry[path_key], project)) != entry[hash_key]:
                    raise ValueError("Selected file changed: " + path_key)
            if entry["seed"] != 67:
                reference = protocol["retained_runs"][model][str(entry["seed"])]
                for name, key in (("best.pt", "checkpoint_sha256"), ("config.json", "config_sha256"), ("summary.json", "summary_sha256")):
                    if entry[key] != reference[name]["sha256"]:
                        raise ValueError("A retained run was replaced")
            entries[model, entry["seed"]] = entry
    return selected, entries


def training_row(model, seed, entry, protocol, project):
    config = read_json(_resolve(entry["config_path"], project))
    summary = read_json(_resolve(entry["summary_path"], project))
    if settings(model, config) != protocol["matched_settings"][model] or config["seed"] != seed:
        raise ValueError("Training configuration differs from the frozen matched settings")
    if summary["state"] != "complete" or summary["smoke"] or summary["best_epoch"] != entry["best_epoch"]:
        raise ValueError("Training completion or selected epoch differs")
    row = {key: summary[key] for key in ("best_epoch", "epochs_completed", "global_step", "elapsed_seconds", "parameter_count", "precision")}
    row.update(seed=seed, checkpoint_sha256=entry["checkpoint_sha256"], config_sha256=entry["config_sha256"],
               summary_sha256=entry["summary_sha256"], selected_updates=entry["best_epoch"] * config["steps_per_epoch"],
               steps_per_epoch=config["steps_per_epoch"], device=summary["device"])
    return row


def _load_runs(root, split, protocol, entries, selected, project):
    reports, sources, training = {}, [], {}
    identities = {"protocol_sha256": sha256(root / "protocol.json"), "analysis_protocol_sha256": sha256(root / "analysis_protocol.json"),
                  "selection_sha256": sha256(root / "selected_before_test.json")}
    for model in MODELS:
        reports[model], training[model] = [], []
        for seed in SEEDS:
            entry = entries[model, seed]
            if seed == 67:
                path = root / f"{model}_seed67" / f"{split}.json"
            else:
                path = project / protocol["retained_runs"][model][str(seed)][f"{split}.json"]["path"]
            report = read_json(path)
            if report["seed"] != seed or report["split"] != split or report["dataset_sha256"] != protocol["datasets"][model]:
                raise ValueError("Report seed, split or dataset differs")
            if report["checkpoint_sha256"] != entry["checkpoint_sha256"]:
                raise ValueError("Report checkpoint differs from selection")
            if seed == 67:
                if report.get("model") != model or any(report.get(k) != v for k, v in identities.items()):
                    raise ValueError("New report provenance differs")
                timestamp = report.get("updated_utc", report.get("created_utc"))
                if datetime.fromisoformat(timestamp) < datetime.fromisoformat(selected["created_utc"]):
                    raise ValueError("New report predates selected checkpoint freeze")
            if model in ("chart", "music") and report["epoch"] != entry["best_epoch"]:
                raise ValueError("Generator evaluation epoch differs")
            if model in ("music_history", "chart_structure", "lstm"):
                expected_variant = "music_history" if model == "music_history" else "chart_structure"
                if report.get("variant") != expected_variant or report["precision"] != protocol["matched_settings"][model]["precision"]:
                    raise ValueError("Comparison variant or precision differs")
            reports[model].append(report)
            training[model].append(training_row(model, seed, entry, protocol, project))
            sources.append({"model": model, "seed": seed, "path": path.relative_to(project).as_posix(), "sha256": sha256(path)})
    return reports, sources, training, identities


def generator_markdown(result):
    lines = [f"# Generator replication: {result['split']}", "", "Entries are mean ± sample SD across seeds 67, 114514 and 1919810.", "",
             "| Generator | Metric | Mean ± sample SD |", "|---|---|---:|"]
    for model in ("chart", "music"):
        for metric in generator.PRIMARY[model]:
            score = result["rows"][model]["metrics"][metric]
            scale = 100 if ("accuracy" in metric or metric.endswith(".f1") or metric == "onset_f1" or metric.endswith(".pitch")) else 1
            label = metric + (" (%)" if scale == 100 else "")
            lines.append(f"| {model} | {label} | {score['mean'] * scale:.3f} ± {score['sample_sd'] * scale:.3f} |")
    lines += ["", DISCLOSURE, ""]
    return "\n".join(lines)


def comparison_markdown(result):
    titles = {METRICS[0]: "Accompaniment F1 (%)", METRICS[1]: "Weighted NLL", METRICS[2]: "Anchor pitch accuracy (%)", METRICS[3]: "Count MAE"}
    lines = [f"# Matched music comparison: {result['split']}", "", "Model estimates are mean ± sample SD across equally weighted training seeds. Fixed empirical references have no training-seed SD.", "",
             "| Predictor | " + " | ".join(titles[m] for m in METRICS) + " |", "|---|---:|---:|---:|---:|"]
    for row in result["rows"]:
        cells = []
        for metric in METRICS:
            values, scale = row["metrics"][metric], 100 if metric in (METRICS[0], METRICS[2]) else 1
            cells.append(f"{values['mean'] * scale:.3f}" + (f" ± {values['sample_sd'] * scale:.3f}" if values["sample_sd"] is not None else ""))
        lines.append("| " + " | ".join([row["label"], *cells]) + " |")
    lines += ["", "## Paired differences", "", "Chart-structure Transformer minus comparator. F1 and accuracy differences use percentage points.", "",
              "| Comparator | F1 difference | NLL difference | Anchor accuracy difference | Count MAE difference |", "|---|---:|---:|---:|---:|"]
    for contrast in result["bootstrap"]["contrasts"]:
        cells = []
        for metric in METRICS:
            values, scale = contrast["metrics"][metric], 100 if metric in (METRICS[0], METRICS[2]) else 1
            cells.append(f"{values['mean_difference'] * scale:.3f} ± {values['seed_difference_sample_sd'] * scale:.3f}")
        lines.append("| " + " | ".join([LABELS[contrast["right"]], *cells]) + " |")
    lines += ["", "The JSON also preserves supporting 95% intervals from 2,000 shared whole-song bootstrap draws. Training-seed SD and song-sampling intervals describe different sources of variation.", "", DISCLOSURE, ""]
    return "\n".join(lines)


def summarize(root, split, allow_test=False, project=None):
    if split not in ("val", "test") or (split == "test" and not allow_test):
        raise ValueError("Test analysis requires explicit --allow-test authorization")
    root, project = Path(root).resolve(), project or project_root()
    protocol = verify_protocol(root, project)
    selected, entries = selected_runs(root, protocol, project)
    reports, sources, training, identities = _load_runs(root, split, protocol, entries, selected, project)
    metadata = {"schema_version": 1, "split": split, "seeds": list(SEEDS), "identities": identities,
                "prior_test_results_already_observed": True, "disclosure": DISCLOSURE,
                "created_utc": datetime.now(timezone.utc).isoformat(), "input_files": sources}
    generators = {**metadata, "rows": {}, "aggregation": protocol["aggregation"]}
    for model in ("chart", "music"):
        row = aggregate_generator(model, reports[model])
        row["training_runs"] = training[model]
        row["training_statistics"] = {key: mean_sd(item[key] for item in training[model]) for key in (
            "epochs_completed", "best_epoch", "global_step", "selected_updates", "elapsed_seconds")}
        generators["rows"][model] = row
    comparison_reports = {condition: reports[model] for condition, model in ROW_MODEL.items()}
    for condition, item in protocol["fixed_empirical_reports"][split].items():
        path = project / item["path"]
        comparison_reports[condition] = [read_json(path)]
        sources.append({"model": condition, "seed": None, **item})
    comparison = {**metadata, **aggregate_comparison(comparison_reports, protocol["comparison_bootstrap"]["expected_song_counts"][split]),
                  "training_runs": {model: training[model] for model in ROW_MODEL.values()}, "interpretation": protocol["interpretation"]}
    verify_protocol(root, project)
    for source in sources:
        if sha256(project / source["path"]) != source["sha256"]:
            raise ValueError("An input report changed during analysis")
    if sha256(root / "selected_before_test.json") != identities["selection_sha256"]:
        raise ValueError("Selection changed during analysis")
    for suffix, result, render in (("generator_summary", generators, generator_markdown), ("comparison", comparison, comparison_markdown)):
        output = root / "analysis" / f"{split}_{suffix}.json"
        write_json(output, result)
        output.with_suffix(".md").write_text(render(result), encoding="utf-8")
    return generators, comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "summarize"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--allow-test", action="store_true")
    args = parser.parse_args()
    if args.command == "freeze":
        freeze_protocol(args.root)
    else:
        summarize(args.root, args.split, args.allow_test)
    print(json.dumps({"state": "complete", "command": args.command, "split": args.split}))


if __name__ == "__main__":
    main()
