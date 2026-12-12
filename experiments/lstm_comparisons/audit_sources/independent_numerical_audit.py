"""Independent read-only audit of LSTM comparison estimates and intervals.

This script imports no production model, evaluator or analysis function.
Use --self-test for synthetic checks without opening experiment reports.
New test reports are opened only with both --split test and --allow-test.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np


SEEDS = (20261211, 114514, 1919810)
WEIGHTS = {"count": 1., "anchor_pitch": 1., "anchor_duration": .3, "anchor_family": .3,
           "background_pitch": 1., "background_duration": .3, "background_family": .3}
METRICS = ("background_pitch_onset_f1", "weighted_nll", "anchor_pitch_accuracy", "background_count_mae")
PRIMARY = ("empirical_structure", "empirical_structure_calibrated", "neural_history",
           "neural_structure", "lstm_structure")
CONTRASTS = {
    "transformer_minus_lstm": ("neural_structure", "lstm_structure"),
    "transformer_minus_history": ("neural_structure", "neural_history"),
    "transformer_minus_calibrated_empirical": ("neural_structure", "empirical_structure_calibrated"),
}
LABELS = {
    "empirical_structure": "Conditional empirical, MAP count",
    "empirical_structure_calibrated": "Conditional empirical, calibrated count",
    "neural_history": "Transformer without explicit chart inputs",
    "neural_structure": "Transformer with chart structure", "lstm_structure": "LSTM with chart structure",
    "empirical_unconditional": "Global empirical", "empirical_historical_roles": "Empirical historical roles",
    "historical_model": "Historical role-conditioned Transformer",
}
STATS = tuple(part for name in WEIGHTS for part in (name + "_sum", name + "_count")) + (
    "pitch_tp", "pitch_fp", "pitch_fn", "anchor_pitch_correct", "count_absolute_error", "chart_onsets")
DENOMINATORS = tuple(name + "_count" for name in WEIGHTS) + ("chart_onsets",)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def point(total):
    def divide(a, b):
        return float(a) / max(1., float(b))
    return {
        "background_pitch_onset_f1": divide(2 * total["pitch_tp"], 2 * total["pitch_tp"] + total["pitch_fp"] + total["pitch_fn"]),
        "weighted_nll": math.fsum(weight * divide(total[name + "_sum"], total[name + "_count"]) for name, weight in WEIGHTS.items()),
        "anchor_pitch_accuracy": divide(total["anchor_pitch_correct"], total["anchor_pitch_count"]),
        "background_count_mae": divide(total["count_absolute_error"], total["count_count"]),
    }


def corpus_point(per_song):
    return point({name: math.fsum(float(row[name]) for row in per_song.values()) for name in STATS})


def mean_sd(values):
    mean = math.fsum(values) / len(values)
    sd = math.sqrt(math.fsum((value - mean) ** 2 for value in values) / (len(values) - 1)) if len(values) > 1 else None
    return mean, sd


def bootstrap_direct(conditions, song_ids, draws=2000, seed=20261211):
    """Independently sum direct sampled song rows, without a weight matrix."""
    samples = np.random.default_rng(seed).integers(0, len(song_ids), size=(draws, len(song_ids)))
    arrays = {condition: np.array([[[replicate[song][name] for name in STATS] for song in song_ids]
                                  for replicate in replicates], dtype=np.float64)
              for condition, replicates in conditions.items()}
    values = {condition: {metric: np.empty((len(replicates), draws)) for metric in METRICS}
              for condition, replicates in conditions.items()}
    for draw, selected in enumerate(samples):
        for condition, array in arrays.items():
            totals = array[:, selected, :].sum(axis=1)
            for replicate, row in enumerate(totals):
                computed = point(dict(zip(STATS, row)))
                for metric, value in computed.items():
                    values[condition][metric][replicate, draw] = value
    return values, hashlib.sha256(samples.astype("<u4").tobytes()).hexdigest()


def audit(root, reference, split="val", allow_test=False):
    if split == "test" and not allow_test:
        raise ValueError("New LSTM test audit requires explicit --allow-test authorization")
    if split not in ("val", "test"):
        raise ValueError("Expected val or test")
    root, reference = Path(root), Path(reference)
    project = root.resolve().parents[1]
    checks, failures, evidence = {}, [], {}

    def check(name, condition):
        checks[name] = bool(condition)
        if not condition:
            failures.append(name)

    def read(path, label):
        evidence[label] = digest(path)
        return json.loads(Path(path).read_text(encoding="utf-8"))

    plan = read(root / "analysis_protocol.json", "lstm/analysis_protocol.json")
    selected = read(root / "selected_before_test.json", "lstm/selected_before_test.json")
    prior_selected = read(reference / "selected_before_test.json", "reference/selected_before_test.json")
    result = read(root / "analysis" / f"{split}_comparison.json", f"lstm/analysis/{split}_comparison.json")
    check("prior_test_observation_disclosed", plan["prior_transformer_test_already_observed"] is True and plan["new_lstm_test_used_for_design"] is False)
    check("three_fixed_training_seeds", plan["seeds"] == list(SEEDS))
    check("all_five_primary_rows_planned", plan["primary_rows"] == list(PRIMARY))
    check("all_three_contrasts_planned", {row["name"]: (row["left"], row["right"]) for row in plan["contrasts"]} == CONTRASTS)
    check("fixed_bootstrap_settings", plan["bootstrap"]["draws"] == 2000 and plan["bootstrap"]["seed"] == 20261211)
    check("fixed_loss_weights", plan["loss_weights"] == WEIGHTS)
    check("same_prepared_dataset", selected["dataset_sha256"] == prior_selected["dataset_sha256"] == plan["dataset_sha256"] == result["dataset_sha256"])
    check("plan_precedes_lstm_selection", datetime.fromisoformat(plan["created_utc"]) <= datetime.fromisoformat(selected["created_utc"]))
    check("selection_pins_analysis_protocol", selected["analysis_protocol_sha256"] == digest(root / "analysis_protocol.json"))
    check("analysis_pins_current_selections", result["selection_sha256"] == digest(root / "selected_before_test.json") and result["prior_selection_sha256"] == digest(reference / "selected_before_test.json"))
    check("analysis_pins_protocol", result["analysis_protocol_sha256"] == digest(root / "analysis_protocol.json"))
    check("prior_selection_hash_unchanged", plan["prior_selection_sha256"] == digest(reference / "selected_before_test.json"))
    check("prior_analysis_protocol_unchanged", plan["prior_analysis_protocol_sha256"] == digest(reference / "analysis_protocol.json"))
    for previous_split, inventory in plan["reference_reports"].items():
        for condition, entries in inventory.items():
            for entry in entries:
                path = reference / entry["path"]
                evidence["reference/" + entry["path"]] = digest(path)
                check("pinned_reference_" + entry["path"], digest(path) == entry["sha256"])
    for origin, selection in (("lstm", selected), ("reference", prior_selected)):
        for name, expected in selection["source_sha256"].items():
            path = project / "src/infinite_chart" / name
            evidence["source/" + name] = digest(path)
            check(origin + "_source_unchanged_" + name, digest(path) == expected)
    checkpoint_checks = []
    for origin, selection, folder in (("lstm", selected, root), ("reference", prior_selected, reference)):
        for item in selection["selected"]:
            path = Path(item["checkpoint"]) if Path(item["checkpoint"]).is_absolute() else folder / item["checkpoint"]
            actual = digest(path)
            checkpoint_checks.append({"area": origin, "name": item["name"], "kind": item["kind"], "sha256": actual, "matches": actual == item["sha256"]})
    check("all_fourteen_checkpoint_hashes_match", len(checkpoint_checks) == 14 and all(row["matches"] for row in checkpoint_checks))
    expected_songs = 74 if split == "test" else 77
    conditions, report_times = {}, []
    for entry in result["input_files"]:
        folder = root if entry["area"] == "lstm" else reference
        path = folder / entry["path"]
        report = read(path, entry["area"] + "/" + entry["path"])
        check("analysis_input_hash_" + entry["area"] + entry["path"], digest(path) == entry["sha256"])
        check("report_identity_" + entry["area"] + entry["path"], report["split"] == split and report["seed"] == entry["seed"] and report["dataset_sha256"] == selected["dataset_sha256"] and report["checkpoint_sha256"] == entry["checkpoint_sha256"])
        check("report_selection_" + entry["area"] + entry["path"], report["selection_sha256"] == digest(folder / "selected_before_test.json"))
        if entry["area"] == "lstm":
            report_times.append(report["created_utc"])
            check("selection_precedes_new_report_" + entry["path"], datetime.fromisoformat(selected["created_utc"]) < datetime.fromisoformat(report["created_utc"]))
        stats = report["metrics"]["per_song"]
        check("complete_report_" + entry["area"] + entry["path"], len(stats) == report["metrics"]["songs"] == expected_songs and report["metrics"]["limited_batches"] is None and report["used_for_selection"] is False)
        conditions.setdefault(entry["condition"], []).append(stats)
    first = conditions["neural_structure"][0]
    song_ids = sorted(first)
    check("correct_song_count", len(song_ids) == expected_songs == result["songs"])
    check("analysis_song_ids_match", result["song_ids"] == song_ids)
    for condition, replicates in conditions.items():
        for replicate, stats in enumerate(replicates):
            check(f"same_songs_{condition}_{replicate}", sorted(stats) == song_ids)
            check(f"same_denominators_{condition}_{replicate}", all(stats[song][key] == first[song][key] for song in song_ids for key in DENOMINATORS))
            check(f"reference_pitch_counts_{condition}_{replicate}", all(row["pitch_tp"] + row["pitch_fn"] == row["background_pitch_count"] for row in stats.values()))
    check("primary_row_order", [row["condition"] for row in result["rows"] if row["scope"] == "primary"] == list(PRIMARY))
    check("all_rows_have_conditions", {row["condition"] for row in result["rows"]} == set(conditions))
    points = {condition: [corpus_point(stats) for stats in replicates] for condition, replicates in conditions.items()}
    distributions, draw_hash = bootstrap_direct(conditions, song_ids)
    check("shared_bootstrap_draws_reproduced", draw_hash == result["bootstrap"]["sample_indices_sha256"])
    row_recalculation, contrast_recalculation = {}, {}
    max_mean_error, max_sd_error, max_row_ci_error, max_contrast_ci_error = 0., 0., 0., 0.
    for row in result["rows"]:
        condition = row["condition"]
        computed = {}
        check("row_label_" + condition, row["label"] == LABELS[condition])
        for metric in METRICS:
            values = [float(rep[metric]) for rep in points[condition]]
            mean, sd = mean_sd(values)
            ci = np.percentile(distributions[condition][metric].mean(axis=0), [2.5, 97.5], method="linear")
            saved = row["metrics"][metric]
            max_mean_error = max(max_mean_error, abs(mean - saved["mean"]))
            if sd is not None:
                max_sd_error = max(max_sd_error, abs(sd - saved["sample_sd"]))
            max_row_ci_error = max(max_row_ci_error, float(np.max(np.abs(ci - saved["song_bootstrap_ci95"]))))
            check("row_point_" + condition + "_" + metric, np.allclose(values, saved["replicate_values"], rtol=0, atol=1e-12) and abs(mean - saved["mean"]) < 1e-12 and (sd is None and saved["sample_sd"] is None or sd is not None and abs(sd - saved["sample_sd"]) < 1e-12))
            check("row_ci_" + condition + "_" + metric, np.allclose(ci, saved["song_bootstrap_ci95"], rtol=0, atol=1e-12))
            computed[metric] = {"mean": mean, "sample_sd": sd, "ci95": ci.tolist()}
        row_recalculation[condition] = computed
    check("paired_contrast_choices", {row["name"]: (row["left"], row["right"]) for row in result["bootstrap"]["contrasts"]} == CONTRASTS)
    for contrast in result["bootstrap"]["contrasts"]:
        left, right = CONTRASTS[contrast["name"]]
        computed = {}
        for metric in METRICS:
            sample_difference = (distributions[left][metric] - distributions[right][metric]).mean(axis=0)
            ci = np.percentile(sample_difference, [2.5, 97.5], method="linear")
            count = len(points[left])
            values = [float(points[left][index][metric] - points[right][index % len(points[right])][metric]) for index in range(count)]
            mean, sd = mean_sd(values)
            saved = contrast["metrics"][metric]
            error = float(np.max(np.abs(ci - saved["song_bootstrap_ci95"])))
            max_contrast_ci_error = max(max_contrast_ci_error, error)
            check("contrast_values_" + contrast["name"] + "_" + metric, abs(mean - saved["mean_difference"]) < 1e-12 and abs(sd - saved["seed_difference_sample_sd"]) < 1e-12 and np.allclose(values, saved["seed_pair_differences"], rtol=0, atol=1e-12))
            check("contrast_ci_" + contrast["name"] + "_" + metric, error < 1e-12)
            computed[metric] = {"mean_difference": mean, "sample_sd": sd, "ci95": ci.tolist()}
        contrast_recalculation[contrast["name"]] = computed

    markdown_path = root / "analysis" / f"{split}_comparison.md"
    evidence[f"lstm/analysis/{split}_comparison.md"] = digest(markdown_path)
    markdown = markdown_path.read_text(encoding="utf-8")
    for condition, metrics in row_recalculation.items():
        cells = []
        for metric in METRICS:
            scale = 100 if metric in (METRICS[0], METRICS[2]) else 1
            value = metrics[metric]
            text = f"{scale * value['mean']:.3f}"
            if value["sample_sd"] is not None:
                text += f" ± {scale * value['sample_sd']:.3f}"
            low, high = value["ci95"]
            cells.append(f"{text} [{scale * low:.3f}, {scale * high:.3f}]")
        check("markdown_row_" + condition, "| " + " | ".join([LABELS[condition]] + cells) + " |" in markdown)
    for name, metrics in contrast_recalculation.items():
        cells = []
        for metric in METRICS:
            scale = 100 if metric in (METRICS[0], METRICS[2]) else 1
            value = metrics[metric]
            low, high = value["ci95"]
            cells.append(f"{scale * value['mean_difference']:.3f} [{scale * low:.3f}, {scale * high:.3f}]")
        check("markdown_contrast_" + name, "| " + " | ".join([LABELS[CONTRASTS[name][1]]] + cells) + " |" in markdown)
    pattern = re.compile(r"\[-?\d+\.\d+, -?\d+\.\d+\]")
    check("numeric_ci_endpoints_only_in_tables", all(line.startswith("|") for line in markdown.splitlines() if pattern.search(line)))
    check("markdown_has_no_semicolons", ";" not in markdown)
    report = {
        "schema_version": 1, "status": "passed" if not failures else "failed", "split": split,
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Independent formulas, direct sampled-song indexing and standard-library mean/SD calculations. No production analysis function is imported or called. No retraining, model selection or data changes.",
        "audit_script_sha256": digest(__file__), "checks": checks, "failures": failures,
        "songs": len(song_ids), "bootstrap_draws": 2000, "bootstrap_seed": 20261211,
        "bootstrap_sample_indices_sha256": draw_hash,
        "selected_lstm_utc": selected["created_utc"], "new_report_timestamps": report_times,
        "checkpoint_checks": checkpoint_checks,
        "maximum_absolute_errors": {"point_means": max_mean_error, "seed_sample_sd": max_sd_error,
                                    "row_ci": max_row_ci_error, "contrast_ci": max_contrast_ci_error},
        "row_recalculation": row_recalculation, "contrast_recalculation": contrast_recalculation,
        "source_and_report_hashes": evidence,
    }
    output = root / f"independent_{split}_audit.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return report


def self_test():
    # Independent known total gives F1=8/15, weighted NLL=10.32, accuracy=.4, MAE=1.2.
    total = {"count_sum": 26., "count_count": 10, "anchor_pitch_sum": 16., "anchor_pitch_count": 5,
             "anchor_duration_sum": 5., "anchor_duration_count": 5, "anchor_family_sum": 5., "anchor_family_count": 5,
             "background_pitch_sum": 32., "background_pitch_count": 10,
             "background_duration_sum": 14., "background_duration_count": 10,
             "background_family_sum": 10., "background_family_count": 10,
             "pitch_tp": 4, "pitch_fp": 1, "pitch_fn": 6, "anchor_pitch_correct": 2,
             "count_absolute_error": 12, "chart_onsets": 7}
    values = point(total)
    expected = {METRICS[0]: 8 / 15, METRICS[1]: 10.32, METRICS[2]: .4, METRICS[3]: 1.2}
    assert all(abs(values[name] - target) < 1e-12 for name, target in expected.items())
    mean, sd = mean_sd([1., 2., 3.])
    assert mean == 2 and sd == 1
    conditions = {"a": [{"s1": total, "s2": total}] * 3, "b": [{"s1": total, "s2": total}] * 3}
    distributions, _ = bootstrap_direct(conditions, ["s1", "s2"], draws=20)
    for metric in METRICS:
        assert np.all(distributions["a"][metric] - distributions["b"][metric] == 0)
    return {"status": "passed", "experiment_reports_opened": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test()))
        return
    if args.split == "test" and not args.allow_test:
        parser.error("Test audit requires --allow-test after authorization and completed reports")
    reference = args.reference or args.root.parent / "conditioning_comparison_20261211"
    report = audit(args.root, reference, args.split, args.allow_test)
    print(json.dumps({"status": report["status"], "split": args.split, "checks": len(report["checks"]),
                      "failures": report["failures"], "maximum_absolute_errors": report["maximum_absolute_errors"]}, indent=2))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
