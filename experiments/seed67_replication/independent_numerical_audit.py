"""Independent audit of replacement-seed means, SDs and supporting intervals."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path

import numpy as np


SEEDS = (67, 114514, 1919810)
MODELS = ("chart", "music", "music_history", "chart_structure", "lstm")
CONDITIONS = {"neural_history": "music_history", "neural_structure": "chart_structure", "lstm_structure": "lstm"}
WEIGHTS = {"count": 1., "anchor_pitch": 1., "anchor_duration": .3, "anchor_family": .3,
           "background_pitch": 1., "background_duration": .3, "background_family": .3}
STAT_NAMES = tuple([item for name in WEIGHTS for item in (name + "_sum", name + "_count")]
                   + ["chart_onsets", "anchor_pitch_correct", "count_absolute_error", "pitch_tp", "pitch_fp", "pitch_fn"])
METRICS = ("background_pitch_onset_f1", "weighted_nll", "anchor_pitch_accuracy", "background_count_mae")
TARGETS = {"chart": ("steps", "note_onsets", "songs"),
           "music": ("steps", "songs", "anchor_labels", "chart_onsets", "anchor_label_coverage", "background_labels", "component_counts")}
PRIMARY = {"chart": ("loss", "mask_accuracy", "onset_f1", "duration_accuracy_given_target_onset"),
           "music": ("loss", "background_pitch_onset.f1", "attribute_accuracy_given_reference_presence.anchor.pitch", "background_count_mae")}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def flatten(value, prefix=""):
    result = {}
    for key, item in value.items():
        name = prefix + key
        if isinstance(item, dict):
            result.update(flatten(item, name + "."))
        elif isinstance(item, (float, int)) and not isinstance(item, bool):
            result[name] = item
    return result


def moments(values):
    average = math.fsum(values) / len(values)
    sd = math.sqrt(math.fsum((item - average) ** 2 for item in values) / (len(values) - 1)) if len(values) > 1 else None
    return average, sd


def calculate(matrix):
    values = {name: matrix[..., column] for column, name in enumerate(STAT_NAMES)}
    return {
        "background_pitch_onset_f1": 2 * values["pitch_tp"] / np.maximum(1, 2 * values["pitch_tp"] + values["pitch_fp"] + values["pitch_fn"]),
        "weighted_nll": sum(weight * values[name + "_sum"] / np.maximum(1, values[name + "_count"]) for name, weight in WEIGHTS.items()),
        "anchor_pitch_accuracy": values["anchor_pitch_correct"] / np.maximum(1, values["anchor_pitch_count"]),
        "background_count_mae": values["count_absolute_error"] / np.maximum(1, values["count_count"]),
    }


def self_test():
    assert np.allclose(moments([.2, .5, .8]), [.5, .3])
    data = {name: 0. for name in STAT_NAMES}
    data.update(pitch_tp=4, pitch_fp=1, pitch_fn=6, anchor_pitch_correct=2, anchor_pitch_count=5,
                count_absolute_error=12, count_count=10)
    result = calculate(np.array([data[name] for name in STAT_NAMES]))
    assert result["background_pitch_onset_f1"] == 8 / 15
    assert result["anchor_pitch_accuracy"] == .4
    assert result["background_count_mae"] == 1.2


def audit(root, split, allow_test=False):
    if split == "test" and not allow_test:
        raise ValueError("Test audit requires --allow-test authorization")
    root = Path(root).resolve()
    project = root.parents[1]
    failures, checks, errors, evidence = [], [], [], []

    def check(name, value, detail=None):
        checks.append(name)
        if not value:
            failures.append({"check": name, "detail": detail})

    def close(name, actual, expected):
        error = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
        errors.append(error)
        check(name, error < 1e-12, {"error": error})

    def check_hash(path, expected, name):
        path = Path(path)
        actual = digest(path)
        check(name, actual == expected)
        evidence.append({"path": path.relative_to(project).as_posix(), "sha256": actual})

    def stat_check(saved, values, name, difference=False):
        mean, sd = moments(values)
        close(name + " mean", saved["mean_difference" if difference else "mean"], mean)
        recorded_sd = saved["seed_difference_sample_sd" if difference else "sample_sd"]
        if sd is None:
            check(name + " no fitted-seed SD", recorded_sd is None)
        else:
            close(name + " SD", recorded_sd, sd)
        close(name + " replicate values", saved["seed_pair_differences" if difference else "replicate_values"], values)

    protocol = read(root / "analysis_protocol.json")
    training = read(root / "protocol.json")
    selected = read(root / "selected_before_test.json")
    generators = read(root / "analysis" / f"{split}_generator_summary.json")
    comparison = read(root / "analysis" / f"{split}_comparison.json")
    gmd = (root / "analysis" / f"{split}_generator_summary.md").read_text(encoding="utf-8")
    cmd = (root / "analysis" / f"{split}_comparison.md").read_text(encoding="utf-8")
    check("seed identities", protocol["seeds"] == training["seeds"] == selected["seeds"] == list(SEEDS))
    check("replacement independent of new results", protocol["seed_replacement_requested_independently_of_new_outcome"] is True)
    check("prior exposure disclosed", protocol["prior_test_results_already_observed"] is True)
    check("equal seed weights", protocol["aggregation"]["equal_weights"] == [1 / 3] * 3)
    check("freeze precedes selection", datetime.fromisoformat(protocol["created_utc"]) <= datetime.fromisoformat(selected["created_utc"]))
    check_hash(root / "analysis_protocol.json", selected["analysis_protocol_sha256"], "analysis selection pin")
    check_hash(root / "protocol.json", selected["protocol_sha256"], "training selection pin")
    for name, value in protocol["source_sha256"].items():
        check_hash(project / "src/infinite_chart" / name, value, "analysis source " + name)
    for name, value in training["source_files"].items():
        check_hash(Path(value["path"]), value["sha256"], "training source " + name)
        check_hash(root / "source_snapshot" / name, value["sha256"], "training source snapshot " + name)
    for group in ("datasets", "prior_protocols", "child_protocols"):
        for name, value in training[group].items():
            check_hash(Path(value["path"]), value["sha256"], group + " " + name)
    for model in MODELS:
        for seed in SEEDS[1:]:
            for name, value in protocol["retained_runs"][model][str(seed)].items():
                check_hash(project / value["path"], value["sha256"], f"retained {model} {seed} {name}")
    for value in protocol["prior_archive_records"]:
        check_hash(project / value["path"], value["sha256"], "archived record " + value["path"])
    for partition, sources in protocol["fixed_empirical_reports"].items():
        for name, value in sources.items():
            check_hash(project / value["path"], value["sha256"], f"empirical reference {partition} {name}")
    for result_name, result in (("generator", generators), ("comparison", comparison)):
        check(result_name + " seed order", result["seeds"] == list(SEEDS))
        for key, filename in (("protocol_sha256", "protocol.json"), ("analysis_protocol_sha256", "analysis_protocol.json"), ("selection_sha256", "selected_before_test.json")):
            check(result_name + " " + key, result["identities"][key] == digest(root / filename))
        for value in result["input_files"]:
            check_hash(project / value["path"], value["sha256"], result_name + " report " + value["path"])

    metadata_protocol = read(root / "evaluation_metadata_protocol.json")
    metadata = read(root / f"evaluation_metadata_{split}.json")
    check_hash(root / "evaluation_metadata_supplement.py", metadata_protocol["source_sha256"], "metadata supplement source")
    check_hash(root / "evaluation_metadata_protocol.json", metadata["protocol_sha256"], "metadata protocol pin")
    check("metadata selection pin", metadata_protocol["selection_sha256"] == digest(root / "selected_before_test.json"))
    runtime = metadata_protocol["runtime_evidence"]
    check("metadata actual CUDA and BF16 evidence", runtime["selected_device_auto"] == "cuda" and runtime["cuda_available"] and runtime["cuda_bf16_supported"])
    check("metadata runtime versions recorded", bool(runtime["device_name"] and runtime["torch_version"] and runtime["cuda_version"]))
    check("metadata condition inventory", {item["condition"] for item in metadata["records"]} == {"music_history", "chart_structure"})
    decoder = json.JSONDecoder()
    for item in metadata["records"]:
        condition = item["condition"]
        raw_path, enriched_path = root / item["raw_path"], root / item["enriched_path"]
        check_hash(raw_path, item["raw_sha256"], condition + " exact raw report")
        check_hash(enriched_path, item["enriched_sha256"], condition + " enriched report")
        raw, enriched = read(raw_path), read(enriched_path)
        expected_added = {"precision": "bfloat16", "metadata_provenance": f"evaluation_metadata_{split}.json"}
        check(condition + " metadata-only fields", item["added_fields"] == expected_added and not set(expected_added).intersection(raw) and enriched == {**raw, **expected_added})
        check(condition + " entire metrics dict unchanged", raw["metrics"] == enriched["metrics"])
        literal_hashes = []
        for path in (raw_path, enriched_path):
            text = path.read_bytes().decode("utf-8")
            start = text.index('"metrics":') + len('"metrics":')
            while text[start].isspace():
                start += 1
            _, end = decoder.raw_decode(text, start)
            literal_hashes.append(digest_bytes(text[start:end].encode("utf-8")))
        check(condition + " literal metrics bytes unchanged", literal_hashes[0] == literal_hashes[1] == item["metrics_literal_sha256"])
        entry = next(value for value in selected["models"][condition]["runs"] if value["seed"] == 67)
        proof = metadata_protocol["checkpoints"][condition]
        check(condition + " precision checkpoint proof", proof["checkpoint_sha256"] == entry["checkpoint_sha256"] and proof["config_sha256"] == entry["config_sha256"] and proof["checkpoint_precision"] == "bfloat16")
        if split == "test":
            check(condition + " metadata frozen before test", datetime.fromisoformat(metadata_protocol["created_utc"]) <= datetime.fromisoformat(raw["updated_utc"]))

    reports, train_rows = {}, {}
    for model in MODELS:
        entries = {entry["seed"]: entry for entry in selected["models"][model]["runs"]}
        check(model + " selected seeds", set(entries) == set(SEEDS))
        reports[model], train_rows[model] = [], []
        for seed in SEEDS:
            entry = entries[seed]
            for path_key, hash_key in (("checkpoint", "checkpoint_sha256"), ("config_path", "config_sha256"), ("summary_path", "summary_sha256")):
                path = Path(entry[path_key])
                if not path.is_absolute():
                    path = project / path
                check_hash(path, entry[hash_key], f"selected {model} {seed} {path_key}")
            config, summary = read(entry["config_path"]), read(entry["summary_path"])
            expected_settings = protocol["matched_settings"][model]
            check(f"matched settings {model} {seed}", {key: config[key] for key in expected_settings} == expected_settings)
            check(f"completed run {model} {seed}", summary["state"] == "complete" and not summary["smoke"] and summary["best_epoch"] == entry["best_epoch"])
            if seed == 67:
                path = root / f"{model}_seed67/{split}.json"
            else:
                path = project / protocol["retained_runs"][model][str(seed)][f"{split}.json"]["path"]
                check(f"retained selected checkpoint {model} {seed}", entry["checkpoint_sha256"] == protocol["retained_runs"][model][str(seed)]["best.pt"]["sha256"])
            report = read(path)
            check(f"report labels {model} {seed}", report["seed"] == seed and report["split"] == split)
            check(f"report dataset {model} {seed}", report["dataset_sha256"] == protocol["datasets"][model])
            check(f"report checkpoint {model} {seed}", report["checkpoint_sha256"] == entry["checkpoint_sha256"])
            if seed == 67:
                check(model + " new report model", report["model"] == model)
                for key, filename in (("protocol_sha256", "protocol.json"), ("analysis_protocol_sha256", "analysis_protocol.json"), ("selection_sha256", "selected_before_test.json")):
                    check(model + " new " + key, report[key] == digest(root / filename))
                check(model + " report after selection", datetime.fromisoformat(report["updated_utc"]) >= datetime.fromisoformat(selected["created_utc"]))
            if split == "val":
                metrics = {k: v for k, v in flatten(report["metrics"]).items() if k != "seconds"}
                validation_record = summary["best_validation"]
                if model in ("music_history", "chart_structure", "lstm"):
                    validation_path = Path(entry["summary_path"]).parent / "best_validation.json"
                    validation_record = read(validation_path)
                    evidence.append({"path": validation_path.relative_to(project).as_posix(), "sha256": digest(validation_path)})
                    complete_aggregate = {k: v for k, v in validation_record.items() if k not in ("per_song", "sufficient_stats", "seconds")}
                    stored_aggregate = {k: v for k, v in summary["best_validation"].items() if k != "seconds"}
                    check(f"selected full validation aggregate {model} {seed}", complete_aggregate == stored_aggregate)
                saved = {k: v for k, v in flatten(validation_record).items() if k != "seconds"}
                check(f"exact validation replay {model} {seed}", metrics == saved)
            row = {key: summary[key] for key in ("best_epoch", "epochs_completed", "global_step", "elapsed_seconds", "parameter_count", "precision")}
            row.update(seed=seed, selected_updates=entry["best_epoch"] * config["steps_per_epoch"])
            train_rows[model].append(row)
            reports[model].append(report)

    for model in ("chart", "music"):
        saved = generators["rows"][model]
        check(model + " summary seed order", saved["seeds"] == list(SEEDS))
        targets = {key: reports[model][0]["metrics"][key] for key in TARGETS[model]}
        check(model + " fixed generator targets", saved["targets"] == targets)
        for report in reports[model]:
            check(f"{model} target denominator {report['seed']}", {key: report["metrics"][key] for key in TARGETS[model]} == targets)
        numbers = [flatten(report["metrics"]) for report in reports[model]]
        excluded = set(flatten(targets)) | {"seconds"}
        metric_names = set(numbers[0]) - excluded
        check(model + " complete metric inventory", set(saved["metrics"]) == metric_names)
        for name in metric_names:
            stat_check(saved["metrics"][name], [values[name] for values in numbers], model + " " + name)
        stat_check(saved["evaluation_seconds"], [values["seconds"] for values in numbers], model + " evaluation seconds")
        for name in ("best_epoch", "epochs_completed", "global_step", "selected_updates", "elapsed_seconds"):
            stat_check(saved["training_statistics"][name], [row[name] for row in train_rows[model]], model + " training " + name)
        for actual, expected in zip(saved["training_runs"], train_rows[model]):
            check(f"{model} training metadata {expected['seed']}", all(actual[key] == value for key, value in expected.items()))
        for name in PRIMARY[model]:
            mean, sd = moments([values[name] for values in numbers])
            scale = 100 if ("accuracy" in name or name.endswith(".f1") or name == "onset_f1" or name.endswith(".pitch")) else 1
            label = name + (" (%)" if scale == 100 else "")
            check(model + " table " + name, f"| {model} | {label} | {mean * scale:.3f} ± {sd * scale:.3f} |" in gmd)

    condition_reports = {name: reports[model] for name, model in CONDITIONS.items()}
    for name, value in protocol["fixed_empirical_reports"][split].items():
        condition_reports[name] = [read(project / value["path"])]
    song_ids = sorted(next(iter(condition_reports.values()))[0]["metrics"]["per_song"])
    check("comparison songs", song_ids == comparison["song_ids"] and len(song_ids) == (77 if split == "val" else 74))
    indices = np.random.Generator(np.random.PCG64(20261211)).integers(0, len(song_ids), size=(2000, len(song_ids)))
    check("shared bootstrap indices", digest_bytes(indices.astype("<u4").tobytes()) == comparison["bootstrap"]["sample_indices_sha256"])
    check("bootstrap specification", comparison["bootstrap"]["draws"] == 2000 and comparison["bootstrap"]["seed"] == 20261211)
    points, distributions, reference_targets = {}, {}, None
    for condition, records in condition_reports.items():
        points[condition], distributions[condition] = [], []
        for report in records:
            songs = report["metrics"]["per_song"]
            check(f"song identity {condition} {report['seed']}", sorted(songs) == song_ids)
            targets = {song: {name: songs[song][name] for name in STAT_NAMES if name.endswith("_count") or name == "chart_onsets"} for song in song_ids}
            if reference_targets is None:
                reference_targets = targets
            check(f"per-song targets {condition} {report['seed']}", targets == reference_targets)
            check(f"reference pitch multiplicities {condition} {report['seed']}", all(songs[s]["pitch_tp"] + songs[s]["pitch_fn"] == songs[s]["background_pitch_count"] for s in song_ids))
            matrix = np.asarray([[songs[song][name] for name in STAT_NAMES] for song in song_ids], dtype=np.float64)
            point = calculate(matrix.sum(axis=0))
            # Direct sampled indexing is independent of production's count-weight matrix multiplication.
            distribution = calculate(matrix[indices].sum(axis=1))
            points[condition].append(point)
            distributions[condition].append(distribution)
            source = report["metrics"]
            recorded = {METRICS[0]: source["background_pitch_onset"]["f1"], METRICS[1]: source["loss"],
                        METRICS[2]: source["attribute_accuracy_given_reference_presence"]["anchor"]["pitch"], METRICS[3]: source["background_count_mae"]}
            for name in METRICS:
                close(f"source aggregate {condition} {report['seed']} {name}", recorded[name], point[name])
    for row in comparison["rows"]:
        name, cells = row["condition"], []
        check(name + " row seeds", row["seeds"] == (list(SEEDS) if name in CONDITIONS else []))
        for metric in METRICS:
            values = [float(point[metric]) for point in points[name]]
            stat_check(row["metrics"][metric], values, name + " " + metric)
            distribution = np.mean([point[metric] for point in distributions[name]], axis=0)
            interval = np.quantile(distribution, [.025, .975], method="linear")
            close(name + " " + metric + " row CI", row["metrics"][metric]["song_bootstrap_ci95"], interval)
            mean, sd = moments(values)
            scale = 100 if metric in (METRICS[0], METRICS[2]) else 1
            cells.append(f"{mean * scale:.3f}" + (f" ± {sd * scale:.3f}" if sd is not None else ""))
        check(name + " full table row", "| " + " | ".join([row["label"], *cells]) + " |" in cmd)
    labels = {row["condition"]: row["label"] for row in comparison["rows"]}
    directional_findings = {}
    for contrast in comparison["bootstrap"]["contrasts"]:
        left, right, cells = contrast["left"], contrast["right"], []
        pairs = [(i, i if len(points[right]) == 3 else 0) for i in range(3)]
        directional_findings[contrast["name"]] = {}
        for metric in METRICS:
            values = [float(points[left][a][metric] - points[right][b][metric]) for a, b in pairs]
            stat_check(contrast["metrics"][metric], values, contrast["name"] + " " + metric, True)
            distribution = np.mean([distributions[left][a][metric] - distributions[right][b][metric] for a, b in pairs], axis=0)
            interval = np.quantile(distribution, [.025, .975], method="linear")
            close(contrast["name"] + " " + metric + " paired CI", contrast["metrics"][metric]["song_bootstrap_ci95"], interval)
            mean, sd = moments(values)
            directional_findings[contrast["name"]][metric] = {
                "mean_difference": mean, "seed_pair_differences": values,
                "all_three_positive": all(value > 0 for value in values),
                "all_three_negative": all(value < 0 for value in values)}
            scale = 100 if metric in (METRICS[0], METRICS[2]) else 1
            cells.append(f"{mean * scale:.3f} ± {sd * scale:.3f}")
        check(contrast["name"] + " full contrast table row", "| " + " | ".join([labels[right], *cells]) + " |" in cmd)
    for model, rows in comparison["training_runs"].items():
        for actual, expected in zip(rows, train_rows[model]):
            check(f"{model} comparison training metadata {expected['seed']}", all(actual[key] == value for key, value in expected.items()))
    result = {"passed": not failures, "split": split, "checks": len(checks), "failures": failures,
              "maximum_numeric_error": max(errors, default=0.), "audit_script_sha256": digest(__file__),
              "method": "Independent standard-library seed arithmetic and direct NumPy sampled-song reaggregation. No production analysis functions are imported.",
              "directional_findings": directional_findings,
              "sources_and_reports": evidence,
              "outputs": {f"{split}_{name}.{suffix}": digest(root / "analysis" / f"{split}_{name}.{suffix}")
                          for name in ("generator_summary", "comparison") for suffix in ("json", "md")}}
    (root / f"independent_{split}_audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if failures:
        raise RuntimeError(json.dumps(failures, indent=2))
    return result


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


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
        result = audit(args.root, args.split, allow_test=args.allow_test)
        print(json.dumps({k: result[k] for k in ("passed", "split", "checks", "maximum_numeric_error")}))


if __name__ == "__main__":
    main()
