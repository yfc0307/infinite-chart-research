"""Verify and replay the five-model replication with seeds 67, 114514 and 1919810."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))

from infinite_chart import seed67_analysis as analysis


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
    for record in (*provenance["reference_files"], *provenance["files"]):
        path = confined(REPOSITORY / record["packaged"])
        if digest(path) != record["packaged_sha256"]:
            raise ValueError(f"Packaged file changed: {record['packaged']}")
        if record["changes"] == "none" and record["source_sha256"] != record["packaged_sha256"]:
            raise ValueError("Unchanged file has unequal source and package hashes")
        if path in records and any(records[path][key] != record[key] for key in ("source_sha256", "packaged_sha256")):
            raise ValueError("Conflicting package provenance identities")
        records[path] = record
    for field in ("source_sha256", "preserved_files_sha256", "reference_package_provenance_sha256"):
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


def check_record(records, value):
    source_identity(records, REPOSITORY / value["path"], value["sha256"])


def verify_sources(root, training, protocol):
    for relative, identity in training["source_files"].items():
        expected = identity["sha256"]
        if digest(confined(REPOSITORY / relative)) != expected or digest(root / "source_snapshot" / relative) != expected:
            raise ValueError(f"Frozen training source or snapshot differs: {relative}")
    for name, expected in protocol["source_sha256"].items():
        if digest(REPOSITORY / "src/infinite_chart" / name) != expected:
            raise ValueError(f"Frozen analysis source differs: {name}")


def verify_child_protocols(root, records, training):
    allowed = {"seeds", "created_utc", "test_evaluated", "seed_policy", "prior_test_observed"}
    for kind in ("conditioning", "lstm"):
        check_record(records, training["prior_protocols"][kind])
        check_record(records, training["child_protocols"][kind])
        prior = read(REPOSITORY / training["prior_protocols"][kind]["path"])
        child = read(REPOSITORY / training["child_protocols"][kind]["path"])
        ignored = allowed | ({"reference_training_protocol_sha256"} if kind == "lstm" else set())
        if {k: v for k, v in prior.items() if k not in ignored} != {k: v for k, v in child.items() if k not in ignored}:
            raise ValueError("Child protocol changes exceed the registered seed replacement")
        if child["seeds"] != [67] or child["test_evaluated"] or not child["prior_test_observed"]:
            raise ValueError("Child seed registration or evaluation scope differs")
        for name, expected in child["source_sha256"].items():
            if digest(REPOSITORY / "src/infinite_chart" / name) != expected:
                raise ValueError("Unchanged child trainer source differs")
            if kind == "lstm" and digest(root / "lstm/source_snapshot" / name) != expected:
                raise ValueError("LSTM source snapshot differs")
        if kind == "lstm":
            source_identity(records, root / "conditioning/protocol.json", child["reference_training_protocol_sha256"])


def metrics_literal_digest(path):
    text = Path(path).read_bytes().decode("utf-8")
    start = text.index('"metrics":') + len('"metrics":')
    start += len(text[start:]) - len(text[start:].lstrip())
    _, end = json.JSONDecoder().raw_decode(text[start:])
    return hashlib.sha256(text[start:start + end].encode("utf-8")).hexdigest()


def verify_metadata_supplement(root, records, entries, identities):
    protocol = read(root / "evaluation_metadata_protocol.json")
    conditions = ("music_history", "chart_structure")
    if protocol["conditions"] != list(conditions) or protocol["selection_sha256"] != identities["selection_sha256"] or protocol["test_evaluated"]:
        raise ValueError("Precision supplement selection or scope differs")
    source_identity(records, root / "evaluation_metadata_supplement.py", protocol["source_sha256"])
    runtime = protocol["runtime_evidence"]
    if runtime["selected_device_auto"] != "cuda" or not runtime["cuda_available"] or not runtime["cuda_bf16_supported"]:
        raise ValueError("Recorded precision runtime evidence differs")
    checkpoint_audit = read(root / "evaluation_metadata_checkpoint_audit.json")
    if not checkpoint_audit["passed"]:
        raise ValueError("Precision checkpoint audit did not pass")
    for model in conditions:
        entry = entries[model, 67]
        config = read(REPOSITORY / entry["config_path"])
        expected = {"checkpoint_sha256": entry["checkpoint_sha256"], "config_sha256": entry["config_sha256"], "checkpoint_precision": "bfloat16"}
        equivalent(protocol["checkpoints"][model], expected, "precision_checkpoint")
        if config["precision"] != "bfloat16" or config["torch_version"] != runtime["torch_version"] or config["device_name"] != runtime["device_name"]:
            raise ValueError("Precision evidence differs from the frozen run configuration")
        audit = next(row for row in checkpoint_audit["records"] if row["condition"] == model)
        if audit["checkpoint_sha256"] != entry["checkpoint_sha256"] or audit["checkpoint_settings_precision"] != "bfloat16" or not audit["matches_frozen_runtime_evidence"]:
            raise ValueError("Checkpoint precision audit identity differs")
    for split in ("val", "test"):
        sidecar = read(root / f"evaluation_metadata_{split}.json")
        source_identity(records, root / "evaluation_metadata_protocol.json", sidecar["protocol_sha256"])
        if sidecar["split"] != split or [row["condition"] for row in sidecar["records"]] != list(conditions):
            raise ValueError("Precision sidecar partition or conditions differ")
        for row in sidecar["records"]:
            raw, enriched = root / row["raw_path"], root / row["enriched_path"]
            source_identity(records, raw, row["raw_sha256"])
            source_identity(records, enriched, row["enriched_sha256"])
            before, after = read(raw), read(enriched)
            added = {"precision": "bfloat16", "metadata_provenance": f"evaluation_metadata_{split}.json"}
            if row["added_fields"] != added or not row["metrics_values_and_bytes_unchanged"]:
                raise ValueError("Precision supplement changed its declared scope")
            if set(before).intersection(added) or {key: value for key, value in after.items() if key not in added} != before:
                raise ValueError("A non-metadata report field changed during enrichment")
            if any(after.get(key) != value for key, value in added.items()):
                raise ValueError("Added precision metadata differs")
            if metrics_literal_digest(raw) != row["metrics_literal_sha256"] or metrics_literal_digest(enriched) != row["metrics_literal_sha256"]:
                raise ValueError("Literal prediction metric bytes changed")
            if split == "test" and datetime.fromisoformat(after["updated_utc"]) < datetime.fromisoformat(protocol["created_utc"]):
                raise ValueError("New test evaluation predates the precision supplement freeze")


def verify_generation(root, records, entries):
    folder = root / "generation"
    protocol = read(folder / "protocol.json")
    if protocol["training_seed"] != 67 or protocol["sampling_seeds"] != list(analysis.SEEDS):
        raise ValueError("Generation training or sampling seeds differ")
    for model, checkpoint in protocol["checkpoints"].items():
        check_record(records, checkpoint)
        entry = entries[model, 67]
        if checkpoint["sha256"] != entry["checkpoint_sha256"] or checkpoint["training_seed"] != 67:
            raise ValueError("Generation uses a different selected seed-67 checkpoint")
        if checkpoint.get("dataset_sha256") != entry["dataset_sha256"]:
            raise ValueError("Generation checkpoint dataset identity differs")
    for name, expected in protocol["source_sha256"].items():
        if digest(REPOSITORY / "src/infinite_chart" / name) != expected:
            raise ValueError(f"Generation source changed: {name}")
    source_identity(records, REPOSITORY / "data/tsfm_profile.json", protocol["profile_sha256"])
    results = {}
    for stage in ("chart", "music", "guided", "probe"):
        result = read(folder / f"{stage}.json")
        source_identity(records, folder / "protocol.json", result["protocol_sha256"])
        if not result["passed"]:
            raise ValueError(f"Recorded generation stage did not pass: {stage}")
        results[stage] = result
    chart = results["chart"]
    equivalent(chart["checkpoint"], protocol["checkpoints"]["chart"], "generation.chart_checkpoint")
    for level in (1, 5, 10):
        rows = [pair["learned"] for pair in chart["matched_runs"] if pair["learned"]["config"]["difficulty"] == level]
        if [row["config"]["seed"] for row in rows] != list(analysis.SEEDS):
            raise ValueError("Chart sampling seed order differs")
        equivalent(statistics.mean(row["note_rate_hz"] for row in rows), chart["mean_note_rate_hz_by_difficulty"][str(level)], "generation.chart_density")
    music = results["music"]
    equivalent(music["checkpoints"], protocol["checkpoints"], "generation.music_checkpoints")
    for name, values in (("total_generated_bars", [row["bars"] for row in music["reports"]]),
                         ("total_chart_notes", [row["chart"]["notes"] for row in music["reports"]]),
                         ("total_background_events", [row["music"]["background_events"] for row in music["reports"]])):
        if sum(values) != music[name]:
            raise ValueError("Recorded generation total differs from its conditions")
    probe = results["probe"]
    if probe["split"] != "val" or probe["checkpoint_sha256"] != entries["music", 67]["checkpoint_sha256"]:
        raise ValueError("Zero-input probe checkpoint or partition differs")
    if probe["dataset_sha256"] != entries["music", 67]["dataset_sha256"]:
        raise ValueError("Zero-input probe dataset differs")
    equivalent(probe["zero_chart_metrics"]["loss"] - probe["metrics"]["loss"], probe["zero_minus_observed_loss"], "probe.loss_difference")
    details = read(folder / "probe_details.json")
    equivalent({key: probe[key] for key in details}, details, "probe_details")
    guided = read(folder / "guided/report.json")
    source_identity(records, folder / "guided/protocol.json", guided["protocol_sha256"])
    equivalent({key: value for key, value in results["guided"].items() if key != "protocol_sha256"},
               {key: value for key, value in guided.items() if key != "protocol_sha256"}, "guided_child_report")
    equivalent(guided["checkpoint_sha256"], {key: item["sha256"] for key, item in protocol["checkpoints"].items()}, "guided_checkpoints")
    audit = read(root / "independent_generation_audit.json")
    if not audit["passed"]:
        raise ValueError("The independent generation audit did not pass")
    for name, expected in audit["source_sha256"].items():
        source_identity(records, folder / name, expected)
    return {"training_seed": 67, "sampling_seeds": list(analysis.SEEDS), "stages_verified": list(results),
            "generated_bars": music["total_generated_bars"], "chart_notes": music["total_chart_notes"],
            "scope": "Recorded identities, pass states and aggregate consistency. Raw generated media are omitted and inference is not repeated."}


def load_reports(root, split, protocol, entries, selected, records, identities):
    reports, training, inputs = {}, {}, []
    for model in analysis.MODELS:
        reports[model], training[model] = [], []
        for seed in analysis.SEEDS:
            entry = entries[model, seed]
            if seed == 67:
                path = root / f"{model}_seed67" / f"{split}.json"
            else:
                identity = protocol["retained_runs"][model][str(seed)][f"{split}.json"]
                check_record(records, identity)
                path = REPOSITORY / identity["path"]
            if path not in records:
                raise ValueError("Evaluation report lacks package provenance")
            report = read(path)
            if report["seed"] != seed or report["split"] != split or report["dataset_sha256"] != protocol["datasets"][model]:
                raise ValueError("Report seed, partition or dataset differs")
            if report["checkpoint_sha256"] != entry["checkpoint_sha256"]:
                raise ValueError("Report checkpoint differs from selected checkpoint")
            if seed == 67:
                if report.get("model") != model or any(report.get(key) != value for key, value in identities.items()):
                    raise ValueError("New report refers to different original frozen identities")
                timestamp = report.get("updated_utc", report.get("created_utc"))
                if datetime.fromisoformat(timestamp) < datetime.fromisoformat(selected["created_utc"]):
                    raise ValueError("New report predates checkpoint selection")
            if model in ("chart", "music") and report["epoch"] != entry["best_epoch"]:
                raise ValueError("Generator evaluation epoch differs")
            if model in ("music_history", "chart_structure", "lstm"):
                variant = "music_history" if model == "music_history" else "chart_structure"
                if report.get("variant") != variant or report["precision"] != protocol["matched_settings"][model]["precision"]:
                    raise ValueError("Comparison input condition or precision differs")
                analysis._check_stored_aggregate(report["metrics"], report["metrics"]["per_song"])
            reports[model].append(report)
            training[model].append(analysis.training_row(model, seed, entry, protocol, REPOSITORY))
            inputs.append({"model": model, "seed": seed, "path": path.relative_to(REPOSITORY).as_posix(),
                           "source_sha256": records[path]["source_sha256"], "packaged_sha256": digest(path)})
    return reports, training, inputs


def verify(root):
    root = confined(root)
    provenance = read(root / "package_provenance.json")
    records = verify_file_records(provenance)
    training = read(root / "protocol.json")
    protocol = read(root / "analysis_protocol.json")
    selected = read(root / "selected_before_test.json")
    if any(value["seeds"] != list(analysis.SEEDS) for value in (provenance, training, protocol, selected)):
        raise ValueError("The registered seed set differs")
    if training["conditions"] != list(analysis.MODELS) or protocol["models"] != list(analysis.MODELS):
        raise ValueError("The registered model conditions differ")
    if not training["equal_seed_weight"] or not selected["equal_seed_weight"]:
        raise ValueError("All three seeds must have equal weight")
    if protocol["aggregation"]["equal_weights"] != [1 / 3] * 3:
        raise ValueError("Analysis seed weights differ")
    for key, name in (("protocol_sha256", "protocol.json"), ("analysis_protocol_sha256", "analysis_protocol.json")):
        source_identity(records, root / name, selected[key])
    if datetime.fromisoformat(selected["created_utc"]) < datetime.fromisoformat(protocol["created_utc"]):
        raise ValueError("Selection predates analysis freeze")
    verify_sources(root, training, protocol)
    verify_child_protocols(root, records, training)
    for identity in protocol["prior_archive_records"]:
        check_record(records, identity)
    for split in ("val", "test"):
        for identity in protocol["fixed_empirical_reports"][split].values():
            check_record(records, identity)
    entries = {}
    for model in analysis.MODELS:
        kind = "chart" if model == "chart" else "music"
        dataset = training["datasets"][kind]["sha256"]
        if protocol["datasets"][model] != dataset:
            raise ValueError("Training and analysis prepared-data identities differ")
        reference = training["references"][model]
        for retained in reference["runs"]:
            for name in ("checkpoint", "config", "summary"):
                check_record(records, retained[name])
        if read(REPOSITORY / reference["runs"][0]["config"]["path"]) != reference["settings"]:
            raise ValueError("Embedded retained configuration differs")
        runs = selected["models"][model]["runs"]
        if [entry["seed"] for entry in runs] != list(analysis.SEEDS):
            raise ValueError("Each selected condition needs the three registered seeds in order")
        for entry in runs:
            if entry["dataset_sha256"] != dataset:
                raise ValueError("Selected checkpoint dataset differs")
            for path_key, hash_key in (("checkpoint", "checkpoint_sha256"), ("config_path", "config_sha256"), ("summary_path", "summary_sha256")):
                source_identity(records, REPOSITORY / entry[path_key], entry[hash_key])
            if entry["seed"] != 67:
                retained = protocol["retained_runs"][model][str(entry["seed"])]
                for identity in retained.values():
                    check_record(records, identity)
                for name, key in (("best.pt", "checkpoint_sha256"), ("config.json", "config_sha256"), ("summary.json", "summary_sha256")):
                    if entry[key] != retained[name]["sha256"]:
                        raise ValueError("A retained run was replaced")
            else:
                for name in ("replication_audit.json", "finite_checkpoint_audit.json"):
                    if not read(root / f"{model}_seed67" / name)["passed"]:
                        raise ValueError("A new training audit did not pass")
            entries[model, entry["seed"]] = entry
    identities = {"protocol_sha256": selected["protocol_sha256"], "analysis_protocol_sha256": selected["analysis_protocol_sha256"],
                  "selection_sha256": records[root / "selected_before_test.json"]["source_sha256"]}
    verify_metadata_supplement(root, records, entries, identities)
    for split in ("val", "test"):
        audit = read(root / f"independent_{split}_audit.json")
        if not audit["passed"] or audit["failures"] or audit["split"] != split:
            raise ValueError("An independent numerical audit did not pass")
        source_identity(records, root / "independent_numerical_audit.py", audit["audit_script_sha256"])
        for name, expected in audit["outputs"].items():
            source_identity(records, root / "analysis" / name, expected)
        reports, _, _ = load_reports(root, split, protocol, entries, selected, records, identities)
        for model in ("chart", "music"):
            analysis.aggregate_generator(model, reports[model])
    generation = verify_generation(root, records, entries)
    result = {"status": "passed", "seeds": list(analysis.SEEDS), "new_files_verified": len(provenance["files"]),
              "selected_checkpoints": len(entries), "new_checkpoints": 5, "reused_checkpoints": 10,
              "prediction_reports": 30, "precision_metadata_reports": 4, "independent_numerical_audits": 2,
              "prior_records_preserved": True, "local_player_assets_unchanged": True,
              "original_identities": identities, "packaged_selection_sha256": digest(root / "selected_before_test.json"),
              "generation": generation, "scope": "Packaged integrity and original frozen references. No training, prediction or generation is repeated."}
    return result, records, protocol, entries, selected


def replay(root, split, output):
    root, output = confined(root), Path(output).resolve()
    frozen = (root, REPOSITORY / "experiments", REPOSITORY / "artifacts", REPOSITORY / "src", REPOSITORY / "scripts", REPOSITORY / "tests")
    if any(output == folder or output.is_relative_to(folder) for folder in frozen):
        raise ValueError("Replay output must be outside frozen records and source directories")
    verification, records, protocol, entries, selected = verify(root)
    reports, training, inputs = load_reports(root, split, protocol, entries, selected, records, verification["original_identities"])
    rows = {}
    for model in ("chart", "music"):
        row = analysis.aggregate_generator(model, reports[model])
        row["training_runs"] = training[model]
        row["training_statistics"] = {key: analysis.mean_sd(item[key] for item in training[model])
                                      for key in ("epochs_completed", "best_epoch", "global_step", "selected_updates", "elapsed_seconds")}
        rows[model] = row
    comparison_reports = {condition: reports[model] for condition, model in analysis.ROW_MODEL.items()}
    for condition, identity in protocol["fixed_empirical_reports"][split].items():
        path = REPOSITORY / identity["path"]
        comparison_reports[condition] = [read(path)]
        inputs.append({"model": condition, "seed": None, "path": identity["path"],
                       "source_sha256": records[path]["source_sha256"], "packaged_sha256": digest(path)})
    bootstrap = protocol["comparison_bootstrap"]
    comparison = analysis.aggregate_comparison(comparison_reports, bootstrap["expected_song_counts"][split],
                                               draws=bootstrap["draws"], bootstrap_seed=bootstrap["seed"])
    comparison["training_runs"] = {model: training[model] for model in analysis.ROW_MODEL.values()}
    saved_generator = read(root / "analysis" / f"{split}_generator_summary.json")
    saved_comparison = read(root / "analysis" / f"{split}_comparison.json")
    equivalent(rows, saved_generator["rows"], "generator.rows")
    equivalent(protocol["aggregation"], saved_generator["aggregation"], "aggregation")
    for key, value in comparison.items():
        equivalent(value, saved_comparison[key], "comparison." + key)
    for saved in (saved_generator, saved_comparison):
        equivalent(verification["original_identities"], saved["identities"], "original_identities")
        for identity in saved["input_files"]:
            check_record(records, identity)
    common = {"split": split, "seeds": list(analysis.SEEDS), "verification": verification,
              "input_files": inputs, "created_utc": datetime.now(timezone.utc).isoformat(),
              "predictions_recomputed": False, "recorded_means_sample_sds_and_bootstraps_match": True}
    generator_result = {**common, "rows": rows, "aggregation": protocol["aggregation"]}
    comparison_result = {**common, **comparison}
    output.mkdir(parents=True, exist_ok=True)
    for suffix, result, render in (("generator_summary", generator_result, analysis.generator_markdown),
                                   ("comparison", comparison_result, analysis.comparison_markdown)):
        target = output / f"{split}_{suffix}.json"
        target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        target.with_suffix(".md").write_text(render(result), encoding="utf-8")
    return {"status": "passed", "split": split, "selected_checkpoints": 15,
            "means_sample_sds_and_bootstraps_match": True, "output": str(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "summarize"))
    parser.add_argument("--root", type=Path, default=REPOSITORY / "experiments/seed67_replication")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--output", type=Path, default=REPOSITORY / "reproduced/seed67_replication")
    args = parser.parse_args()
    result = verify(args.root)[0] if args.command == "verify" else replay(args.root, args.split, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
