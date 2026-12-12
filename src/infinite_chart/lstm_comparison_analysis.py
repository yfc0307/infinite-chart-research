"""Song-bootstrap analysis for the added LSTM and frozen prior predictors."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from .music_comparison_analysis import (
    METRICS, REQUIRED_STATS, _check_stored_aggregate, metric_values,
    summed_stats, validate_matched_song_statistics)
from .music_model import LOSS_WEIGHTS


SEEDS = (20261211, 114514, 1919810)
DEFAULT_ROOT = Path("artifacts/lstm_comparison_20261211")
DEFAULT_REFERENCE = Path("artifacts/conditioning_comparison_20261211")
DRAWS = 2000
RESAMPLING_SEED = 20261211
PRIMARY_ROWS = ("empirical_structure", "empirical_structure_calibrated", "neural_history",
                "neural_structure", "lstm_structure")
SUPPLEMENTARY_ROWS = ("empirical_unconditional", "empirical_historical_roles", "historical_model")
LABELS = {
    "empirical_structure": "Conditional empirical, MAP count",
    "empirical_structure_calibrated": "Conditional empirical, calibrated count",
    "neural_history": "Transformer without explicit chart inputs",
    "neural_structure": "Transformer with chart structure",
    "lstm_structure": "LSTM with chart structure",
    "empirical_unconditional": "Global empirical",
    "empirical_historical_roles": "Empirical historical roles",
    "historical_model": "Historical role-conditioned Transformer",
}
CONTRASTS = (
    {"name": "transformer_minus_lstm", "left": "neural_structure", "right": "lstm_structure",
     "pairing": "same training seed"},
    {"name": "transformer_minus_history", "left": "neural_structure", "right": "neural_history",
     "pairing": "same training seed"},
    {"name": "transformer_minus_calibrated_empirical", "left": "neural_structure",
     "right": "empirical_structure_calibrated", "pairing": "each neural seed against one fixed empirical reference"},
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def source_hashes():
    folder = Path(__file__).resolve().parent
    return {name: sha256(folder / name) for name in (
        "lstm_comparison_analysis.py", "music_comparison_analysis.py",
        "conditioning_comparison.py", "music_model.py", "train_music.py")}


def reference_paths(split):
    """Paths are relative to the prior experiment, without loading reports."""
    return {
        "empirical_structure": [f"empirical_verified/chart_structure_{split}.json"],
        "empirical_structure_calibrated": [f"empirical_verified/chart_structure_calibrated_{split}.json"],
        "neural_history": [f"music_history_seed{seed}/{split}.json" for seed in SEEDS],
        "neural_structure": [f"chart_structure_seed{seed}/{split}.json" for seed in SEEDS],
        "empirical_unconditional": [f"empirical_verified/unconditional_{split}.json"],
        "empirical_historical_roles": [f"empirical_verified/historical_roles_{split}.json"],
        "historical_model": [f"historical_roles_{split}.json"],
    }


def protocol_body(reference):
    reference = Path(reference)
    selected = read_json(reference / "selected_before_test.json")
    inventories = {}
    for split in ("val", "test"):
        inventories[split] = {}
        for condition, paths in reference_paths(split).items():
            if condition in SUPPLEMENTARY_ROWS and not all((reference / path).is_file() for path in paths):
                continue
            inventories[split][condition] = [{"path": path, "sha256": sha256(reference / path)} for path in paths]
    return {
        "schema_version": 1,
        "purpose": "Additional trained LSTM comparison with frozen prior music predictors",
        "prior_transformer_test_already_observed": True,
        "new_lstm_test_used_for_design": False,
        "disclosure": "The prior Transformer and empirical test results were observed before this extension. The LSTM protocol and this analysis are fixed before its new test evaluation. The original song assignments are reused.",
        "seeds": list(SEEDS), "primary_rows": list(PRIMARY_ROWS),
        "supplementary_rows": list(SUPPLEMENTARY_ROWS),
        "expected_song_counts": {"val": 77, "test": 74},
        "dataset_sha256": selected["dataset_sha256"],
        "prior_selection_sha256": sha256(reference / "selected_before_test.json"),
        "prior_analysis_protocol_sha256": sha256(reference / "analysis_protocol.json"),
        "reference_reports": inventories,
        "metric_definitions": {
            "background_pitch_onset_f1": "Primary. Micro 2TP/(2TP+FP+FN), using predicted accompaniment counts and pitch multiplicities per frame. Zero when its denominator is zero.",
            "weighted_nll": "Secondary. Fixed weighted sum of corpus-wide component negative log-likelihoods normalized by their scored-label counts. Lower is better.",
            "anchor_pitch_accuracy": "Secondary. Correct matched anchor pitches divided by matched anchor labels, conditional on reference presence.",
            "background_count_mae": "Secondary. Absolute accompaniment-count error divided by valid frames. Lower is better.",
        },
        "loss_weights": dict(LOSS_WEIGHTS),
        "row_statistics": "For each trained model, report the arithmetic mean and sample SD across the three fixed seeds. Deterministic references have no training-seed SD. The row CI resamples whole songs jointly and averages the reaggregated metric across trained seeds in every draw.",
        "contrasts": list(CONTRASTS),
        "bootstrap": {
            "draws": DRAWS, "seed": RESAMPLING_SEED, "rng": "NumPy default_rng with PCG64",
            "unit": "metadata-defined song", "sampling": "Sample the sorted song IDs with replacement, keeping the original song count. The same draw is used for every model and training seed.",
            "reaggregation": "Sum per-song sufficient statistics, recompute nonlinear micro metrics for each trained replicate, then average seed-paired differences or row metrics.",
            "interval": "Nominal 95% percentile CI at quantiles 0.025 and 0.975, with linear interpolation",
            "scope": "Song-sampling uncertainty conditional on the trained replicates. Training-seed variability is reported separately.",
            "multiplicity": "No multiple-comparison correction. Accompaniment F1 is primary and other metrics are secondary diagnostics.",
        },
        "target_matching": "Identical dataset hash, song set, per-song scored-label counts, chart-onset count and reference pitch multiplicities across all included models",
        "presentation": "Row estimates and their confidence intervals appear together in tables. Paired contrasts and their intervals appear in a separate table panel. Explanatory prose does not repeat numerical interval endpoints.",
        "interpretation": "Teacher-forced prediction of estimated symbolic targets. The intervals and model comparisons do not establish listening preference or enjoyment.",
        "source_sha256": source_hashes(),
    }


def freeze_protocol(root, reference=DEFAULT_REFERENCE):
    """Pin prior evidence and analysis choices without opening new LSTM reports."""
    root = Path(root)
    target = root / "analysis_protocol.json"
    body = protocol_body(reference)
    if target.exists():
        saved = read_json(target)
        if {key: value for key, value in saved.items() if key != "created_utc"} != body:
            raise ValueError("LSTM analysis differs from its frozen protocol")
        return saved
    body["created_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(target, body)
    return body


def verify_protocol(root, reference=DEFAULT_REFERENCE):
    saved = read_json(Path(root) / "analysis_protocol.json")
    if {key: value for key, value in saved.items() if key != "created_utc"} != protocol_body(reference):
        raise ValueError("LSTM analysis sources, prior reports or settings changed after freeze")
    return saved


def bootstrap_statistics(conditions, contrasts=CONTRASTS, draws=DRAWS, seed=RESAMPLING_SEED):
    """Compute row intervals and paired contrasts using one shared song draw."""
    if draws < 1:
        raise ValueError("Bootstrap draws must be positive")
    songs = validate_matched_song_statistics(conditions)
    indices = np.random.default_rng(seed).integers(0, len(songs), size=(draws, len(songs)))
    weights = np.stack([np.bincount(row, minlength=len(songs)) for row in indices]).astype(np.float64)
    distributions, points, intervals = {}, {}, {}
    for condition, replicates in conditions.items():
        distributions[condition], points[condition] = [], []
        for replicate in replicates:
            matrix = np.array([[replicate[song][name] for name in REQUIRED_STATS] for song in songs], dtype=np.float64)
            pooled = weights @ matrix
            distributions[condition].append(metric_values({name: pooled[:, column] for column, name in enumerate(REQUIRED_STATS)}))
            points[condition].append(metric_values({name: matrix[:, column].sum() for column, name in enumerate(REQUIRED_STATS)}))
        intervals[condition] = {}
        for metric in METRICS:
            row_means = np.stack([rep[metric] for rep in distributions[condition]]).mean(axis=0)
            intervals[condition][metric] = np.quantile(row_means, [.025, .975], method="linear").tolist()
    comparisons = []
    for contrast in contrasts:
        left, right = contrast["left"], contrast["right"]
        n_left, n_right = len(points[left]), len(points[right])
        if n_left != n_right and min(n_left, n_right) != 1:
            raise ValueError("Seed-paired contrasts require equal replicate counts or a single fixed reference")
        pairs = [(index % n_left, index % n_right) for index in range(max(n_left, n_right))]
        values = {}
        for metric in METRICS:
            deltas = np.stack([distributions[left][a][metric] - distributions[right][b][metric] for a, b in pairs]).mean(axis=0)
            point_deltas = np.array([points[left][a][metric] - points[right][b][metric] for a, b in pairs])
            values[metric] = {
                "mean_difference": float(point_deltas.mean()),
                "seed_difference_sample_sd": float(point_deltas.std(ddof=1)) if len(pairs) > 1 else None,
                "song_bootstrap_ci95": np.quantile(deltas, [.025, .975], method="linear").tolist(),
                "seed_pair_differences": point_deltas.tolist(),
            }
        comparisons.append({**contrast, "metrics": values})
    return {"draws": draws, "seed": seed, "songs": len(songs),
            "sample_indices_sha256": hashlib.sha256(indices.astype("<u4").tobytes()).hexdigest(),
            "model_intervals": intervals, "contrasts": comparisons}


def _load_report(path, expected_split, expected_seed, expected_selection, dataset_sha):
    report = read_json(path)
    if report.get("split") != expected_split or report.get("seed") != expected_seed:
        raise ValueError(f"Report split or seed differs: {path.name}")
    if report.get("dataset_sha256") != dataset_sha or report.get("selection_sha256") != expected_selection:
        raise ValueError(f"Report dataset or selected-checkpoint identity differs: {path.name}")
    if not report.get("checkpoint_sha256"):
        raise ValueError(f"Report lacks checkpoint hash: {path.name}")
    metrics = report["metrics"]
    if metrics.get("limited_batches") is not None:
        raise ValueError(f"Partial evaluation cannot be analyzed: {path.name}")
    _check_stored_aggregate(metrics, metrics["per_song"])
    return report


def markdown_table(result):
    labels = {
        "background_pitch_onset_f1": "Accompaniment F1 (%)",
        "weighted_nll": "Weighted NLL", "anchor_pitch_accuracy": "Anchor pitch accuracy (%)",
        "background_count_mae": "Count MAE",
    }

    def cell(values, metric, difference=False):
        scale = 100 if metric in (METRICS[0], METRICS[2]) else 1
        mean = values["mean_difference" if difference else "mean"]
        text = f"{scale * mean:.3f}"
        if not difference and values["sample_sd"] is not None:
            text += f" ± {scale * values['sample_sd']:.3f}"
        low, high = values["song_bootstrap_ci95"]
        return f"{text} [{scale * low:.3f}, {scale * high:.3f}]"

    lines = [f"# Trained LSTM comparison: {result['split']}", "",
             "Model cells contain the mean, sample SD across training seeds where available, and the 95% song-bootstrap CI in brackets. Single fitted references have no training-seed SD.", ""]
    for scope, heading in (("primary", "Model estimates and intervals"), ("supplementary", "Supplementary references")):
        rows = [row for row in result["rows"] if row["scope"] == scope]
        if not rows:
            continue
        lines += [f"## {heading}", "", "| Predictor | " + " | ".join(labels[name] for name in METRICS) + " |",
                  "|---|---:|---:|---:|---:|"]
        for row in rows:
            lines.append("| " + " | ".join([row["label"]] + [cell(row["metrics"][metric], metric) for metric in METRICS]) + " |")
        lines.append("")
    lines += ["## Paired contrasts", "",
              "Each cell reports chart-structure Transformer minus the comparator, followed by its 95% song-bootstrap CI. F1 and accuracy differences use percentage points. Lower NLL and count MAE are favorable.", "",
              "| Comparator | F1 difference (pp) | NLL difference | Anchor accuracy difference (pp) | Count MAE difference |",
              "|---|---:|---:|---:|---:|"]
    for contrast in result["bootstrap"]["contrasts"]:
        lines.append("| " + " | ".join([LABELS[contrast["right"]]] + [cell(contrast["metrics"][metric], metric, True) for metric in METRICS]) + " |")
    lines += ["", "All intervals use the same paired resamples of whole songs across models and training seeds. Each draw pools event counts before recomputing nonlinear metrics. The intervals describe song-sampling uncertainty conditional on the trained models. Training-seed SD is a separate measure.", "",
              "The prior Transformer and empirical test results were observed before the LSTM extension. The new LSTM analysis was fixed before its test evaluation. The original song partitions are retained. Historical-role references use transcription-derived side information and are shown separately.", "",
              "These comparisons concern teacher-forced symbolic prediction. They do not establish listening preference or enjoyment.", ""]
    return "\n".join(lines)


def summarize(root, reference, split):
    root, reference = Path(root), Path(reference)
    protocol = verify_protocol(root, reference)
    if split not in protocol["expected_song_counts"]:
        raise ValueError("Split must be val or test")
    new_selection = root / "selected_before_test.json"
    selection_sha = sha256(new_selection)
    selected = read_json(new_selection)
    if selected.get("analysis_protocol_sha256") != sha256(root / "analysis_protocol.json"):
        raise ValueError("LSTM checkpoint selection does not match the analysis freeze")
    if selected.get("dataset_sha256") != protocol["dataset_sha256"]:
        raise ValueError("LSTM selection and prior predictors use different datasets")
    inventories = protocol["reference_reports"][split]
    conditions, sources = {}, []
    ordered = [*PRIMARY_ROWS, *SUPPLEMENTARY_ROWS]
    for condition in ordered:
        if condition == "lstm_structure":
            entries = [{"path": f"lstm_seed{seed}/{split}.json"} for seed in SEEDS]
            folder, area, expected_selection = root, "lstm", selection_sha
        elif condition in inventories:
            entries = inventories[condition]
            folder, area, expected_selection = reference, "reference", protocol["prior_selection_sha256"]
        else:
            continue
        conditions[condition] = []
        for index, entry in enumerate(entries):
            seed = SEEDS[index] if condition in ("neural_history", "neural_structure", "lstm_structure") else None
            path = folder / entry["path"]
            report = _load_report(path, split, seed, expected_selection, protocol["dataset_sha256"])
            conditions[condition].append(report["metrics"]["per_song"])
            sources.append({"condition": condition, "area": area, "path": entry["path"],
                            "sha256": sha256(path), "checkpoint_sha256": report["checkpoint_sha256"], "seed": seed})
    songs = validate_matched_song_statistics(conditions, protocol["expected_song_counts"][split])
    bootstrap = bootstrap_statistics(conditions)
    rows = []
    for condition, replicates in conditions.items():
        points = [metric_values(summed_stats(replicate)) for replicate in replicates]
        values = {}
        for metric in METRICS:
            array = np.array([point[metric] for point in points], dtype=np.float64)
            values[metric] = {"mean": float(array.mean()), "sample_sd": float(array.std(ddof=1)) if len(array) > 1 else None,
                              "song_bootstrap_ci95": bootstrap["model_intervals"][condition][metric],
                              "replicate_values": array.tolist()}
        rows.append({"condition": condition, "label": LABELS[condition],
                     "scope": "primary" if condition in PRIMARY_ROWS else "supplementary",
                     "replicates": len(replicates), "seeds": list(SEEDS) if len(replicates) == 3 else [], "metrics": values})
    bootstrap.pop("model_intervals")
    result = {"schema_version": 1, "split": split, "songs": len(songs), "song_ids": songs,
              "dataset_sha256": protocol["dataset_sha256"], "analysis_protocol_sha256": sha256(root / "analysis_protocol.json"),
              "selection_sha256": selection_sha, "prior_selection_sha256": protocol["prior_selection_sha256"],
              "prior_test_results_already_observed": True, "target_identity_verified": True,
              "input_files": sources, "rows": rows, "bootstrap": bootstrap,
              "numpy_version": np.__version__, "created_utc": datetime.now(timezone.utc).isoformat(),
              "interpretation": protocol["interpretation"]}
    verify_protocol(root, reference)
    for source in sources:
        folder = root if source["area"] == "lstm" else reference
        if sha256(folder / source["path"]) != source["sha256"]:
            raise RuntimeError("An evaluation report changed during analysis")
    if sha256(new_selection) != selection_sha:
        raise RuntimeError("LSTM selection changed during analysis")
    output = root / "analysis"
    write_json(output / f"{split}_comparison.json", result)
    (output / f"{split}_comparison.md").write_text(markdown_table(result), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("freeze", "summarize"):
        part = commands.add_parser(command)
        part.add_argument("--root", type=Path, default=DEFAULT_ROOT)
        part.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
        if command == "summarize":
            part.add_argument("--split", choices=("val", "test"), required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze_protocol(args.root, args.reference)
        print(json.dumps({"status": "frozen", "new_lstm_evaluation_reports_read": False,
                          "protocol": "analysis_protocol.json"}))
    else:
        result = summarize(args.root, args.reference, args.split)
        print(json.dumps({"status": "complete", "split": args.split, "songs": result["songs"],
                          "outputs": [f"analysis/{args.split}_comparison.json", f"analysis/{args.split}_comparison.md"]}))


if __name__ == "__main__":
    main()
