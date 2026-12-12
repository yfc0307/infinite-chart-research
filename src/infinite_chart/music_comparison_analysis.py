"""Aggregate matched symbolic-music comparisons with paired song bootstrap."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from .music_model import LOSS_WEIGHTS


SEEDS = (20261211, 114514, 1919810)
DEFAULT_ROOT = Path("artifacts/conditioning_comparison_20261211")
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261211
METRICS = ("background_pitch_onset_f1", "weighted_nll", "anchor_pitch_accuracy", "background_count_mae")
DENOMINATORS = tuple(name + "_count" for name in LOSS_WEIGHTS) + ("chart_onsets",)
REQUIRED_STATS = tuple(dict.fromkeys(
    [part for name in LOSS_WEIGHTS for part in (name + "_sum", name + "_count")]
    + ["chart_onsets", "anchor_pitch_correct", "count_absolute_error", "pitch_tp", "pitch_fp", "pitch_fn"]))
PRIMARY_ROWS = ("empirical_unconditional", "empirical_structure", "empirical_structure_calibrated",
                "neural_history", "neural_structure")
ROW_NAMES = {
    "empirical_unconditional": "Empirical marginal",
    "empirical_structure": "Empirical chart structure",
    "empirical_structure_calibrated": "Empirical chart structure with calibrated count",
    "neural_history": "Transformer without explicit chart inputs",
    "neural_structure": "Transformer with chart structure",
    "empirical_historical_roles": "Empirical historical roles",
    "historical_model": "Historical role-conditioned Transformer",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _source_hashes():
    folder = Path(__file__).resolve().parent
    return {name: sha256(folder / name) for name in
            ("music_comparison_analysis.py", "conditioning_comparison.py", "music_model.py", "train_music.py")}


def _protocol_body():
    return {
        "schema_version": 1,
        "purpose": "Supplementary symbolic-prediction comparison on the existing song partitions",
        "seeds": list(SEEDS),
        "primary_rows": list(PRIMARY_ROWS),
        "privileged_information_rows": ["empirical_historical_roles", "historical_model"],
        "expected_song_counts": {"val": 77, "test": 74},
        "metrics": {
            "background_pitch_onset_f1": "Primary. Micro 2TP/(2TP+FP+FN), with predicted counts and per-frame pitch multiplicities. Zero when the denominator is zero.",
            "weighted_nll": "Secondary. Sum of fixed loss weights times corpus-wide component NLL sums divided by their valid-label counts. Lower is better.",
            "anchor_pitch_accuracy": "Secondary. Correct matched anchor pitches divided by matched anchor labels, conditional on reference presence.",
            "background_count_mae": "Secondary. Absolute background-count errors divided by valid frames. Lower is better.",
        },
        "loss_weights": dict(LOSS_WEIGHTS),
        "training_seed_variability": "Arithmetic mean and sample SD (ddof=1) over the three separately trained seeds. A single deterministic or historical reference has no seed SD.",
        "empirical_decoding": "Retain the MAP references and add a chart-structure reference with a nonzero-count logit bias selected by validation background pitch-onset F1. Its base smoothing remains selected by validation NLL. No test score selects either setting.",
        "empirical_nonzero_count_bias_candidates": [0., .5, 1., 2., 3.],
        "contrasts": [
            {"name": "chart_structure_minus_music_history", "left": "neural_structure", "right": "neural_history", "pairing": "same training seed"},
            {"name": "chart_structure_minus_empirical_structure", "left": "neural_structure", "right": "empirical_structure", "pairing": "each neural seed against the same empirical reference"},
            {"name": "chart_structure_minus_calibrated_empirical_structure", "left": "neural_structure", "right": "empirical_structure_calibrated", "pairing": "each neural seed against the same validation-calibrated empirical reference"},
        ],
        "bootstrap": {
            "draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED,
            "generator": "NumPy PCG64 via default_rng",
            "unit": "metadata-defined song",
            "sampling": "Sample the sorted song IDs with replacement, preserving the number of songs. Use the same draw for all conditions and training seeds.",
            "reaggregation": "Sum per-song sufficient statistics within each draw, recompute each nonlinear micro metric for each seed, then average paired metric differences across the three seeds.",
            "interval": "Nominal 95% percentile interval, quantiles 0.025 and 0.975 with linear interpolation",
            "scope": "Song-sampling uncertainty conditional on the trained replicates. It excludes additional model-training uncertainty.",
            "multiplicity": "No multiple-comparison correction. Background pitch-onset F1 is primary. Remaining metrics are secondary diagnostics.",
        },
        "matching_requirements": "Identical dataset hashes, song sets, per-song component-label counts, chart-onset counts and reference pitch multiplicities across every included report",
        "interpretation": "Measures prediction of estimated symbolic transcription targets. It does not establish listening preference, enjoyment or generator-quality rankings.",
        "source_sha256": _source_hashes(),
    }


def freeze_protocol(root):
    """Write the analysis plan without reading validation or test reports."""
    root = Path(root)
    path = root / "analysis_protocol.json"
    body = _protocol_body()
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if {key: value for key, value in saved.items() if key != "created_utc"} != body:
            raise ValueError("Analysis protocol differs from the frozen plan")
        return saved
    body["created_utc"] = datetime.now(timezone.utc).isoformat()
    _write_json(path, body)
    return body


def verify_protocol(root):
    path = Path(root) / "analysis_protocol.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    if {key: value for key, value in saved.items() if key != "created_utc"} != _protocol_body():
        raise ValueError("Analysis settings or sources changed after freezing")
    return saved


def metric_values(totals):
    """Compute micro metrics from scalars or arrays of sufficient statistics."""
    def ratio(numerator, denominator):
        return np.asarray(numerator, dtype=np.float64) / np.maximum(1., np.asarray(denominator, dtype=np.float64))
    return {
        "background_pitch_onset_f1": ratio(2 * np.asarray(totals["pitch_tp"]),
                                           2 * np.asarray(totals["pitch_tp"]) + totals["pitch_fp"] + totals["pitch_fn"]),
        "weighted_nll": sum(weight * ratio(totals[name + "_sum"], totals[name + "_count"])
                            for name, weight in LOSS_WEIGHTS.items()),
        "anchor_pitch_accuracy": ratio(totals["anchor_pitch_correct"], totals["anchor_pitch_count"]),
        "background_count_mae": ratio(totals["count_absolute_error"], totals["count_count"]),
    }


def summed_stats(per_song):
    return {name: sum(float(row[name]) for row in per_song.values()) for name in REQUIRED_STATS}


def validate_matched_song_statistics(conditions, expected_songs=None):
    """Validate target identity without assuming equal prediction outcomes."""
    reference = None
    song_ids = None
    for condition, replicates in conditions.items():
        if not replicates:
            raise ValueError(f"No replicates for {condition}")
        for replicate in replicates:
            current_ids = sorted(replicate)
            if song_ids is None:
                song_ids, reference = current_ids, replicate
            if current_ids != song_ids:
                raise ValueError(f"Song sets differ for {condition}")
            for song in song_ids:
                row = replicate[song]
                missing = set(REQUIRED_STATS).difference(row)
                if missing:
                    raise ValueError(f"Missing sufficient statistics for {condition}: {sorted(missing)}")
                if any(not np.isfinite(row[name]) or row[name] < 0 for name in REQUIRED_STATS):
                    raise ValueError(f"Invalid sufficient statistics for {condition}/{song}")
                if any(row[name] != reference[song][name] for name in DENOMINATORS):
                    raise ValueError(f"Target denominators differ for {condition}/{song}")
                if row["pitch_tp"] + row["pitch_fn"] != row["background_pitch_count"]:
                    raise ValueError(f"Reference pitch multiplicity differs from labels for {condition}/{song}")
                if row["anchor_pitch_correct"] > row["anchor_pitch_count"]:
                    raise ValueError(f"Anchor correct count exceeds target count for {condition}/{song}")
    if not song_ids:
        raise ValueError("No songs to compare")
    if expected_songs is not None and len(song_ids) != expected_songs:
        raise ValueError(f"Expected {expected_songs} songs, received {len(song_ids)}")
    return song_ids


def paired_bootstrap(conditions, contrasts, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    """Resample songs jointly and average seed-paired metric differences."""
    if draws < 1:
        raise ValueError("Bootstrap draws must be positive")
    song_ids = validate_matched_song_statistics(conditions)
    samples = np.random.default_rng(seed).integers(0, len(song_ids), size=(draws, len(song_ids)))
    weights = np.stack([np.bincount(row, minlength=len(song_ids)) for row in samples]).astype(np.float64)
    boot = {}
    point = {}
    for condition, replicates in conditions.items():
        boot[condition], point[condition] = [], []
        for replicate in replicates:
            columns = {name: np.array([replicate[song][name] for song in song_ids], dtype=np.float64) for name in REQUIRED_STATS}
            matrix = np.column_stack([columns[name] for name in REQUIRED_STATS])
            pooled = weights @ matrix
            boot[condition].append(metric_values({name: pooled[:, index] for index, name in enumerate(REQUIRED_STATS)}))
            point[condition].append(metric_values({name: values.sum() for name, values in columns.items()}))
    results = []
    for contrast in contrasts:
        left, right = contrast["left"], contrast["right"]
        n_left, n_right = len(point[left]), len(point[right])
        if n_left != n_right and min(n_left, n_right) != 1:
            raise ValueError("Contrasts require matched replicate counts or one fixed reference")
        pairs = [(index % n_left, index % n_right) for index in range(max(n_left, n_right))]
        metrics = {}
        for metric in METRICS:
            differences = np.stack([boot[left][a][metric] - boot[right][b][metric] for a, b in pairs])
            mean_differences = differences.mean(axis=0)
            point_differences = np.array([point[left][a][metric] - point[right][b][metric] for a, b in pairs])
            low, high = np.quantile(mean_differences, [.025, .975], method="linear")
            metrics[metric] = {"mean_difference": float(point_differences.mean()),
                               "seed_difference_sample_sd": float(point_differences.std(ddof=1)) if len(pairs) > 1 else None,
                               "song_bootstrap_ci95": [float(low), float(high)],
                               "seed_pair_differences": point_differences.tolist()}
        results.append({**contrast, "metrics": metrics})
    return {"draws": draws, "seed": seed, "songs": len(song_ids),
            "sample_indices_sha256": hashlib.sha256(samples.astype("<u4").tobytes()).hexdigest(),
            "contrasts": results}


def _report_paths(root, split):
    root = Path(root)
    paths = {
        "empirical_unconditional": [root / "empirical_verified" / f"unconditional_{split}.json"],
        "empirical_structure": [root / "empirical_verified" / f"chart_structure_{split}.json"],
        "empirical_structure_calibrated": [root / "empirical_verified" / f"chart_structure_calibrated_{split}.json"],
        "neural_history": [root / f"music_history_seed{seed}" / f"{split}.json" for seed in SEEDS],
        "neural_structure": [root / f"chart_structure_seed{seed}" / f"{split}.json" for seed in SEEDS],
    }
    for name, path in (
            ("empirical_historical_roles", root / "empirical_verified" / f"historical_roles_{split}.json"),
            ("historical_model", root / f"historical_roles_{split}.json")):
        if path.exists():
            paths[name] = [path]
    return paths


def _check_stored_aggregate(metrics, per_song):
    recomputed = metric_values(summed_stats(per_song))
    recorded = {"background_pitch_onset_f1": metrics["background_pitch_onset"]["f1"],
                "weighted_nll": metrics["loss"],
                "anchor_pitch_accuracy": metrics["attribute_accuracy_given_reference_presence"]["anchor"]["pitch"],
                "background_count_mae": metrics["background_count_mae"]}
    for name in METRICS:
        if not np.isclose(recomputed[name], recorded[name], rtol=1e-7, atol=1e-8):
            raise ValueError(f"Recorded aggregate disagrees with per-song statistics: {name}")
    if "sufficient_stats" in metrics:
        for name, value in summed_stats(per_song).items():
            if not np.isclose(value, metrics["sufficient_stats"][name], rtol=1e-10, atol=1e-8):
                raise ValueError(f"Stored sufficient-statistic total differs: {name}")


def markdown_table(result):
    def format_value(row, metric, percentage=False):
        values = row["metrics"][metric]
        scale = 100 if percentage else 1
        text = f"{scale * values['mean']:.2f}"
        if values["sample_sd"] is not None:
            text += f" ± {scale * values['sample_sd']:.2f}"
        return text

    lines = [f"# Symbolic music comparison: {result['split']}", "",
             "Values are means across three training seeds with sample SD where available. Single fitted references have no seed SD. F1 and accuracy are percentages.", ""]
    for scope, title in (("primary", "Primary comparisons"), ("privileged", "Historical role side information")):
        rows = [row for row in result["rows"] if row["scope"] == scope]
        if not rows:
            continue
        lines += [f"## {title}", "", "| Predictor | Background F1 (%) | Weighted NLL | Anchor pitch accuracy (%) | Count MAE |",
                  "|---|---:|---:|---:|---:|"]
        for row in rows:
            lines.append("| " + " | ".join([row["label"], format_value(row, METRICS[0], True),
                                              format_value(row, METRICS[1]), format_value(row, METRICS[2], True),
                                              format_value(row, METRICS[3])]) + " |")
        lines.append("")
    lines += ["## Paired song-bootstrap differences", "",
              "Differences are chart-structure Transformer minus the comparator. F1 and accuracy differences use percentage points. Intervals describe song-sampling uncertainty conditional on the trained models.", "",
              "| Comparator | Metric | Mean difference | 95% song interval |", "|---|---|---:|---:|"]
    for contrast in result["bootstrap"]["contrasts"]:
        for metric, values in contrast["metrics"].items():
            scale = 100 if metric in (METRICS[0], METRICS[2]) else 1
            low, high = values["song_bootstrap_ci95"]
            lines.append(f"| {ROW_NAMES[contrast['right']]} | {metric.replace('_', ' ')} | {scale * values['mean_difference']:.3f} | [{scale * low:.3f}, {scale * high:.3f}] |")
    lines += ["", "The paired bootstrap uses 2,000 draws of whole songs with replacement and identical draws across conditions and seeds. Each draw reaggregates event counts before recomputing nonlinear micro metrics. Background F1 is primary. Other metrics are secondary diagnostics with nominal intervals.", "",
              "The empirical MAP references remain separate from the count-calibrated reference. Its nonzero-count logit bias is selected by validation background F1 after base smoothing is fixed by validation NLL.", "",
              "Both trained variants retain reference previous music, including chart-associated anchor slots. Their difference concerns explicit chart masks and durations. Historical-role rows additionally receive transcription-derived roles. These measurements do not establish listening preference or enjoyment.", ""]
    return "\n".join(lines)


def summarize(root, split):
    root = Path(root)
    protocol = verify_protocol(root)
    if split not in protocol["expected_song_counts"]:
        raise ValueError("Split must be val or test")
    paths = _report_paths(root, split)
    conditions, input_files, dataset_hashes, selection_hashes = {}, [], set(), set()
    for name, files in paths.items():
        conditions[name] = []
        for index, path in enumerate(files):
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("split") != split:
                raise ValueError(f"Report split differs: {path.name}")
            if not payload.get("dataset_sha256"):
                raise ValueError(f"Report lacks dataset hash: {path.name}")
            if not payload.get("selection_sha256"):
                raise ValueError(f"Report lacks frozen-selection hash: {path.name}")
            dataset_hashes.add(payload["dataset_sha256"])
            selection_hashes.add(payload["selection_sha256"])
            if name.startswith("neural_") and payload.get("seed") != SEEDS[index]:
                raise ValueError(f"Neural report seed differs: {path.name}")
            metrics = payload["metrics"]
            per_song = metrics["per_song"]
            _check_stored_aggregate(metrics, per_song)
            conditions[name].append(per_song)
            input_files.append({"condition": name, "seed": payload.get("seed"),
                                "path": path.relative_to(root).as_posix(), "sha256": sha256(path),
                                "checkpoint_sha256": payload.get("checkpoint_sha256")})
    if len(dataset_hashes) != 1:
        raise ValueError("Evaluation reports use different datasets")
    if selection_hashes != {sha256(root / "selected_before_test.json")}:
        raise ValueError("Evaluation reports use different frozen selections")
    song_ids = validate_matched_song_statistics(conditions, protocol["expected_song_counts"][split])
    rows = []
    for name, replicates in conditions.items():
        values = [metric_values(summed_stats(replicate)) for replicate in replicates]
        metrics = {}
        for metric in METRICS:
            scores = np.array([value[metric] for value in values], dtype=np.float64)
            metrics[metric] = {"mean": float(scores.mean()),
                               "sample_sd": float(scores.std(ddof=1)) if len(scores) > 1 else None,
                               "replicate_values": scores.tolist()}
        rows.append({"condition": name, "label": ROW_NAMES[name], "scope": "primary" if name in PRIMARY_ROWS else "privileged",
                     "replicates": len(replicates), "seeds": list(SEEDS) if name.startswith("neural_") else [], "metrics": metrics})
    bootstrap = paired_bootstrap(conditions, protocol["contrasts"])
    result = {"schema_version": 1, "split": split, "songs": len(song_ids),
              "song_ids": song_ids, "dataset_sha256": next(iter(dataset_hashes)),
              "analysis_protocol_sha256": sha256(root / "analysis_protocol.json"),
              "selection_sha256": next(iter(selection_hashes)),
              "numpy_version": np.__version__, "input_files": input_files, "rows": rows,
              "bootstrap": bootstrap, "target_identity_verified": True,
              "created_utc": datetime.now(timezone.utc).isoformat(),
              "interpretation": protocol["interpretation"]}
    verify_protocol(root)
    for record in input_files:
        if sha256(root / record["path"]) != record["sha256"]:
            raise RuntimeError("An input report changed during analysis")
    output = root / "analysis"
    _write_json(output / f"{split}_comparison.json", result)
    (output / f"{split}_comparison.md").write_text(markdown_table(result), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("freeze", "summarize"):
        part = sub.add_parser(name)
        part.add_argument("--root", type=Path, default=DEFAULT_ROOT)
        if name == "summarize":
            part.add_argument("--split", choices=("val", "test"), required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze_protocol(args.root)
        print(json.dumps({"status": "frozen", "protocol": "analysis_protocol.json", "evaluation_reports_read": False}))
    else:
        result = summarize(args.root, args.split)
        print(json.dumps({"status": "complete", "split": result["split"], "songs": result["songs"],
                          "outputs": [f"analysis/{args.split}_comparison.json", f"analysis/{args.split}_comparison.md"]}))


if __name__ == "__main__":
    main()
