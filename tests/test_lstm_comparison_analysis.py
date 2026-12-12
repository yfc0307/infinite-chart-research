"""Numeric and provenance checks for the separate LSTM analysis extension."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile

import pytest

from infinite_chart.lstm_comparison_analysis import (
    METRICS, PRIMARY_ROWS, SEEDS, bootstrap_statistics, freeze_protocol,
    reference_paths, sha256, summarize, verify_protocol)


@pytest.fixture
def workspace():
    base = Path(__file__).resolve().parents[1] / "artifacts/test_tmp"
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as directory:
        root = Path(directory) / "lstm"
        reference = Path(directory) / "reference"
        root.mkdir()
        reference.mkdir()
        yield root, reference


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def songs():
    a = {"count_sum": 8., "count_count": 4,
         "anchor_pitch_sum": 4., "anchor_pitch_count": 2,
         "anchor_duration_sum": 2., "anchor_duration_count": 2,
         "anchor_family_sum": 1., "anchor_family_count": 2,
         "background_pitch_sum": 12., "background_pitch_count": 6,
         "background_duration_sum": 6., "background_duration_count": 6,
         "background_family_sum": 3., "background_family_count": 6,
         "chart_onsets": 3, "anchor_pitch_correct": 2, "count_absolute_error": 2,
         "pitch_tp": 3, "pitch_fp": 1, "pitch_fn": 3}
    b = {"count_sum": 18., "count_count": 6,
         "anchor_pitch_sum": 12., "anchor_pitch_count": 3,
         "anchor_duration_sum": 3., "anchor_duration_count": 3,
         "anchor_family_sum": 4., "anchor_family_count": 3,
         "background_pitch_sum": 20., "background_pitch_count": 4,
         "background_duration_sum": 8., "background_duration_count": 4,
         "background_family_sum": 7., "background_family_count": 4,
         "chart_onsets": 4, "anchor_pitch_correct": 0, "count_absolute_error": 10,
         "pitch_tp": 1, "pitch_fp": 0, "pitch_fn": 3}
    return {"a": a, "b": b}


def test_row_ci_is_recomputed_from_song_counts():
    data = songs()
    result = bootstrap_statistics({"reference": [data]}, contrasts=[])
    intervals = result["model_intervals"]["reference"]
    # The two-song sample can contain only A, both A and B, or only B.
    # F1 values are .6, 8/15 and .4. Whole-song resampling gives these endpoints.
    assert intervals["background_pitch_onset_f1"] == pytest.approx([.4, .6])
    assert intervals["anchor_pitch_accuracy"] == pytest.approx([0., 1.])
    assert intervals["background_count_mae"] == pytest.approx([.5, 10 / 6])
    assert result["draws"] == 2000


def test_row_ci_averages_seed_metrics_after_nonlinear_reaggregation():
    first = songs()
    second = deepcopy(first)
    second["a"].update(pitch_tp=2, pitch_fp=0, pitch_fn=4)
    second["b"].update(pitch_tp=2, pitch_fp=2, pitch_fn=2)
    result = bootstrap_statistics({"trained": [first, second, deepcopy(first)]}, contrasts=[])
    # Seed-specific F1s for all-A are (.6,.5,.6), and for all-B (.4,.5,.4).
    assert result["model_intervals"]["trained"]["background_pitch_onset_f1"] == pytest.approx([1.3 / 3, 1.7 / 3])


def test_identical_models_have_zero_paired_ci_with_nonzero_row_uncertainty():
    replicas = [songs(), songs(), songs()]
    result = bootstrap_statistics({"transformer": replicas, "lstm": deepcopy(replicas)},
                                  contrasts=[{"name": "difference", "left": "transformer", "right": "lstm"}])
    assert result["model_intervals"]["transformer"]["background_pitch_onset_f1"] == pytest.approx([.4, .6])
    for metric in METRICS:
        values = result["contrasts"][0]["metrics"][metric]
        assert values["mean_difference"] == 0
        assert values["song_bootstrap_ci95"] == [0., 0.]


def test_one_empirical_reference_is_paired_with_each_training_seed():
    trained = songs()
    empirical = deepcopy(trained)
    for row in empirical.values():
        row.update(pitch_tp=0, pitch_fp=0, pitch_fn=row["background_pitch_count"])
    result = bootstrap_statistics({"trained": [trained] * 3, "empirical": [empirical]},
                                  contrasts=[{"name": "difference", "left": "trained", "right": "empirical"}])
    values = result["contrasts"][0]["metrics"]["background_pitch_onset_f1"]
    assert values["mean_difference"] == pytest.approx(8 / 15)
    assert values["seed_pair_differences"] == pytest.approx([8 / 15] * 3)
    assert values["song_bootstrap_ci95"] == pytest.approx([.4, .6])


def test_target_denominator_changes_are_rejected():
    changed = songs()
    changed["a"]["anchor_pitch_count"] += 1
    with pytest.raises(ValueError, match="Target denominators differ"):
        bootstrap_statistics({"a": [songs()], "b": [changed]}, contrasts=[])


def frozen_reference(reference):
    write_json(reference / "selected_before_test.json", {"dataset_sha256": "a" * 64})
    write_json(reference / "analysis_protocol.json", {"previous_analysis": True})
    for split in ("val", "test"):
        for paths in reference_paths(split).values():
            for path in paths:
                target = reference / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("pinned prior report bytes", encoding="utf-8")


def test_freeze_preserves_prior_artifacts_and_never_opens_new_lstm_reports(workspace):
    root, reference = workspace
    frozen_reference(reference)
    for split in ("val", "test"):
        target = root / "lstm_seed20261211" / f"{split}.json"
        target.parent.mkdir(exist_ok=True)
        target.write_text("invalid new evaluation JSON", encoding="utf-8")
    before = {str(path.relative_to(reference)): sha256(path) for path in reference.rglob("*") if path.is_file()}
    protocol = freeze_protocol(root, reference)
    assert protocol["prior_transformer_test_already_observed"] is True
    assert protocol["new_lstm_test_used_for_design"] is False
    assert freeze_protocol(root, reference) == protocol
    assert verify_protocol(root, reference) == protocol
    assert str(root) not in json.dumps(protocol)
    assert str(reference) not in json.dumps(protocol)
    after = {str(path.relative_to(reference)): sha256(path) for path in reference.rglob("*") if path.is_file()}
    assert before == after


def test_frozen_prior_report_changes_are_rejected(workspace):
    root, reference = workspace
    frozen_reference(reference)
    freeze_protocol(root, reference)
    (reference / "chart_structure_seed20261211/test.json").write_text("changed report", encoding="utf-8")
    with pytest.raises(ValueError, match="changed after freeze"):
        verify_protocol(root, reference)


def synthetic_report(split, seed, selection_hash):
    count = 77 if split == "val" else 74
    per_song = {f"song_{index:02d}": deepcopy(songs()["a"]) for index in range(count)}
    return {"split": split, "seed": seed, "dataset_sha256": "a" * 64,
            "selection_sha256": selection_hash, "checkpoint_sha256": "b" * 64,
            "metrics": {"per_song": per_song, "background_pitch_onset": {"f1": .6}, "loss": 6.9,
                        "attribute_accuracy_given_reference_presence": {"anchor": {"pitch": 1.}},
                        "background_count_mae": .5, "limited_batches": None}}


def test_summary_includes_five_primary_rows_with_ci_and_paired_table(workspace):
    root, reference = workspace
    write_json(reference / "selected_before_test.json", {"dataset_sha256": "a" * 64})
    write_json(reference / "analysis_protocol.json", {"previous_analysis": True})
    prior_sha = sha256(reference / "selected_before_test.json")
    for split in ("val", "test"):
        for condition, paths in reference_paths(split).items():
            for index, path in enumerate(paths):
                seed = SEEDS[index] if condition in ("neural_history", "neural_structure") else None
                write_json(reference / path, synthetic_report(split, seed, prior_sha))
    freeze_protocol(root, reference)
    write_json(root / "selected_before_test.json", {
        "dataset_sha256": "a" * 64, "analysis_protocol_sha256": sha256(root / "analysis_protocol.json")})
    selection_sha = sha256(root / "selected_before_test.json")
    for seed in SEEDS:
        write_json(root / f"lstm_seed{seed}/val.json", synthetic_report("val", seed, selection_sha))
    result = summarize(root, reference, "val")
    assert result["songs"] == 77
    assert len(result["rows"]) == 8
    primary = [row for row in result["rows"] if row["scope"] == "primary"]
    assert [row["condition"] for row in primary] == list(PRIMARY_ROWS)
    for row in result["rows"]:
        values = row["metrics"]["background_pitch_onset_f1"]
        assert values["mean"] == pytest.approx(.6)
        assert values["song_bootstrap_ci95"] == pytest.approx([.6, .6])
    assert len(result["bootstrap"]["contrasts"]) == 3
    assert str(root) not in json.dumps(result)
    text = (root / "analysis/val_comparison.md").read_text(encoding="utf-8")
    assert ";" not in text
    assert "60.000 ± 0.000 [60.000, 60.000]" in text
    assert all(line.startswith("|") for line in text.splitlines() if "[60.000, 60.000]" in line)
    wrong = synthetic_report("val", SEEDS[0], "incorrect-selection")
    write_json(root / f"lstm_seed{SEEDS[0]}/val.json", wrong)
    with pytest.raises(ValueError, match="selected-checkpoint identity differs"):
        summarize(root, reference, "val")
