"""Independent numeric checks for song-level comparison statistics."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile

import numpy as np
import pytest

from infinite_chart.music_comparison_analysis import (
    METRICS, SEEDS, freeze_protocol, metric_values, paired_bootstrap, sha256,
    summarize, summed_stats, validate_matched_song_statistics, verify_protocol)


@pytest.fixture
def tmp_path():
    base = Path(__file__).resolve().parents[1] / "artifacts/test_tmp"
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as folder:
        yield Path(folder)


def song_statistics():
    first = {
        "count_sum": 8., "count_count": 4,
        "anchor_pitch_sum": 4., "anchor_pitch_count": 2,
        "anchor_duration_sum": 2., "anchor_duration_count": 2,
        "anchor_family_sum": 1., "anchor_family_count": 2,
        "background_pitch_sum": 12., "background_pitch_count": 6,
        "background_duration_sum": 6., "background_duration_count": 6,
        "background_family_sum": 3., "background_family_count": 6,
        "chart_onsets": 3, "anchor_pitch_correct": 2,
        "count_absolute_error": 2, "pitch_tp": 3, "pitch_fp": 1, "pitch_fn": 3,
    }
    second = {
        "count_sum": 18., "count_count": 6,
        "anchor_pitch_sum": 12., "anchor_pitch_count": 3,
        "anchor_duration_sum": 3., "anchor_duration_count": 3,
        "anchor_family_sum": 4., "anchor_family_count": 3,
        "background_pitch_sum": 20., "background_pitch_count": 4,
        "background_duration_sum": 8., "background_duration_count": 4,
        "background_family_sum": 7., "background_family_count": 4,
        "chart_onsets": 4, "anchor_pitch_correct": 0,
        "count_absolute_error": 10, "pitch_tp": 1, "pitch_fp": 0, "pitch_fn": 3,
    }
    return {"song_a": first, "song_b": second}


def test_numeric_golden_reaggregation_uses_pooled_counts():
    result = metric_values(summed_stats(song_statistics()))
    # Pooled TP=4, FP=1, FN=6 gives 8/15, not mean song F1 (0.5).
    assert result["background_pitch_onset_f1"] == pytest.approx(8 / 15)
    assert result["background_pitch_onset_f1"] != pytest.approx(.5)
    # Component NLLs are 2.6, 3.2, 1, 1, 3.2, 1.4, 1.
    assert result["weighted_nll"] == pytest.approx(10.32)
    assert result["anchor_pitch_accuracy"] == pytest.approx(2 / 5)
    assert result["background_count_mae"] == pytest.approx(12 / 10)


def test_identical_seed_paired_models_have_exact_zero_difference_and_interval():
    replicates = []
    for seed_number in range(3):
        songs = song_statistics()
        for row in songs.values():
            row["pitch_tp"] += seed_number
            row["pitch_fn"] -= seed_number
        replicates.append(songs)
    result = paired_bootstrap(
        {"a": replicates, "b": deepcopy(replicates)},
        [{"name": "a_minus_b", "left": "a", "right": "b"}])
    for metric in METRICS:
        values = result["contrasts"][0]["metrics"][metric]
        assert values["mean_difference"] == 0
        assert values["song_bootstrap_ci95"] == [0, 0]
        assert values["seed_difference_sample_sd"] == 0
    assert result["draws"] == 2000


def test_bootstrap_recomputes_nonlinear_f1_and_reuses_fixed_reference():
    left = song_statistics()
    right = deepcopy(left)
    for row in right.values():
        row["pitch_tp"] = 0
        row["pitch_fp"] = 0
        row["pitch_fn"] = row["background_pitch_count"]
    result = paired_bootstrap(
        {"a": [left, deepcopy(left), deepcopy(left)], "b": [right]},
        [{"name": "a_minus_b", "left": "a", "right": "b"}])
    values = result["contrasts"][0]["metrics"]["background_pitch_onset_f1"]
    assert values["mean_difference"] == pytest.approx(8 / 15)
    # The two-song bootstrap has F1 values .4, 8/15 and .6.
    assert values["song_bootstrap_ci95"] == pytest.approx([.4, .6])
    assert values["seed_pair_differences"] == pytest.approx([8 / 15] * 3)
    repeated = paired_bootstrap(
        {"a": [left] * 3, "b": [right]},
        [{"name": "a_minus_b", "left": "a", "right": "b"}])
    assert repeated["sample_indices_sha256"] == result["sample_indices_sha256"]


@pytest.mark.parametrize("problem", ["songs", "denominator", "multiplicity", "nonfinite", "missing"])
def test_matched_targets_are_required(problem):
    first = song_statistics()
    second = deepcopy(first)
    if problem == "songs":
        second.pop("song_b")
    elif problem == "denominator":
        second["song_b"]["count_count"] += 1
    elif problem == "multiplicity":
        second["song_b"]["pitch_fn"] += 1
    elif problem == "nonfinite":
        second["song_b"]["count_sum"] = float("nan")
    else:
        second["song_b"].pop("anchor_pitch_correct")
    with pytest.raises(ValueError):
        validate_matched_song_statistics({"a": [first], "b": [second]})


def test_expected_song_count_is_checked():
    assert validate_matched_song_statistics({"a": [song_statistics()]}, 2) == ["song_a", "song_b"]
    with pytest.raises(ValueError, match="Expected 74 songs"):
        validate_matched_song_statistics({"a": [song_statistics()]}, 74)


def test_empty_metric_denominators_are_defined():
    totals = {name: 0 for name in summed_stats(song_statistics())}
    result = metric_values(totals)
    assert all(value == 0 for value in result.values())


def test_freeze_never_opens_evaluation_reports_and_detects_changes(tmp_path):
    # These invalid files must not be parsed while freezing an analysis plan.
    (tmp_path / "test.json").write_text("unreadable evaluation content", encoding="utf-8")
    nested = tmp_path / "chart_structure_seed20261211"
    nested.mkdir()
    (nested / "test.json").write_text("unreadable evaluation content", encoding="utf-8")
    first = freeze_protocol(tmp_path)
    assert freeze_protocol(tmp_path) == first
    assert verify_protocol(tmp_path) == first
    assert first["bootstrap"]["draws"] == 2000
    assert first["bootstrap"]["seed"] == 20261211
    assert str(tmp_path) not in json.dumps(first)
    saved = deepcopy(first)
    saved["bootstrap"]["draws"] = 50
    (tmp_path / "analysis_protocol.json").write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(ValueError, match="changed after freezing"):
        verify_protocol(tmp_path)


def test_summary_reads_matched_reports_and_writes_portable_outputs(tmp_path):
    freeze_protocol(tmp_path)
    selection = tmp_path / "selected_before_test.json"
    selection.write_text("{}", encoding="utf-8")
    songs = {f"song_{index:02d}": deepcopy(song_statistics()["song_a"]) for index in range(77)}
    # Each identical song has F1=.6, weighted NLL=6.9, accuracy=1 and MAE=.5.
    metrics = {"per_song": songs, "background_pitch_onset": {"f1": .6}, "loss": 6.9,
               "attribute_accuracy_given_reference_presence": {"anchor": {"pitch": 1.}},
               "background_count_mae": .5}
    files = [(f"empirical_verified/{mode}_val.json", None) for mode in ("unconditional", "chart_structure", "chart_structure_calibrated")]
    files += [(f"{variant}_seed{seed}/val.json", seed) for variant in ("chart_structure", "music_history") for seed in SEEDS]
    for name, seed in files:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({"split": "val", "seed": seed, "dataset_sha256": "a" * 64,
                                    "selection_sha256": sha256(selection), "metrics": metrics}), encoding="utf-8")
    result = summarize(tmp_path, "val")
    assert result["songs"] == 77
    assert result["target_identity_verified"] is True
    assert len(result["rows"]) == 5
    assert len(result["bootstrap"]["contrasts"]) == 3
    for row in result["rows"]:
        assert row["metrics"]["background_pitch_onset_f1"]["mean"] == pytest.approx(.6)
        assert row["metrics"]["weighted_nll"]["mean"] == pytest.approx(6.9)
        assert row["metrics"]["background_pitch_onset_f1"]["sample_sd"] == (0. if row["replicates"] == 3 else None)
    assert (tmp_path / "analysis/val_comparison.json").is_file()
    markdown = (tmp_path / "analysis/val_comparison.md").read_text(encoding="utf-8")
    assert "60.00 ± 0.00" in markdown
    assert ";" not in markdown
    assert str(tmp_path) not in json.dumps(result)
