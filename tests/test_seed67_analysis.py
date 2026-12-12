from copy import deepcopy
from pathlib import Path
import tempfile

import pytest

from infinite_chart import seed67_analysis as analysis


@pytest.fixture
def workspace():
    base = Path(__file__).resolve().parents[1] / "artifacts/test_tmp"
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as folder:
        yield Path(folder)


def chart(seed, value):
    return {"model": "chart", "seed": seed, "split": "val", "dataset_sha256": "fixed",
            "metrics": {"loss": 2., "mask_nll": 1., "duration_nll": 2., "song_macro_loss": 2.,
                        "mask_accuracy": value, "onset_precision": value, "onset_recall": value,
                        "onset_f1": value, "duration_accuracy_given_target_onset": .8,
                        "steps": 100, "note_onsets": 50, "songs": 2, "seconds": 1.,
                        "scope": "teacher-forced", "duration_conditioning": "reference mask", "limited_batches": None}}


def song_stats():
    return {
        "a": {"count_sum": 8., "count_count": 4, "anchor_pitch_sum": 4., "anchor_pitch_count": 2,
              "anchor_duration_sum": 2., "anchor_duration_count": 2, "anchor_family_sum": 1., "anchor_family_count": 2,
              "background_pitch_sum": 12., "background_pitch_count": 6, "background_duration_sum": 6., "background_duration_count": 6,
              "background_family_sum": 3., "background_family_count": 6, "chart_onsets": 3, "anchor_pitch_correct": 2,
              "count_absolute_error": 2, "pitch_tp": 3, "pitch_fp": 1, "pitch_fn": 3},
        "b": {"count_sum": 18., "count_count": 6, "anchor_pitch_sum": 12., "anchor_pitch_count": 3,
              "anchor_duration_sum": 3., "anchor_duration_count": 3, "anchor_family_sum": 4., "anchor_family_count": 3,
              "background_pitch_sum": 20., "background_pitch_count": 4, "background_duration_sum": 8., "background_duration_count": 4,
              "background_family_sum": 7., "background_family_count": 4, "chart_onsets": 4, "anchor_pitch_correct": 0,
              "count_absolute_error": 10, "pitch_tp": 1, "pitch_fp": 0, "pitch_fn": 3},
    }


def music(seed):
    songs = song_stats()
    if seed == 114514:
        songs["a"].update(pitch_tp=2, pitch_fp=0, pitch_fn=4)
        songs["b"].update(pitch_tp=2, pitch_fp=2, pitch_fn=2)
        f1 = .5
    elif seed == 1919810:
        songs["a"].update(pitch_tp=1, pitch_fp=1, pitch_fn=5)
        songs["b"].update(pitch_tp=2, pitch_fp=1, pitch_fn=2)
        f1 = .4
    else:
        f1 = 8 / 15
    return {"seed": seed, "split": "val", "dataset_sha256": "fixed", "metrics": {
        "per_song": songs, "loss": 10.32, "background_pitch_onset": {"f1": f1},
        "attribute_accuracy_given_reference_presence": {"anchor": {"pitch": .4}},
        "background_count_mae": 1.2, "limited_batches": None}}


def comparisons():
    return {condition: [music(seed) for seed in analysis.SEEDS] if condition in analysis.ROW_MODEL else [music(None)]
            for condition in analysis.PRIMARY_ROWS}


def test_requested_seeds_are_sorted_into_fixed_equal_weight_order():
    reports = [chart(seed, score) for seed, score in zip(analysis.SEEDS, (.2, .5, .8))]
    result = analysis.aggregate_generator("chart", reports[::-1])
    assert result["seeds"] == [67, 114514, 1919810]
    values = result["metrics"]["onset_f1"]
    assert values["mean"] == pytest.approx(.5)
    assert values["sample_sd"] == pytest.approx(.3)
    assert values["replicate_values"] == [.2, .5, .8]
    assert "steps" not in result["metrics"]


@pytest.mark.parametrize("seeds", [(20261211, 114514, 1919810), (67, 67, 1919810), (67, 114514)])
def test_old_or_missing_or_duplicate_seed_is_refused(seeds):
    with pytest.raises(ValueError, match="each requested seed"):
        analysis.aggregate_generator("chart", [chart(seed, .5) for seed in seeds])


def test_generator_denominator_change_is_refused():
    reports = [chart(seed, .5) for seed in analysis.SEEDS]
    reports[-1]["metrics"]["note_onsets"] = 51
    with pytest.raises(ValueError, match="target counts"):
        analysis.aggregate_generator("chart", reports)


def test_comparison_golden_means_and_seed_pairing():
    reports = comparisons()
    reports["lstm_structure"].reverse()
    result = analysis.aggregate_comparison(reports, expected_songs=2)
    row = next(x for x in result["rows"] if x["condition"] == "neural_structure")
    # Values 8/15, 1/2 and 2/5 have mean43/90 and sample variance13/2700.
    assert row["metrics"]["background_pitch_onset_f1"]["mean"] == pytest.approx(43 / 90)
    assert row["metrics"]["background_pitch_onset_f1"]["sample_sd"] == pytest.approx((13 / 2700) ** .5)
    assert row["metrics"]["weighted_nll"]["mean"] == pytest.approx(10.32)
    assert row["metrics"]["background_pitch_onset_f1"]["replicate_values"] == pytest.approx([8 / 15, .5, .4])
    for contrast in result["bootstrap"]["contrasts"][:2]:
        for metric in analysis.METRICS:
            item = contrast["metrics"][metric]
            assert item["mean_difference"] == 0.
            assert item["seed_difference_sample_sd"] == 0.
            assert item["song_bootstrap_ci95"] == [0., 0.]
    empirical = next(x for x in result["rows"] if x["condition"] == "empirical_structure")
    assert empirical["metrics"]["background_pitch_onset_f1"]["song_bootstrap_ci95"] == pytest.approx([.4, .6])


def test_comparison_old_seed_is_not_silently_relabelled():
    reports = comparisons()
    reports["neural_structure"][0]["seed"] = 20261211
    with pytest.raises(ValueError, match="requested seed pairing"):
        analysis.aggregate_comparison(reports)


@pytest.mark.parametrize("change", ["dataset", "split", "song", "target"])
def test_matched_comparison_identity_changes_are_refused(change):
    reports = comparisons()
    item = reports["lstm_structure"][0]
    if change == "dataset":
        item["dataset_sha256"] = "different"
    elif change == "split":
        item["split"] = "test"
    elif change == "song":
        item["metrics"]["per_song"]["c"] = item["metrics"]["per_song"].pop("b")
    else:
        item["metrics"]["per_song"]["a"]["chart_onsets"] += 1
    with pytest.raises(ValueError):
        analysis.aggregate_comparison(reports)


def test_freeze_refuses_existing_new_test_before_reading_references(workspace, monkeypatch):
    path = workspace / "chart_seed67/test.json"
    path.parent.mkdir()
    path.write_text("{}")
    monkeypatch.setattr(analysis, "protocol_body", lambda *_: pytest.fail("No reference access expected"))
    with pytest.raises(ValueError, match="before analysis freeze"):
        analysis.freeze_protocol(workspace)


def test_freeze_preserves_prior_hashes_and_refuses_changed_sources(workspace, monkeypatch):
    body = {"seeds": list(analysis.SEEDS), "source_sha256": {"module": "old"}}
    monkeypatch.setattr(analysis, "protocol_body", lambda *_: deepcopy(body))
    analysis.freeze_protocol(workspace)
    analysis.verify_protocol(workspace)
    body["source_sha256"]["module"] = "changed"
    with pytest.raises(ValueError, match="Frozen analysis"):
        analysis.verify_protocol(workspace)


def test_test_summary_requires_explicit_authorization_before_access(workspace, monkeypatch):
    monkeypatch.setattr(analysis, "verify_protocol", lambda *_: pytest.fail("No access before authorization"))
    with pytest.raises(ValueError, match="allow-test"):
        analysis.summarize(workspace, "test")


def test_comparison_markdown_reports_seed_sd_without_ci_cells():
    result = {"split": "val", **analysis.aggregate_comparison(comparisons(), expected_songs=2)}
    text = analysis.comparison_markdown(result)
    assert "47.778 ± 6.939" in text
    assert ";" not in text
    assert "seed-67 outcomes" in text
    assert not any("[" in line for line in text.splitlines() if line.startswith("|"))
