import copy
import json
from pathlib import Path
import tempfile

import pytest

from infinite_chart import generator_seed_analysis as analysis


@pytest.fixture
def local_tmp():
    base = Path(__file__).resolve().parents[1] / "artifacts" / "test_tmp"
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as folder:
        yield Path(folder)


def chart_report(seed, score=.5):
    return {"model": "chart", "seed": seed, "split": "test", "dataset_sha256": "fixed",
            "metrics": {"loss": 2., "mask_nll": 1., "duration_nll": 2., "song_macro_loss": 2.1,
                        "mask_accuracy": score, "onset_precision": score, "onset_recall": score,
                        "onset_f1": score, "duration_accuracy_given_target_onset": .75,
                        "steps": 100, "note_onsets": 50, "songs": 3, "seconds": 1.,
                        "scope": "chart prediction", "duration_conditioning": "reference mask",
                        "limited_batches": None}}


def music_report(seed):
    components = {key: 1. for key in analysis.LOSS_WEIGHTS}
    scores = {"precision": .5, "recall": .5, "f1": .5,
              "true_positive": 10, "false_positive": 10, "false_negative": 10}
    return {"model": "music", "seed": seed, "split": "test", "dataset_sha256": "fixed",
            "metrics": {"loss": 4.2, "components_nll": components, "song_macro_loss": 4.2,
                        "background_count_accuracy": .5, "background_count_mae": 1.,
                        "background_presence": copy.deepcopy(scores), "background_pitch_onset": scores,
                        "steps": 100, "songs": 3, "anchor_labels": 30, "chart_onsets": 40,
                        "anchor_label_coverage": .75, "background_labels": 20, "predicted_background_notes": 20,
                        "component_counts": {key: 100 if key == "count" else 30 if key.startswith("anchor") else 20 for key in components},
                        "attribute_accuracy_given_reference_presence": {group: {key: .5 for key in ("pitch", "duration", "family")} for group in ("anchor", "background")},
                        "duration_mae_steps_given_reference_presence": {"anchor": .5, "background": .5},
                        "seconds": 1., "limited_batches": None,
                        **{key: key for key in analysis.SCOPE_KEYS["music"] if key != "limited_batches"}}}


def test_independent_three_seed_mean_and_sample_sd():
    # Hand-computed values: mean=0.5, sample variance=(.09+0+.09)/2=.09.
    reports = [chart_report(seed, value) for seed, value in zip(analysis.SEEDS, (.2, .5, .8))]
    result = analysis.aggregate_reports("chart", reports[::-1])
    assert result["metrics"]["onset_f1"]["mean"] == pytest.approx(.5)
    assert result["metrics"]["onset_f1"]["sample_sd"] == pytest.approx(.3)
    assert result["metrics"]["onset_f1"]["replicate_values"] == [.2, .5, .8]
    assert "steps" not in result["metrics"]
    assert result["targets"]["note_onsets"] == 50


def test_all_nested_music_metrics_are_retained_without_averaging_denominators():
    result = analysis.aggregate_reports("music", [music_report(seed) for seed in analysis.SEEDS])
    assert result["metrics"]["components_nll.anchor_pitch"]["mean"] == 1.
    assert result["metrics"]["attribute_accuracy_given_reference_presence.anchor.pitch"]["sample_sd"] == 0.
    assert "component_counts.count" not in result["metrics"]
    assert result["targets"]["component_counts"]["background_pitch"] == 20


@pytest.mark.parametrize("field,value", [("note_onsets", 51), ("songs", 4), ("limited_batches", 1), ("duration_conditioning", "predicted mask")])
def test_target_and_scope_mismatches_are_refused(field, value):
    reports = [chart_report(seed) for seed in analysis.SEEDS]
    reports[-1]["metrics"][field] = value
    with pytest.raises(ValueError):
        analysis.aggregate_reports("chart", reports)


@pytest.mark.parametrize("kind", ["duplicate_seed", "missing_seed", "different_dataset", "different_split", "invalid_f1", "invalid_loss", "nonfinite"])
def test_invalid_aggregation_is_refused(kind):
    reports = [chart_report(seed) for seed in analysis.SEEDS]
    if kind == "duplicate_seed":
        reports[-1]["seed"] = analysis.SEEDS[0]
    elif kind == "missing_seed":
        reports.pop()
    elif kind == "different_dataset":
        reports[-1]["dataset_sha256"] = "changed"
    elif kind == "different_split":
        reports[-1]["split"] = "val"
    elif kind == "invalid_f1":
        reports[-1]["metrics"]["onset_f1"] = .9
    elif kind == "invalid_loss":
        reports[-1]["metrics"]["loss"] = 99.
    else:
        reports[-1]["metrics"]["mask_accuracy"] = float("nan")
    with pytest.raises(ValueError):
        analysis.aggregate_reports("chart", reports)


def test_music_detection_counts_are_recomputed():
    report = music_report(analysis.SEEDS[0])
    report["metrics"]["background_pitch_onset"]["true_positive"] = 11
    with pytest.raises(ValueError, match="inconsistent"):
        analysis.check_metric_consistency("music", report["metrics"])


def test_analysis_freeze_refuses_new_test_before_loading_references(local_tmp, monkeypatch):
    output = local_tmp / "chart_seed114514" / "test.json"
    output.parent.mkdir()
    output.write_text("{}")
    monkeypatch.setattr(analysis, "protocol_body", lambda *_: pytest.fail("Must reject before reference access"))
    with pytest.raises(ValueError, match="before analysis freeze"):
        analysis.freeze(local_tmp)


def test_protocol_verification_detects_source_change(local_tmp, monkeypatch):
    body = {"source_hashes": {"analysis.py": "old"}, "seeds": list(analysis.SEEDS)}
    monkeypatch.setattr(analysis, "protocol_body", lambda *_: copy.deepcopy(body))
    analysis.freeze(local_tmp)
    analysis.verify_protocol(local_tmp)
    body["source_hashes"]["analysis.py"] = "new"
    with pytest.raises(ValueError, match="identity changed"):
        analysis.verify_protocol(local_tmp)


def test_freeze_does_not_require_or_open_new_test_reports(local_tmp, monkeypatch):
    monkeypatch.setattr(analysis, "protocol_body", lambda *_: {"seeds": list(analysis.SEEDS)})
    frozen = analysis.freeze(local_tmp)
    assert frozen["seeds"] == list(analysis.SEEDS)
    assert set(local_tmp.iterdir()) == {local_tmp / "analysis_protocol.json"}
