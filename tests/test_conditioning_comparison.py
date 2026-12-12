"""Matched conditioning isolation and additive evaluation accounting."""
from pathlib import Path
import tempfile

import pytest
import torch

from infinite_chart.conditioning_comparison import (
    evaluate_comparison, explicit_input_batch, freeze_protocol,
    metrics_from_sufficient_stats, sum_sufficient_stats, verify_protocol)
from infinite_chart.music_model import MusicModelConfig, MusicTransformer
from infinite_chart.train_music import evaluate


def batch():
    size, length = 2, 8
    item = {"chart_masks": torch.ones(size, length, dtype=torch.long),
            "chart_durations": torch.zeros(size, length, 4, dtype=torch.long),
            "chart_roles": torch.zeros(size, length, 4, dtype=torch.long),
            "phase": torch.arange(length)[None].expand(size, -1),
            "bpm": torch.full((size, length), 150.),
            "anchors": torch.zeros(size, length, 4, 3, dtype=torch.long),
            "anchor_valid": torch.zeros(size, length, 4, dtype=torch.bool),
            "background": torch.zeros(size, length, 12, 3, dtype=torch.long),
            "background_count": torch.full((size, length), 2, dtype=torch.long),
            "valid": torch.ones(size, length, dtype=torch.bool),
            "song_id": ["song_a", "song_b"]}
    item["chart_roles"][..., 0] = 6
    item["chart_durations"][..., 0] = 2
    item["anchors"][..., 0, :] = torch.tensor([60, 2, 0])
    item["anchor_valid"][..., 0] = True
    item["background"][..., 0, :] = torch.tensor([48, 4, 4])
    item["background"][..., 1, :] = torch.tensor([67, 2, 0])
    item["valid"][1, 5:] = False
    for name in ("anchors", "anchor_valid", "background", "background_count"):
        item["previous_" + name] = torch.zeros_like(item[name])
        item["previous_" + name][:, 1:] = item[name][:, :-1]
    return item


@pytest.fixture
def model():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(41)
    result = MusicTransformer(MusicModelConfig(d_model=24, n_layers=2, n_heads=4,
                                               feedforward=48, dropout=0., context_steps=8)).eval()
    yield result
    torch.set_num_threads(original)


def assert_metric_equal(first, second):
    for key in ("loss", "song_macro_loss", "background_count_accuracy", "background_count_mae",
                "anchor_label_coverage", "steps", "anchor_labels", "chart_onsets", "background_labels"):
        assert first[key] == pytest.approx(second[key], abs=2e-6)
    for key in ("background_presence", "background_pitch_onset", "component_counts"):
        assert first[key] == pytest.approx(second[key], abs=2e-6)
    for group in ("anchor", "background"):
        assert first["attribute_accuracy_given_reference_presence"][group] == pytest.approx(
            second["attribute_accuracy_given_reference_presence"][group])


def test_input_isolation_preserves_targets_and_previous_music():
    original = batch()
    for variant in ("chart_structure", "music_history"):
        masked = explicit_input_batch(original, variant)
        assert masked["chart_roles"].sum() == 0
        for name in ("anchors", "anchor_valid", "background", "background_count", "valid",
                     "previous_anchors", "previous_anchor_valid", "previous_background", "phase", "bpm"):
            assert masked[name] is original[name]
    structure = explicit_input_batch(original, "chart_structure")
    assert structure["chart_masks"] is original["chart_masks"]
    assert structure["chart_durations"] is original["chart_durations"]
    history = explicit_input_batch(original, "music_history")
    assert history["chart_masks"].sum() == history["chart_durations"].sum() == 0
    assert original["chart_roles"].sum() > 0
    assert original["chart_masks"].sum() > 0
    with pytest.raises(ValueError, match="Unknown comparison"):
        explicit_input_batch(original, "unknown")


def test_role_free_predictions_ignore_transcription_roles(model):
    original = batch()
    changed = dict(original, chart_roles=torch.full_like(original["chart_roles"], 7))
    with torch.no_grad():
        for variant in ("chart_structure", "music_history"):
            first = model(explicit_input_batch(original, variant))
            second = model(explicit_input_batch(changed, variant))
            for name in first:
                torch.testing.assert_close(first[name], second[name], rtol=0, atol=0)


def test_history_model_ignores_current_chart_but_structure_model_uses_it(model):
    original = batch()
    changed = dict(original, chart_masks=torch.full_like(original["chart_masks"], 15),
                   chart_durations=torch.full_like(original["chart_durations"], 8))
    with torch.no_grad():
        first = model(explicit_input_batch(original, "music_history"))
        second = model(explicit_input_batch(changed, "music_history"))
        for name in first:
            torch.testing.assert_close(first[name], second[name], rtol=0, atol=0)
        first = model(explicit_input_batch(original, "chart_structure"))
        second = model(explicit_input_batch(changed, "chart_structure"))
        assert not torch.equal(first["anchor_pitch"], second["anchor_pitch"])


@pytest.mark.parametrize("variant,zero_chart", [("historical_roles", False), ("music_history", True)])
def test_aggregate_metrics_match_historical_evaluator(model, variant, zero_chart):
    original = batch()
    expected = evaluate(model, [original], torch.device("cpu"), zero_chart=zero_chart)
    actual = evaluate_comparison(model, [original], torch.device("cpu"), variant=variant)
    assert_metric_equal(expected, actual)
    assert actual["chart_onsets"] == 13
    assert actual["anchor_labels"] == 13
    assert actual["background_labels"] == 26


def test_song_statistics_reconstruct_all_aggregate_counts_and_weighted_loss(model):
    original = batch()
    actual = evaluate_comparison(model, [original], torch.device("cpu"))
    totals = sum_sufficient_stats(actual["per_song"].values())
    assert totals == actual["sufficient_stats"]
    rebuilt = metrics_from_sufficient_stats(totals)
    for key in rebuilt:
        assert rebuilt[key] == actual[key]
    assert actual["per_song"]["song_a"]["count_count"] == 8
    assert actual["per_song"]["song_b"]["count_count"] == 5
    # Duplicating a song doubles sufficient counts but leaves its normalized loss unchanged.
    single = actual["per_song"]["song_a"]
    duplicated = sum_sufficient_stats([single, single])
    assert metrics_from_sufficient_stats(single)["loss"] == metrics_from_sufficient_stats(duplicated)["loss"]


def test_repeated_song_windows_are_merged(model):
    original = batch()
    original["song_id"] = ["same_song", "same_song"]
    actual = evaluate_comparison(model, [original], torch.device("cpu"))
    assert actual["songs"] == 1
    assert actual["per_song"]["same_song"]["count_count"] == 13
    assert actual["song_macro_loss"] == actual["loss"]


def test_protocol_is_immutable_and_detects_dataset_changes():
    base = Path(__file__).resolve().parents[1] / "artifacts/test_tmp"
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as temp:
        root = Path(temp)
        (root / "dataset.json").write_text("{}", encoding="utf-8")
        first = freeze_protocol(root, root / "comparison")
        second = freeze_protocol(root, root / "comparison")
        assert first == second
        verify_protocol(root, root / "comparison/protocol.json")
        (root / "dataset.json").write_text('{"changed": true}', encoding="utf-8")
        with pytest.raises(ValueError, match="dataset hashes"):
            verify_protocol(root, root / "comparison/protocol.json")
        with pytest.raises(ValueError, match="protocol differs"):
            freeze_protocol(root, root / "comparison")
