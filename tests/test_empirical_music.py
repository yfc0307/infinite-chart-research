from types import SimpleNamespace

import numpy as np
import pytest
import torch

from infinite_chart.empirical_music import EmpiricalMusic, collect_counts, smooth_counts


def fixture_data():
    anchors = np.zeros((4, 4, 3), dtype=np.int64)
    anchors[:, 0] = [[36, 1, 16], [60, 2, 0], [36, 1, 16], [64, 2, 0]]
    background = np.zeros((4, 12, 3), dtype=np.int64)
    background[0, 0] = [48, 1, 4]
    background[2, :2] = [[50, 1, 4], [72, 2, 0]]
    segment = {"phase": np.array([0, 4, 0, 4]), "chart_masks": np.ones(4, dtype=np.int64),
               "chart_durations": np.zeros((4, 4), dtype=np.int64),
               "chart_roles": np.array([[1, 0, 0, 0], [6, 0, 0, 0], [1, 0, 0, 0], [6, 0, 0, 0]]),
               "anchor_valid": np.array([[True, False, False, False]] * 4),
               "anchors": anchors, "background": background,
               "background_count": np.array([1, 0, 2, 0])}
    return SimpleNamespace(split="train", segments=[segment])


def batch_from(data):
    return {key: torch.from_numpy(value)[None] for key, value in data.segments[0].items()}


def test_fit_counts_labels_once_and_rejects_held_out_fitting():
    data = fixture_data()
    counts = collect_counts(data)
    assert (counts["frames"], counts["anchor_labels"], counts["background_labels"]) == (4, 4, 3)
    assert counts["heads"]["anchor_pitch"]["global"][0, 36] == 2
    assert counts["heads"]["anchor_pitch"]["global"].sum() == 4
    assert counts["heads"]["background_pitch"]["global"].sum() == 3
    assert counts["heads"]["count"]["global"].tolist() == [[2, 1, 1] + [0] * 10]
    data.split = "val"
    with pytest.raises(ValueError, match="training data"):
        collect_counts(data)


@pytest.mark.parametrize("mode", ["unconditional", "chart_structure", "historical_roles"])
def test_all_contexts_have_finite_normalized_probabilities(mode):
    tables = smooth_counts(collect_counts(fixture_data(), mode), 10)
    for values in tables.values():
        assert np.isfinite(values).all()
        np.testing.assert_allclose(np.exp(values).sum(-1), 1, atol=2e-6)


def test_structure_predictor_never_uses_target_roles_or_previous_music():
    data = fixture_data()
    model = EmpiricalMusic("chart_structure", smooth_counts(collect_counts(data), 1))
    batch = batch_from(data)
    before = model(batch)
    changed = dict(batch, chart_roles=torch.full_like(batch["chart_roles"], 7),
                   previous_anchors=torch.randint(0, 128, (1, 4, 4, 3)))
    after = model(changed)
    for key in before:
        torch.testing.assert_close(before[key], after[key], atol=0, rtol=0)
    assert model(batch, counts=batch["background_count"])["anchor_pitch"].shape == (1, 4, 4, 128)


def test_count_conditioned_attributes_are_decoded_from_supplied_count():
    data = fixture_data()
    model = EmpiricalMusic("chart_structure", smooth_counts(collect_counts(data), 1))
    hidden = model.encode(batch_from(data))
    one = model.decode(hidden, counts=torch.ones((1, 4), dtype=torch.long))
    two = model.decode(hidden, counts=torch.full((1, 4), 2, dtype=torch.long))
    assert not torch.equal(one["background_pitch"], two["background_pitch"])
    torch.testing.assert_close(one["background_count"], two["background_count"])


def test_historical_role_prior_exposes_role_side_information():
    data = fixture_data()
    model = EmpiricalMusic("historical_roles", smooth_counts(collect_counts(data, "historical_roles"), 1))
    batch = batch_from(data)
    original = model(batch)["anchor_pitch"]
    changed_roles = batch["chart_roles"].clone()
    changed_roles[..., 0] = 6
    changed = model(dict(batch, chart_roles=changed_roles))["anchor_pitch"]
    assert original[0, 0, 0].argmax() == 36
    assert changed[0, 0, 0].argmax() != 36


def test_unconditional_prior_is_invariant_to_chart_and_phase():
    data = fixture_data()
    model = EmpiricalMusic("unconditional", smooth_counts(collect_counts(data, "unconditional"), 1))
    batch = batch_from(data)
    before = model(batch)
    after = model(dict(batch, phase=torch.full_like(batch["phase"], 15),
                       chart_masks=torch.full_like(batch["chart_masks"], 15),
                       chart_durations=torch.full_like(batch["chart_durations"], 8)))
    for key in before:
        torch.testing.assert_close(before[key], after[key], atol=0, rtol=0)
