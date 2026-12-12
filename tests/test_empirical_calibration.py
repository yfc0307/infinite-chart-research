import torch

from infinite_chart.calibrate_empirical_music import CalibratedEmpirical
from infinite_chart.empirical_music import collect_counts, smooth_counts
from test_empirical_music import fixture_data, batch_from


def test_zero_bias_reproduces_original_probabilities():
    from infinite_chart.empirical_music import EmpiricalMusic
    data = fixture_data()
    tables = smooth_counts(collect_counts(data), 10)
    batch = batch_from(data)
    original = EmpiricalMusic("chart_structure", tables)(batch)
    calibrated = CalibratedEmpirical(tables, 0)(batch)
    for key in original:
        torch.testing.assert_close(original[key], calibrated[key], rtol=0, atol=0)


def test_calibration_changes_count_odds_without_changing_fixed_count_attributes():
    data = fixture_data()
    tables = smooth_counts(collect_counts(data), 10)
    batch = batch_from(data)
    zero = CalibratedEmpirical(tables, 0)(batch, counts=batch["background_count"])
    calibrated = CalibratedEmpirical(tables, 2)(batch, counts=batch["background_count"])
    before = zero["background_count"].softmax(-1)
    after = calibrated["background_count"].softmax(-1)
    torch.testing.assert_close((after[..., 1] / after[..., 0]) / (before[..., 1] / before[..., 0]),
                               torch.full_like(before[..., 0], torch.exp(torch.tensor(2.)).item()))
    for key in zero:
        if key != "background_count":
            torch.testing.assert_close(zero[key], calibrated[key], rtol=0, atol=0)
