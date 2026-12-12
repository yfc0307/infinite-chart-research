"""Recurrent baseline capacity, shared interfaces and causal isolation."""
from dataclasses import asdict
import json
from pathlib import Path
import tempfile

import pytest
import torch
from torch import nn

from infinite_chart.conditioning_comparison import (TRAINING_SETTINGS, evaluate_comparison,
                                                    explicit_input_batch)
from infinite_chart.lstm_music_comparison import (MusicLSTM, evaluate_suite, freeze_protocol,
                                                 load_lstm_checkpoint, parameter_match,
                                                 verify_protocol)
from infinite_chart.music_model import MusicModelConfig, MusicTransformer
from infinite_chart.train_music import evaluate


@pytest.fixture(autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def config():
    return MusicModelConfig(d_model=24, n_layers=3, n_heads=4, feedforward=48,
                            dropout=0., context_steps=8)


def batch():
    size, length = 2, 8
    result = {"chart_masks": torch.ones(size, length, dtype=torch.long),
              "chart_durations": torch.zeros(size, length, 4, dtype=torch.long),
              "chart_roles": torch.zeros(size, length, 4, dtype=torch.long),
              "phase": torch.arange(length)[None].expand(size, -1),
              "bpm": torch.full((size, length), 150.),
              "anchors": torch.zeros(size, length, 4, 3, dtype=torch.long),
              "anchor_valid": torch.zeros(size, length, 4, dtype=torch.bool),
              "background": torch.zeros(size, length, 12, 3, dtype=torch.long),
              "background_count": torch.ones(size, length, dtype=torch.long),
              "valid": torch.ones(size, length, dtype=torch.bool), "song_id": ["a", "b"]}
    result["chart_roles"][..., 0] = 6
    result["anchors"][..., 0, :] = torch.tensor([60, 2, 0])
    result["anchor_valid"][..., 0] = True
    result["background"][..., 0, :] = torch.tensor([48, 4, 4])
    for name in ("anchors", "anchor_valid", "background", "background_count"):
        result["previous_" + name] = torch.zeros_like(result[name])
        result["previous_" + name][:, 1:] = result[name][:, :-1]
    return result


def model():
    torch.manual_seed(17)
    return MusicLSTM(config(), hidden_size=23).eval()


def test_parameter_match_is_closest_and_removes_transformer_parameters():
    match = parameter_match()
    assert match["chosen"] == {"hidden_size": 142, "parameters": 648815, "absolute_difference": 1568}
    assert match["reference_parameters"] == 647247
    assert all(row["absolute_difference"] >= 1568 for row in match["neighbors"])
    lstm = MusicLSTM()
    assert sum(p.numel() for p in lstm.parameters()) == 648815
    assert not any(isinstance(module, nn.TransformerEncoderLayer) for module in lstm.modules())
    assert lstm.layers[0].recurrent.num_layers == 3
    assert not lstm.layers[0].recurrent.bidirectional
    assert lstm.layers[0].recurrent.dropout == .1


def test_shared_stem_and_decoder_weights_and_outputs_match():
    torch.manual_seed(20261211)
    transformer = MusicTransformer(config()).eval()
    torch.manual_seed(20261211)
    lstm = MusicLSTM(config(), 23).eval()
    original = transformer.state_dict()
    replacement = lstm.state_dict()
    for key, value in original.items():
        if not key.startswith("layers."):
            torch.testing.assert_close(value, replacement[key], rtol=0, atol=0)
    data = explicit_input_batch(batch(), "chart_structure")
    captured = {}
    first = transformer.layers[0].register_forward_pre_hook(lambda module, args: captured.update(transformer=args[0].detach()))
    second = lstm.layers[0].register_forward_pre_hook(lambda module, args: captured.update(lstm=args[0].detach()))
    with torch.no_grad():
        transformer.encode(data)
        lstm.encode(data)
        hidden = torch.randn(2, 8, 24)
        a = transformer.decode(hidden, data["background_count"])
        b = lstm.decode(hidden, data["background_count"])
    first.remove()
    second.remove()
    torch.testing.assert_close(captured["transformer"], captured["lstm"], rtol=0, atol=0)
    for name in a:
        torch.testing.assert_close(a[name], b[name], rtol=0, atol=0)


def test_future_changes_do_not_change_causal_prefix():
    network, original = model(), batch()
    changed = {key: value.clone() if isinstance(value, torch.Tensor) else value for key, value in original.items()}
    changed["chart_masks"][:, 5:] = 15
    changed["chart_durations"][:, 5:] = 8
    changed["previous_background"][:, 5:, :, 0] = 100
    changed["previous_background_count"][:, 5:] = 12
    with torch.no_grad():
        a = network(explicit_input_batch(original, "chart_structure"))
        b = network(explicit_input_batch(changed, "chart_structure"))
    for name in a:
        torch.testing.assert_close(a[name][:, :5], b[name][:, :5], rtol=0, atol=1e-6)
    assert not torch.equal(a["background_pitch"][:, 5:], b["background_pitch"][:, 5:])


def test_padding_cannot_change_valid_predictions_or_metrics():
    network, original = model(), batch()
    original["valid"][:, 5:] = False
    changed = {key: value.clone() if isinstance(value, torch.Tensor) else value for key, value in original.items()}
    changed["chart_masks"][:, 5:] = 15
    changed["chart_durations"][:, 5:] = 8
    changed["previous_anchors"][:, 5:, :, 0] = 100
    a = evaluate_comparison(network, [original], torch.device("cpu"))
    b = evaluate_comparison(network, [changed], torch.device("cpu"))
    assert a["sufficient_stats"] == b["sufficient_stats"]
    assert a["steps"] == 10


def test_roles_are_ignored_and_state_is_reset_each_window():
    network, original = model(), batch()
    changed = dict(original, chart_roles=torch.full_like(original["chart_roles"], 7))
    with torch.no_grad():
        first = network(explicit_input_batch(original, "chart_structure"))
        network(explicit_input_batch(dict(original, chart_masks=original["chart_masks"] * 15), "chart_structure"))
        repeated = network(explicit_input_batch(changed, "chart_structure"))
    for name in first:
        torch.testing.assert_close(first[name], repeated[name], rtol=0, atol=0)


def test_evaluator_matches_original_formulas_and_checkpoint_reload():
    network, original = model(), batch()
    expected = evaluate(network, [explicit_input_batch(original, "chart_structure")], torch.device("cpu"))
    actual = evaluate_comparison(network, [original], torch.device("cpu"))
    assert actual["loss"] == pytest.approx(expected["loss"], abs=2e-6)
    assert actual["background_pitch_onset"] == expected["background_pitch_onset"]
    assert actual["attribute_accuracy_given_reference_presence"] == expected["attribute_accuracy_given_reference_presence"]
    root = Path(__file__).resolve().parents[1] / "artifacts/test_tmp"
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        checkpoint = Path(temp) / "lstm.pt"
        torch.save({"model_kind": "chart_structure_music_lstm", "hidden_size": 23,
                    "model_config": asdict(network.config), "model_state": network.state_dict()}, checkpoint)
        loaded, _ = load_lstm_checkpoint(checkpoint)
        metrics = evaluate_comparison(loaded, [original], torch.device("cpu"))
        assert metrics["sufficient_stats"] == actual["sufficient_stats"]


def test_protocol_snapshots_detect_changes():
    root = Path(__file__).resolve().parents[1] / "artifacts/test_tmp"
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        path = Path(temp)
        data, reference, output = path / "data", path / "reference", path / "output"
        data.mkdir()
        reference.mkdir()
        (data / "dataset.json").write_text("{}", encoding="utf-8")
        from infinite_chart.chart_model import file_sha256
        old = {"dataset_sha256": file_sha256(data / "dataset.json"),
               "training": TRAINING_SETTINGS, "model_config": asdict(MusicModelConfig())}
        (reference / "protocol.json").write_text(json.dumps(old), encoding="utf-8")
        freeze_protocol(output, data, reference)
        verify_protocol(output, data)
        (output / "source_snapshot/lstm_music_comparison.py").write_text("changed", encoding="utf-8")
        with pytest.raises(ValueError, match="snapshot changed"):
            verify_protocol(output, data)


def test_test_partition_requires_explicit_gate_before_loading_data():
    with pytest.raises(ValueError, match="requires --allow-test"):
        evaluate_suite(root=Path("does_not_exist"), data=Path("does_not_exist"), split="test")
