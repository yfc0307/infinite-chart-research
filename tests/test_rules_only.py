"""Rules-only music has no hidden learned scores and keeps matched constraints."""
from copy import deepcopy
from unittest.mock import patch

import torch

from infinite_chart.compare_rules_only import RulesOnlyArranger, RulesOnlyPolicy, diagnostics, selected_metrics, summarize
from infinite_chart.core import Config, Generator, audit_bars
from infinite_chart.music_validation import chart_fingerprint, music_stream_audit


def test_rules_only_policy_uses_fixed_scores_without_loading_or_calling_music_weights():
    config = Config(bars_per_section=1)
    with patch("infinite_chart.learned_music.LearnedMusicPolicy", side_effect=AssertionError("No learned policy allowed")), \
            patch("torch.load", side_effect=AssertionError("No weights allowed")):
        policy = RulesOnlyPolicy(config)
        counts = []
        for step in range(64):
            values, hidden = policy.predict([{"phase": step % 16, "previous_anchors": [[127, 16, 16]] * 4}])
            probabilities = torch.softmax(values / .9, dim=-1)
            assert int((probabilities > 0).sum()) == 1
            counts.append(int(probabilities.argmax()))
            output = policy.decode(hidden, counts[-1])
            assert all(torch.count_nonzero(value) == 0 for value in output.values())
        assert [index for index, count in enumerate(counts) if count] == [35, 43]
        assert policy.steps == policy.decode_calls == 64
        assert not policy.is_trained and policy.provenance["checkpoint_sha256"] is None


def test_rules_only_shared_arrangement_preserves_chart_and_final_history():
    config = Config(seed=114514, bpm=280, difficulty=10, bars_per_section=2, hold_mode="ln_hybrid", game_mode="stamina")
    source = Generator(config).next_bars(18)
    original = deepcopy(source)
    first, second = RulesOnlyArranger(config), RulesOnlyArranger(config)
    state = torch.random.get_rng_state().clone()
    expected = [first.arrange_bar(bar) for bar in source]
    actual = [second.arrange_bar(bar) for bar in source[:3]]
    torch.rand(9)
    actual.extend(second.arrange_bar(bar) for bar in source[3:])
    assert actual == expected
    assert source == original
    assert audit_bars(actual, config)["status"] == "passed"
    assert music_stream_audit(actual, config, chart_fingerprint(original))["passed"]
    assert all(bar["music_diagnostics"]["backend"] == "rules_only_music" for bar in actual)
    assert all(bar["music_diagnostics"]["music_model_calls"] == 0 for bar in actual)
    assert first.provenance["learned_outputs"] == "None for the music component"
    assert not first.is_trained
    assert not torch.equal(state, torch.random.get_rng_state())  # Only the explicit torch.rand above changes it.
    isolated_state = torch.random.get_rng_state().clone()
    RulesOnlyArranger(config).arrange_bar(source[0])
    assert torch.equal(isolated_state, torch.random.get_rng_state())


def test_rules_only_count_rule_remains_chorus_in_stamina():
    policy = RulesOnlyPolicy(Config(bars_per_section=1, game_mode="stamina"))
    values = []
    for step in range(80):
        logits, _ = policy.predict([{"phase": step % 16}])
        values.append(int(logits.argmax()))
    assert sum(values[:32]) == 0
    assert sum(values[32:]) == 6


def test_descriptive_summary_keeps_boundary_checks_out_of_primary_means():
    config = Config(seed=19, bars_per_section=2)
    arranger = RulesOnlyArranger(config)
    bars = [arranger.arrange_bar(bar) for bar in Generator(config).next_bars(8)]
    values = selected_metrics(diagnostics(bars, config))
    rows = []
    for offset, primary in ((0., True), (2., True), (1000., False)):
        rows.append({"primary_comparison": primary, "arms": {
            "rules_only": {"metrics": {key: 1. for key in values}},
            "learned": {"metrics": {key: 1. + offset for key in values}}}})
    report = summarize(rows)
    for metric in report.values():
        assert metric["learned"]["mean"] == 2.
        assert metric["learned"]["n"] == 2
        assert metric["paired_learned_minus_rules"]["mean"] == 1.
