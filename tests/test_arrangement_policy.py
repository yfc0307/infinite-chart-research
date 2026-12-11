"""Observable timing, streaming and history contracts for phrase-guided decoding."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from infinite_chart.cli import main
from infinite_chart.core import Config, Generator, audit_bars
from infinite_chart.learned_music import LearnedArranger, LearnedMusicPolicy
from infinite_chart.music import DRUM_PITCHES
from infinite_chart.music_validation import chart_fingerprint, music_stream_audit


class RecordingMusicModel(nn.Module):
    """Offer long, dense accompaniment and retain inputs for an independent audit."""

    def __init__(self, capture=False):
        super().__init__()
        self.config = SimpleNamespace(context_steps=128)
        self.capture = capture
        self.inputs = []

    def encode(self, batch):
        if self.capture:
            self.inputs.append({key: value.clone() for key, value in batch.items()})
        return torch.zeros(1, batch["phase"].shape[1], 4)

    def count_head(self, hidden):
        values = torch.full((*hidden.shape[:2], 13), -40.)
        values[..., 4] = 40
        return values

    def decode(self, hidden, counts=None):
        result = {}
        for name, slots in (("anchor", 4), ("background", 12)):
            result[f"{name}_pitch"] = torch.linspace(-.5, .5, 128).expand(*hidden.shape[:2], slots, 128).clone()
            durations = torch.full((*hidden.shape[:2], slots, 16), -40.)
            durations[..., 15] = 40
            result[f"{name}_duration"] = durations
            families = torch.full((*hidden.shape[:2], slots, 17), -40.)
            for slot in range(slots):
                families[..., slot, (4, 11, 0, 16)[slot % 4]] = 40
            result[f"{name}_family"] = families
        return result


def make_policy(capture=False):
    return LearnedMusicPolicy(RecordingMusicModel(capture))


def guided(config, policy=None):
    return LearnedArranger(config, policy or make_policy(), arrangement_policy="phrase_guided")


@pytest.mark.parametrize("game_mode,bpm,difficulty", [
    ("normal", 80, 1), ("normal", 280, 10),
    ("stamina", 80, 10), ("stamina", 280, 1),
])
def test_guidance_preserves_chart_timing_through_sections_and_palette_changes(game_mode, bpm, difficulty):
    config = Config(seed=114514, bpm=bpm, difficulty=difficulty,
                    game_mode=game_mode, hold_mode="ln_hybrid", bars_per_section=2)
    source = Generator(config).next_bars(18)
    original = deepcopy(source)
    arranger = guided(config)
    bars = [arranger.arrange_bar(bar) for bar in source]
    assert source == original
    assert [bar["notes"] for bar in bars] == [bar["notes"] for bar in original]
    assert audit_bars(bars, config)["status"] == "passed"
    report = music_stream_audit(bars, config, chart_fingerprint(original))
    assert report["passed"], report
    assert report["maximum_anchor_onset_error_ms"] == 0
    assert report["hold_end_alignment_exact"]
    assert any(note["end_tick"] > note["tick"] for bar in source for note in bar["notes"])
    for bar in bars:
        allowed = {(bar["style"]["key_midi"] + degree) % 12 for degree in bar["style"]["scale"]}
        for event in bar["music"]:
            if event["role"] not in DRUM_PITCHES:
                assert event["pitch"] % 12 in allowed
    if game_mode == "stamina":
        assert all(bar["section"] == "chorus" for bar in bars[4:])


def test_model_history_contains_the_final_audible_events_after_guidance():
    config = Config(seed=17, difficulty=10, bars_per_section=2, hold_mode="ln_hybrid")
    policy = make_policy(capture=True)
    source = Generator(config).next_bars(12)
    arranger = guided(config, policy)
    bars = [arranger.arrange_bar(bar) for bar in source]
    by_tick = {}
    lane_by_id = {note["id"]: note["lane"] for bar in source for note in bar["notes"]}
    for bar in bars:
        for event in bar["music"]:
            by_tick.setdefault(event["tick"], []).append(event)
    assert len(policy.model.inputs) == 12 * 16
    for index, batch in enumerate(policy.model.inputs):
        prior = by_tick.get((index - 1) * config.ticks_per_step, [])
        anchors = [[0, 0, 0] for _ in range(4)]
        valid = [False] * 4
        background = []
        for event in prior:
            duration = (event["end_tick"] - event["tick"]) // config.ticks_per_step
            family = 16 if event["role"] in DRUM_PITCHES else event["program"] // 8
            row = [event["pitch"], duration, family]
            if event["backbone"]:
                lane = lane_by_id[event["chart_note_id"]]
                anchors[lane] = [row[0], min(16, duration), row[2]]
                valid[lane] = True
            else:
                background.append(row)
        background.sort(key=lambda row: (row[2], row[0], row[1]))
        assert batch["previous_anchors"][0, -1].tolist() == anchors
        assert batch["previous_anchor_valid"][0, -1].tolist() == valid
        assert int(batch["previous_background_count"][0, -1]) == len(background)
        assert batch["previous_background"][0, -1].tolist() == background + [[0, 0, 0]] * (12 - len(background))
        assert batch["phase"].shape[1] <= 128
        assert int(batch["phase"][0, 0]) == 0


def test_independent_sessions_and_refill_boundaries_do_not_change_music():
    config = Config(seed=1919810, bars_per_section=2)
    source = Generator(config).next_bars(18)
    policy = make_policy()
    shared_provenance = deepcopy(policy.provenance)
    first, second = guided(config, policy), guided(config, policy)
    unrelated = guided(Config(seed=71), policy)
    state = torch.random.get_rng_state().clone()
    expected = [first.arrange_bar(bar) for bar in source]
    assert torch.equal(torch.random.get_rng_state(), state)
    actual = []
    for start, end in ((0, 1), (1, 9), (9, 11), (11, 18)):
        unrelated.arrange_bar(Generator(unrelated.config).plan_bar(unrelated.next_bar_index) | {"notes": []})
        actual.extend(second.arrange_bar(bar) for bar in source[start:end])
    assert actual == expected
    assert policy.provenance == shared_provenance
    assert first.provenance is not policy.provenance
    assert first.provenance is not second.provenance
    first.provenance["model_config"]["context_steps"] = -1
    assert policy.provenance == shared_provenance
    assert second.provenance["model_config"] == shared_provenance["model_config"]


def test_background_onsets_do_not_retrigger_an_identical_sounding_voice():
    config = Config(seed=20261211, difficulty=10, bars_per_section=2, hold_mode="ln_hybrid")
    arranger = guided(config)
    bars = [arranger.arrange_bar(bar) for bar in Generator(config).next_bars(18)]
    all_events = sorted([event for bar in bars for event in bar["music"]],
                        key=lambda event: (event["tick"], not event["backbone"]))
    active = []
    checked = 0
    for event in all_events:
        active = [prior for prior in active if prior["end_tick"] > event["tick"]]
        if not event["backbone"]:
            identity = (event["pitch"], event["program"], event["role"] in DRUM_PITCHES)
            assert not any((prior["pitch"], prior["program"], prior["role"] in DRUM_PITCHES) == identity
                           for prior in active)
            checked += 1
        active.append(event)
    assert checked > 0


def test_guidance_preserves_a_hold_across_an_ordinary_bar_boundary():
    config = Config(seed=12, bpm=280)
    planner = Generator(config)
    source = [planner.plan_bar(index) | {"notes": []} for index in range(3)]
    source[0]["notes"] = [{"id": "cross-bar-lead", "tick": config.ticks_per_bar - config.ticks_per_step,
                            "end_tick": config.ticks_per_bar + 4 * config.ticks_per_step,
                            "lane": 0, "role": "lead", "velocity": 90}]
    original = deepcopy(source)
    arranger = guided(config)
    bars = [arranger.arrange_bar(bar) for bar in source]
    assert source == original
    report = music_stream_audit(bars, config, chart_fingerprint(original))
    assert report["passed"], report
    anchor = next(event for event in bars[0]["music"] if event["backbone"])
    assert anchor["end_tick"] == source[0]["notes"][0]["end_tick"]


def test_repeated_lead_positions_use_motif_memory_and_shared_harmony():
    config = Config(seed=23, bars_per_section=16)
    planner = Generator(config)
    source = []
    for index in range(8):
        bar = planner.plan_bar(index)
        bar["notes"] = [{"id": f"lead-{index}-{phase}",
                         "tick": bar["start_tick"] + phase * config.ticks_per_step,
                         "end_tick": bar["start_tick"] + phase * config.ticks_per_step,
                         "lane": number % 4, "role": "lead", "velocity": 90}
                        for number, phase in enumerate((0, 4, 8, 12))]
        source.append(bar)
    arranger = guided(config)
    bars = [arranger.arrange_bar(bar) for bar in source]
    assert sum(bar["music_diagnostics"]["motif_recalls"] for bar in bars[2:]) > 0
    lead_pitches = [event["pitch"] for bar in bars for event in bar["music"] if event["role"] == "lead"]
    assert max(lead_pitches) - min(lead_pitches) <= 24
    for bar in bars:
        style = bar["style"]
        scale = style["scale"]
        degree = bar["music_diagnostics"]["chord_degree"]
        assert 0 <= degree < len(scale)
        root = (style["key_midi"] + scale[degree]) % 12
        chord = {(style["key_midi"] + scale[(degree + offset) % len(scale)]) % 12
                 for offset in (0, 2, 4)}
        for event in bar["music"]:
            phase = (event["tick"] - bar["start_tick"]) // config.ticks_per_step
            if event["role"] == "pad":
                assert event["pitch"] % 12 in chord
            if event["role"] == "bass" and phase % 8 == 0:
                assert event["pitch"] % 12 == root


def test_legacy_arranger_default_matches_explicit_model_only():
    config = Config(seed=12, bars_per_section=1)
    source = Generator(config).next_bars(8)
    policy = make_policy()
    default = LearnedArranger(config, policy)
    explicit = LearnedArranger(config, policy, arrangement_policy="model_only")
    assert [default.arrange_bar(bar) for bar in source] == [explicit.arrange_bar(bar) for bar in source]


def test_unknown_policy_fails_before_generation():
    with pytest.raises(ValueError, match="policy"):
        LearnedArranger(Config(), make_policy(), arrangement_policy="typo")


@pytest.mark.parametrize("arguments,expected", [([], "phrase_guided"),
                                               (["--arrangement-policy", "model_only"], "model_only")])
def test_player_cli_selects_guidance_and_allows_original_decoding(arguments, expected):
    with patch("sys.argv", ["infinite-chart", "serve", *arguments]), patch("infinite_chart.cli.serve") as serve:
        main()
    assert serve.call_args.args[-1] == expected


@pytest.mark.parametrize("command", ["demo", "validate"])
def test_export_and_validation_cli_retain_original_decoding_by_default(command):
    class DispatchCaptured(Exception):
        pass

    with patch("sys.argv", ["infinite-chart", command]), \
            patch("infinite_chart.cli.load_profile", return_value={}), \
            patch("infinite_chart.cli.resolve_generator_factory"), \
            patch("infinite_chart.cli.resolve_arranger_factory", side_effect=DispatchCaptured) as resolve:
        with pytest.raises(DispatchCaptured):
            main()
    assert resolve.call_args.args[-1] == "model_only"
