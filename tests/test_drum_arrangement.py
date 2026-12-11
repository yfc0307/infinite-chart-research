"""Contracts for loop style selection, structured drums and retained anchors."""
from collections import Counter
from copy import deepcopy
import http.client
import json
import threading

import pytest
import torch

from infinite_chart.core import Config, Generator, audit_bars
from infinite_chart.drum_patterns import DRUM_STYLES, plan_drum_bar
from infinite_chart.learned_music import LearnedArranger
from infinite_chart.music import DRUM_PITCHES
from infinite_chart.music_styles import MUSIC_STYLES, resolve_music_style
from infinite_chart.music_validation import chart_fingerprint, music_stream_audit
from infinite_chart.server import Sessions, make_server


class RecordingPolicy:
    """Retain conditions while proposing dense accompaniment at every step."""

    context_steps = 128
    is_trained = False
    provenance = {"backend": "learned", "is_trained": False, "checkpoint_sha256": None,
                  "model_config": {"context_steps": 128}}

    def __init__(self):
        self.records = []

    def predict(self, records):
        self.records.append(deepcopy(records[-1]))
        counts = torch.zeros(13)
        counts[6] = 12
        return counts, None

    def decode(self, hidden, count):
        return {"anchor_pitch": torch.zeros(4, 128),
                "background_pitch": torch.zeros(12, 128),
                "background_family": torch.zeros(12, 17),
                "background_duration": torch.zeros(12, 16)}


def guided(config, policy=None):
    return LearnedArranger(config, policy or RecordingPolicy(), arrangement_policy="phrase_guided")


@pytest.mark.parametrize("seed", [20261211, 114514, 1919810])
def test_auto_style_is_constant_within_a_loop_and_changes_at_the_boundary(seed):
    config = Config(seed=seed)
    planner = Generator(config)
    plans = [resolve_music_style(config, planner.plan_bar(i)) for i in (0, 3, 31, 63, 64, 90, 127)]
    assert all(plan == plans[0] for plan in plans[:4])
    assert all(plan == plans[4] for plan in plans[4:])
    assert plans[0]["id"] != plans[4]["id"]
    assert plans[0]["drum_style"] == plans[0]["id"]
    assert resolve_music_style(config, planner.plan_bar(0)) == plans[0]


@pytest.mark.parametrize("style", DRUM_STYLES)
def test_manual_style_is_retained_across_loops(style):
    config = Config(seed=71, music_style=style)
    planner = Generator(config)
    plans = [resolve_music_style(config, planner.plan_bar(i)) for i in (0, 63, 64, 128)]
    assert {plan["id"] for plan in plans} == {style}
    assert {plan["drum_style"] for plan in plans} == {style}
    assert all(0 <= plan[field] <= 127 for plan in plans
               for field in ("bass_program", "lead_program", "pad_program"))


@pytest.mark.parametrize("invalid", ["dubstep_typo", "", None, [], True])
def test_invalid_style_is_rejected_before_session_generation(invalid):
    with pytest.raises(ValueError, match="music_style"):
        Config(music_style=invalid)
    sessions = Sessions({})
    with pytest.raises(ValueError, match="music_style"):
        sessions.create(1, 150, music_style=invalid)
    assert sessions.items == {}


@pytest.mark.parametrize("style", DRUM_STYLES)
def test_prominent_drum_patterns_develop_and_thin_with_sections(style):
    config = Config(seed=20261211, music_style=style, bars_per_section=8)
    planner = Generator(config)
    counts = Counter()
    intro_rows, outro_rows = [], []
    for index in range(config.bars_per_loop):
        bar = planner.plan_bar(index)
        pattern = plan_drum_bar(config, bar, style)
        count = sum(map(len, pattern.hits.values()))
        counts[bar["section"]] += count
        assert pattern.roles_at(0)[0] == "kick"
        assert all(0 <= phase < 16 for phase in pattern.hits)
        assert 0 < pattern.support_gain < pattern.main_gain
        assert all(role in DRUM_PITCHES for roles in pattern.hits.values() for role in roles)
        if bar["section"] == "intro":
            intro_rows.append(count)
        if bar["section"] == "outro":
            outro_rows.append(count)
    assert counts["intro"] < counts["buildup"] < counts["chorus"]
    assert counts["outro"] < counts["chorus"]
    assert max(intro_rows) <= 2
    assert outro_rows[-1] < outro_rows[0]


@pytest.mark.parametrize("style", DRUM_STYLES)
def test_groove_has_repeatable_phrase_variation_and_seed_variation(style):
    signatures = []
    for seed in (1, 3, 5, 7, 11, 17):
        config = Config(seed=seed, music_style=style, bars_per_section=8)
        planner = Generator(config)
        bars = [planner.plan_bar(i) for i in range(16, 24)]
        patterns = [plan_drum_bar(config, bar, style) for bar in bars]
        signature = tuple(tuple(sorted(pattern.hits.items())) for pattern in patterns)
        assert signature == tuple(tuple(sorted(plan_drum_bar(config, bar, style).hits.items())) for bar in bars)
        core_hits = lambda pattern: {(phase, role) for phase, roles in pattern.hits.items()
                                     for role in roles if role in ("kick", "snare", "hat")}
        assert core_hits(patterns[0]) == core_hits(patterns[1])
        assert len({tuple(sorted(pattern.hits.items())) for pattern in patterns}) > 1
        signatures.append(signature)
    assert len(set(signatures)) > 1


@pytest.mark.parametrize("style", DRUM_STYLES)
def test_all_styles_preserve_chart_fields_and_positive_ghost_anchors(style):
    config = Config(seed=114514, music_style=style, difficulty=10, hold_mode="ln_hybrid", bars_per_section=2)
    source = Generator(config).next_bars(12)
    original = deepcopy(source)
    arranger = guided(config)
    bars = [arranger.arrange_bar(bar) for bar in source]
    assert source == original
    assert [{key: bar[key] for key in original[index]} for index, bar in enumerate(bars)] == original
    audit = music_stream_audit(bars, config, chart_fingerprint(original))
    assert audit["passed"], audit
    assert audit_bars(bars, config)["status"] == "passed"
    assert audit["maximum_anchor_onset_error_ms"] == 0
    assert audit["hold_end_alignment_exact"]
    ghosts = 0
    for bar in bars:
        assert bar["music_plan"]["id"] == style
        for event in bar["music"]:
            if event["role"] not in DRUM_PITCHES:
                continue
            assert event["drum_style"] == style
            assert 0 < event["drum_gain"] <= 1.2
            assert event["drum_variant"] in range(4)
            assert isinstance(event["drum_prominent"], bool)
            if event["backbone"] and not event["drum_prominent"]:
                ghosts += 1
                assert event["drum_gain"] < .3
    assert ghosts > 0


def test_history_records_accepted_drum_events_and_style_programs():
    config = Config(seed=91, music_style="metal", difficulty=10, bars_per_section=2)
    policy = RecordingPolicy()
    source = Generator(config).next_bars(10)
    arranger = guided(config, policy)
    bars = [arranger.arrange_bar(bar) for bar in source]
    events_by_tick = {}
    lanes = {note["id"]: note["lane"] for bar in source for note in bar["notes"]}
    for bar in bars:
        for event in bar["music"]:
            events_by_tick.setdefault(event["tick"], []).append(event)
    for step, record in enumerate(policy.records):
        previous = events_by_tick.get((step - 1) * config.ticks_per_step, [])
        anchors, valid, background = [[0, 0, 0] for _ in range(4)], [False] * 4, []
        for event in previous:
            duration = (event["end_tick"] - event["tick"]) // config.ticks_per_step
            family = 16 if event["role"] in DRUM_PITCHES else event["program"] // 8
            row = [event["pitch"], duration, family]
            if event["backbone"]:
                lane = lanes[event["chart_note_id"]]
                anchors[lane] = [row[0], min(16, duration), row[2]]
                valid[lane] = True
            else:
                background.append(row)
        background.sort(key=lambda row: (row[2], row[0], row[1]))
        assert record["previous_anchors"] == anchors
        assert record["previous_anchor_valid"] == valid
        assert record["previous_background_count"] == len(background)
        assert record["previous_background"] == background + [[0, 0, 0]] * (12 - len(background))


def test_session_retries_and_refills_preserve_styles_and_music():
    sessions = Sessions({}, arranger_factory=lambda cfg: guided(cfg))
    initial = sessions.create(23, 150, difficulty=10, music_style="house")
    following = sessions.next(initial["session_id"], 8, 16)
    assert sessions.next(initial["session_id"], 8, 16) == following
    config = Config(seed=23, difficulty=10, music_style="house")
    arranger = guided(config)
    expected = [arranger.arrange_bar(bar) for bar in Generator(config).next_bars(24)]
    assert initial["bars"] + following["bars"] == expected


def test_stamina_retains_chorus_drums_across_loop_boundaries():
    config = Config(seed=5, game_mode="stamina", bars_per_section=2, music_style="auto")
    planner = Generator(config)
    for index in range(4, 25):
        bar = planner.plan_bar(index)
        plan = resolve_music_style(config, bar)
        pattern = plan_drum_bar(config, bar, plan["drum_style"])
        assert bar["section"] == "chorus"
        assert sum(map(len, pattern.hits.values())) >= 8
        assert pattern.main_gain == 1


def test_http_session_accepts_supported_style_and_rejects_invalid_style():
    server = make_server(0, {}, arranger_factory=lambda cfg: guided(cfg))
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        for style, expected in (("trap", 200), ("no-such-style", 400), ([], 400)):
            connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=15)
            try:
                connection.request("POST", "/api/session", json.dumps({"seed": 1, "bpm": 150, "music_style": style}),
                                   {"Content-Type": "application/json"})
                response = connection.getresponse()
                payload = json.loads(response.read())
                assert response.status == expected
                if expected == 200:
                    assert payload["config"]["music_style"] == style
                    assert {bar["music_plan"]["id"] for bar in payload["bars"]} == {style}
                else:
                    assert "music_style" in payload["error"]
            finally:
                connection.close()
    finally:
        server.shutdown()
        worker.join(timeout=5)
        server.server_close()
