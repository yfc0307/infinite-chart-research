"""Acoustic, cross-renderer and legacy contracts for procedural drum kits."""
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from infinite_chart.core import Config
from infinite_chart.drum_synthesis import DRUM_ROLES, KIT_SPECS, drum_duration, render_drum
from infinite_chart.export import _voice_duration, render_wav, synth_voice, write_midi
from infinite_chart.music import stable_int


def event(style="edm", role="kick", variant=0, **kwargs):
    return {"drum_style": style, "drum_variant": variant, "drum_gain": 1.,
            "tick": 0, "end_tick": 120, "pitch": 36, "program": 0,
            "velocity": 127, "role": role, "backbone": False, **kwargs}


def test_all_kits_have_finite_immediate_bounded_attacks_and_distinct_timbres():
    waves = {}
    for style in KIT_SPECS:
        for role in DRUM_ROLES:
            note = event(style, role)
            samples = render_drum(note, 8000)
            assert len(samples) == round(drum_duration(note) * 8000)
            assert .08 <= len(samples) / 8000 <= 1.4
            assert np.isfinite(samples).all()
            peak = float(np.max(np.abs(samples)))
            assert .01 < peak < 1
            assert np.max(np.abs(samples[:40])) > peak * .08
            assert np.max(np.abs(samples[-8:])) < peak * .005
            if role in ("kick", "snare"):
                padded = np.pad(samples, (0, 11200 - len(samples))).astype(np.float64)
                waves[style, role] = padded / np.linalg.norm(padded)
    for role in ("kick", "snare"):
        for index, first in enumerate(KIT_SPECS):
            for second in tuple(KIT_SPECS)[index + 1:]:
                # Unit-energy waveforms distinguish timbre from simple loudness.
                assert abs(float(waves[first, role] @ waves[second, role])) < .995


def test_velocity_and_support_gain_are_applied_once_without_mutating_cached_sound():
    full = render_drum(event("lofi", "snare"), 24000)
    reduced = render_drum(event("lofi", "snare", velocity=63.5, drum_gain=.2), 24000)
    np.testing.assert_allclose(reduced, full * .1, atol=1e-8)
    reduced[:] = 0
    np.testing.assert_array_equal(render_drum(event("lofi", "snare"), 24000), full)
    assert not np.array_equal(full, render_drum(event("lofi", "snare", variant=1), 24000))


def test_browser_and_offline_kit_waveforms_match():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is needed to compare browser and offline waveforms")
    js = Path(__file__).resolve().parents[1] / "web/drum-synth.js"
    requests, expected = [], []
    for style in KIT_SPECS:
        for role in DRUM_ROLES:
            for variant in (0, 3):
                note = event(style, role, variant)
                samples = render_drum(note, 24000)
                indices = sorted(set([0, 1, 7, 31, 117, 503, len(samples) // 2, len(samples) - 1]))
                requests.append({"event": note, "indices": indices})
                expected.append((len(samples), samples[indices]))
    script = "const fs=require('fs'),d=require(process.argv[1]);const r=JSON.parse(fs.readFileSync(0,'utf8')).map(x=>{const y=d.renderSamples(x.event,24000);return {length:y.length,values:x.indices.map(i=>y[i])};});process.stdout.write(JSON.stringify(r));"
    result = subprocess.run([node, "-e", script, str(js)], input=json.dumps(requests), text=True,
                            capture_output=True, check=True)
    actual = json.loads(result.stdout)
    for value, (length, samples) in zip(actual, expected):
        assert value["length"] == length
        np.testing.assert_allclose(value["values"], samples, atol=2e-7, rtol=2e-6)


def test_new_kit_export_retains_absolute_onset_and_full_one_shot_tail(tmp_path):
    config = Config(bpm=280)
    note = event("trap", "kick", tick=1800, end_tick=1920, velocity=90)
    original = dict(note)
    bars = [{"start_tick": 0, "end_tick": 1920, "notes": [], "music": [note]}]
    assert _voice_duration(note, config) == (drum_duration(note), 0)
    assert len(synth_voice(note, config, 24000)) == round(drum_duration(note) * 24000)
    report = render_wav(tmp_path / "kit.wav", bars, config)
    assert report["truncated_voice_samples"] == report["clipped_pcm_samples"] == 0
    assert report["latest_voice_end_seconds"] > config.tick_to_seconds(note["end_tick"])
    assert report["maximum_scheduling_rounding_error_ms"] <= 1000 / 24000
    assert note == original


def test_legacy_percussion_keeps_its_original_waveform():
    config, sample_rate = Config(), 24000
    for role in DRUM_ROLES:
        note = event(role=role, tick=120, velocity=90)
        note.pop("drum_style")
        note.pop("drum_variant")
        note.pop("drum_gain")
        duration = {"kick": .30, "snare": .20, "hat": .075, "crash": .60, "accent": .32}[role]
        t = np.arange(round(duration * sample_rate), dtype=np.float64) / sample_rate
        if role == "kick":
            phase = 2 * np.pi * (48 * t + 72 * .035 * (1 - np.exp(-t / .035)))
            reference = np.sin(phase) * np.exp(-t / .07)
        else:
            rng = np.random.default_rng(stable_int(f"{note['tick']}/{note['pitch']}/{role}"))
            noise = rng.uniform(-1, 1, len(t))
            reference = np.concatenate(([0.], np.diff(noise))) * .5
            decay = {"snare": .045, "hat": .018, "crash": .19, "accent": .09}[role]
            reference *= np.exp(-t / decay)
            if role == "snare":
                reference += .35 * np.sin(2 * np.pi * 185 * t) * np.exp(-t / .045)
        gain = {"kick": .45, "snare": .24, "hat": .18, "crash": .17, "accent": .20}[role]
        np.testing.assert_array_equal(synth_voice(note, config, sample_rate), (reference * gain * .9).astype(np.float32))


def test_midi_encodes_kit_dynamics_and_preserves_source_events(tmp_path):
    from copy import deepcopy
    from test_export_regressions import decode_midi_notes

    events = [event("metal", "kick", velocity=90, drum_gain=.18),
              event("metal", "snare", tick=480, end_tick=600, pitch=38, velocity=100, drum_gain=1.5),
              event("lofi", "hat", tick=960, end_tick=1080, pitch=42, velocity=1, drum_gain=.1)]
    legacy = event("edm", "kick", tick=1440, end_tick=1560, velocity=80)
    for name in ("drum_style", "drum_variant", "drum_gain"):
        legacy.pop(name)
    events.append(legacy)
    bars = [{"start_tick": 0, "end_tick": 1920, "notes": [], "music": events}]
    original = deepcopy(bars)
    path = tmp_path / "drum-dynamics.mid"
    report = write_midi(path, bars, Config())
    decoded = sorted(decode_midi_notes(path), key=lambda row: row[1])
    assert [(row[1], row[2], row[3], row[4]) for row in decoded] == [
        (0, 120, 36, 16), (480, 600, 38, 127), (960, 1080, 42, 1), (1440, 1560, 36, 80)]
    assert bars == original
    assert report["percussion_kit_events"] == 3
    assert report["percussion_velocity_adjustments"] == 2
    assert report["percussion_velocity_clamps"] == 2
    assert report["percussion_drum_styles"] == ["lofi", "metal"]


@pytest.mark.parametrize("change", [{"drum_style": "missing"}, {"drum_variant": 4}, {"drum_gain": 0}, {"drum_gain": float("nan")}])
def test_invalid_kit_events_are_rejected(change):
    with pytest.raises(ValueError):
        render_drum(event(**change), 24000)
