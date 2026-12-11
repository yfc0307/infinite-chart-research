"""Serialized-event regression checks, independent of the export implementation."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from infinite_chart.core import Config, Generator
from infinite_chart.export import render_wav, synth_voice, write_midi
from infinite_chart.music import DRUM_PITCHES, arrange_bar


def decode_midi_notes(path):
    """Read explicit-status MIDI records and pair independent channel/pitch voices."""
    data = path.read_bytes()
    position = 14
    result = []
    active = {}
    programs = {}

    def read_vlq(payload, offset):
        value = 0
        while True:
            byte = payload[offset]
            offset += 1
            value = (value << 7) | (byte & 127)
            if not byte & 128:
                return value, offset

    for _ in range(int.from_bytes(data[10:12], "big")):
        assert data[position:position + 4] == b"MTrk"
        size = int.from_bytes(data[position + 4:position + 8], "big")
        payload = data[position + 8:position + 8 + size]
        position += 8 + size
        tick, offset = 0, 0
        while offset < len(payload):
            delta, offset = read_vlq(payload, offset)
            tick += delta
            status = payload[offset]
            offset += 1
            if status == 255:
                offset += 1
                size, offset = read_vlq(payload, offset)
                offset += size
                continue
            channel, kind = status & 15, status & 240
            if kind == 192:
                # A program change while notes sound would change their instrument.
                assert not any(c == channel for c, _ in active)
                programs[channel] = payload[offset]
                offset += 1
                continue
            pitch, velocity = payload[offset:offset + 2]
            offset += 2
            key = channel, pitch
            if kind == 144 and velocity:
                assert key not in active, "Ambiguous overlapping MIDI channel/pitch voice"
                active[key] = (tick, velocity, programs.get(channel, 0))
            elif kind == 128 or (kind == 144 and not velocity):
                start, strength, program = active.pop(key)
                result.append((channel, start, tick, pitch, strength, program))
            else:
                raise AssertionError(f"Unexpected channel message {status}")
    assert not active
    return result


def event(identity, tick, end_tick, lane, role="bass", pitch=40, program=38, backbone=True):
    note = {"id": identity, "tick": tick, "end_tick": end_tick, "lane": lane, "role": role}
    music = {"tick": tick, "end_tick": end_tick, "role": role, "pitch": pitch,
             "velocity": 80, "program": program, "backbone": backbone}
    if backbone:
        music["chart_note_id"] = identity
    return note, music


def bar_with_events(pairs, end_tick=1920):
    return {"start_tick": 0, "end_tick": end_tick,
            "notes": [n for n, e in pairs if e["backbone"]],
            "music": [e for n, e in pairs]}


class ExportRegressionTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1] / "artifacts/test_tmp"
        root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)

    def assert_exact_melodic_events(self, bars, decoded):
        expected = Counter((e["tick"], e["end_tick"], e["pitch"], e["velocity"], e["program"])
                           for b in bars for e in b["music"] if e["role"] not in DRUM_PITCHES)
        actual = Counter(record[1:] for record in decoded if record[0] != 9)
        self.assertEqual(expected, actual)

    def test_equal_pitch_holds_and_background_keep_independent_voices(self):
        cfg = Config()
        pairs = [event("hold-a", 0, 960, 0), event("hold-b", 0, 1440, 1),
                 event("background", 0, 1200, 0, backbone=False),
                 event("tap-tail-a", 1440, 1800, 0), event("tap-tail-b", 1560, 1920, 0),
                 event("new-program", 1920, 2040, 0, program=33)]
        bars = [bar_with_events(pairs)]
        original = deepcopy(bars)
        report = write_midi(self.path / "voices.mid", bars, cfg)
        decoded = decode_midi_notes(self.path / "voices.mid")
        self.assert_exact_melodic_events(bars, decoded)
        self.assertEqual(report["melodic_source_events"], 6)
        self.assertTrue(report["melodic_events_preserved"])
        self.assertEqual(bars, original)
        channels_at_zero = [row[0] for row in decoded if row[1] == 0]
        self.assertEqual(len(set(channels_at_zero)), 3)

    def test_generated_streams_keep_all_melodic_durations(self):
        profile = {"train": {"note_rate_hz": {"p10": 3, "p50": 6, "p90": 12},
                             "hold_ratio": .5, "lane_probabilities": [.7, .1, .1, .1]}}
        for bpm in (80, 137.5, 150, 220):
            with self.subTest(bpm=bpm):
                cfg = Config(seed=114514, bpm=bpm)
                bars = [arrange_bar(b, cfg) for b in Generator(cfg, profile).next_bars(64)]
                report = write_midi(self.path / "generated.mid", bars, cfg)
                self.assert_exact_melodic_events(bars, decode_midi_notes(self.path / "generated.mid"))
                self.assertGreater(report["melodic_backbone_events"], 0)

    def test_percussion_loss_is_explicit_and_distinct_onsets_survive(self):
        pairs = [event("accent", 0, 120, 0, role="accent", pitch=49, program=0),
                 event("crash", 0, 180, 1, role="crash", pitch=49, program=0),
                 event("next-crash", 60, 120, 2, role="crash", pitch=49, program=0)]
        bars = [bar_with_events(pairs)]
        original = deepcopy(bars)
        report = write_midi(self.path / "drums.mid", bars, Config())
        decoded = decode_midi_notes(self.path / "drums.mid")
        self.assertEqual([(r[1], r[2]) for r in decoded], [(0, 60), (60, 120)])
        self.assertEqual(report["percussion_source_events"], 3)
        self.assertEqual(report["percussion_encoded_events"], 2)
        self.assertEqual(report["percussion_simultaneous_events_merged"], 1)
        self.assertEqual(report["percussion_note_durations_shortened"], 1)
        self.assertEqual(bars, original)

    def test_midi_capacity_exhaustion_raises_instead_of_changing_notes(self):
        pairs = [event(str(i), 0, 960, i % 4) for i in range(16)]
        write_midi(self.path / "fifteen.mid", [bar_with_events(pairs[:15])], Config())
        self.assertEqual(len(decode_midi_notes(self.path / "fifteen.mid")), 15)
        with self.assertRaisesRegex(ValueError, "exceeds 15 channels"):
            write_midi(self.path / "sixteen.mid", [bar_with_events(pairs)], Config())
        self.assertFalse((self.path / "sixteen.mid").exists())

    def test_partial_wav_export_preserves_crossing_hold_and_release(self):
        cfg, rate = Config(bpm=80), 12000
        pair = event("crossing-hold", 1800, 2760, 0)
        bars = [bar_with_events([pair])]
        report = render_wav(self.path / "partial.wav", bars, cfg, rate)
        start = cfg.tick_to_sample(pair[1]["tick"], rate)
        voice = synth_voice(pair[1], cfg, rate)
        expected = np.round(np.tanh(voice) * 32700).astype("<i2")
        with wave.open(str(self.path / "partial.wav")) as wav:
            self.assertEqual(wav.getnframes(), start + len(voice))
            decoded = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
        np.testing.assert_array_equal(decoded[start:], expected)
        old_cutoff = cfg.tick_to_sample(1920, rate) + rate
        self.assertGreater(np.count_nonzero(decoded[old_cutoff:]), 100)
        self.assertEqual(report["truncated_voice_samples"], 0)


if __name__ == "__main__":
    unittest.main()
