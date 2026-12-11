"""Clock and stream invariants for the chart-first prototype."""
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
import unittest

from infinite_chart.core import Config, Generator, audit_bars


class ClockTests(unittest.TestCase):
    def test_absolute_sample_positions_do_not_accumulate_drift(self):
        config = Config(bpm=137.5)
        tick = config.ticks_per_bar * 1_000_000
        exact = Fraction(tick * 60 * 48000, config.ticks_per_beat) / Fraction("137.5")
        observed = config.tick_to_sample(tick)
        self.assertLessEqual(abs(Fraction(observed) - exact), Fraction(1, 2))
        self.assertEqual(config.tick_to_sample(0), 0)

    def test_invalid_configuration_fails_early(self):
        for kwargs in ({"bpm": 0}, {"bpm": float("nan")}, {"bars_per_section": 0},
                       {"max_chord": 5}, {"ticks_per_beat": 481}, {"min_lane_interval_ms": -1},
                       {"beats_per_bar": 3}):
            with self.assertRaises(ValueError):
                Config(**kwargs)


class StreamTests(unittest.TestCase):
    def test_game_modes_validate_and_normal_preserves_the_current_default(self):
        for value in (None, True, [], {}, 0, "Normal", "unknown"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Config(game_mode=value)
        implicit = Generator(Config(seed=114514)).next_bars(130)
        explicit = Generator(Config(seed=114514, game_mode="normal")).next_bars(130)
        self.assertEqual(implicit, explicit)

    def test_stamina_warms_up_once_and_preserves_the_palette_cycle(self):
        cfg = Config(game_mode="stamina")
        gen = Generator(cfg)
        plans = [gen.plan_bar(index) for index in range(194)]
        self.assertEqual([p["section"] for p in plans], ["intro"] * 16 + ["buildup"] * 16 + ["chorus"] * 162)
        self.assertEqual([plans[index]["target_intensity"] for index in (0, 15, 16, 31, 32, 48, 64, 80, 128, 192)],
                         [.15, .15, .2, .8, .95, .95, .95, .95, .95, .95])
        self.assertEqual(gen.plan_bar(1_000_000)["target_intensity"], .95)
        for index in (64, 128, 192):
            self.assertEqual(plans[index]["loop"], index // 64)
            self.assertNotEqual(plans[index - 1]["style"], plans[index]["style"])
        compact = Generator(Config(game_mode="stamina", bars_per_section=1))
        self.assertEqual([compact.plan_bar(i)["section"] for i in range(9)],
                         ["intro", "buildup"] + ["chorus"] * 7)

    def test_stamina_preserves_constraints_and_batching_across_palette_boundaries(self):
        for mode in ("rice", "rice_hybrid", "ln_hybrid"):
            with self.subTest(hold_mode=mode):
                cfg = Config(seed=114514, bpm=280, difficulty=10, hold_mode=mode, game_mode="stamina")
                expected = Generator(cfg).next_bars(130)
                generator = Generator(cfg)
                actual = generator.next_bars(16) + generator.next_bars(16) + generator.next_bars(32) + generator.next_bars(66)
                self.assertEqual(expected, actual)
                report = audit_bars(actual, cfg)
                self.assertEqual(report["status"], "passed", report["errors"][:5])
                self.assertNotIn("outro", report["section_note_rate_hz"])
                self.assertTrue(all(b["section"] == "chorus" and b["target_intensity"] == .95 for b in actual[32:]))

    def test_stamina_audit_rejects_reintroduced_intro_or_dropped_intensity(self):
        cfg = Config(game_mode="stamina")
        bars = Generator(cfg).next_bars(130)
        bad_labels = deepcopy(bars)
        bad_labels[64]["section"] = "intro"
        self.assertTrue(any("plan labels" in error for error in audit_bars(bad_labels, cfg)["errors"]))
        bad_intensity = deepcopy(bars)
        bad_intensity[128]["target_intensity"] = .15
        self.assertTrue(any("target intensity" in error for error in audit_bars(bad_intensity, cfg)["errors"]))

    def test_hold_modes_validate_and_preserve_the_current_default(self):
        for value in (None, True, [], {}, 0, "Rice", "unknown"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Config(hold_mode=value)
        implicit = Generator(Config(seed=114514)).next_bars(65)
        explicit = Generator(Config(seed=114514, hold_mode="rice_hybrid")).next_bars(65)
        self.assertEqual(implicit, explicit)

    def test_hold_presets_keep_constraints_and_batch_independence_at_high_tempo(self):
        for mode in ("rice", "ln_hybrid"):
            for bpm in (80, 180, 280):
                for difficulty in (1, 10):
                    with self.subTest(mode=mode, bpm=bpm, difficulty=difficulty):
                        cfg = Config(seed=114514, bpm=bpm, difficulty=difficulty, hold_mode=mode)
                        expected = Generator(cfg).next_bars(130)
                        generator = Generator(cfg)
                        actual = generator.next_bars(1) + generator.next_bars(63) + generator.next_bars(66)
                        self.assertEqual(expected, actual)
                        report = audit_bars(actual, cfg)
                        self.assertEqual(report["status"], "passed", report["errors"][:5])
                        notes = [n for bar in actual for n in bar["notes"]]
                        holds = sum(n["end_tick"] > n["tick"] for n in notes)
                        if mode == "rice":
                            self.assertEqual(holds, 0)
                        else:
                            self.assertEqual(holds, (3 * len(notes) + 4) // 5)
                            self.assertGreaterEqual(report["hold_fraction"], .60)

    def test_batch_boundaries_cannot_change_the_stream(self):
        config = Config(seed=1729)
        together = Generator(config).next_bars(96)
        stream = Generator(config)
        chunks = []
        for size in [1, 7, 32, 3, 21, 32]:
            chunks.extend(stream.next_bars(size))
        self.assertEqual(together, chunks)

    def test_ten_minute_stream_and_difficulty_arc(self):
        config = Config()
        generator = Generator(config)
        bars = generator.next_bars(384)
        report = audit_bars(bars, config)
        self.assertEqual(report["status"], "passed", report["errors"][:5])
        self.assertGreaterEqual(report["duration_seconds"], 600)
        rates = report["section_note_rate_hz"]
        self.assertGreater(rates["chorus"], rates["buildup"])
        self.assertGreater(rates["buildup"], rates["intro"])
        self.assertGreater(rates["chorus"], rates["outro"])
        self.assertGreater(report["hold_fraction"], 0)
        self.assertLess(abs(report["left_onset_share"] - 0.5), 0.10)
        self.assertLessEqual(len(generator._history), config.history_beats * config.subdivisions_per_beat * 4 + 4)

    def test_loop_boundary_preserves_the_low_density_target(self):
        gen = Generator(Config())
        end = gen.plan_bar(gen.config.bars_per_loop - 1)
        start = gen.plan_bar(gen.config.bars_per_loop)
        self.assertEqual(end["target_intensity"], start["target_intensity"])
        self.assertNotEqual(end["style"]["name"], start["style"]["name"])
        shortest = Generator(Config(bars_per_section=1))
        self.assertEqual(shortest.plan_bar(3)["target_intensity"], shortest.plan_bar(4)["target_intensity"])

    def test_default_loop_doubles_duration_and_preserves_four_section_arc(self):
        config = Config(bpm=137.5)
        original = Config(bpm=137.5, bars_per_section=8)
        self.assertEqual(config.bars_per_loop, 64)
        self.assertEqual(config.seconds_per_bar, original.seconds_per_bar)
        self.assertEqual(config.tick_to_seconds(config.bars_per_loop * config.ticks_per_bar),
                         2 * original.tick_to_seconds(original.bars_per_loop * original.ticks_per_bar))
        generator = Generator(config)
        plans = [generator.plan_bar(index) for index in range(65)]
        for section, start in (("intro", 0), ("buildup", 16), ("chorus", 32), ("outro", 48)):
            self.assertTrue(all(plan["section"] == section for plan in plans[start:start + 16]))
        self.assertEqual([plans[index]["target_intensity"] for index in (0, 15, 16, 31, 32, 47, 48, 63, 64)],
                         [.15, .15, .2, .8, .95, .95, .8, .15, .15])
        self.assertTrue(all(plan["style"] == plans[0]["style"] for plan in plans[:64]))
        self.assertNotEqual(plans[63]["style"], plans[64]["style"])
        self.assertEqual(plans[64]["loop"], 1)

    def test_profile_is_optional_and_does_not_require_quality_labels(self):
        profile = {"train": {"note_rate_hz": {"p10": 5, "p50": 7, "p90": 9},
                             "hold_ratio": 0.2, "lane_probabilities": [0.1, 0.4, 0.4, 0.1]}}
        generator = Generator(Config(), profile)
        self.assertEqual(audit_bars(generator.next_bars(64), generator.config)["status"], "passed")
        self.assertNotEqual(generator.high_nps, Generator().high_nps)

    def test_audit_detects_cross_bar_hold_collision(self):
        config = Config()
        bars = Generator(config).next_bars(2)
        bars[0]["notes"] = [{"id": "hold", "tick": 1800, "end_tick": 2040,
                              "lane": 0, "role": "bass", "velocity": 90}]
        bars[1]["notes"] = [{"id": "tap", "tick": 1920, "end_tick": 1920,
                              "lane": 0, "role": "kick", "velocity": 90}]
        errors = audit_bars(bars, config)["errors"]
        self.assertTrue(any("hold collision" in error for error in errors))
        self.assertTrue(any("minimum lane interval" in error for error in errors))

    def test_audit_rejects_off_grid_and_duplicate_events(self):
        config = Config()
        bars = Generator(config).next_bars(1)
        duplicate = deepcopy(bars[0]["notes"][0])
        bars[0]["notes"].append(duplicate)
        bars[0]["notes"][0]["tick"] += 1
        errors = audit_bars(bars, config)["errors"]
        self.assertTrue(any("off-grid" in error for error in errors))
        self.assertTrue(any("duplicate note id" in error for error in errors))

    def test_seed_changes_notes_and_preserves_constraints(self):
        a = Generator(Config(seed=1)).next_bars(32)
        b = Generator(Config(seed=2)).next_bars(32)
        self.assertNotEqual(a, b)
        self.assertEqual(audit_bars(a, Config(seed=1))["status"], "passed")
        self.assertEqual(audit_bars(b, Config(seed=2))["status"], "passed")

    def test_audit_reports_invalid_lane_without_crashing(self):
        config = Config()
        bars = Generator(config).next_bars(1)
        bars[0]["notes"][0]["lane"] = 9
        result = audit_bars(bars, config)
        self.assertEqual(result["status"], "failed")
        self.assertTrue(any("invalid lane" in error for error in result["errors"]))

    def test_jack_run_crossing_bar_boundary_is_detected(self):
        config = Config(max_jack_run=2)
        bars = Generator(config).next_bars(2)
        bars[0]["notes"] = [
            {"id": "jack0", "tick": 1440, "end_tick": 1440, "lane": 0, "role": "hat", "velocity": 90},
            {"id": "jack1", "tick": 1680, "end_tick": 1680, "lane": 0, "role": "hat", "velocity": 90}]
        bars[1]["notes"] = [
            {"id": "jack2", "tick": 1920, "end_tick": 1920, "lane": 0, "role": "hat", "velocity": 90}]
        report = audit_bars(bars, config)
        self.assertTrue(any("jack-run limit" in error for error in report["errors"]))
        self.assertFalse(any("minimum lane interval" in error for error in report["errors"]))
        self.assertEqual(report["maximum_jack_run"], 3)

    def test_tempo_seed_profile_sweep_preserves_constraints(self):
        dense_profile = {"train": {"note_rate_hz": {"p10": 8, "p50": 14, "p90": 20},
                                   "hold_ratio": 0.3, "lane_probabilities": [0.9, 0.05, 0.03, 0.02]}}
        for bpm in (80, 137.5, 150, 220):
            for seed in (1, 114514, 1919810):
                for profile in (None, dense_profile):
                    with self.subTest(bpm=bpm, seed=seed, profile=bool(profile)):
                        config = Config(bpm=bpm, seed=seed)
                        result = audit_bars(Generator(config, profile).next_bars(96), config)
                        self.assertEqual(result["status"], "passed", result["errors"][:3])
                        self.assertLessEqual(result["maximum_jack_run"], config.max_jack_run)


class DifficultyTests(unittest.TestCase):
    def test_fractional_difficulty_and_invalid_values(self):
        cfg = Config(difficulty=3.7)
        self.assertEqual(cfg.difficulty, 3.7)
        self.assertEqual(audit_bars(Generator(cfg).next_bars(64), cfg)["status"], "passed")
        for value in (0, .99, 10.01, 11, float("nan"), float("inf"), -float("inf"),
                      True, False, "3.7", None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Config(difficulty=value)
        Config(difficulty=1)
        Config(difficulty=10.0)

    def test_original_loop_setting_preserves_clearance_baseline_streams_exactly(self):
        # Recorded after fixing hold-release clearance. Cover complete loops,
        # style transitions, fractional BPM and a slower tempo.
        expected = {(20261211, 150): "71bed761c1598218885c3f6a5ffb0f7ac78e63d603951586e65cdf59d907c2e7",
                    (114514, 137.5): "7d05a48180654901df801d42cb719108f4e8b8584b350f95e7669a2558632f57",
                    (1919810, 80): "0b9b19fc5fbe23bb7905d5fd793daf49b6330ea051560fc29b8dece7201f6acc"}
        for (seed, bpm), digest in expected.items():
            with self.subTest(seed=seed, bpm=bpm):
                bars = Generator(Config(seed=seed, bpm=bpm, bars_per_section=8)).next_bars(64)
                serialized = json.dumps(bars, sort_keys=True, separators=(",", ":")).encode()
                self.assertEqual(hashlib.sha256(serialized).hexdigest(), digest)
                self.assertEqual(bars, Generator(Config(seed=seed, bpm=bpm, difficulty=5.0, bars_per_section=8)).next_bars(64))

    def test_difficulty_preserves_plans_and_batch_invariance(self):
        cfg = Config(seed=1919810, difficulty=3.7)
        expected = Generator(cfg).next_bars(96)
        stream, actual = Generator(cfg), []
        for count in (1, 31, 8, 5, 51):
            actual.extend(stream.next_bars(count))
        self.assertEqual(expected, actual)
        easy, hard = Generator(Config(difficulty=1)), Generator(Config(difficulty=10))
        for index in range(96):
            self.assertEqual(easy.plan_bar(index), hard.plan_bar(index))

    def test_difficulty_sweep_preserves_constraints_and_changes_density(self):
        dense = {"train": {"note_rate_hz": {"p10": 8, "p50": 14, "p90": 20},
                            "hold_ratio": .3, "lane_probabilities": [.9, .05, .03, .02]}}
        totals = {level: {"notes": 0, "holds": 0, "onsets": 0, "chords": 0}
                  for level in (1, 5, 10)}
        for bpm in (80, 137.5, 150, 220):
            for profile in (None, dense):
                counts = {level: 0 for level in totals}
                for level in totals:
                    for seed in (1, 114514, 1919810):
                        with self.subTest(bpm=bpm, profile=bool(profile), level=level, seed=seed):
                            cfg = Config(bpm=bpm, seed=seed, difficulty=level)
                            bars = Generator(cfg, profile).next_bars(64)
                            result = audit_bars(bars, cfg)
                            self.assertEqual(result["status"], "passed", result["errors"][:3])
                            rates = result["section_note_rate_hz"]
                            self.assertGreater(rates["chorus"], rates["intro"])
                            counts[level] += result["notes"]
                            notes = [n for bar in bars for n in bar["notes"]]
                            groups = {}
                            for note in notes:
                                groups[note["tick"]] = groups.get(note["tick"], 0) + 1
                            totals[level]["notes"] += len(notes)
                            totals[level]["holds"] += sum(n["end_tick"] > n["tick"] for n in notes)
                            totals[level]["onsets"] += len(groups)
                            totals[level]["chords"] += sum(size > 1 for size in groups.values())
                # Aggregate matched seeds for each tempo/profile. Constraint
                # saturation means individual bars need not increase monotonically.
                self.assertLess(counts[1], .65 * counts[5], (bpm, bool(profile), counts))
                self.assertGreater(counts[10], 1.05 * counts[5], (bpm, bool(profile), counts))
        for numerator, denominator in (("holds", "notes"), ("chords", "onsets")):
            fractions = [totals[level][numerator] / totals[level][denominator] for level in (1, 5, 10)]
            self.assertLess(fractions[0], fractions[1], fractions)
            self.assertLess(fractions[1], fractions[2], fractions)


if __name__ == "__main__":
    unittest.main()
