"""Regressions for tap and hold heads colliding with a previous hold's tail."""
from copy import deepcopy
import unittest

from infinite_chart.core import Config, Generator, audit_bars


PROFILE = {"train": {"note_rate_hz": {"p10": 8.12, "p50": 9.82, "p90": 11.77},
                     "hold_ratio": 0.193,
                     "lane_probabilities": [0.246379878100137, 0.25379165271480897,
                                            0.25399091605672225, 0.24583755312833175]}}


def fixture_bars(config, hold_start, hold_end, next_start, lane=1):
    first = hold_start // config.ticks_per_bar
    final = next_start // config.ticks_per_bar
    generator = Generator(config)
    bars = [generator.plan_bar(index) for index in range(first, final + 1)]
    for bar in bars:
        bar["notes"] = []
    bars[0]["notes"].append({"id": "hold", "tick": hold_start, "end_tick": hold_end,
                             "lane": lane, "role": "bass", "velocity": 80})
    bars[-1]["notes"].append({"id": "following", "tick": next_start, "end_tick": next_start,
                              "lane": lane, "role": "hat", "velocity": 80})
    return bars


class HoldClearanceTests(unittest.TestCase):
    def test_old_default_tail_contact_is_rejected(self):
        # Seed 20261211 at level 5 formerly put b12-n3 at the end of b12-n1.
        config = Config(bars_per_section=8)
        bars = fixture_bars(config, 23280, 23760, 23760)
        report = audit_bars(bars, config)
        self.assertEqual(report["status"], "failed")
        self.assertTrue(any("hold release interval" in e for e in report["errors"]))

    def test_audit_rejects_interior_touching_and_short_positive_gaps(self):
        config = Config()
        for following in (840, 960, 1080):
            with self.subTest(following=following):
                report = audit_bars(fixture_bars(config, 480, 960, following), config)
                self.assertEqual(report["status"], "failed")
                self.assertTrue(any("hold release interval" in e for e in report["errors"]))
        self.assertEqual(audit_bars(fixture_bars(config, 480, 960, 1200), config)["status"], "passed")

    def test_release_clearance_applies_across_bar_boundary(self):
        config = Config()
        bars = fixture_bars(config, 1800, 2160, 2280)
        self.assertEqual(len(bars), 2)
        report = audit_bars(bars, config)
        self.assertTrue(any("hold release interval" in e for e in report["errors"]))
        bars[-1]["notes"][-1].update(tick=2400, end_tick=2400)
        self.assertEqual(audit_bars(bars, config)["status"], "passed")

    def test_zero_onset_interval_still_requires_one_grid_step_after_hold(self):
        config = Config(min_lane_interval_ms=0)
        contact = fixture_bars(config, 480, 960, 960)
        self.assertTrue(any("hold release interval" in e for e in audit_bars(contact, config)["errors"]))
        spaced = deepcopy(contact)
        spaced[-1]["notes"][-1].update(tick=1080, end_tick=1080)
        self.assertEqual(audit_bars(spaced, config)["status"], "passed")
        generated = Generator(config, PROFILE).next_bars(128)
        self.assert_stream_clear(generated, config)

    def test_generated_streams_keep_clearance_across_batches_and_bars(self):
        for bpm in (80, 200):
            for difficulty in (5, 10):
                with self.subTest(bpm=bpm, difficulty=difficulty):
                    config = Config(bpm=bpm, difficulty=difficulty)
                    generator = Generator(config, PROFILE)
                    bars = []
                    for count in (1, 7, 8, 16, 31, 1, 64):
                        bars.extend(generator.next_bars(count))
                    self.assert_stream_clear(bars, config)
                    self.assertEqual(audit_bars(bars, config)["status"], "passed")

    def assert_stream_clear(self, bars, config):
        required = max(config.ticks_per_step, config.minimum_lane_ticks)
        last = {}
        hold_followups = 0
        for note in sorted((n for b in bars for n in b["notes"]), key=lambda n: (n["tick"], n["lane"])):
            previous = last.get(note["lane"])
            if previous and previous["end_tick"] > previous["tick"]:
                hold_followups += 1
                self.assertGreaterEqual(note["tick"] - previous["end_tick"], required,
                                        f"Hold {previous['id']} conflicts with {note['id']}")
            last[note["lane"]] = note
        self.assertGreater(hold_followups, 0)


if __name__ == "__main__":
    unittest.main()
