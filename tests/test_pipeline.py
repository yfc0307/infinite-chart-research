from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import wave

from infinite_chart.core import Config, Generator, audit_bars
from infinite_chart.export import render_wav, write_midi, write_osu
from infinite_chart.music import arrange_bar, backbone_audit
from infinite_chart.server import make_server
from infinite_chart.timing import check_rigid_translation, onset_error_report


class PipelineTests(unittest.TestCase):
    def test_short_boundary_hold_keeps_its_exact_duration(self):
        cfg = Config()
        bar = Generator(cfg).plan_bar(cfg.bars_per_loop - 1)
        bar["notes"] = [{"id": "short-bass", "tick": bar["end_tick"] - 120,
                         "end_tick": bar["end_tick"], "lane": 0, "role": "bass", "velocity": 80}]
        arranged = arrange_bar(bar, cfg)
        event = next(e for e in arranged["music"] if e["backbone"])
        self.assertEqual(event["end_tick"], bar["end_tick"])
        self.assertTrue(backbone_audit([arranged])["passed"])
        event["end_tick"] += 120
        self.assertFalse(backbone_audit([arranged])["passed"])

    def test_backbone_identity_and_corruption_detection(self):
        cfg = Config()
        bars = [arrange_bar(b, cfg) for b in Generator(cfg).next_bars(64)]
        self.assertTrue(backbone_audit(bars)["passed"])
        event = next(e for e in bars[0]["music"] if e["backbone"])
        event["tick"] += 1
        self.assertFalse(backbone_audit(bars)["passed"])

    def test_exports_keep_event_timing_and_generate_valid_audio(self):
        cfg = Config(bpm=137.5)
        bars = [arrange_bar(b, cfg) for b in Generator(cfg).next_bars(4)]
        workspace_temp = Path(__file__).resolve().parents[1] / "artifacts/test_tmp"
        workspace_temp.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=workspace_temp) as temporary:
            root = Path(temporary)
            write_midi(root / "music.mid", bars, cfg)
            write_osu(root / "chart.osu", bars, cfg)
            report = render_wav(root / "preview.wav", bars, cfg, 12000)
            midi = (root / "music.mid").read_bytes()
            self.assertEqual(midi[:4], b"MThd")
            self.assertEqual(int.from_bytes(midi[12:14], "big"), 480)
            self.assertEqual(midi.count(b"MTrk"), int.from_bytes(midi[10:12], "big"))
            objects = (root / "chart.osu").read_text().split("[HitObjects]\n")[1].strip().splitlines()
            expected = [n for b in bars for n in b["notes"]]
            self.assertEqual(len(objects), len(expected))
            for line, note in zip(objects, expected):
                parts = line.split(",")
                self.assertEqual(int(parts[0]), 64 + 128 * note["lane"])
                self.assertEqual(int(parts[2]), round(cfg.tick_to_seconds(note["tick"]) * 1000))
            with wave.open(str(root / "preview.wav")) as wav:
                self.assertEqual(wav.getframerate(), 12000)
                self.assertEqual(wav.getsampwidth(), 2)
                self.assertEqual(wav.getnframes(), cfg.tick_to_sample(4 * cfg.ticks_per_bar, 12000) + 12000)
            self.assertLessEqual(report["maximum_scheduling_rounding_error_ms"], 1000 / 12000 / 2 + 1e-8)
            self.assertEqual(report["clipped_pcm_samples"], 0)
            self.assertGreater(report["output_peak"], .01)


class AlignmentTests(unittest.TestCase):
    def test_matching_does_not_reuse_an_observed_onset(self):
        refs = [{"time": 0., "role": "kick"}, {"time": .08, "role": "kick"}]
        obs = [{"time": .04, "role": "kick"}]
        report = onset_error_report(refs, obs)
        self.assertEqual(report["matched"], 1)
        self.assertEqual(report["unmatched_reference"], 1)

    def test_rigid_translation_does_not_remove_jitter(self):
        refs = [{"time": i * .5, "role": "kick"} for i in range(4)]
        obs = [{"time": e["time"] + offset, "role": e["role"]}
               for e, offset in zip(refs, (.01, .02, .03, .04))]
        result = onset_error_report(refs, obs)
        self.assertAlmostEqual(result["translation_ms"], 25)
        self.assertAlmostEqual(result["timing"]["signed_std_ms"], result["timing"]["residual_std_ms"])
        self.assertAlmostEqual(result["timing"]["residual_mean_ms"], 0)

    def test_translation_cap_retains_large_residual(self):
        refs = [{"time": i * .5, "role": "hat"} for i in range(4)]
        obs = [{"time": e["time"] + .080, "role": "hat"} for e in refs]
        result = onset_error_report(refs, obs)
        self.assertAlmostEqual(result["translation_ms"], 25)
        self.assertAlmostEqual(result["timing"]["residual_mean_ms"], 55)

    def test_shift_can_break_a_boundary_even_with_rigid_internal_spacing(self):
        cfg = Config()
        previous = [{"tick": 1680, "end_tick": 1920, "lane": 0}]
        candidate = [{"tick": 1920, "end_tick": 1920, "lane": 0}]
        original = deepcopy(candidate)
        self.assertTrue(check_rigid_translation(previous, candidate, [], cfg, 0)["passed"])
        shifted = check_rigid_translation(previous, candidate, [], cfg, -20)
        self.assertFalse(shifted["passed"])
        self.assertFalse(shifted["absolute_grid_preserved"])
        self.assertEqual(candidate, original)


class LocalServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = make_server(0, profile={})
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def post(self, path, data):
        request = Request(self.base + path, json.dumps(data).encode(), {"Content-Type": "application/json"})
        with urlopen(request, timeout=10) as response:
            return json.load(response)

    def test_player_loads_its_judgement_and_feedback_modules(self):
        with urlopen(self.base + "/") as response:
            page = response.read().decode("utf-8")
        for route in ("/judgement.js", "/play-feedback.js"):
            self.assertIn(f'src="{route}"', page)
            with urlopen(self.base + route) as response:
                self.assertEqual(response.status, 200)
                self.assertIn("javascript", response.headers["Content-Type"])
                self.assertGreater(len(response.read()), 500)

    def test_stream_continuation_matches_single_generation(self):
        initial = self.post("/api/session", {"seed": 910, "bpm": 150})
        following = self.post("/api/next", {"session_id": initial["session_id"], "count": 8, "start_bar": 16})
        cfg = Config(**initial["config"])
        expected = [arrange_bar(b, cfg) for b in Generator(cfg).next_bars(24)]
        combined = initial["bars"] + following["bars"]
        self.assertEqual(expected, combined)
        self.assertEqual(audit_bars(combined, cfg)["status"], "passed")

    def test_lost_response_can_be_retried_without_skipping_bars(self):
        initial = self.post("/api/session", {"seed": 912, "bpm": 150})
        request = {"session_id": initial["session_id"], "count": 8, "start_bar": 16}
        original_response = self.post("/api/next", request)
        retry = self.post("/api/next", request)
        self.assertEqual(original_response, retry)
        with self.assertRaises(HTTPError):
            self.post("/api/next", {**request, "start_bar": 32})
        following = self.post("/api/next", {**request, "start_bar": 24})
        cfg = Config(**initial["config"])
        expected = [arrange_bar(b, cfg) for b in Generator(cfg).next_bars(32)]
        self.assertEqual(expected, initial["bars"] + retry["bars"] + following["bars"])

    def test_invalid_requests_fail_without_corrupting_service(self):
        for path, body in [("/api/session", {"bpm": 0}), ("/api/next", {"session_id": "unknown"}),
                           ("/api/session", {"seed": 1.5}), ("/api/session", {"difficulty": 10.1}),
                           ("/api/session", {"difficulty": True}), ("/api/session", {"difficulty": 0}),
                           ("/api/session", {"bpm": 281}), ("/api/session", {"bpm": 79}),
                           ("/api/session", {"bpm": 137.5}), ("/api/session", {"bpm": True}),
                           ("/api/session", {"hold_mode": []}), ("/api/session", {"hold_mode": {}}),
                           ("/api/session", {"hold_mode": None}), ("/api/session", {"hold_mode": "unknown"}),
                           ("/api/session", {"game_mode": None}), ("/api/session", {"game_mode": []}),
                           ("/api/session", {"game_mode": {}}), ("/api/session", {"game_mode": "unknown"})]:
            with self.assertRaises(HTTPError) as caught:
                self.post(path, body)
            self.assertEqual(caught.exception.code, 400)
        with urlopen(self.base + "/api/health") as response:
            self.assertEqual(json.load(response)["status"], "ok")

    def test_session_preserves_hold_modes_at_280_bpm(self):
        for mode in ("rice", "rice_hybrid", "ln_hybrid"):
            with self.subTest(mode=mode):
                initial = self.post("/api/session", {"seed": 114514, "bpm": 280, "hold_mode": mode})
                self.assertEqual(initial["config"]["hold_mode"], mode)
                self.assertEqual(initial["config"]["bpm"], 280)
                following = self.post("/api/next", {"session_id": initial["session_id"], "start_bar": 16, "count": 8})
                cfg = Config(**initial["config"])
                bars = initial["bars"] + following["bars"]
                self.assertEqual(audit_bars(bars, cfg)["status"], "passed")
                self.assertTrue(backbone_audit(bars)["passed"])
                notes = [n for b in bars for n in b["notes"]]
                holds = sum(n["end_tick"] > n["tick"] for n in notes)
                if mode == "rice":
                    self.assertEqual(holds, 0)
                elif mode == "ln_hybrid":
                    self.assertEqual(holds, (3 * len(notes) + 4) // 5)

    def test_stamina_session_stays_chorus_after_refills_and_palette_boundaries(self):
        initial = self.post("/api/session", {"seed": 114514, "bpm": 280, "difficulty": 10,
                                             "hold_mode": "ln_hybrid", "game_mode": "stamina"})
        self.assertEqual(initial["config"]["game_mode"], "stamina")
        bars = initial["bars"]
        for start in (16, 48, 80, 112):
            result = self.post("/api/next", {"session_id": initial["session_id"], "start_bar": start, "count": 32})
            bars += result["bars"]
        cfg = Config(**initial["config"])
        self.assertEqual([b["section"] for b in bars], ["intro"] * 16 + ["buildup"] * 16 + ["chorus"] * 112)
        self.assertTrue(all(b["target_intensity"] == .95 for b in bars[32:]))
        self.assertEqual(audit_bars(bars, cfg)["status"], "passed")
        self.assertTrue(backbone_audit(bars)["passed"])

    def test_session_preserves_fractional_difficulty_and_changes_density(self):
        low = self.post("/api/session", {"seed": 910, "bpm": 150, "difficulty": 1.0})
        middle = self.post("/api/session", {"seed": 910, "bpm": 150, "difficulty": 3.7})
        high = self.post("/api/session", {"seed": 910, "bpm": 150, "difficulty": 10.0})
        self.assertEqual(middle["config"]["difficulty"], 3.7)
        self.assertLess(sum(len(b["notes"]) for b in low["bars"]),
                        sum(len(b["notes"]) for b in high["bars"]))


if __name__ == "__main__":
    unittest.main()
