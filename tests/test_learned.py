"""Constraint and reproducibility checks for the learned chart runtime."""
from dataclasses import asdict
import hashlib
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from infinite_chart.chart_model import ChartTransformer, ModelConfig
from infinite_chart.core import Config, audit_bars
from infinite_chart.learned import LearnedGenerator, LearnedPolicy, build_generator_factory
from infinite_chart.music import arrange_bar, backbone_audit


class BiasedModel(nn.Module):
    """Prefer illegal four-key chords to exercise conditional masking."""

    def __init__(self, holds=False, context_steps=8):
        super().__init__()
        self.config = ModelConfig(d_model=8, n_layers=1, n_heads=1, feedforward=16,
                                  dropout=0, context_steps=context_steps)
        bias = torch.full((16,), 3.0)
        bias[0] = -2
        bias[15] = 20
        self.register_buffer("bias", bias)
        self.holds = holds
        self.seen = []

    def encode(self, previous_masks, previous_durations, phase, controls):
        self.seen.append((previous_masks.clone(), previous_durations.clone(), phase.clone()))
        return controls.clone()

    def mask_head(self, hidden):
        return self.bias.expand(*hidden.shape[:-1], 16)

    def duration_logits(self, hidden, masks):
        logits = torch.full((*hidden.shape[:-1], 4, 9), -30.0)
        logits[..., 8 if self.holds else 0] = 30
        return logits


def tiny_policy():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(713)
        model = ChartTransformer(ModelConfig(d_model=32, n_layers=1, n_heads=4,
                                            feedforward=64, dropout=0.1, context_steps=16))
    return LearnedPolicy(model)


class LearnedRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_stamina_keeps_learned_chorus_controls_through_multiple_palette_cycles(self):
        for hold_mode in ("rice", "rice_hybrid", "ln_hybrid"):
            with self.subTest(hold_mode=hold_mode):
                policy = LearnedPolicy(BiasedModel(holds=True))
                cfg = Config(seed=114514, bpm=280, difficulty=10, hold_mode=hold_mode, game_mode="stamina")
                expected = LearnedGenerator(cfg, {}, policy).next_bars(130)
                generator = LearnedGenerator(cfg, {}, policy)
                actual = generator.next_bars(31) + generator.next_bars(17) + generator.next_bars(16) + generator.next_bars(66)
                self.assertEqual(expected, actual)
                self.assertTrue(all(b["section"] == "chorus" and b["target_intensity"] == .95 for b in actual[32:]))
                report = audit_bars(actual, cfg)
                self.assertEqual(report["status"], "passed", report["errors"][:5])
                self.assertTrue(backbone_audit([arrange_bar(b, cfg) for b in actual])["passed"])
                budgets = [b["diagnostics"]["requested_notes"] for b in actual[32:]]
                self.assertEqual(min(budgets), max(budgets))
                self.assertGreater(len(actual[64]["notes"]), 0)

    def test_normal_mode_preserves_learned_sampling(self):
        policy = tiny_policy()
        implicit = LearnedGenerator(Config(seed=114514), {}, policy).next_bars(8)
        explicit = LearnedGenerator(Config(seed=114514, game_mode="normal"), {}, policy).next_bars(8)
        self.assertEqual(implicit, explicit)

    def test_hold_presets_override_conflicting_logits_without_losing_constraints(self):
        for mode in ("rice", "ln_hybrid"):
            for bpm in (80, 280):
                for level in (1, 10):
                    with self.subTest(mode=mode, bpm=bpm, difficulty=level):
                        # Rice opposes a hold-only model. LN Hybrid opposes tap-only logits.
                        policy = LearnedPolicy(BiasedModel(holds=mode == "rice"))
                        cfg = Config(seed=1919810, bpm=bpm, difficulty=level, hold_mode=mode)
                        expected = LearnedGenerator(cfg, {}, policy).next_bars(66)
                        generator = LearnedGenerator(cfg, {}, policy)
                        actual = generator.next_bars(7) + generator.next_bars(57) + generator.next_bars(2)
                        self.assertEqual(expected, actual)
                        report = audit_bars(actual, cfg)
                        self.assertEqual(report["status"], "passed", report["errors"][:5])
                        self.assertTrue(backbone_audit([arrange_bar(b, cfg) for b in actual])["passed"])
                        notes = [n for b in actual for n in b["notes"]]
                        holds = sum(n["end_tick"] > n["tick"] for n in notes)
                        self.assertGreater(len(notes), 0)
                        if mode == "rice":
                            self.assertEqual(holds, 0)
                        else:
                            self.assertEqual(holds, (3 * len(notes) + 4) // 5)
                            self.assertGreaterEqual(report["hold_fraction"], .60)

    def test_explicit_rice_hybrid_keeps_the_current_learned_sampling(self):
        policy = tiny_policy()
        expected = LearnedGenerator(Config(seed=114514), {}, policy).next_bars(8)
        actual = LearnedGenerator(Config(seed=114514, hold_mode="rice_hybrid"), {}, policy).next_bars(8)
        self.assertEqual(expected, actual)

    def test_real_model_sampling_is_seeded_and_batch_independent(self):
        policy = tiny_policy()
        cfg = Config(seed=114514, difficulty=7.3)
        expected = LearnedGenerator(cfg, {}, policy).next_bars(4)
        generator = LearnedGenerator(cfg, {}, policy)
        actual = generator.next_bars(1) + generator.next_bars(3)
        self.assertEqual(expected, actual)
        self.assertEqual(audit_bars(actual, cfg)["status"], "passed")
        different = LearnedGenerator(Config(seed=1919810, difficulty=7.3), {}, policy).next_bars(4)
        self.assertNotEqual([b["notes"] for b in actual], [b["notes"] for b in different])
        self.assertFalse(generator.is_trained)

    def test_masking_rejects_illegal_chords_and_preserves_holds_across_loops(self):
        model = BiasedModel(holds=True)
        policy = LearnedPolicy(model)
        cfg = Config(seed=114514, difficulty=10)
        generator = LearnedGenerator(cfg, {}, policy)
        bars = generator.next_bars(16) + generator.next_bars(cfg.bars_per_loop - 8)
        report = audit_bars(bars, cfg)
        self.assertEqual(report["status"], "passed", report["errors"][:5])
        self.assertGreater(report["hold_fraction"], 0.5)
        self.assertEqual(report["loops_represented"], 2)
        self.assertTrue(any(b["diagnostics"]["constraint_forced_empty_steps"] for b in bars))
        self.assertGreater(sum(b["diagnostics"]["mean_raw_invalid_probability"] for b in bars) / len(bars), .99)
        self.assertTrue(all(b["diagnostics"]["model_context_steps"] <= 7 for b in bars))
        self.assertTrue(backbone_audit([arrange_bar(b, cfg) for b in bars])["passed"])
        for b in bars:
            self.assertLessEqual(len(b["notes"]), b["diagnostics"]["requested_notes"])
            self.assertTrue(all(n["end_tick"] <= (b["loop"] + 1) * cfg.bars_per_loop * cfg.ticks_per_bar
                                for n in b["notes"]))
        # Only accepted lane masks, never the raw four-key preference, become input.
        self.assertTrue(all(not (record[0] == 15).any() for record in model.seen))

    def test_sliding_context_has_real_previous_events_and_single_origin_bos(self):
        model = BiasedModel(context_steps=4)
        cfg = Config(seed=20261211, difficulty=5)
        bars = LearnedGenerator(cfg, {}, LearnedPolicy(model)).next_bars(2)
        by_step = {}
        for bar in bars:
            for note in bar["notes"]:
                step = note["tick"] // cfg.ticks_per_step
                by_step[step] = by_step.get(step, 0) | (1 << note["lane"])
        for step, (previous, durations, phases) in enumerate(model.seen):
            start = max(0, step - 3)
            expected = [16 if current == 0 else by_step.get(current - 1, 0)
                        for current in range(start, step + 1)]
            self.assertEqual(previous.tolist(), [expected])
            self.assertEqual(phases.tolist(), [[current % 16 for current in range(start, step + 1)]])
            self.assertEqual(durations.shape, (1, len(expected), 4))

    def test_holds_clip_at_the_new_loop_end_and_cross_the_former_boundary(self):
        class LastStepHoldModel(BiasedModel):
            def encode(self, previous_masks, previous_durations, phase, controls):
                return phase[..., None].float()

            def mask_head(self, hidden):
                logits = torch.full((*hidden.shape[:-1], 16), -1000.)
                last = hidden[..., 0] == 15
                logits[..., 0] = torch.where(last, -1000., 1000.)
                logits[..., 1] = torch.where(last, 1000., -1000.)
                return logits

            def duration_logits(self, hidden, masks):
                return (torch.arange(9).float() * 1000).expand(*hidden.shape[:-1], 4, 9)

        cfg = Config(seed=114514, difficulty=10)
        policy = LearnedPolicy(LastStepHoldModel())
        for index in (31, cfg.bars_per_loop - 1):
            generator = LearnedGenerator(cfg, {}, policy)
            generator.next_bar_index = index
            bar = generator.next_bars(1)[0]
            self.assertEqual(len(bar["notes"]), 1)
            hold = bar["notes"][0]
            self.assertEqual(hold["tick"], bar["end_tick"] - cfg.ticks_per_step)
            if index == 31:
                self.assertEqual(hold["end_tick"], hold["tick"] + 8 * cfg.ticks_per_step)
                self.assertGreater(hold["end_tick"], bar["end_tick"])
            else:
                self.assertEqual(hold["end_tick"], cfg.bars_per_loop * cfg.ticks_per_bar)

    def test_difficulty_changes_budget_and_aggregate_density(self):
        policy = LearnedPolicy(BiasedModel())
        counts = []
        for level in (1, 5, 10):
            cfg = Config(seed=20261211, difficulty=level)
            bars = LearnedGenerator(cfg, {}, policy).next_bars(cfg.bars_per_loop)
            report = audit_bars(bars, cfg)
            self.assertEqual(report["status"], "passed", report["errors"][:5])
            self.assertGreater(report["section_note_rate_hz"]["chorus"], report["section_note_rate_hz"]["intro"])
            counts.append(report["notes"])
            self.assertTrue(all(b["diagnostics"]["budget_shortfall"] >= 0 for b in bars))
        self.assertLess(counts[0], counts[1])
        self.assertLess(counts[1], counts[2])

    def test_full_context_retains_training_bar_phase_alignment(self):
        model = BiasedModel(context_steps=128)
        cfg = Config(seed=910)
        bars = LearnedGenerator(cfg, {}, LearnedPolicy(model)).next_bars(10)
        by_step = {}
        for bar in bars:
            for note in bar["notes"]:
                step = note["tick"] // cfg.ticks_per_step
                by_step[step] = by_step.get(step, 0) | (1 << note["lane"])
        self.assertGreater(len(model.seen), 128)
        for step, (previous, durations, phases) in enumerate(model.seen):
            length = phases.shape[1]
            self.assertLessEqual(length, 128)
            self.assertEqual(phases.tolist(), [[i % 16 for i in range(length)]])
            start = step + 1 - length
            expected_first = 16 if start == 0 else by_step.get(start - 1, 0)
            self.assertEqual(int(previous[0, 0]), expected_first)
            self.assertEqual(int(previous[0, -1]), 16 if step == 0 else by_step.get(step - 1, 0))
            if step >= 128:
                self.assertGreaterEqual(length, 113)

    def test_sessions_do_not_share_sampling_state(self):
        policy = LearnedPolicy(BiasedModel())
        cfg = Config(seed=910)
        expected = LearnedGenerator(cfg, {}, policy).next_bars(4)
        a, b = LearnedGenerator(cfg, {}, policy), LearnedGenerator(Config(seed=5), {}, policy)
        actual = a.next_bars(2)
        b.next_bars(3)
        actual += a.next_bars(2)
        self.assertEqual(expected, actual)

    def test_configuration_and_sampling_fail_clearly(self):
        policy = LearnedPolicy(BiasedModel())
        with self.assertRaisesRegex(ValueError, "sixteen grid steps"):
            LearnedGenerator(Config(subdivisions_per_beat=8), {}, policy)
        for value in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                LearnedGenerator(Config(), {}, policy, temperature=value)

    def test_checkpoint_factory_shares_policy_and_records_provenance(self):
        temporary_root = Path(__file__).resolve().parents[1] / "artifacts/test_tmp"
        temporary_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as temporary:
            path = Path(temporary) / "test-model.pt"
            policy = tiny_policy()
            torch.save({"checkpoint_schema": 1, "model_config": asdict(policy.model.config),
                        "model_state": policy.model.state_dict(), "global_step": 12,
                        "training_performed": True, "epoch": 1, "seed": 91}, path)
            before = torch.get_rng_state().clone()
            factory = build_generator_factory(path)
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            a, b = factory(Config(), {}), factory(Config(seed=2), {})
            self.assertIs(a.policy, b.policy)
            self.assertTrue(a.is_trained)
            self.assertTrue(a.provenance["is_trained"])
            self.assertEqual(a.provenance["checkpoint_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(a.provenance["optimizer_steps"], 12)
            self.assertEqual(a.provenance["training_seed"], 91)
        with self.assertRaises(FileNotFoundError):
            LearnedPolicy(temporary_root / "nonexistent-model.pt")


if __name__ == "__main__":
    unittest.main()
