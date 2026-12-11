"""Causality, supervision, segment isolation and checkpoint regressions."""
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from infinite_chart.chart_model import (BOS_MASK, ChartTransformer, ChartWindowDataset,
                                       ModelConfig, load_chart_checkpoint, loss_terms)
from infinite_chart.train_chart import atomic_checkpoint, rng_state, restore_rng


class ChartModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def model(self):
        torch.manual_seed(17)
        return ChartTransformer(ModelConfig(d_model=24, n_layers=2, n_heads=4,
                                            feedforward=48, dropout=0, context_steps=16))

    def batch(self):
        torch.manual_seed(91)
        return (torch.randint(0, 17, (2, 16)), torch.randint(0, 9, (2, 16, 4)),
                torch.arange(16)[None].expand(2, -1), torch.rand(2, 16, 3))

    def test_future_inputs_cannot_change_earlier_predictions(self):
        model = self.model().eval()
        masks, durations, phase, controls = self.batch()
        with torch.no_grad():
            original, _ = model(masks, durations, phase, controls)
            masks[:, 9:] = (masks[:, 9:] + 3) % 17
            durations[:, 9:] = (durations[:, 9:] + 4) % 9
            controls[:, 9:] = 10
            changed, _ = model(masks, durations, phase, controls)
        torch.testing.assert_close(original[:, :9], changed[:, :9], atol=1e-6, rtol=1e-6)
        self.assertFalse(torch.allclose(original[:, 9:], changed[:, 9:]))

    def test_target_mask_conditions_only_duration_head(self):
        model = self.model().eval()
        inputs = self.batch()
        with torch.no_grad():
            a_mask, a_duration = model(*inputs, target_masks=torch.zeros(2, 16, dtype=torch.long))
            b_mask, b_duration = model(*inputs, target_masks=torch.full((2, 16), 15, dtype=torch.long))
        torch.testing.assert_close(a_mask, b_mask)
        self.assertFalse(torch.allclose(a_duration, b_duration))
        self.assertFalse(torch.equal(model.layers[0].self_attn.in_proj_weight,
                                     model.layers[1].self_attn.in_proj_weight))

    def test_padding_and_non_onset_lanes_have_no_duration_loss(self):
        masks = torch.randn(1, 3, 16, requires_grad=True)
        durations = torch.randn(1, 3, 4, 9, requires_grad=True)
        target = torch.tensor([[1, 2, 15]])
        held = torch.tensor([[[2, 0, 0, 0], [0, 0, 0, 0], [8, 8, 8, 8]]])
        valid = torch.tensor([[True, True, False]])
        result = loss_terms(masks, durations, target, held, valid)
        result["loss"].backward()
        self.assertEqual(result["duration_count"].item(), 2)
        self.assertEqual(durations.grad[0, 0, 1:].abs().sum().item(), 0)
        self.assertEqual(durations.grad[0, 2].abs().sum().item(), 0)
        self.assertEqual(masks.grad[0, 2].abs().sum().item(), 0)
        self.assertGreater(durations.grad[0, 0, 0].abs().sum().item(), 0)

    def test_optimizer_updates_model_and_checkpoint_restores_predictions(self):
        model = self.model()
        inputs = self.batch()
        target = torch.ones(2, 16, dtype=torch.long)
        duration_target = torch.zeros(2, 16, 4, dtype=torch.long)
        valid = torch.ones(2, 16, dtype=torch.bool)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.005)
        with torch.no_grad():
            before = loss_terms(*model(*inputs, target_masks=target), target, duration_target, valid)["loss"].item()
        for _ in range(12):
            optimizer.zero_grad()
            loss = loss_terms(*model(*inputs, target_masks=target), target, duration_target, valid)["loss"]
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            expected = model(*inputs, target_masks=target)
            after = loss_terms(*expected, target, duration_target, valid)["loss"].item()
        self.assertLess(after, before * .5)
        workspace = Path(__file__).resolve().parents[1] / "artifacts/test_tmp"
        workspace.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=workspace) as directory:
            path = Path(directory) / "checkpoint.pt"
            atomic_checkpoint(path, {"checkpoint_schema": 1, "model_config": asdict(model.config),
                                     "model_state": model.state_dict(), "epoch": 1})
            loaded, metadata = load_chart_checkpoint(path)
            self.assertEqual(metadata["epoch"], 1)
            with torch.no_grad():
                actual = loaded(*inputs, target_masks=target)
            torch.testing.assert_close(actual[0], expected[0])
            torch.testing.assert_close(actual[1], expected[1])

    def test_rng_restore_reproduces_model_and_loader_randomness(self):
        generator = torch.Generator().manual_seed(12)
        saved = rng_state(generator)
        expected = (torch.rand(5), torch.randperm(8, generator=generator), np.random.rand(4))
        restore_rng(saved, generator)
        actual = (torch.rand(5), torch.randperm(8, generator=generator), np.random.rand(4))
        torch.testing.assert_close(actual[0], expected[0])
        torch.testing.assert_close(actual[1], expected[1])
        np.testing.assert_array_equal(actual[2], expected[2])

    def test_windows_preserve_split_and_segment_boundaries(self):
        workspace = Path(__file__).resolve().parents[1] / "artifacts/test_tmp"
        workspace.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=workspace) as directory:
            root = Path(directory)
            entries = []
            for name, mask, split, size in (("a", 1, "train", 20), ("b", 8, "train", 3), ("c", 15, "test", 8)):
                np.savez(root / f"{name}.npz", masks=np.full(size, mask, np.uint8),
                         durations=np.zeros((size, 4), np.uint8), controls=np.zeros((size, 3), np.float32),
                         phase=np.arange(size, dtype=np.uint8) % 16)
                entries.append({"path": f"{name}.npz", "split": split, "chart_id": name,
                                "song_id": name, "steps": size, "bpm": 150})
            (root / "dataset.json").write_text(json.dumps({"schema_version": 1, "segments": entries}))
            dataset = ChartWindowDataset(root, "train", context_steps=8)
            self.assertEqual(len(dataset), 4)
            first, continuation, second_song = dataset[0], dataset[1], dataset[3]
            self.assertEqual(first["previous_masks"][0].item(), BOS_MASK)
            self.assertEqual(continuation["previous_masks"][0].item(), 1)
            self.assertEqual(second_song["previous_masks"][0].item(), BOS_MASK)
            self.assertEqual(second_song["valid"].sum().item(), 3)
            self.assertEqual(set(second_song["target_masks"][:3].tolist()), {8})
            self.assertNotIn("c", [segment["song_id"] for segment in dataset.segments])


if __name__ == "__main__":
    unittest.main()
