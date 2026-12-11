"""Music causality, observed-label masking, dataset integrity and count metrics."""
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

from infinite_chart.chart_model import file_sha256
from infinite_chart.music_model import (MusicModelConfig, MusicTransformer, MusicWindowDataset,
                                        load_music_checkpoint, loss_terms, pitch_histograms,
                                        zero_chart_conditions)
from infinite_chart.train_chart import atomic_checkpoint
from infinite_chart.train_music import evaluate


class MusicModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def model(self):
        torch.manual_seed(9)
        return MusicTransformer(MusicModelConfig(d_model=24, n_layers=2, n_heads=4,
                                                 feedforward=48, dropout=0, context_steps=16))

    def batch(self):
        torch.manual_seed(41)
        batch = {"chart_masks": torch.ones(2, 16, dtype=torch.long),
                 "chart_durations": torch.zeros(2, 16, 4, dtype=torch.long),
                 "chart_roles": torch.zeros(2, 16, 4, dtype=torch.long),
                 "phase": torch.arange(16)[None].expand(2, -1),
                 "bpm": torch.full((2, 16), 150.),
                 "anchors": torch.zeros(2, 16, 4, 3, dtype=torch.long),
                 "anchor_valid": torch.zeros(2, 16, 4, dtype=torch.bool),
                 "background": torch.zeros(2, 16, 12, 3, dtype=torch.long),
                 "background_count": torch.full((2, 16), 2, dtype=torch.long),
                 "valid": torch.ones(2, 16, dtype=torch.bool), "song_id": ["a", "b"]}
        batch["chart_roles"][..., 0] = 6
        batch["anchors"][..., 0, :] = torch.tensor([60, 2, 0])
        batch["anchor_valid"][..., 0] = True
        batch["background"][..., 0, :] = torch.tensor([48, 4, 4])
        batch["background"][..., 1, :] = torch.tensor([67, 2, 0])
        for name in ("anchors", "anchor_valid", "background", "background_count"):
            batch["previous_" + name] = torch.zeros_like(batch[name])
            batch["previous_" + name][:, 1:] = batch[name][:, :-1]
        return batch

    def test_music_model_is_causal_and_uses_current_chart(self):
        model, batch = self.model().eval(), self.batch()
        with torch.no_grad():
            original = model(batch)
            changed = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            changed["chart_masks"][:, 9:] = 15
            changed["chart_roles"][:, 9:] = 7
            changed["previous_background"][:, 9:, :, 0] = 99
            changed["previous_background_count"][:, 9:] = 12
            later = model(changed)
        for key in original:
            torch.testing.assert_close(original[key][:, :9], later[key][:, :9], atol=1e-6, rtol=1e-6)
        self.assertFalse(torch.allclose(original["anchor_pitch"][:, 9:], later["anchor_pitch"][:, 9:]))
        self.assertFalse(torch.equal(model.layers[0].self_attn.in_proj_weight, model.layers[1].self_attn.in_proj_weight))

    def test_targets_do_not_leak_and_count_conditions_only_background_attributes(self):
        model, batch = self.model().eval(), self.batch()
        with torch.no_grad():
            hidden = model.encode(batch)
            first = model.decode(hidden, torch.zeros(2, 16, dtype=torch.long))
            second = model.decode(hidden, torch.full((2, 16), 12, dtype=torch.long))
            batch["anchors"][:] = 0
            batch["background"][:] = 0
            batch["background_count"][:] = 12
            torch.testing.assert_close(hidden, model.encode(batch))
        for name in ("anchor_pitch", "anchor_duration", "anchor_family", "background_count"):
            torch.testing.assert_close(first[name], second[name])
        self.assertFalse(torch.allclose(first["background_pitch"], second["background_pitch"]))

    def test_absent_history_slot_values_do_not_change_encoding(self):
        model, batch = self.model().eval(), self.batch()
        with torch.no_grad():
            expected = model.encode(batch)
            batch["previous_anchors"][..., 1:, 0] = 99
            batch["previous_anchors"][..., 1:, 1] = 16
            batch["previous_background"][..., 2:, 2] = 16
            torch.testing.assert_close(expected, model.encode(batch))

    def test_inactive_and_padded_labels_have_zero_gradient(self):
        batch = self.batch()
        batch["valid"][:, 12:] = False
        logits = self.model()(batch, counts=batch["background_count"])
        for tensor in logits.values():
            tensor.retain_grad()
        terms = loss_terms(logits, batch)
        terms["loss"].backward()
        self.assertEqual(terms["count_count"].item(), 24)
        self.assertEqual(terms["anchor_pitch_count"].item(), 24)
        self.assertEqual(terms["background_pitch_count"].item(), 48)
        for name, value in logits.items():
            self.assertEqual(value.grad[:, 12:].abs().sum().item(), 0)
            if name.startswith("anchor"):
                self.assertEqual(value.grad[..., 1:, :].abs().sum().item(), 0)
            elif name != "background_count":
                self.assertEqual(value.grad[..., 2:, :].abs().sum().item(), 0)
        self.assertGreater(logits["anchor_pitch"].grad[:, :12, 0].abs().sum().item(), 0)

    def test_pitch_matching_ignores_slot_order_and_counts_duplicate_pitches(self):
        prediction = torch.tensor([[[60, 67, 60, 90]]])
        reference = torch.tensor([[[67, 60, 72, 0]]])
        active = torch.tensor([[[True, True, True, False]]])
        a = pitch_histograms(prediction, active)
        b = pitch_histograms(reference, active)
        self.assertEqual(a[0, 0, 60].item(), 2)
        self.assertEqual(torch.minimum(a, b).sum().item(), 2)
        torch.testing.assert_close(a, pitch_histograms(prediction.flip(-1), active.flip(-1)))

    def test_chart_ablation_preserves_targets_and_music_history(self):
        batch = self.batch()
        ablated = zero_chart_conditions(batch)
        self.assertEqual(ablated["chart_masks"].sum().item(), 0)
        self.assertGreater(batch["chart_masks"].sum().item(), 0)
        for name in ("anchors", "background", "background_count", "previous_anchors", "previous_background", "phase", "bpm"):
            self.assertIs(batch[name], ablated[name])

    def test_optimizer_learns_and_checkpoint_roundtrip_preserves_heads(self):
        model, batch = self.model(), self.batch()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        with torch.no_grad():
            before = loss_terms(model(batch, batch["background_count"]), batch)["loss"].item()
        for _ in range(12):
            optimizer.zero_grad()
            loss = loss_terms(model(batch, batch["background_count"]), batch)["loss"]
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            expected = model(batch, batch["background_count"])
            after = loss_terms(expected, batch)["loss"].item()
        self.assertLess(after, before * .5)
        with tempfile.TemporaryDirectory(dir=self.workspace()) as directory:
            path = Path(directory) / "model.pt"
            atomic_checkpoint(path, {"checkpoint_schema": 1, "model_kind": "chart_conditioned_music",
                                     "model_config": asdict(model.config), "model_state": model.state_dict(),
                                     "training_performed": True, "optimizer_steps": 12})
            loaded, metadata = load_music_checkpoint(path)
            self.assertEqual(metadata["optimizer_steps"], 12)
            with torch.no_grad():
                actual = loaded(batch, batch["background_count"])
            for name in expected:
                torch.testing.assert_close(expected[name], actual[name])

    def workspace(self):
        path = Path(__file__).resolve().parents[1] / "artifacts/test_tmp"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def write_dataset(self, root):
        entries = []
        for name, split, length in (("a", "train", 20), ("b", "train", 3), ("c", "val", 8)):
            arrays = {"chart_masks": np.ones(length, np.uint8),
                      "chart_durations": np.zeros((length, 4), np.uint8),
                      "chart_roles": np.zeros((length, 4), np.uint8),
                      "phase": np.arange(length, dtype=np.uint8) % 16,
                      "anchors": np.zeros((length, 4, 3), np.uint8),
                      "anchor_valid": np.zeros((length, 4), bool),
                      "background": np.zeros((length, 12, 3), np.uint8),
                      "background_count": np.ones(length, np.uint8)}
            arrays["chart_roles"][:, 0] = 6
            arrays["anchors"][:, 0] = [60, 2, 0]
            arrays["anchor_valid"][:, 0] = True
            arrays["background"][:, 0] = [48, 4, 4]
            path = root / (name + ".npz")
            np.savez(path, **arrays)
            entries.append({"path": path.name, "sha256": file_sha256(path), "split": split,
                            "chart_id": name, "song_id": name, "recording_id": name,
                            "steps": length, "bpm": 150})
        manifest = {"kind": "music", "schema_version": 1, "segments": entries}
        (root / "dataset.json").write_text(json.dumps(manifest), encoding="utf-8")
        return manifest

    def test_windows_preserve_boundaries_previous_events_and_padding(self):
        with tempfile.TemporaryDirectory(dir=self.workspace()) as directory:
            root = Path(directory)
            self.write_dataset(root)
            data = MusicWindowDataset(root, "train", context_steps=8)
            self.assertEqual(len(data), 4)
            self.assertFalse(data[0]["previous_anchor_valid"][0].any())
            self.assertEqual(data[1]["previous_anchors"][0, 0, 0].item(), 60)
            self.assertEqual(data[3]["valid"].sum().item(), 3)
            self.assertEqual(data[3]["previous_background_count"][0].item(), 0)
            self.assertNotIn("c", [s["song_id"] for s in data.segments])
            metrics = evaluate(self.model(), DataLoader(data, batch_size=2), torch.device("cpu"))
            self.assertEqual(metrics["steps"], 23)
            self.assertEqual(metrics["anchor_labels"], 23)
            self.assertEqual(metrics["background_labels"], 23)
            self.assertTrue(np.isfinite(metrics["loss"]))

    def test_loader_rejects_cross_split_sources_and_changed_hashes(self):
        with tempfile.TemporaryDirectory(dir=self.workspace()) as directory:
            root = Path(directory)
            manifest = self.write_dataset(root)
            manifest["segments"][-1]["song_id"] = "a"
            (root / "dataset.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "crosses dataset splits"):
                MusicWindowDataset(root, "train")
            manifest = self.write_dataset(root)
            with (root / "a.npz").open("ab") as handle:
                handle.write(b"changed")
            with self.assertRaisesRegex(ValueError, "segment changed"):
                MusicWindowDataset(root, "train")


if __name__ == "__main__":
    unittest.main()
