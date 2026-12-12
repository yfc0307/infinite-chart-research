"""Training-only categorical references for matched symbolic music evaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .chart_model import file_sha256
from .music_model import MusicWindowDataset
from .music_schema import BACKGROUND_SLOTS


MODES = ("unconditional", "chart_structure", "historical_roles")
HEADS = {"pitch": 128, "duration": 16, "family": 17}


def _accumulate(table, keys, labels):
    categories = table.shape[1]
    table += np.bincount(np.asarray(keys).reshape(-1) * categories
                         + np.asarray(labels).reshape(-1),
                         minlength=table.size).reshape(table.shape)


def collect_counts(dataset, mode="chart_structure"):
    """Count each retained training frame once, without overlapping windows."""
    if mode not in MODES:
        raise ValueError(f"Unknown empirical mode: {mode}")
    if dataset.split != "train":
        raise ValueError("Empirical distributions can only be fitted on training data")
    anchor_parents = 8 if mode == "historical_roles" else 2
    result = {"mode": mode, "frames": 0, "anchor_labels": 0, "background_labels": 0,
              "heads": {}}
    specifications = {"count": (13, 16, 80)}
    specifications.update({f"anchor_{name}": (classes, anchor_parents, anchor_parents * 16 * 4)
                           for name, classes in HEADS.items()})
    specifications.update({f"background_{name}": (classes, BACKGROUND_SLOTS, 13 * 16 * BACKGROUND_SLOTS)
                           for name, classes in HEADS.items()})
    for name, (classes, parents, contexts) in specifications.items():
        result["heads"][name] = {"global": np.zeros((1, classes), np.int64),
                                  "parent": np.zeros((parents, classes), np.int64),
                                  "context": np.zeros((contexts, classes), np.int64)}
    for segment in dataset.segments:
        phase = segment["phase"].astype(np.int64)
        masks = segment["chart_masks"].astype(np.int64)
        onset_count = ((masks[:, None] >> np.arange(4)) & 1).sum(-1)
        count = segment["background_count"].astype(np.int64)
        row = result["heads"]["count"]
        _accumulate(row["global"], np.zeros_like(count), count)
        _accumulate(row["parent"], phase, count)
        _accumulate(row["context"], phase * 5 + onset_count, count)
        result["frames"] += len(phase)
        for group in ("anchor", "background"):
            slots = 4 if group == "anchor" else BACKGROUND_SLOTS
            active = (segment["anchor_valid"].astype(bool) if group == "anchor"
                      else np.arange(slots) < count[:, None])
            frame, slot = np.nonzero(active)
            events = segment["anchors" if group == "anchor" else "background"][active].astype(np.int64)
            if group == "anchor":
                parent = (segment["chart_roles"][active].astype(np.int64)
                          if mode == "historical_roles"
                          else (segment["chart_durations"][active] > 0).astype(np.int64))
                context = (parent * 16 + phase[frame]) * 4 + slot
            else:
                parent = slot
                context = (count[frame] * 16 + phase[frame]) * slots + slot
            result[f"{group}_labels"] += len(frame)
            for column, name in enumerate(HEADS):
                labels = events[:, column] - int(name == "duration")
                row = result["heads"][f"{group}_{name}"]
                _accumulate(row["global"], np.zeros_like(labels), labels)
                _accumulate(row["parent"], parent, labels)
                _accumulate(row["context"], context, labels)
    return result


def smooth_counts(counts, strength):
    """Hierarchical Dirichlet backoff with a fixed half-count global prior."""
    if not np.isfinite(strength) or strength <= 0:
        raise ValueError("Smoothing strength must be finite and positive")
    result = {}
    for name, rows in counts["heads"].items():
        global_p = rows["global"].astype(np.float64) + .5
        global_p /= global_p.sum(-1, keepdims=True)
        parent_p = rows["parent"] + strength * global_p
        parent_p /= parent_p.sum(-1, keepdims=True)
        if name == "count":
            mapping = np.arange(rows["context"].shape[0]) // 5
        elif name.startswith("anchor"):
            mapping = np.arange(rows["context"].shape[0]) // (16 * 4)
        else:
            mapping = np.arange(rows["context"].shape[0]) % BACKGROUND_SLOTS
        context_p = rows["context"] + strength * parent_p[mapping]
        context_p /= context_p.sum(-1, keepdims=True)
        probabilities = global_p if counts["mode"] == "unconditional" else context_p
        result[name] = np.log(probabilities).astype(np.float32)
    return result


class EmpiricalMusic(nn.Module):
    """Compatible encode/decode interface, with no temporal or neural predictor."""
    def __init__(self, mode, log_probabilities):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown empirical mode: {mode}")
        self.mode = mode
        for name, values in log_probabilities.items():
            self.register_buffer(name, torch.as_tensor(values, dtype=torch.float32))

    def encode(self, batch):
        phase = batch["phase"].long()
        masks = batch["chart_masks"].long()
        onset_count = ((masks[..., None] >> torch.arange(4, device=masks.device)) & 1).sum(-1)
        parent = (batch["chart_roles"].long() if self.mode == "historical_roles"
                  else (batch["chart_durations"] > 0).long())
        anchor_keys = (parent * 16 + phase[..., None]) * 4 + torch.arange(4, device=masks.device)
        return {"phase": phase, "count_keys": phase * 5 + onset_count, "anchor_keys": anchor_keys}

    def _lookup(self, name, keys):
        table = getattr(self, name)
        return table[torch.zeros_like(keys) if self.mode == "unconditional" else keys]

    def decode(self, hidden, counts=None):
        count_logits = self._lookup("count", hidden["count_keys"])
        if counts is None:
            counts = count_logits.argmax(-1)
        background_keys = ((counts.long() * 16 + hidden["phase"])[..., None] * BACKGROUND_SLOTS
                           + torch.arange(BACKGROUND_SLOTS, device=counts.device))
        result = {"background_count": count_logits}
        for name in HEADS:
            result[f"anchor_{name}"] = self._lookup(f"anchor_{name}", hidden["anchor_keys"])
            result[f"background_{name}"] = self._lookup(f"background_{name}", background_keys)
        return result

    def forward(self, batch, counts=None):
        return self.decode(self.encode(batch), counts)


def fit_and_validate(data_root, output, strengths=(1., 10., 100.), batch_size=64, device="cpu"):
    from .conditioning_comparison import evaluate_comparison
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "selection.json").exists():
        raise ValueError("Use a fresh output directory to preserve the selected empirical references")
    training = MusicWindowDataset(data_root, "train", 128, stride=128)
    validation = MusicWindowDataset(data_root, "val", 128)
    if training.manifest_sha256 != validation.manifest_sha256:
        raise ValueError("Training and validation manifests differ")
    protocol = {"kind": "empirical_music_baselines", "status": "fixed_before_validation_and_test",
                "dataset_sha256": training.manifest_sha256, "modes": list(MODES),
                "smoothing_candidates": list(strengths), "selection": "minimum validation weighted loss",
                "fit_scope": "training frames once per retained segment",
                "test_used_for_selection": False, "global_pseudocount": .5,
                "conditioning": {"count": "metrical phase and number of current chart onsets",
                                  "anchor_chart_structure": "hold/tap indicator, phase and lane",
                                  "anchor_historical_roles": "transcription-derived role, phase and lane",
                                  "background": "reference or predicted count, phase and ordered slot",
                                  "unconditional": "one marginal distribution per output attribute"},
                "source_sha256": {name: file_sha256(Path(__file__).parent / name) for name in (
                    "empirical_music.py", "conditioning_comparison.py", "music_model.py",
                    "music_schema.py", "chart_model.py", "train_music.py", "train_chart.py")},
                "threads": torch.get_num_threads()}
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    snapshot = output / "source_snapshot"
    snapshot.mkdir(exist_ok=True)
    for name, digest in protocol["source_sha256"].items():
        payload = (Path(__file__).parent / name).read_bytes()
        (snapshot / name).write_bytes(payload)
        if file_sha256(snapshot / name) != digest:
            raise RuntimeError("Empirical source changed while recording provenance")
    loader = DataLoader(validation, batch_size=batch_size, shuffle=False, num_workers=0)
    reports = {}
    for mode in MODES:
        counts = collect_counts(training, mode)
        selections = []
        for strength in strengths:
            model = EmpiricalMusic(mode, smooth_counts(counts, strength)).to(device)
            variant = "historical_roles" if mode == "historical_roles" else "chart_structure"
            metrics = evaluate_comparison(model, loader, torch.device(device), amp=False, variant=variant)
            selections.append({"strength": strength, "metrics": metrics})
            print(json.dumps({"mode": mode, "strength": strength, "validation_loss": metrics["loss"]}), flush=True)
            if mode == "unconditional":
                break
        selected = min(selections, key=lambda item: item["metrics"]["loss"])
        model = EmpiricalMusic(mode, smooth_counts(counts, selected["strength"]))
        checkpoint_path = output / f"{mode}.pt"
        torch.save({"kind": "empirical_music", "mode": mode, "state_dict": model.state_dict(),
                    "strength": selected["strength"], "dataset_sha256": training.manifest_sha256,
                    "fit_frames": counts["frames"], "fit_anchor_labels": counts["anchor_labels"],
                    "fit_background_labels": counts["background_labels"], "test_used_for_selection": False}, checkpoint_path)
        reports[mode] = {"selected_strength": selected["strength"], "candidates": selections,
                         "checkpoint": checkpoint_path.name, "sha256": file_sha256(checkpoint_path),
                         "training_counts": {key: value for key, value in counts.items() if key != "heads"}}
    if file_sha256(training.manifest_path) != training.manifest_sha256:
        raise RuntimeError("The original dataset manifest changed")
    for name, digest in protocol["source_sha256"].items():
        if file_sha256(Path(__file__).parent / name) != digest:
            raise RuntimeError("Empirical evaluator dependencies changed during fitting")
    result = {"protocol": protocol, "models": reports, "test_evaluated": False}
    (output / "selection.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def load_empirical(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("kind") != "empirical_music":
        raise ValueError("Not an empirical music checkpoint")
    return EmpiricalMusic(checkpoint["mode"], checkpoint["state_dict"]).to(device).eval(), checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("artifacts/music_training/data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    fit_and_validate(args.data, args.output, batch_size=args.batch_size, device=args.device)


if __name__ == "__main__":
    main()
