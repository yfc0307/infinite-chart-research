"""Validation-only count calibration for a non-silent empirical reference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .chart_model import file_sha256
from .conditioning_comparison import evaluate_comparison
from .empirical_music import EmpiricalMusic, load_empirical
from .music_model import MusicWindowDataset
from .train_chart import atomic_json, utc_now


COUNT_BIASES = (0., .5, 1., 2., 3.)


class CalibratedEmpirical(EmpiricalMusic):
    def __init__(self, log_probabilities, count_bias):
        super().__init__("chart_structure", log_probabilities)
        self.count_bias = float(count_bias)

    def decode(self, hidden, counts=None):
        original = self._lookup("count", hidden["count_keys"])
        offset = torch.tensor([0.] + [self.count_bias] * 12, device=original.device)
        calibrated = original + offset
        if counts is None:
            counts = calibrated.argmax(-1)
        result = super().decode(hidden, counts)
        result["background_count"] = calibrated
        return result


def calibrate(data, empirical, output, device="cpu", threads=4):
    data, empirical, output = Path(data), Path(empirical), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "calibration.json").exists():
        raise ValueError("Count calibration has already been selected")
    torch.set_num_threads(threads)
    base, checkpoint = load_empirical(empirical)
    if checkpoint["mode"] != "chart_structure":
        raise ValueError("Calibrate the matched chart-structure empirical baseline")
    protocol = {"kind": "validation_count_calibration", "created_utc": utc_now(),
                "base_checkpoint_sha256": file_sha256(empirical),
                "dataset_sha256": file_sha256(data / "dataset.json"),
                "candidate_nonzero_count_logit_biases": list(COUNT_BIASES),
                "selection": "maximum validation accompaniment pitch-onset F1, then smallest bias",
                "reason": "The earlier validation MAP reference selected count zero at all observed contexts",
                "smoothing": "Already selected by validation weighted NLL. No additional smoothing search",
                "test_used_for_selection": False,
                "source_sha256": {name: file_sha256(Path(__file__).parent / name) for name in (
                    "calibrate_empirical_music.py", "empirical_music.py", "conditioning_comparison.py",
                    "music_model.py", "music_schema.py", "chart_model.py", "train_music.py", "train_chart.py")}}
    if checkpoint["dataset_sha256"] != protocol["dataset_sha256"]:
        raise ValueError("Empirical checkpoint and evaluation data differ")
    atomic_json(output / "calibration_protocol.json", protocol)
    validation = MusicWindowDataset(data, "val", 128)
    loader = DataLoader(validation, batch_size=64, shuffle=False, num_workers=0)
    candidates = []
    for bias in COUNT_BIASES:
        model = CalibratedEmpirical(base.state_dict(), bias).to(device)
        metrics = evaluate_comparison(model, loader, torch.device(device), variant="chart_structure")
        candidates.append({"bias": bias, "metrics": metrics})
        print(json.dumps({"count_bias": bias, "validation_loss": metrics["loss"],
                          "validation_f1": metrics["background_pitch_onset"]["f1"]}), flush=True)
    chosen = max(candidates, key=lambda item: (item["metrics"]["background_pitch_onset"]["f1"], -item["bias"]))
    target = output / "chart_structure_calibrated.pt"
    torch.save({"kind": "calibrated_empirical_music", "mode": "chart_structure", "count_bias": chosen["bias"],
                "state_dict": base.state_dict(), "dataset_sha256": protocol["dataset_sha256"],
                "base_sha256": protocol["base_checkpoint_sha256"], "test_used_for_selection": False}, target)
    for name, digest in protocol["source_sha256"].items():
        if file_sha256(Path(__file__).parent / name) != digest:
            raise RuntimeError("Calibration source changed during validation")
    result = {"protocol": protocol, "selected_bias": chosen["bias"], "candidates": candidates,
              "checkpoint": target.name, "sha256": file_sha256(target), "test_evaluated": False}
    atomic_json(output / "calibration.json", result)
    return result


def load_calibrated(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("kind") != "calibrated_empirical_music":
        raise ValueError("Not a calibrated empirical checkpoint")
    return CalibratedEmpirical(checkpoint["state_dict"], checkpoint["count_bias"]).to(device).eval(), checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("artifacts/music_training/data"))
    parser.add_argument("--empirical", type=Path, default=Path("artifacts/conditioning_comparison_20261211/empirical_verified/chart_structure.pt"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/conditioning_comparison_20261211/empirical_verified"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    calibrate(args.data, args.empirical, args.output, args.device, args.threads)


if __name__ == "__main__":
    main()
