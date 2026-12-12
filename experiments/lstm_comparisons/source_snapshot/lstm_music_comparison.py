"""Parameter-matched recurrent baseline for role-free chart-conditioned music."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
from torch.utils.data import DataLoader

from .chart_model import file_sha256
from .conditioning_comparison import (DEFAULT_SEEDS, TRAINING_SETTINGS, compact_metrics,
                                      evaluate_comparison, explicit_input_batch)
from .music_model import LOSS_WEIGHTS, MusicModelConfig, MusicTransformer, MusicWindowDataset, loss_terms
from .train_chart import atomic_checkpoint, atomic_json, move_batch, seed_all, selected_device, utc_now


DEFAULT_ROOT = Path("artifacts/lstm_comparison_20261211")
DEFAULT_DATA = Path("artifacts/music_training/data")
DEFAULT_REFERENCE = Path("artifacts/conditioning_comparison_20261211")
VARIANT = "chart_structure"
SOURCES = ("lstm_music_comparison.py", "conditioning_comparison.py", "music_model.py",
           "music_schema.py", "train_music.py", "train_chart.py", "chart_model.py")


class RecurrentTemporal(nn.Module):
    """Three causal recurrent layers with a projection to the shared head width."""

    def __init__(self, width: int, hidden_size: int, layers: int, dropout: float):
        super().__init__()
        self.recurrent = nn.LSTM(width, hidden_size, num_layers=layers,
                                 dropout=dropout if layers > 1 else 0.,
                                 batch_first=True, bidirectional=False)
        self.projection = nn.Linear(hidden_size, width)
        self.last_dtypes = {}

    def forward(self, source, src_mask=None, is_causal=True):
        # No hidden state is supplied or retained. Every window starts from zero.
        recurrent, _ = self.recurrent(source)
        result = self.projection(recurrent)
        self.last_dtypes = {"input": str(source.dtype), "recurrent_output": str(recurrent.dtype),
                            "projection_output": str(result.dtype)}
        return result


class MusicLSTM(MusicTransformer):
    """Reuse the exact music stem and heads, replacing only temporal layers.

    Parent construction preserves shared parameter initialization under a matched
    seed. Reassigning layers removes every Transformer parameter from this model.
    """

    def __init__(self, config: MusicModelConfig | None = None, hidden_size: int = 142):
        super().__init__(config)
        self.hidden_size = int(hidden_size)
        if self.hidden_size < 1:
            raise ValueError("Recurrent hidden size must be positive")
        self.layers = nn.ModuleList([RecurrentTemporal(self.config.d_model, self.hidden_size,
                                                      self.config.n_layers, self.config.dropout)])


def parameter_match(config: MusicModelConfig | None = None) -> dict:
    """Choose the closest integer hidden width using parameter counts only."""
    config = config or MusicModelConfig()
    with torch.random.fork_rng(devices=[]):
        reference = MusicTransformer(config)
    target = sum(p.numel() for p in reference.parameters())
    removed = sum(p.numel() for p in reference.layers.parameters())
    shared = target - removed
    d, layers = config.d_model, config.n_layers

    def count(hidden):
        recurrent = 4 * hidden * (d + hidden + 2)
        recurrent += (layers - 1) * 4 * hidden * (2 * hidden + 2)
        return shared + recurrent + hidden * d + d

    candidates = [{"hidden_size": hidden, "parameters": count(hidden),
                   "absolute_difference": abs(count(hidden) - target)}
                  for hidden in range(1, 513)]
    chosen = min(candidates, key=lambda row: (row["absolute_difference"], row["hidden_size"]))
    return {"selection": "Minimum absolute total-parameter difference over integer widths 1 through 512, ties choose smaller width",
            "reference_parameters": target, "removed_transformer_parameters": removed,
            "shared_parameters": shared, "chosen": chosen,
            "relative_difference_percent": 100 * (chosen["parameters"] - target) / target,
            "neighbors": [row for row in candidates if abs(row["hidden_size"] - chosen["hidden_size"]) <= 2],
            "selection_uses_data_or_scores": False}


def source_hashes():
    folder = Path(__file__).resolve().parent
    return {name: file_sha256(folder / name) for name in SOURCES}


def freeze_protocol(root=DEFAULT_ROOT, data=DEFAULT_DATA, reference=DEFAULT_REFERENCE):
    root, data, reference = Path(root), Path(data), Path(reference)
    root.mkdir(parents=True, exist_ok=True)
    reference_protocol = json.loads((reference / "protocol.json").read_text(encoding="utf-8"))
    dataset_sha = file_sha256(data / "dataset.json")
    if reference_protocol["dataset_sha256"] != dataset_sha:
        raise ValueError("LSTM and Transformer prepared datasets differ")
    if reference_protocol["training"] != TRAINING_SETTINGS or reference_protocol["model_config"] != asdict(MusicModelConfig()):
        raise ValueError("Historical matched training settings differ")
    source = source_hashes()
    protocol = {"schema_version": 1, "created_utc": utc_now(), "kind": "matched_lstm_music",
                "dataset_sha256": dataset_sha, "seeds": list(DEFAULT_SEEDS), "variant": VARIANT,
                "model_config": asdict(MusicModelConfig()), "training": TRAINING_SETTINGS,
                "parameter_match": parameter_match(), "source_sha256": source,
                "reference_training_protocol_sha256": file_sha256(reference / "protocol.json"),
                "role_policy": "Explicit chart roles are zero throughout training and evaluation",
                "temporal_policy": "Three-layer unidirectional LSTM, fresh zero state per 128-frame window, then projection to width 128",
                "shared_policy": "Original stem, input dropout, final norm, all prediction heads, losses and target masks",
                "padding_policy": "Trailing padded steps have zero loss. Causal recurrence prevents them affecting valid prefixes",
                "precision_policy": "Same CUDA bfloat16 autocast when supported, with observed recurrent/output dtypes recorded. Backend errors are not silently retried in another precision",
                "training_backend": "PyTorch LSTM, using cuDNN when the installed backend supports it",
                "test_evaluated": False,
                "test_scope": "Supplementary architecture comparison after prior Transformer test results were observed",
                "selection": "Minimum validation weighted loss with the matched patience and improvement threshold"}
    path = root / "protocol.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if {k: v for k, v in old.items() if k != "created_utc"} != {k: v for k, v in protocol.items() if k != "created_utc"}:
            raise ValueError("Existing LSTM protocol differs")
        protocol = old
    else:
        atomic_json(path, protocol)
    snapshot = root / "source_snapshot"
    snapshot.mkdir(exist_ok=True)
    for name, digest in source.items():
        target = snapshot / name
        if target.exists() and file_sha256(target) != digest:
            raise ValueError("Existing LSTM source snapshot differs")
        if not target.exists():
            target.write_bytes((Path(__file__).parent / name).read_bytes())
    return protocol


def verify_protocol(root=DEFAULT_ROOT, data=DEFAULT_DATA):
    root, data = Path(root), Path(data)
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    if protocol["dataset_sha256"] != file_sha256(data / "dataset.json"):
        raise ValueError("LSTM prepared-data manifest changed")
    if protocol["source_sha256"] != source_hashes():
        raise ValueError("LSTM comparison source changed after freezing")
    if protocol["training"] != TRAINING_SETTINGS or protocol["model_config"] != asdict(MusicModelConfig()):
        raise ValueError("LSTM settings changed after freezing")
    for name, digest in protocol["source_sha256"].items():
        if file_sha256(root / "source_snapshot" / name) != digest:
            raise ValueError("LSTM frozen source snapshot changed")
    return protocol, file_sha256(root / "protocol.json")


def load_lstm_checkpoint(path: Path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint.get("model_kind") != "chart_structure_music_lstm":
        raise ValueError("Not a matched LSTM music checkpoint")
    model = MusicLSTM(MusicModelConfig(**checkpoint["model_config"]), checkpoint["hidden_size"])
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval(), checkpoint


def train_lstm(args):
    protocol, protocol_sha = verify_protocol(args.root, args.data)
    if args.seed not in protocol["seeds"]:
        raise ValueError("Seed was not fixed in the protocol")
    output = args.output.resolve()
    if (output / "latest.pt").exists():
        raise ValueError("Run already exists. Use a new output path.")
    output.mkdir(parents=True, exist_ok=True)
    device = selected_device(args.device)
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    seed_all(args.seed)
    config = MusicModelConfig(**protocol["model_config"])
    training = MusicWindowDataset(args.data, "train", config.context_steps, stride=config.context_steps // 2)
    validation = MusicWindowDataset(args.data, "val", config.context_steps)
    if training.manifest_sha256 != validation.manifest_sha256 or training.manifest_sha256 != protocol["dataset_sha256"]:
        raise ValueError("Training and validation data do not match the protocol")
    (output / "dataset_manifest.json").write_bytes(training.manifest_path.read_bytes())
    generator = torch.Generator().manual_seed(args.seed)
    settings = dict(TRAINING_SETTINGS)
    loader = DataLoader(training, batch_size=settings["batch_size"], shuffle=True, num_workers=0,
                        pin_memory=device.type == "cuda", generator=generator)
    val_loader = DataLoader(validation, batch_size=settings["batch_size"], shuffle=False, num_workers=0,
                            pin_memory=device.type == "cuda")
    hidden = protocol["parameter_match"]["chosen"]["hidden_size"]
    model = MusicLSTM(config, hidden).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    if parameters != protocol["parameter_match"]["chosen"]["parameters"]:
        raise ValueError("Actual LSTM parameter count differs from the frozen search")
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    steps_per_epoch = min(len(loader), args.smoke_steps) if args.smoke else len(loader)
    epochs = 1 if args.smoke else settings["epochs"]
    total_steps = epochs * steps_per_epoch
    if not args.smoke and total_steps != settings["max_optimizer_steps"]:
        raise ValueError("The training windows changed the fixed optimizer budget")
    warmup = max(1, round(settings["warmup_fraction"] * total_steps))

    def rate(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1, (step - warmup) / max(1, total_steps - warmup))
        return .1 + .9 * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported() and not args.float32
    settings.update(model_config=asdict(config), hidden_size=hidden, variant=VARIANT, seed=args.seed,
                    dataset_sha256=training.manifest_sha256, protocol_sha256=protocol_sha,
                    source_sha256=protocol["source_sha256"], train_windows=len(training), val_windows=len(validation),
                    parameter_count=parameters, torch_version=torch.__version__,
                    precision="bfloat16" if amp else "float32", cudnn_version=torch.backends.cudnn.version(),
                    cudnn_enabled=torch.backends.cudnn.enabled,
                    device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                    effective_epochs=epochs, steps_per_epoch=steps_per_epoch, loss_weights=LOSS_WEIGHTS,
                    smoke=args.smoke, started_utc=utc_now())
    atomic_json(output / "config.json", settings)
    best_loss, best_epoch, bad_epochs, global_step = float("inf"), 0, 0, 0
    max_batches = 2 if args.smoke else None
    started = time.perf_counter()
    atomic_json(output / "status.json", {"state": "initial_validation", "seed": args.seed, "updated_utc": utc_now()})
    untrained = evaluate_comparison(model, val_loader, device, amp, VARIANT, max_batches)
    settings["observed_temporal_dtypes"] = dict(model.layers[0].last_dtypes)
    atomic_json(output / "config.json", settings)
    atomic_json(output / "untrained_validation.json", untrained)
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_started, summed_loss, batches = time.perf_counter(), 0., 0
        for step, source in enumerate(loader, 1):
            if step > steps_per_epoch:
                break
            batch = move_batch(source, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(explicit_input_batch(batch, VARIANT), counts=batch["background_count"])
                terms = loss_terms(logits, batch)
            if not torch.isfinite(terms["loss"]):
                raise RuntimeError(f"Nonfinite loss at epoch {epoch}, step {step}")
            terms["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"])
            optimizer.step()
            scheduler.step()
            global_step += 1
            batches += 1
            summed_loss += terms["loss"].item()
            if step % 20 == 0 or step == steps_per_epoch:
                atomic_json(output / "status.json", {"state": "training", "architecture": "lstm",
                            "seed": args.seed, "epoch": epoch, "epochs": epochs, "step": step,
                            "steps_per_epoch": steps_per_epoch, "global_step": global_step,
                            "mean_train_batch_loss": summed_loss / batches, "updated_utc": utc_now()})
        metrics = evaluate_comparison(model, val_loader, device, amp, VARIANT, max_batches)
        if not math.isfinite(metrics["loss"]):
            raise RuntimeError("Nonfinite validation loss")
        improved = metrics["loss"] < best_loss - settings["selection_min_delta"]
        if improved:
            best_loss, best_epoch, bad_epochs = metrics["loss"], epoch, 0
        else:
            bad_epochs += 1
        verify_protocol(args.root, args.data)
        record = {"epoch": epoch, "global_step": global_step,
                  "train_batch_mean_loss": summed_loss / batches, "validation": compact_metrics(metrics),
                  "best": improved, "epoch_seconds": time.perf_counter() - epoch_started,
                  "lr": optimizer.param_groups[0]["lr"], "updated_utc": utc_now()}
        with (output / "history.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, allow_nan=False) + "\n")
        checkpoint = {"checkpoint_schema": 1, "model_kind": "chart_structure_music_lstm",
                      "variant": VARIANT, "hidden_size": hidden, "model_config": asdict(config),
                      "model_state": model.state_dict(), "training_performed": True,
                      "optimizer_steps": global_step, "seed": args.seed,
                      "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
                      "epoch": epoch, "global_step": global_step, "best_loss": best_loss,
                      "best_epoch": best_epoch, "bad_epochs": bad_epochs,
                      "validation": compact_metrics(metrics), "dataset_sha256": training.manifest_sha256,
                      "protocol_sha256": protocol_sha, "settings": settings, "test_used_for_selection": False}
        atomic_checkpoint(output / "latest.pt", checkpoint)
        if improved:
            atomic_checkpoint(output / "best.pt", checkpoint)
            atomic_json(output / "best_validation.json", metrics)
        print(json.dumps({"architecture": "lstm", "seed": args.seed, "epoch": epoch,
                          "val_loss": metrics["loss"], "background_f1": metrics["background_pitch_onset"]["f1"],
                          "best": improved, "seconds": record["epoch_seconds"]}), flush=True)
        if bad_epochs >= settings["patience"]:
            break
    best_model, best_checkpoint = load_lstm_checkpoint(output / "best.pt", device)
    best_validation = evaluate_comparison(best_model, val_loader, device, amp, VARIANT, max_batches)
    saved_best = json.loads((output / "best_validation.json").read_text(encoding="utf-8"))
    if abs(best_validation["loss"] - saved_best["loss"]) > 1e-6:
        raise RuntimeError("LSTM checkpoint reload changed validation loss")
    verify_protocol(args.root, args.data)
    result = {"state": "complete", "updated_utc": utc_now(), "architecture": "lstm", "variant": VARIANT,
              "seed": args.seed, "smoke": args.smoke, "epochs_completed": epoch,
              "best_epoch": best_checkpoint["epoch"], "global_step": global_step,
              "elapsed_seconds": time.perf_counter() - started, "parameter_count": parameters,
              "device": settings["device_name"], "precision": settings["precision"],
              "observed_temporal_dtypes": settings["observed_temporal_dtypes"],
              "best_validation": compact_metrics(best_validation), "test_evaluated": False,
              "checkpoint_sha256": {name: file_sha256(output / name) for name in ("best.pt", "latest.pt")},
              "dataset_sha256": training.manifest_sha256, "protocol_sha256": protocol_sha,
              "checkpoint_reload_verified": True,
              "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}
    atomic_json(output / "summary.json", result)
    atomic_json(output / "status.json", result)
    return result


def freeze_selection(root=DEFAULT_ROOT, data=DEFAULT_DATA):
    root, data = Path(root), Path(data)
    protocol, protocol_sha = verify_protocol(root, data)
    analysis = root / "analysis_protocol.json"
    if not analysis.is_file():
        raise ValueError("Freeze the LSTM analysis protocol before selected checkpoints")
    selected = []
    for seed in DEFAULT_SEEDS:
        folder = root / f"lstm_seed{seed}"
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        if (summary["state"] != "complete" or summary.get("smoke") or summary["test_evaluated"]
                or summary["seed"] != seed or summary["protocol_sha256"] != protocol_sha
                or summary["dataset_sha256"] != protocol["dataset_sha256"]):
            raise ValueError("Incomplete or inconsistent selected LSTM run")
        checkpoint_path = folder / "best.pt"
        digest = file_sha256(checkpoint_path)
        if digest != summary["checkpoint_sha256"]["best.pt"]:
            raise ValueError("Selected LSTM checkpoint changed")
        _, checkpoint = load_lstm_checkpoint(checkpoint_path)
        if checkpoint["seed"] != seed or checkpoint["protocol_sha256"] != protocol_sha:
            raise ValueError("Selected checkpoint metadata differs")
        selected.append({"name": folder.name, "kind": "lstm", "seed": seed, "variant": VARIANT,
                         "checkpoint": f"{folder.name}/best.pt", "sha256": digest,
                         "selected_epoch": summary["best_epoch"]})
    sources = {**source_hashes(), "lstm_comparison_analysis.py": file_sha256(Path(__file__).parent / "lstm_comparison_analysis.py")}
    frozen = {"kind": "lstm_selected_before_test", "created_utc": utc_now(),
              "training_protocol_sha256": protocol_sha, "analysis_protocol_sha256": file_sha256(analysis),
              "dataset_sha256": protocol["dataset_sha256"], "source_sha256": sources,
              "selected": selected, "test_data_accessed": False}
    target = root / "selected_before_test.json"
    if target.exists():
        old = json.loads(target.read_text(encoding="utf-8"))
        if {k: v for k, v in old.items() if k != "created_utc"} != {k: v for k, v in frozen.items() if k != "created_utc"}:
            raise ValueError("Selected LSTM checkpoints or analysis changed")
        return old
    atomic_json(target, frozen)
    return frozen


def verify_selection(root, data):
    root, data = Path(root), Path(data)
    protocol, protocol_sha = verify_protocol(root, data)
    selected = json.loads((root / "selected_before_test.json").read_text(encoding="utf-8"))
    if selected["training_protocol_sha256"] != protocol_sha or selected["dataset_sha256"] != protocol["dataset_sha256"]:
        raise ValueError("Selected LSTM protocol differs")
    if selected["analysis_protocol_sha256"] != file_sha256(root / "analysis_protocol.json"):
        raise ValueError("LSTM analysis protocol changed")
    for name, digest in selected["source_sha256"].items():
        if file_sha256(Path(__file__).parent / name) != digest:
            raise ValueError("Selected LSTM source changed")
    for item in selected["selected"]:
        if file_sha256(root / item["checkpoint"]) != item["sha256"]:
            raise ValueError("Selected LSTM checkpoint changed")
    return selected


def evaluate_suite(root=DEFAULT_ROOT, data=DEFAULT_DATA, split="val", device_name="auto", threads=4,
                   allow_test=False):
    if split == "test" and not allow_test:
        raise ValueError("Test evaluation requires --allow-test after frozen selection and authorization")
    root, data = Path(root), Path(data)
    frozen = verify_selection(root, data)
    if split not in ("val", "test"):
        raise ValueError("Unknown evaluation split")
    device = selected_device(device_name)
    torch.set_num_threads(threads)
    torch.set_float32_matmul_precision("high")
    source = MusicWindowDataset(data, split, 128)
    loader = DataLoader(source, batch_size=64, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    selection_sha = file_sha256(root / "selected_before_test.json")
    completed = []
    for item in frozen["selected"]:
        model, checkpoint = load_lstm_checkpoint(root / item["checkpoint"], device)
        if checkpoint["dataset_sha256"] != frozen["dataset_sha256"] or checkpoint["seed"] != item["seed"]:
            raise ValueError("Evaluation checkpoint identity differs")
        target = root / item["name"] / f"{split}.json"
        if target.exists():
            previous = json.loads(target.read_text(encoding="utf-8"))
            if previous["selection_sha256"] != selection_sha or previous["checkpoint_sha256"] != item["sha256"]:
                raise ValueError("Existing LSTM evaluation differs")
            completed.append(item["name"])
            continue
        amp = (device.type == "cuda" and torch.cuda.is_bf16_supported()
               and checkpoint["settings"]["precision"] == "bfloat16")
        metrics = evaluate_comparison(model, loader, device, amp, VARIANT)
        if metrics["songs"] != (77 if split == "val" else 74):
            raise ValueError("Incomplete LSTM evaluation split")
        result = {"kind": "lstm", "name": item["name"], "variant": VARIANT, "split": split,
                  "seed": item["seed"], "checkpoint_sha256": item["sha256"],
                  "dataset_sha256": frozen["dataset_sha256"], "selection_sha256": selection_sha,
                  "created_utc": utc_now(), "used_for_selection": False,
                  "precision": "bfloat16" if amp else "float32", "metrics": metrics}
        atomic_json(target, result)
        completed.append(item["name"])
        print(json.dumps({"name": item["name"], "split": split, "loss": metrics["loss"],
                          "f1": metrics["background_pitch_onset"]["f1"]}), flush=True)
    verify_selection(root, data)
    atomic_json(root / f"evaluation_{split}_status.json", {"complete": True, "completed": completed,
                                                           "updated_utc": utc_now()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "train", "suite", "freeze-selection", "evaluate"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, choices=DEFAULT_SEEDS, default=DEFAULT_SEEDS[0])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--float32", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-steps", type=int, default=3)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--allow-test", action="store_true")
    args = parser.parse_args()
    if args.command == "freeze":
        result = freeze_protocol(args.root, args.data, args.reference)
        print(json.dumps(result["parameter_match"], indent=2))
    elif args.command == "freeze-selection":
        freeze_selection(args.root, args.data)
    elif args.command == "evaluate":
        evaluate_suite(args.root, args.data, args.split, args.device, args.threads, args.allow_test)
    else:
        seeds = DEFAULT_SEEDS if args.command == "suite" else (args.seed,)
        results = []
        for seed in seeds:
            settings = argparse.Namespace(**vars(args))
            settings.seed = seed
            settings.output = args.output or args.root / f"lstm_seed{seed}"
            if args.command == "suite" and args.output is not None:
                raise ValueError("Suite output uses one subdirectory per seed")
            try:
                results.append(train_lstm(settings))
            except BaseException as error:
                atomic_json(settings.output / "failure.json", {"error": str(error), "updated_utc": utc_now()})
                raise
            if args.command == "suite":
                atomic_json(args.root / "training_suite.json", {"runs": results, "complete": len(results) == 3,
                                                                 "test_evaluated": False, "updated_utc": utc_now()})


if __name__ == "__main__":
    main()
