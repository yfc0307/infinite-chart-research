"""Train and evaluate the causal chart generator on fixed song partitions."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .chart_model import (ChartTransformer, ChartWindowDataset, ModelConfig,
                          file_sha256, load_chart_checkpoint, loss_terms)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def atomic_checkpoint(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def move_batch(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def predict(model: ChartTransformer, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    return model(batch["previous_masks"], batch["previous_durations"], batch["phase"],
                 batch["controls"], target_masks=batch["target_masks"])


@torch.inference_mode()
def evaluate(model: ChartTransformer, loader: DataLoader, device: torch.device,
             amp: bool = False, max_batches: int | None = None) -> dict:
    model.eval()
    total = defaultdict(float)
    songs = defaultdict(lambda: np.zeros(4, dtype=np.float64))
    started = time.perf_counter()
    for index, batch in enumerate(loader):
        if max_batches is not None and index >= max_batches:
            break
        batch = move_batch(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            mask_logits, duration_logits = predict(model, batch)
            terms = loss_terms(mask_logits, duration_logits, batch["target_masks"], batch["target_durations"], batch["valid"])
        valid = batch["valid"]
        predicted = mask_logits.argmax(-1)
        target = batch["target_masks"]
        lane = torch.arange(4, device=device)
        predicted_onsets = ((predicted[..., None] >> lane) & 1).bool() & valid[..., None]
        target_onsets = terms["onset"]
        for name in ("mask_sum", "duration_sum", "mask_count", "duration_count"):
            total[name] += terms[name].item()
        total["correct_masks"] += ((predicted == target) & valid).sum().item()
        total["true_positive"] += (predicted_onsets & target_onsets).sum().item()
        total["false_positive"] += (predicted_onsets & ~target_onsets).sum().item()
        total["false_negative"] += (~predicted_onsets & target_onsets).sum().item()
        total["correct_durations"] += ((duration_logits.argmax(-1) == batch["target_durations"]) & target_onsets).sum().item()
        row_values = torch.stack(((terms["mask_ce"] * valid).sum(1),
                                  valid.sum(1),
                                  (terms["duration_ce"] * target_onsets).sum((1, 2)),
                                  target_onsets.sum((1, 2))), dim=1).double().cpu().numpy()
        for song, values in zip(batch["song_id"], row_values):
            songs[song] += values
    if not total["mask_count"]:
        raise ValueError("Evaluation contained no valid steps")
    mask_loss = total["mask_sum"] / total["mask_count"]
    duration_loss = total["duration_sum"] / max(1, total["duration_count"])
    precision = total["true_positive"] / max(1, total["true_positive"] + total["false_positive"])
    recall = total["true_positive"] / max(1, total["true_positive"] + total["false_negative"])
    song_losses = [x[0] / max(1, x[1]) + .5 * x[2] / max(1, x[3]) for x in songs.values()]
    return {"loss": mask_loss + .5 * duration_loss, "mask_nll": mask_loss,
            "duration_nll": duration_loss, "song_macro_loss": float(np.mean(song_losses)),
            "mask_accuracy": total["correct_masks"] / total["mask_count"],
            "onset_precision": precision, "onset_recall": recall,
            "onset_f1": 2 * precision * recall / max(1e-12, precision + recall),
            "duration_accuracy_given_target_onset": total["correct_durations"] / max(1, total["duration_count"]),
            "steps": int(total["mask_count"]), "note_onsets": int(total["duration_count"]),
            "songs": len(songs), "seconds": time.perf_counter() - started,
            "scope": "Teacher-forced chart-step prediction with measured source-bar controls",
            "duration_conditioning": "Ground-truth current onset mask",
            "limited_batches": max_batches}


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state(loader_generator: torch.Generator) -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "loader": loader_generator.get_state()}


def restore_rng(value: dict, loader_generator: torch.Generator) -> None:
    random.setstate(value["python"])
    np.random.set_state(value["numpy"])
    torch.set_rng_state(value["torch_cpu"].cpu())
    if torch.cuda.is_available() and value["torch_cuda"]:
        torch.cuda.set_rng_state_all([x.cpu() for x in value["torch_cuda"]])
    loader_generator.set_state(value["loader"].cpu())


def selected_device(value: str) -> torch.device:
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return device


def train(args: argparse.Namespace) -> dict:
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "latest.pt").exists() and args.resume is None:
        raise ValueError("The output already contains a run. Use --resume or another output directory.")
    device = selected_device(args.device)
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    seed_all(args.seed)
    config = ModelConfig(d_model=args.d_model, n_layers=args.layers, n_heads=args.heads,
                         feedforward=args.feedforward, dropout=args.dropout, context_steps=args.context)
    train_data = ChartWindowDataset(args.data, "train", config.context_steps, stride=config.context_steps // 2)
    val_data = ChartWindowDataset(args.data, "val", config.context_steps)
    if train_data.manifest_sha256 != val_data.manifest_sha256:
        raise ValueError("Training and validation manifests differ")
    manifest_snapshot = train_data.manifest_path.read_bytes()
    if hashlib.sha256(manifest_snapshot).hexdigest() != train_data.manifest_sha256:
        raise RuntimeError("The prepared dataset manifest changed while loading the training data")
    snapshot_path = output / "dataset_manifest.json"
    snapshot_temporary = snapshot_path.with_suffix(".json.tmp")
    snapshot_temporary.write_bytes(manifest_snapshot)
    snapshot_temporary.replace(snapshot_path)
    loader_generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=0,
                              pin_memory=device.type == "cuda", generator=loader_generator)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=0,
                            pin_memory=device.type == "cuda")
    model = ChartTransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = min(len(train_loader), args.smoke_steps) if args.smoke else len(train_loader)
    epochs = 1 if args.smoke else args.epochs
    total_steps = epochs * steps_per_epoch
    warmup = max(1, round(total_steps * .05))

    def rate(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1, (step - warmup) / max(1, total_steps - warmup))
        return .1 + .9 * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported() and not args.float32
    settings = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings.update(model_config=asdict(config), dataset_sha256=train_data.manifest_sha256,
                    train_windows=len(train_data), val_windows=len(val_data),
                    parameter_count=sum(p.numel() for p in model.parameters()),
                    torch_version=torch.__version__, precision="bfloat16" if amp else "float32",
                    device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                    effective_epochs=epochs, steps_per_epoch=steps_per_epoch,
                    control_names=["notes_per_grid_step", "chord_onset_fraction", "hold_start_fraction"],
                    started_utc=utc_now())
    start_epoch, global_step, best_loss, best_epoch, bad_epochs = 1, 0, float("inf"), 0, 0
    untrained_validation = None
    if args.resume is not None:
        saved = torch.load(args.resume, map_location=device, weights_only=False)
        if saved["dataset_sha256"] != train_data.manifest_sha256 or saved["model_config"] != asdict(config):
            raise ValueError("Resume data or model configuration differs")
        for key in ("seed", "batch_size", "lr", "weight_decay", "epochs", "smoke", "smoke_steps"):
            if saved["settings"][key] != settings[key]:
                raise ValueError(f"Resume training setting changed: {key}")
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        scheduler.load_state_dict(saved["scheduler_state"])
        start_epoch, global_step = saved["epoch"] + 1, saved["global_step"]
        best_loss, best_epoch, bad_epochs = saved["best_loss"], saved["best_epoch"], saved["bad_epochs"]
        untrained_validation = saved["untrained_validation"]
        restore_rng(saved["rng_state"], loader_generator)
    atomic_json(output / "config.json", settings)
    started = time.perf_counter()
    atomic_json(output / "status.json", {"state": "initial_validation", "updated_utc": utc_now(), "settings": settings})
    if untrained_validation is None:
        untrained_validation = evaluate(model, val_loader, device, amp, 4 if args.smoke else None)
        atomic_json(output / "untrained_validation.json", untrained_validation)
        print(json.dumps({"stage": "untrained_validation", **untrained_validation}), flush=True)
    history_path = output / "history.jsonl"
    final_epoch = start_epoch - 1
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        epoch_started = time.perf_counter()
        summed_loss, batches = 0.0, 0
        for step, batch in enumerate(train_loader, start=1):
            if step > steps_per_epoch:
                break
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                logits, durations = predict(model, batch)
                terms = loss_terms(logits, durations, batch["target_masks"], batch["target_durations"], batch["valid"])
            if not torch.isfinite(terms["loss"]):
                raise RuntimeError(f"Nonfinite loss at epoch {epoch}, step {step}")
            terms["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1
            batches += 1
            summed_loss += terms["loss"].item()
            if step % 20 == 0 or step == steps_per_epoch:
                elapsed = time.perf_counter() - epoch_started
                atomic_json(output / "status.json", {"state": "training", "updated_utc": utc_now(),
                            "epoch": epoch, "epochs": epochs, "step": step, "steps_per_epoch": steps_per_epoch,
                            "global_step": global_step, "mean_train_batch_loss": summed_loss / batches,
                            "epoch_elapsed_seconds": elapsed,
                            "estimated_epoch_seconds_remaining": elapsed / step * (steps_per_epoch - step),
                            "best_validation_loss": None if not math.isfinite(best_loss) else best_loss})
        atomic_json(output / "status.json", {"state": "validation", "updated_utc": utc_now(), "epoch": epoch,
                                             "epochs": epochs, "global_step": global_step})
        validation = evaluate(model, val_loader, device, amp, 4 if args.smoke else None)
        improved = validation["loss"] < best_loss - 1e-5
        if improved:
            best_loss, best_epoch, bad_epochs = validation["loss"], epoch, 0
        else:
            bad_epochs += 1
        record = {"epoch": epoch, "global_step": global_step, "train_batch_mean_loss": summed_loss / max(1, batches),
                  "validation": validation, "best": improved, "epoch_seconds": time.perf_counter() - epoch_started,
                  "lr": optimizer.param_groups[0]["lr"], "updated_utc": utc_now()}
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, allow_nan=False) + "\n")
        checkpoint = {"checkpoint_schema": 1, "model_config": asdict(config), "model_state": model.state_dict(),
                      "training_performed": True, "optimizer_steps": global_step, "seed": args.seed,
                      "prepared_dataset_sha256": train_data.manifest_sha256,
                      "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
                      "rng_state": rng_state(loader_generator), "epoch": epoch, "global_step": global_step,
                      "best_loss": best_loss, "best_epoch": best_epoch, "bad_epochs": bad_epochs,
                      "untrained_validation": untrained_validation, "validation": validation,
                      "dataset_sha256": train_data.manifest_sha256, "settings": settings,
                      "control_names": settings["control_names"], "training_scope": "train partition only",
                      "selection_scope": "validation loss only", "test_used_for_selection": False}
        atomic_checkpoint(output / "latest.pt", checkpoint)
        if improved:
            atomic_checkpoint(output / "best.pt", checkpoint)
        print(json.dumps(record), flush=True)
        final_epoch = epoch
        if bad_epochs >= args.patience:
            break
    if not (output / "best.pt").is_file():
        raise RuntimeError("No best checkpoint was written")
    if file_sha256(train_data.manifest_path) != train_data.manifest_sha256:
        raise RuntimeError("The prepared dataset manifest changed during training. "
                           "The starting manifest is retained in dataset_manifest.json. "
                           "This run cannot receive a final verified summary.")
    best_model, best_checkpoint = load_chart_checkpoint(output / "best.pt", device)
    best_validation = evaluate(best_model, val_loader, device, amp, 4 if args.smoke else None)
    if file_sha256(train_data.manifest_path) != train_data.manifest_sha256:
        raise RuntimeError("The prepared dataset manifest changed during final validation")
    result = {"state": "complete", "updated_utc": utc_now(), "smoke": args.smoke,
              "epochs_completed": final_epoch, "best_epoch": best_epoch, "global_step": global_step,
              "elapsed_seconds": time.perf_counter() - started,
              "parameter_count": settings["parameter_count"], "device": settings["device_name"],
              "precision": settings["precision"], "untrained_validation": untrained_validation,
              "best_validation": best_validation, "test_evaluated": False,
              "checkpoint_sha256": {name: file_sha256(output / name) for name in ("best.pt", "latest.pt")},
              "dataset_sha256": train_data.manifest_sha256, "best_checkpoint_reload_verified": True,
              "starting_manifest_snapshot": str(snapshot_path), "final_manifest_hash_verified": True,
              "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}
    atomic_json(output / "summary.json", result)
    atomic_json(output / "status.json", result)
    print(json.dumps(result), flush=True)
    return result


def evaluate_checkpoint(args: argparse.Namespace) -> dict:
    device = selected_device(args.device)
    torch.set_num_threads(args.threads)
    model, checkpoint = load_chart_checkpoint(args.checkpoint, device)
    data = ChartWindowDataset(args.data, args.split, model.config.context_steps)
    if data.manifest_sha256 != checkpoint["dataset_sha256"]:
        raise ValueError("Checkpoint and evaluation dataset manifests differ")
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False, num_workers=0,
                        pin_memory=device.type == "cuda")
    amp = device.type == "cuda" and checkpoint["settings"]["precision"] == "bfloat16" and torch.cuda.is_bf16_supported()
    result = {"split": args.split, "epoch": checkpoint["epoch"], "checkpoint": str(args.checkpoint.resolve()),
              "checkpoint_sha256": file_sha256(args.checkpoint), "dataset_sha256": data.manifest_sha256,
              "metrics": evaluate(model, loader, device, amp), "used_for_checkpoint_selection": args.split == "val",
              "updated_utc": utc_now()}
    atomic_json(args.output, result)
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    trainer = sub.add_parser("train")
    trainer.add_argument("--data", type=Path, default=Path("artifacts/chart_training/data"))
    trainer.add_argument("--output", type=Path, default=Path("artifacts/chart_training/run_seed20261211"))
    trainer.add_argument("--resume", type=Path)
    trainer.add_argument("--seed", type=int, default=20261211)
    trainer.add_argument("--epochs", type=int, default=12)
    trainer.add_argument("--batch-size", type=int, default=64)
    trainer.add_argument("--lr", type=float, default=3e-4)
    trainer.add_argument("--weight-decay", type=float, default=.01)
    trainer.add_argument("--patience", type=int, default=4)
    trainer.add_argument("--context", type=int, default=128)
    trainer.add_argument("--d-model", type=int, default=128)
    trainer.add_argument("--layers", type=int, default=3)
    trainer.add_argument("--heads", type=int, default=4)
    trainer.add_argument("--feedforward", type=int, default=384)
    trainer.add_argument("--dropout", type=float, default=.1)
    trainer.add_argument("--device", default="auto")
    trainer.add_argument("--threads", type=int, default=4)
    trainer.add_argument("--float32", action="store_true")
    trainer.add_argument("--smoke", action="store_true")
    trainer.add_argument("--smoke-steps", type=int, default=10)
    evaluator = sub.add_parser("evaluate")
    evaluator.add_argument("--data", type=Path, default=Path("artifacts/chart_training/data"))
    evaluator.add_argument("--checkpoint", type=Path, required=True)
    evaluator.add_argument("--split", choices=("val", "test"), default="val")
    evaluator.add_argument("--output", type=Path, required=True)
    evaluator.add_argument("--batch-size", type=int, default=64)
    evaluator.add_argument("--device", default="auto")
    evaluator.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1 or args.batch_size < 1:
        parser.error("threads and batch size must be positive")
    if args.command == "train":
        if args.epochs < 1 or args.patience < 1 or args.smoke_steps < 1 or args.context < 2:
            parser.error("epochs, patience and smoke steps must be positive, with context at least two")
        try:
            train(args)
        except BaseException as error:
            failure = {"state": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                       "error": str(error), "updated_utc": utc_now(),
                       "resume_scope": "Latest completed epoch checkpoint, if available"}
            atomic_json(args.output / "failure.json", failure)
            atomic_json(args.output / "status.json", failure)
            raise
    else:
        evaluate_checkpoint(args)


if __name__ == "__main__":
    main()
