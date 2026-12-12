"""Train chart-conditioned music on fixed paired transcription partitions."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .chart_model import file_sha256
from .music_model import (LOSS_WEIGHTS, MusicModelConfig, MusicTransformer,
                          MusicWindowDataset, load_music_checkpoint, loss_terms,
                          pitch_histograms, zero_chart_conditions)
from .music_schema import BACKGROUND_SLOTS
from .train_chart import (atomic_checkpoint, atomic_json, move_batch, restore_rng,
                          rng_state, seed_all, selected_device, utc_now)


def ratio(numerator: float, denominator: float) -> float:
    return numerator / max(1, denominator)


def detection_metrics(tp: float, fp: float, fn: float) -> dict:
    precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
    return {"precision": precision, "recall": recall,
            "f1": 2 * precision * recall / max(1e-12, precision + recall),
            "true_positive": int(tp), "false_positive": int(fp), "false_negative": int(fn)}


@torch.inference_mode()
def evaluate(model: MusicTransformer, loader: DataLoader, device: torch.device,
             amp: bool = False, max_batches: int | None = None,
             zero_chart: bool = False) -> dict:
    model.eval()
    totals = defaultdict(float)
    names = list(LOSS_WEIGHTS)
    songs = defaultdict(lambda: np.zeros(len(names) * 2, dtype=np.float64))
    started = time.perf_counter()
    for index, batch in enumerate(loader):
        if max_batches is not None and index >= max_batches:
            break
        batch = move_batch(batch, device)
        inputs = zero_chart_conditions(batch) if zero_chart else batch
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            hidden = model.encode(inputs)
            logits = model.decode(hidden, batch["background_count"])
            terms = loss_terms(logits, batch)
            predicted_counts = logits["background_count"].argmax(-1)
            sampled_count_logits = model.decode(hidden, predicted_counts)
        valid = batch["valid"]
        row_values = []
        for name in names:
            active = valid if name == "count" else terms["anchor_active" if name.startswith("anchor") else "background_active"]
            axes = tuple(range(1, active.ndim))
            row_values.extend(((terms[name + "_ce"] * active).sum(axes), active.sum(axes)))
            totals[name + "_sum"] += terms[name + "_sum"].item()
            totals[name + "_count"] += terms[name + "_count"].item()
        for song, values in zip(batch["song_id"], torch.stack(row_values, -1).double().cpu().numpy()):
            songs[song] += values
        totals["count_correct"] += ((predicted_counts == batch["background_count"]) & valid).sum().item()
        totals["count_absolute_error"] += ((predicted_counts - batch["background_count"]).abs() * valid).sum().item()
        totals["predicted_background_notes"] += (predicted_counts * valid).sum().item()
        lanes = torch.arange(4, device=device)
        totals["chart_onsets"] += ((((batch["chart_masks"][..., None] >> lanes) & 1).bool()) & valid[..., None]).sum().item()
        present = (predicted_counts > 0) & valid
        reference_present = (batch["background_count"] > 0) & valid
        totals["presence_tp"] += (present & reference_present).sum().item()
        totals["presence_fp"] += (present & ~reference_present).sum().item()
        totals["presence_fn"] += (~present & reference_present).sum().item()
        for group in ("anchor", "background"):
            target = batch["anchors" if group == "anchor" else "background"]
            active = terms[group + "_active"]
            for column, attribute in enumerate(("pitch", "duration", "family")):
                predicted = logits[group + "_" + attribute].argmax(-1)
                if attribute == "duration":
                    predicted = predicted + 1
                    totals[group + "_duration_absolute_error"] += ((predicted - target[..., column]).abs() * active).sum().item()
                totals[group + "_" + attribute + "_correct"] += ((predicted == target[..., column]) & active).sum().item()
        predicted_active = ((torch.arange(BACKGROUND_SLOTS, device=device) < predicted_counts[..., None]) & valid[..., None])
        predicted_pitches = sampled_count_logits["background_pitch"].argmax(-1)
        predicted_hist = pitch_histograms(predicted_pitches, predicted_active)
        reference_hist = pitch_histograms(batch["background"][..., 0], terms["background_active"])
        matched = torch.minimum(predicted_hist, reference_hist).sum().item()
        totals["pitch_tp"] += matched
        totals["pitch_fp"] += predicted_hist.sum().item() - matched
        totals["pitch_fn"] += reference_hist.sum().item() - matched
    if not totals["count_count"]:
        raise ValueError("Evaluation contained no valid music steps")
    components = {name: ratio(totals[name + "_sum"], totals[name + "_count"]) for name in names}
    song_losses = [sum(LOSS_WEIGHTS[name] * ratio(values[2 * i], values[2 * i + 1])
                       for i, name in enumerate(names)) for values in songs.values()]
    result = {"loss": sum(LOSS_WEIGHTS[name] * value for name, value in components.items()),
              "components_nll": components, "song_macro_loss": float(np.mean(song_losses)),
              "background_count_accuracy": ratio(totals["count_correct"], totals["count_count"]),
              "background_count_mae": ratio(totals["count_absolute_error"], totals["count_count"]),
              "background_presence": detection_metrics(totals["presence_tp"], totals["presence_fp"], totals["presence_fn"]),
              "background_pitch_onset": detection_metrics(totals["pitch_tp"], totals["pitch_fp"], totals["pitch_fn"]),
              "steps": int(totals["count_count"]), "songs": len(songs),
              "anchor_labels": int(totals["anchor_pitch_count"]),
              "chart_onsets": int(totals["chart_onsets"]),
              "anchor_label_coverage": ratio(totals["anchor_pitch_count"], totals["chart_onsets"]),
              "background_labels": int(totals["background_pitch_count"]),
              "predicted_background_notes": int(totals["predicted_background_notes"]),
              "attribute_accuracy_given_reference_presence": {},
              "duration_mae_steps_given_reference_presence": {},
              "component_counts": {name: int(totals[name + "_count"]) for name in names},
              "seconds": time.perf_counter() - started, "limited_batches": max_batches,
              "chart_conditions": "zeroed mask, durations and roles" if zero_chart else "observed source chart",
              "scope": "Teacher-forced prediction of estimated symbolic transcription targets",
              "history_conditioning": "Reference previous anchor and background music events",
              "attribute_conditioning": "Reference background count and reference active anchor slots",
              "pitch_onset_scope": "Background pitch multiplicities per grid step, using predicted count. Instrument identity is ignored.",
              "anchor_scope": "Matched transcription labels only. Unmatched chart anchors are not scored."}
    for group in ("anchor", "background"):
        count = totals[group + "_pitch_count"]
        result["attribute_accuracy_given_reference_presence"][group] = {
            attr: ratio(totals[group + "_" + attr + "_correct"], count) for attr in ("pitch", "duration", "family")}
        result["duration_mae_steps_given_reference_presence"][group] = ratio(totals[group + "_duration_absolute_error"], count)
    return result


def train(args: argparse.Namespace) -> dict:
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "latest.pt").exists() and args.resume is None:
        raise ValueError("The output already contains a run. Use --resume or another directory.")
    if args.resume is not None and args.resume.resolve().parent != output:
        raise ValueError("Resume must use the original run directory, which retains its best checkpoint")
    device = selected_device(args.device)
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    seed_all(args.seed)
    config = MusicModelConfig(d_model=args.d_model, n_layers=args.layers, n_heads=args.heads,
                              feedforward=args.feedforward, dropout=args.dropout, context_steps=args.context)
    training = MusicWindowDataset(args.data, "train", config.context_steps, stride=config.context_steps // 2)
    validation_data = MusicWindowDataset(args.data, "val", config.context_steps)
    if training.manifest_sha256 != validation_data.manifest_sha256:
        raise ValueError("Training and validation manifests differ")
    snapshot = training.manifest_path.read_bytes()
    if hashlib.sha256(snapshot).hexdigest() != training.manifest_sha256:
        raise RuntimeError("The paired manifest changed during data loading")
    snapshot_path = output / "dataset_manifest.json"
    temporary_snapshot = output / "dataset_manifest.json.tmp"
    temporary_snapshot.write_bytes(snapshot)
    temporary_snapshot.replace(snapshot_path)
    loader_generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(training, batch_size=args.batch_size, shuffle=True, num_workers=0,
                              pin_memory=device.type == "cuda", generator=loader_generator)
    val_loader = DataLoader(validation_data, batch_size=args.batch_size, shuffle=False, num_workers=0,
                            pin_memory=device.type == "cuda")
    model = MusicTransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = min(len(train_loader), args.smoke_steps) if args.smoke else len(train_loader)
    epochs = 1 if args.smoke else args.epochs
    total_steps = epochs * steps_per_epoch
    warmup = max(1, round(.05 * total_steps))

    def rate(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1, (step - warmup) / max(1, total_steps - warmup))
        return .1 + .9 * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported() and not args.float32
    settings = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings.update(model_config=asdict(config), dataset_sha256=training.manifest_sha256,
                    train_windows=len(training), val_windows=len(validation_data),
                    parameter_count=sum(p.numel() for p in model.parameters()),
                    torch_version=torch.__version__, precision="bfloat16" if amp else "float32",
                    device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                    effective_epochs=epochs, steps_per_epoch=steps_per_epoch,
                    loss_weights=LOSS_WEIGHTS, started_utc=utc_now())
    start_epoch, global_step, best_loss, best_epoch, bad_epochs = 1, 0, float("inf"), 0, 0
    untrained = None
    if args.resume is not None:
        saved = torch.load(args.resume, map_location=device, weights_only=False)
        if saved.get("model_kind") != "chart_conditioned_music" or saved["dataset_sha256"] != training.manifest_sha256 or saved["model_config"] != asdict(config):
            raise ValueError("Resume model or data configuration differs")
        for key in ("seed", "batch_size", "lr", "weight_decay", "epochs", "smoke", "smoke_steps", "precision"):
            if saved["settings"][key] != settings[key]:
                raise ValueError(f"Resume training setting changed: {key}")
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        scheduler.load_state_dict(saved["scheduler_state"])
        start_epoch, global_step = saved["epoch"] + 1, saved["global_step"]
        best_loss, best_epoch, bad_epochs = saved["best_loss"], saved["best_epoch"], saved["bad_epochs"]
        untrained = saved["untrained_validation"]
        restore_rng(saved["rng_state"], loader_generator)
    atomic_json(output / "config.json", settings)
    started = time.perf_counter()
    atomic_json(output / "status.json", {"state": "initial_validation", "updated_utc": utc_now(), "settings": settings})
    max_validation_batches = 4 if args.smoke else None
    if untrained is None:
        untrained = evaluate(model, val_loader, device, amp, max_validation_batches)
        atomic_json(output / "untrained_validation.json", untrained)
        print(json.dumps({"stage": "untrained_validation", **untrained}), flush=True)
    final_epoch = start_epoch - 1
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        epoch_started = time.perf_counter()
        summed_loss, batches = 0.0, 0
        for step, batch in enumerate(train_loader, 1):
            if step > steps_per_epoch:
                break
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(batch, counts=batch["background_count"])
                terms = loss_terms(logits, batch)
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
                            "best_validation_loss": best_loss if math.isfinite(best_loss) else None})
        atomic_json(output / "status.json", {"state": "validation", "epoch": epoch, "global_step": global_step,
                                             "updated_utc": utc_now()})
        validation = evaluate(model, val_loader, device, amp, max_validation_batches)
        if not math.isfinite(validation["loss"]):
            raise RuntimeError("Nonfinite validation loss")
        improved = validation["loss"] < best_loss - 1e-5
        if improved:
            best_loss, best_epoch, bad_epochs = validation["loss"], epoch, 0
        else:
            bad_epochs += 1
        if file_sha256(training.manifest_path) != training.manifest_sha256:
            raise RuntimeError("The paired music manifest changed during training")
        record = {"epoch": epoch, "global_step": global_step, "train_batch_mean_loss": summed_loss / max(1, batches),
                  "validation": validation, "best": improved, "epoch_seconds": time.perf_counter() - epoch_started,
                  "lr": optimizer.param_groups[0]["lr"], "updated_utc": utc_now()}
        with (output / "history.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, allow_nan=False) + "\n")
        checkpoint = {"checkpoint_schema": 1, "model_kind": "chart_conditioned_music",
                      "model_config": asdict(config), "model_state": model.state_dict(),
                      "training_performed": True, "optimizer_steps": global_step, "seed": args.seed,
                      "prepared_dataset_sha256": training.manifest_sha256,
                      "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
                      "rng_state": rng_state(loader_generator), "epoch": epoch, "global_step": global_step,
                      "best_loss": best_loss, "best_epoch": best_epoch, "bad_epochs": bad_epochs,
                      "untrained_validation": untrained, "validation": validation,
                      "dataset_sha256": training.manifest_sha256, "settings": settings,
                      "source_manifest": {k: v for k, v in training.manifest.items() if k != "segments"},
                      "training_scope": "train partition only", "selection_scope": "validation loss only",
                      "target_scope": "Estimated transcription anchors and residual accompaniment",
                      "velocity_source": "procedural, absent from cache",
                      "role_scope": "Anchor roles estimated from matched transcription instrument family and register, with unknown for unmatched anchors",
                      "test_used_for_selection": False}
        atomic_checkpoint(output / "latest.pt", checkpoint)
        if improved:
            atomic_checkpoint(output / "best.pt", checkpoint)
        print(json.dumps(record), flush=True)
        final_epoch = epoch
        if bad_epochs >= args.patience:
            break
    if not (output / "best.pt").is_file():
        raise RuntimeError("No selected music checkpoint was written")
    if file_sha256(training.manifest_path) != training.manifest_sha256:
        raise RuntimeError("The paired music manifest changed before final verification")
    best_model, best_checkpoint = load_music_checkpoint(output / "best.pt", device)
    best_validation = evaluate(best_model, val_loader, device, amp, max_validation_batches)
    if file_sha256(training.manifest_path) != training.manifest_sha256:
        raise RuntimeError("The paired music manifest changed during final verification")
    result = {"state": "complete", "updated_utc": utc_now(), "smoke": args.smoke,
              "epochs_completed": final_epoch, "best_epoch": best_checkpoint["epoch"], "global_step": global_step,
              "elapsed_seconds": time.perf_counter() - started,
              "parameter_count": settings["parameter_count"], "device": settings["device_name"],
              "precision": settings["precision"], "untrained_validation": untrained,
              "best_validation": best_validation, "test_evaluated": False,
              "checkpoint_sha256": {name: file_sha256(output / name) for name in ("best.pt", "latest.pt")},
              "dataset_sha256": training.manifest_sha256, "best_checkpoint_reload_verified": True,
              "starting_manifest_snapshot": str(snapshot_path), "final_manifest_hash_verified": True,
              "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}
    atomic_json(output / "summary.json", result)
    atomic_json(output / "status.json", result)
    print(json.dumps(result), flush=True)
    return result


def evaluate_checkpoint(args: argparse.Namespace, ablation: bool = False) -> dict:
    device = selected_device(args.device)
    torch.set_num_threads(args.threads)
    model, checkpoint = load_music_checkpoint(args.checkpoint, device)
    split = "val" if ablation else args.split
    data = MusicWindowDataset(args.data, split, model.config.context_steps)
    if data.manifest_sha256 != checkpoint["dataset_sha256"]:
        raise ValueError("Music checkpoint and evaluation manifest differ")
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False, num_workers=0,
                        pin_memory=device.type == "cuda")
    amp = device.type == "cuda" and checkpoint["settings"]["precision"] == "bfloat16" and torch.cuda.is_bf16_supported()
    original = evaluate(model, loader, device, amp)
    result = {"split": split, "epoch": checkpoint["epoch"], "checkpoint": str(args.checkpoint.resolve()),
              "checkpoint_sha256": file_sha256(args.checkpoint), "dataset_sha256": data.manifest_sha256,
              "metrics": original, "used_for_checkpoint_selection": False, "updated_utc": utc_now()}
    if ablation:
        zeroed = evaluate(model, loader, device, amp, zero_chart=True)
        result.update(zero_chart_metrics=zeroed,
                      zero_minus_observed_loss=zeroed["loss"] - original["loss"],
                      zero_minus_observed_song_macro_loss=zeroed["song_macro_loss"] - original["song_macro_loss"],
                      zero_minus_observed_background_pitch_f1=zeroed["background_pitch_onset"]["f1"] - original["background_pitch_onset"]["f1"],
                      scope="Chart-conditioning dependence probe with unchanged reference music history. This is not causal evidence of music quality.")
    if file_sha256(data.manifest_path) != data.manifest_sha256:
        raise RuntimeError("The paired music manifest changed during evaluation")
    atomic_json(args.output, result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    trainer = sub.add_parser("train")
    trainer.add_argument("--data", type=Path, default=Path("artifacts/music_training/data"))
    trainer.add_argument("--output", type=Path, default=Path("artifacts/music_training/run_seed20261211"))
    trainer.add_argument("--resume", type=Path)
    trainer.add_argument("--seed", type=int, default=20261211)
    trainer.add_argument("--epochs", type=int, default=20)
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
    for name in ("evaluate", "ablate"):
        evaluator = sub.add_parser(name)
        evaluator.add_argument("--data", type=Path, default=Path("artifacts/music_training/data"))
        evaluator.add_argument("--checkpoint", type=Path, required=True)
        evaluator.add_argument("--output", type=Path, required=True)
        evaluator.add_argument("--batch-size", type=int, default=64)
        evaluator.add_argument("--device", default="auto")
        evaluator.add_argument("--threads", type=int, default=4)
        if name == "evaluate":
            evaluator.add_argument("--split", choices=("val", "test"), default="val")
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
        evaluate_checkpoint(args, ablation=args.command == "ablate")


if __name__ == "__main__":
    main()
