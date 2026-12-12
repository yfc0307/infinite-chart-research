"""Matched music predictors with and without explicit chart structure."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .chart_model import file_sha256
from .music_model import (LOSS_WEIGHTS, MusicModelConfig, MusicTransformer,
                          MusicWindowDataset, loss_terms, pitch_histograms)
from .music_schema import BACKGROUND_SLOTS
from .train_chart import (atomic_checkpoint, atomic_json, move_batch, seed_all,
                          selected_device, utc_now)
from .train_music import detection_metrics, ratio


VARIANTS = ("chart_structure", "music_history")
EVALUATION_VARIANTS = (*VARIANTS, "historical_roles")
DEFAULT_SEEDS = (20261211, 114514, 1919810)
DEFAULT_DATA = Path("artifacts/music_training/data")
DEFAULT_OUTPUT = Path("artifacts/conditioning_comparison_20261211")
TRAINING_SETTINGS = {"epochs": 20, "batch_size": 64, "lr": 3e-4,
                     "weight_decay": .01, "patience": 4, "max_optimizer_steps": 5100,
                     "gradient_clip": 1.0, "warmup_fraction": .05,
                     "minimum_lr_fraction": .1, "selection_min_delta": 1e-5}


def explicit_input_batch(batch: dict, variant: str) -> dict:
    """Replace predictor inputs without changing labels or loss masks.

    Historical roles are evaluation-only and preserve the original setting.
    Neither matched training variant receives transcription-derived roles.
    """
    if variant not in EVALUATION_VARIANTS:
        raise ValueError(f"Unknown comparison variant: {variant}")
    result = dict(batch)
    if variant != "historical_roles":
        result["chart_roles"] = torch.zeros_like(batch["chart_roles"])
    if variant == "music_history":
        for name in ("chart_masks", "chart_durations"):
            result[name] = torch.zeros_like(batch[name])
    return result


def metrics_from_sufficient_stats(totals: dict) -> dict:
    """Recompute additive-micro metrics from one song or a resampled corpus."""
    components = {name: ratio(totals[name + "_sum"], totals[name + "_count"])
                  for name in LOSS_WEIGHTS}
    result = {"loss": sum(LOSS_WEIGHTS[name] * value for name, value in components.items()),
              "components_nll": components,
              "background_count_accuracy": ratio(totals["count_correct"], totals["count_count"]),
              "background_count_mae": ratio(totals["count_absolute_error"], totals["count_count"]),
              "background_presence": detection_metrics(totals["presence_tp"], totals["presence_fp"], totals["presence_fn"]),
              "background_pitch_onset": detection_metrics(totals["pitch_tp"], totals["pitch_fp"], totals["pitch_fn"]),
              "steps": int(totals["count_count"]), "anchor_labels": int(totals["anchor_pitch_count"]),
              "chart_onsets": int(totals["chart_onsets"]),
              "anchor_label_coverage": ratio(totals["anchor_pitch_count"], totals["chart_onsets"]),
              "background_labels": int(totals["background_pitch_count"]),
              "predicted_background_notes": int(totals["predicted_background_notes"]),
              "component_counts": {name: int(totals[name + "_count"]) for name in LOSS_WEIGHTS},
              "attribute_accuracy_given_reference_presence": {},
              "duration_mae_steps_given_reference_presence": {}}
    for group in ("anchor", "background"):
        denominator = totals[group + "_pitch_count"]
        result["attribute_accuracy_given_reference_presence"][group] = {
            name: ratio(totals[group + "_" + name + "_correct"], denominator)
            for name in ("pitch", "duration", "family")}
        result["duration_mae_steps_given_reference_presence"][group] = ratio(
            totals[group + "_duration_absolute_error"], denominator)
    return result


def sum_sufficient_stats(rows) -> dict:
    result = defaultdict(float)
    for row in rows:
        for key, value in row.items():
            result[key] += float(value)
    return dict(result)


@torch.inference_mode()
def evaluate_comparison(model, loader: DataLoader, device: torch.device,
                        amp: bool = False, variant: str = "chart_structure",
                        max_batches: int | None = None) -> dict:
    """Use historical metric formulas and retain per-song sufficient statistics.

    The predictor only needs eval(), encode(batch) and decode(hidden, counts).
    Counts in the attribute loss are reference counts. Pitch-onset F1 instead
    uses predicted counts and the corresponding second decode.
    """
    model.eval()
    songs = defaultdict(lambda: defaultdict(float))
    started = time.perf_counter()
    for index, source in enumerate(loader):
        if max_batches is not None and index >= max_batches:
            break
        batch = move_batch(source, device)
        inputs = explicit_input_batch(batch, variant)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            hidden = model.encode(inputs)
            logits = model.decode(hidden, batch["background_count"])
            terms = loss_terms(logits, batch)
            counts = logits["background_count"].argmax(-1)
            predicted_logits = model.decode(hidden, counts)
        valid = batch["valid"].bool()
        rows = {}

        def add(name, values):
            rows[name] = values.sum(tuple(range(1, values.ndim))).double()

        for name in LOSS_WEIGHTS:
            active = valid if name == "count" else terms[
                "anchor_active" if name.startswith("anchor") else "background_active"]
            add(name + "_sum", terms[name + "_ce"] * active)
            add(name + "_count", active)
        add("count_correct", (counts == batch["background_count"]) & valid)
        add("count_absolute_error", (counts - batch["background_count"]).abs() * valid)
        add("predicted_background_notes", counts * valid)
        lanes = torch.arange(4, device=device)
        add("chart_onsets", (((batch["chart_masks"][..., None] >> lanes) & 1).bool()) & valid[..., None])
        present = (counts > 0) & valid
        reference_present = (batch["background_count"] > 0) & valid
        add("presence_tp", present & reference_present)
        add("presence_fp", present & ~reference_present)
        add("presence_fn", ~present & reference_present)
        for group in ("anchor", "background"):
            target = batch["anchors" if group == "anchor" else "background"]
            active = terms[group + "_active"]
            for column, attribute in enumerate(("pitch", "duration", "family")):
                prediction = logits[group + "_" + attribute].argmax(-1)
                if attribute == "duration":
                    prediction = prediction + 1
                    add(group + "_duration_absolute_error", (prediction - target[..., column]).abs() * active)
                add(group + "_" + attribute + "_correct", (prediction == target[..., column]) & active)
        predicted_active = (torch.arange(BACKGROUND_SLOTS, device=device) < counts[..., None]) & valid[..., None]
        predicted_hist = pitch_histograms(predicted_logits["background_pitch"].argmax(-1), predicted_active)
        reference_hist = pitch_histograms(batch["background"][..., 0], terms["background_active"])
        matching = torch.minimum(predicted_hist, reference_hist)
        add("pitch_tp", matching)
        add("pitch_fp", predicted_hist - matching)
        add("pitch_fn", reference_hist - matching)
        keys = tuple(rows)
        values = torch.stack([rows[key] for key in keys], -1).cpu().numpy()
        for song, row in zip(batch["song_id"], values):
            for key, value in zip(keys, row):
                songs[str(song)][key] += float(value)
    per_song = {song: dict(row) for song, row in sorted(songs.items())}
    totals = sum_sufficient_stats(per_song.values())
    if not totals.get("count_count"):
        raise ValueError("Evaluation contained no valid music steps")
    result = metrics_from_sufficient_stats(totals)
    result.update(song_macro_loss=float(np.mean([metrics_from_sufficient_stats(row)["loss"] for row in per_song.values()])),
                  songs=len(per_song), sufficient_stats=totals, per_song=per_song,
                  seconds=time.perf_counter() - started, limited_batches=max_batches,
                  variant=variant,
                  chart_conditions={"chart_structure": "Observed masks and durations, all explicit roles zeroed",
                                    "music_history": "All explicit masks, durations and roles zeroed",
                                    "historical_roles": "Historical observed masks, durations and transcription-derived roles"}[variant],
                  scope="Teacher-forced prediction of estimated symbolic transcription targets",
                  history_conditioning="Reference previous music with anchor slots and validity retained",
                  attribute_conditioning="Reference background count and matched anchor labels",
                  pitch_onset_scope="Background pitch multiplicities per frame with predicted count, ignoring instrument identity",
                  anchor_scope="Matched transcription labels only, with identical target masks across variants")
    return result


def source_hashes() -> dict:
    root = Path(__file__).resolve().parent
    names = ("conditioning_comparison.py", "music_model.py", "music_schema.py",
             "train_music.py", "train_chart.py", "chart_model.py")
    return {name: file_sha256(root / name) for name in names}


def freeze_protocol(data: Path, output: Path) -> dict:
    """Freeze methods and source hashes before any held-out test evaluation."""
    protocol = {"schema_version": 1, "created_utc": utc_now(),
                "dataset_sha256": file_sha256(data / "dataset.json"),
                "data": str(data.resolve()), "seeds": list(DEFAULT_SEEDS), "variants": list(VARIANTS),
                "model_config": asdict(MusicModelConfig()), "training": TRAINING_SETTINGS,
                "source_sha256": source_hashes(), "test_evaluated": False,
                "role_policy": "Explicit roles are zero for both matched variants at every stage",
                "parameter_policy": "Identical MusicTransformer with all embeddings retained. Omitted inputs use constant row zero. No parameter is frozen.",
                "history_policy": "Both receive identical reference previous music, including previous anchor-slot validity",
                "target_policy": "Original matched labels, target presence and scoring masks remain unchanged",
                "selection": "Validation weighted loss only, identical patience and minimum improvement",
                "evaluation": "Teacher forcing, micro metrics and song-level sufficient statistics",
                "test_scope": "Supplementary evaluation on the existing previously inspected test partition"}
    path = output / "protocol.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if {k: v for k, v in old.items() if k != "created_utc"} != {k: v for k, v in protocol.items() if k != "created_utc"}:
            raise ValueError("Existing protocol differs. Use a new experiment directory.")
        return old
    atomic_json(path, protocol)
    return protocol


def verify_protocol(data: Path, protocol_path: Path) -> tuple[dict, str]:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol["dataset_sha256"] != file_sha256(data / "dataset.json"):
        raise ValueError("Protocol and dataset hashes differ")
    if protocol["source_sha256"] != source_hashes():
        raise ValueError("Comparison sources changed after protocol freeze")
    if protocol["training"] != TRAINING_SETTINGS or protocol["model_config"] != asdict(MusicModelConfig()):
        raise ValueError("Protocol settings differ from the implemented comparison")
    return protocol, file_sha256(protocol_path)


def load_comparison_checkpoint(path: Path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint.get("model_kind") != "music_conditioning_comparison" or checkpoint.get("variant") not in VARIANTS:
        raise ValueError("Not a matched conditioning checkpoint")
    model = MusicTransformer(MusicModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval(), checkpoint


def compact_metrics(value: dict) -> dict:
    return {key: item for key, item in value.items() if key not in ("per_song", "sufficient_stats")}


def train_comparison(args) -> dict:
    protocol, protocol_sha = verify_protocol(args.data, args.protocol)
    if args.variant not in protocol["variants"] or args.seed not in protocol["seeds"]:
        raise ValueError("Unregistered training variant or seed")
    output = args.output.resolve()
    if (output / "latest.pt").exists():
        raise ValueError("Run exists. Use a new output path.")
    output.mkdir(parents=True, exist_ok=True)
    device = selected_device(args.device)
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    seed_all(args.seed)
    config = MusicModelConfig(**protocol["model_config"])
    training = MusicWindowDataset(args.data, "train", config.context_steps, stride=config.context_steps // 2)
    validation = MusicWindowDataset(args.data, "val", config.context_steps)
    if training.manifest_sha256 != validation.manifest_sha256 or training.manifest_sha256 != protocol["dataset_sha256"]:
        raise ValueError("Training, validation or protocol manifests differ")
    (output / "dataset_manifest.json").write_bytes(training.manifest_path.read_bytes())
    generator = torch.Generator().manual_seed(args.seed)
    settings = dict(TRAINING_SETTINGS)
    loader = DataLoader(training, batch_size=settings["batch_size"], shuffle=True, num_workers=0,
                        pin_memory=device.type == "cuda", generator=generator)
    val_loader = DataLoader(validation, batch_size=settings["batch_size"], shuffle=False, num_workers=0,
                            pin_memory=device.type == "cuda")
    model = MusicTransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    steps_per_epoch = min(len(loader), args.smoke_steps) if args.smoke else len(loader)
    epochs = 1 if args.smoke else settings["epochs"]
    total_steps = epochs * steps_per_epoch
    if not args.smoke and total_steps != settings["max_optimizer_steps"]:
        raise ValueError("Prepared training windows changed the frozen optimizer-step budget")
    warmup = max(1, round(settings["warmup_fraction"] * total_steps))

    def rate(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1, (step - warmup) / max(1, total_steps - warmup))
        return .1 + .9 * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported() and not args.float32
    settings.update(model_config=asdict(config), variant=args.variant, seed=args.seed,
                    dataset_sha256=training.manifest_sha256, protocol_sha256=protocol_sha,
                    source_sha256=protocol["source_sha256"], train_windows=len(training),
                    val_windows=len(validation), parameter_count=sum(p.numel() for p in model.parameters()),
                    torch_version=torch.__version__, precision="bfloat16" if amp else "float32",
                    device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                    effective_epochs=epochs, steps_per_epoch=steps_per_epoch,
                    loss_weights=LOSS_WEIGHTS, smoke=args.smoke, started_utc=utc_now())
    atomic_json(output / "config.json", settings)
    best_loss, best_epoch, bad_epochs, global_step = float("inf"), 0, 0, 0
    max_batches = 2 if args.smoke else None
    started = time.perf_counter()
    untrained = evaluate_comparison(model, val_loader, device, amp, args.variant, max_batches)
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
                logits = model(explicit_input_batch(batch, args.variant), counts=batch["background_count"])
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
                atomic_json(output / "status.json", {"state": "training", "variant": args.variant,
                            "seed": args.seed, "epoch": epoch, "epochs": epochs, "step": step,
                            "steps_per_epoch": steps_per_epoch, "global_step": global_step,
                            "mean_train_batch_loss": summed_loss / batches, "updated_utc": utc_now()})
        metrics = evaluate_comparison(model, val_loader, device, amp, args.variant, max_batches)
        if not math.isfinite(metrics["loss"]):
            raise RuntimeError("Nonfinite validation loss")
        improved = metrics["loss"] < best_loss - settings["selection_min_delta"]
        if improved:
            best_loss, best_epoch, bad_epochs = metrics["loss"], epoch, 0
        else:
            bad_epochs += 1
        verify_protocol(args.data, args.protocol)
        record = {"epoch": epoch, "global_step": global_step,
                  "train_batch_mean_loss": summed_loss / batches, "validation": compact_metrics(metrics),
                  "best": improved, "epoch_seconds": time.perf_counter() - epoch_started,
                  "lr": optimizer.param_groups[0]["lr"], "updated_utc": utc_now()}
        with (output / "history.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, allow_nan=False) + "\n")
        checkpoint = {"checkpoint_schema": 1, "model_kind": "music_conditioning_comparison",
                      "variant": args.variant, "model_config": asdict(config), "model_state": model.state_dict(),
                      "training_performed": True, "optimizer_steps": global_step, "seed": args.seed,
                      "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
                      "epoch": epoch, "global_step": global_step, "best_loss": best_loss,
                      "best_epoch": best_epoch, "bad_epochs": bad_epochs,
                      "validation": compact_metrics(metrics), "dataset_sha256": training.manifest_sha256,
                      "protocol_sha256": protocol_sha, "settings": settings, "test_used_for_selection": False,
                      "training_scope": "train partition only", "selection_scope": "validation loss only",
                      "role_scope": "All explicit role inputs zeroed throughout training and evaluation"}
        atomic_checkpoint(output / "latest.pt", checkpoint)
        if improved:
            atomic_checkpoint(output / "best.pt", checkpoint)
            atomic_json(output / "best_validation.json", metrics)
        print(json.dumps({"variant": args.variant, "seed": args.seed, "epoch": epoch,
                          "val_loss": metrics["loss"], "background_f1": metrics["background_pitch_onset"]["f1"],
                          "best": improved, "seconds": record["epoch_seconds"]}), flush=True)
        if bad_epochs >= settings["patience"]:
            break
    best_model, best_checkpoint = load_comparison_checkpoint(output / "best.pt", device)
    best_validation = evaluate_comparison(best_model, val_loader, device, amp, args.variant, max_batches)
    saved_best = json.loads((output / "best_validation.json").read_text(encoding="utf-8"))
    if abs(best_validation["loss"] - saved_best["loss"]) > 1e-6:
        raise RuntimeError("Checkpoint reload changed validation loss")
    verify_protocol(args.data, args.protocol)
    result = {"state": "complete", "updated_utc": utc_now(), "variant": args.variant,
              "seed": args.seed, "smoke": args.smoke, "epochs_completed": epoch,
              "best_epoch": best_checkpoint["epoch"], "global_step": global_step,
              "elapsed_seconds": time.perf_counter() - started, "parameter_count": settings["parameter_count"],
              "device": settings["device_name"], "precision": settings["precision"],
              "best_validation": compact_metrics(best_validation), "test_evaluated": False,
              "checkpoint_sha256": {name: file_sha256(output / name) for name in ("best.pt", "latest.pt")},
              "dataset_sha256": training.manifest_sha256, "protocol_sha256": protocol_sha,
              "checkpoint_reload_verified": True,
              "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}
    atomic_json(output / "summary.json", result)
    atomic_json(output / "status.json", result)
    return result


def evaluate_checkpoint(args):
    protocol, protocol_sha = verify_protocol(args.data, args.protocol)
    if args.split == "test" and not args.allow_test:
        raise ValueError("Test evaluation requires --allow-test after the complete protocol is frozen")
    device = selected_device(args.device)
    torch.set_num_threads(args.threads)
    model, checkpoint = load_comparison_checkpoint(args.checkpoint, device)
    if checkpoint["dataset_sha256"] != protocol["dataset_sha256"] or checkpoint["protocol_sha256"] != protocol_sha:
        raise ValueError("Checkpoint and protocol differ")
    if checkpoint["settings"]["smoke"]:
        raise ValueError("Smoke checkpoints cannot be used for reported evaluation")
    data = MusicWindowDataset(args.data, args.split, model.config.context_steps)
    loader = DataLoader(data, batch_size=64, shuffle=False, num_workers=0,
                        pin_memory=device.type == "cuda")
    amp = device.type == "cuda" and checkpoint["settings"]["precision"] == "bfloat16" and torch.cuda.is_bf16_supported()
    metrics = evaluate_comparison(model, loader, device, amp, checkpoint["variant"])
    result = {"split": args.split, "checkpoint_sha256": file_sha256(args.checkpoint),
              "dataset_sha256": data.manifest_sha256, "protocol_sha256": protocol_sha,
              "variant": checkpoint["variant"], "seed": checkpoint["seed"], "epoch": checkpoint["epoch"],
              "metrics": metrics, "used_for_selection": False, "updated_utc": utc_now()}
    verify_protocol(args.data, args.protocol)
    atomic_json(args.output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--data", type=Path, default=DEFAULT_DATA)
    freeze.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    for command in ("train", "suite", "evaluate"):
        part = sub.add_parser(command)
        part.add_argument("--data", type=Path, default=DEFAULT_DATA)
        part.add_argument("--protocol", type=Path, default=DEFAULT_OUTPUT / "protocol.json")
        part.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
        part.add_argument("--device", default="auto")
        part.add_argument("--threads", type=int, default=4)
        if command != "evaluate":
            part.add_argument("--variant", choices=VARIANTS, default="chart_structure")
            part.add_argument("--seed", type=int, choices=DEFAULT_SEEDS, default=DEFAULT_SEEDS[0])
            part.add_argument("--float32", action="store_true")
            part.add_argument("--smoke", action="store_true")
            part.add_argument("--smoke-steps", type=int, default=3)
        else:
            part.add_argument("--checkpoint", type=Path, required=True)
            part.add_argument("--split", choices=("val", "test"), default="val")
            part.add_argument("--allow-test", action="store_true")
    args = parser.parse_args()
    if args.command == "freeze":
        freeze_protocol(args.data, args.output)
    elif args.command == "evaluate":
        evaluate_checkpoint(args)
    elif args.command == "train":
        try:
            train_comparison(args)
        except BaseException as error:
            atomic_json(args.output / "failure.json", {"error": str(error), "updated_utc": utc_now()})
            raise
    else:
        root = args.output
        results = []
        for seed in DEFAULT_SEEDS:
            for variant in VARIANTS:
                settings = argparse.Namespace(**vars(args))
                settings.seed, settings.variant = seed, variant
                settings.output = root / f"{variant}_seed{seed}"
                summary = settings.output / "summary.json"
                if summary.exists():
                    previous = json.loads(summary.read_text(encoding="utf-8"))
                    if previous.get("state") == "complete" and previous.get("protocol_sha256") == file_sha256(args.protocol):
                        results.append(previous)
                        continue
                results.append(train_comparison(settings))
                atomic_json(root / "training_suite.json", {"runs": results, "complete": len(results) == 6,
                                                            "test_evaluated": False, "updated_utc": utc_now()})


if __name__ == "__main__":
    main()
