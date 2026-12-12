"""Repeat the fixed generation and conditioning checks with seed-67 weights."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import statistics

from .core import Config, Generator
from .server import load_profile

SEEDS = (67, 114514, 1919810)
PROJECT = Path(__file__).resolve().parents[2]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, value: dict) -> None:
    if path.exists():
        raise FileExistsError(f"Preserve the existing record: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def conditions() -> list[tuple[Config, int]]:
    rows = [(Config(seed=seed, bpm=150, difficulty=level, bars_per_section=8), 64)
            for seed in SEEDS for level in (1, 5, 10)]
    rows.extend((Config(seed=114514, bpm=bpm, difficulty=level, bars_per_section=8), count)
                for bpm, level, count in ((80, 5, 64), (200, 10, 64), (150, 10, 384)))
    return rows


def freeze(output: Path, chart: Path, music: Path) -> dict:
    import torch
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new directory for the generation protocol")
    checkpoints = {}
    for kind, path in (("chart", chart), ("music", music)):
        value = torch.load(path, map_location="cpu", weights_only=False)
        if value["settings"]["seed"] != 67 or value["global_step"] <= 0:
            raise ValueError("Generation requires completed seed-67 checkpoints")
        checkpoints[kind] = {"path": path.resolve().relative_to(PROJECT).as_posix(),
                             "sha256": digest(path), "training_seed": 67,
                             "epoch": value["epoch"], "global_step": value["global_step"],
                             "dataset_sha256": value["dataset_sha256"]}
    source_names = ("seed67_generation.py", "evaluate_generator.py", "evaluate_music.py",
                    "compare_rules_only.py", "compare_arrangements.py", "train_music.py",
                    "core.py", "learned.py", "learned_music.py", "music.py",
                    "music_validation.py", "export.py", "arrangement_policy.py",
                    "music_styles.py", "drum_patterns.py", "drum_synthesis.py")
    record = {"created_utc": datetime.now(timezone.utc).isoformat(),
              "training_seed": 67, "sampling_seeds": list(SEEDS),
              "checkpoints": checkpoints,
              "model_only_conditions": [{"config": asdict(c), "bars": n} for c, n in conditions()],
              "guided_conditions": "Three 64-bar 150-BPM difficulty-5 streams, plus the unchanged seed-114514 280-BPM Stamina boundary case",
              "probe": "Validation only, jointly zero chart masks, durations and roles with unchanged reference history",
              "source_sha256": {name: digest(Path(__file__).with_name(name)) for name in source_names},
              "profile_sha256": digest(PROJECT / "data/tsfm_profile.json"),
              "prior_results_observed": True,
              "seed_selection": "Seed 67 replaces 20261211 at the user's request before observing seed-67 results. No result-based seed selection or tuning.",
              "scope": "Timing, constraints and descriptive generation measurements. Training-replicate prediction summaries are evaluated separately."}
    save(output / "protocol.json", record)
    return record


def verify(output: Path) -> dict:
    value = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    for record in value["checkpoints"].values():
        if digest(PROJECT / record["path"]) != record["sha256"]:
            raise ValueError("Generation checkpoint identity changed")
    for name, expected in value["source_sha256"].items():
        if digest(Path(__file__).with_name(name)) != expected:
            raise ValueError(f"Generation source changed: {name}")
    if digest(PROJECT / "data/tsfm_profile.json") != value["profile_sha256"]:
        raise ValueError("Corpus profile changed")
    return value


def run_chart(output: Path, protocol: dict) -> dict:
    from .evaluate_generator import check_stream
    from .learned import build_generator_factory
    factory = build_generator_factory(PROJECT / protocol["checkpoints"]["chart"]["path"])
    profile = load_profile()
    matched = []
    for config, count in conditions()[:9]:
        learned = check_stream(factory, config, count, profile)
        heuristic = check_stream(Generator, config, count, profile)
        matched.append({"learned": learned, "heuristic": heuristic})
        print(json.dumps({"stage": "chart", "seed": config.seed, "difficulty": config.difficulty,
                          "status": learned["status"]}), flush=True)
    extra = [check_stream(factory, c, n, profile) for c, n in conditions()[9:]]
    means = {str(level): statistics.mean(p["learned"]["note_rate_hz"] for p in matched
                                        if p["learned"]["config"]["difficulty"] == level)
             for level in (1, 5, 10)}
    rows = [p["learned"] for p in matched] + extra
    structural = all(r["status"] == "passed" and r["backbone"]["passed"] for r in rows)
    ordered = means["1"] < means["5"] < means["10"]
    runtime = all(r["faster_than_realtime"] for r in rows)
    return {"checkpoint": protocol["checkpoints"]["chart"], "sampling_seeds": list(SEEDS),
            "structural_checks_passed": structural, "difficulty_density_ordered": ordered,
            "runtime_checks_passed": runtime, "passed": structural and ordered and runtime,
            "mean_note_rate_hz_by_difficulty": means, "matched_runs": matched, "additional_runs": extra}


def run_music(output: Path, protocol: dict) -> dict:
    from .evaluate_music import check_music_stream
    from .export import render_wav, write_midi, write_osu
    from .learned import build_generator_factory
    from .learned_music import build_arranger_factory
    from .music_validation import isolated_attack_report
    chart = build_generator_factory(PROJECT / protocol["checkpoints"]["chart"]["path"])
    music = build_arranger_factory(PROJECT / protocol["checkpoints"]["music"]["path"],
                                  arrangement_policy="model_only")
    profile, reports = load_profile(), []
    midi_dir = output / "stream_midi_checks"
    midi_dir.mkdir(exist_ok=True)
    for config, count in conditions():
        bars, report = check_music_stream(chart, music, config, count, profile)
        filename = f"seed{config.seed}_bpm{config.bpm}_difficulty{config.difficulty}_bars{count}.mid"
        report["midi"] = write_midi(midi_dir / filename, bars, config)
        report["isolated_attack"] = isolated_attack_report(bars, config, maximum=64)
        report["passed"] = report["passed"] and report["isolated_attack"]["passed_finite"] and report["isolated_attack"]["silent_voices"] == 0
        reports.append(report)
        if config.seed == 67 and config.bpm == 150 and config.difficulty == 5:
            preview_bars, preview_config = bars, config
        print(json.dumps({"stage": "music", "seed": config.seed, "bpm": config.bpm,
                          "difficulty": config.difficulty, "passed": report["passed"]}), flush=True)
    preview = output / "preview"
    preview.mkdir(exist_ok=True)
    render = render_wav(preview / "preview.wav", preview_bars, preview_config)
    midi = write_midi(preview / "arrangement.mid", preview_bars, preview_config)
    write_osu(preview / "chart.osu", preview_bars, preview_config)
    save(preview / "session.json", {"config": asdict(preview_config), "bars": preview_bars})
    return {"checkpoints": protocol["checkpoints"], "sampling_seeds": list(SEEDS),
            "total_generated_bars": sum(r["bars"] for r in reports),
            "total_chart_notes": sum(r["chart"]["notes"] for r in reports),
            "total_background_events": sum(r["music"]["background_events"] for r in reports),
            "passed": all(r["passed"] and r["music"]["background_events"] > 0 for r in reports),
            "reports": reports, "preview_audio": render, "preview_midi": midi}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "chart", "music", "guided", "probe"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chart-checkpoint", type=Path)
    parser.add_argument("--music-checkpoint", type=Path)
    parser.add_argument("--data", type=Path, default=PROJECT / "artifacts/music_training/data")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args.output, args.chart_checkpoint, args.music_checkpoint)
        return
    protocol = verify(args.output)
    destination = args.output / f"{args.stage}.json"
    if destination.exists():
        raise FileExistsError(destination)
    if args.stage in ("chart", "music"):
        result = (run_chart if args.stage == "chart" else run_music)(args.output, protocol)
    elif args.stage == "guided":
        from .compare_rules_only import compare
        result = compare(chart_checkpoint=PROJECT / protocol["checkpoints"]["chart"]["path"],
                         music_checkpoint=PROJECT / protocol["checkpoints"]["music"]["path"],
                         output=args.output / "guided", seeds=SEEDS)
    else:
        from .train_music import evaluate_checkpoint
        result = evaluate_checkpoint(argparse.Namespace(data=args.data,
                                     checkpoint=PROJECT / protocol["checkpoints"]["music"]["path"],
                                     output=args.output / "probe_details.json", batch_size=64,
                                     device=args.device, threads=args.threads), ablation=True)
        result["passed"] = True
    verify(args.output)
    result["protocol_sha256"] = digest(args.output / "protocol.json")
    save(destination, result)
    print(json.dumps({"stage": args.stage, "passed": result["passed"]}), flush=True)
    gc.collect()
    import torch
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    gc.collect()
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
