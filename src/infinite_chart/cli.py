"""Run the local player, export a session or audit a long generated stream."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time

from .core import Config, Generator, HOLD_MODES, GAME_MODES, audit_bars
from .music_styles import MUSIC_STYLES
from .music import backbone_audit, ProceduralArranger
from .server import ROOT, load_profile, resolve_generator_factory, resolve_arranger_factory, serve


def generated_bars(config: Config, count: int, profile: dict, generator_factory=Generator,
                   arranger_factory=ProceduralArranger) -> tuple[list[dict], dict]:
    generator = generator_factory(config, profile)
    arranger = arranger_factory(config)
    bars = []
    times = []
    while len(bars) < count:
        started = time.perf_counter()
        batch = generator.next_bars(min(8, count - len(bars)))
        bars.extend(arranger.arrange_bar(bar) for bar in batch)
        times.append(time.perf_counter() - started)
    report = audit_bars(bars, config)
    report["symbolic_backbone"] = backbone_audit(bars)
    report["generation_seconds"] = sum(times)
    report["maximum_batch_seconds"] = max(times)
    report["generated_seconds_per_wall_second"] = report["duration_seconds"] / max(sum(times), 1e-9)
    report["config"] = asdict(config)
    report["profile_used"] = bool(profile)
    report["generator"] = getattr(generator, "provenance", {"backend": "heuristic", "is_trained": False})
    report["training_performed"] = bool(getattr(generator, "is_trained", False))
    report["chart_training_performed"] = bool(getattr(generator, "is_trained", False))
    report["music_training_performed"] = bool(getattr(arranger, "is_trained", False))
    report["arranger"] = arranger.provenance
    report["human_evaluation_performed"] = False
    report["audio_alignment_measured"] = False
    return bars, report


def main():
    parser = argparse.ArgumentParser(prog="infinite-chart")
    sub = parser.add_subparsers(dest="command", required=True)
    server = sub.add_parser("serve")
    server.add_argument("--port", type=int, default=8765)
    server.add_argument("--checkpoint", type=Path)
    server.add_argument("--heuristic", action="store_true")
    server.add_argument("--music-checkpoint", type=Path)
    server.add_argument("--procedural-music", action="store_true")
    server.add_argument("--arrangement-policy", choices=("model_only", "phrase_guided_v1", "phrase_guided"), default="phrase_guided",
                        help="Phrase-guided music is the player default. Model-only retains the original decoding.")
    for name in ("demo", "validate"):
        command = sub.add_parser(name)
        command.add_argument("--seed", type=int, default=20261211)
        command.add_argument("--bpm", type=float, default=150)
        command.add_argument("--difficulty", type=float, default=5.0)
        command.add_argument("--hold-mode", choices=HOLD_MODES, default="rice_hybrid",
                             help="Rice has no holds, Rice Hybrid preserves current behavior, LN Hybrid targets 60%% holds.")
        command.add_argument("--game-mode", choices=GAME_MODES, default="normal",
                             help="Stamina plays intro and buildup once, then stays at chorus intensity.")
        command.add_argument("--music-style", choices=MUSIC_STYLES, default="auto")
        command.add_argument("--bars-per-section", type=int, default=16,
                             help="Bars per section. Normal repeats four sections. Use 8 for the original 32-bar cycles.")
        command.add_argument("--profile", type=Path)
        command.add_argument("--checkpoint", type=Path)
        command.add_argument("--heuristic", action="store_true")
        command.add_argument("--music-checkpoint", type=Path)
        command.add_argument("--procedural-music", action="store_true")
        command.add_argument("--arrangement-policy", choices=("model_only", "phrase_guided_v1", "phrase_guided"), default="model_only",
                             help="Music decoding policy. Export and validation retain the original model-only default.")
        command.add_argument("--output", type=Path, default=Path("artifacts") / name)
        if name == "demo":
            command.add_argument("--loops", type=int, default=2)
            command.add_argument("--sample-rate", type=int, default=24000)
        else:
            command.add_argument("--minutes", type=float, default=10)
    args = parser.parse_args()
    if args.command == "serve":
        serve(args.port, args.checkpoint, args.heuristic, args.music_checkpoint, args.procedural_music,
              args.arrangement_policy)
        return
    config = Config(seed=args.seed, bpm=args.bpm, difficulty=args.difficulty,
                    bars_per_section=args.bars_per_section, hold_mode=args.hold_mode, game_mode=args.game_mode,
                    music_style=args.music_style)
    if args.command == "demo":
        if not 1 <= args.loops <= 32:
            parser.error("loops must be between 1 and 32")
        count = args.loops * config.bars_per_loop
    else:
        if not math.isfinite(args.minutes) or not 0 < args.minutes <= 180:
            parser.error("minutes must be positive and no more than 180")
        count = math.ceil(args.minutes * 60 / config.seconds_per_bar)
    profile = load_profile(args.profile)
    bars, report = generated_bars(config, count, profile, resolve_generator_factory(args.checkpoint, args.heuristic),
                                  resolve_arranger_factory(args.music_checkpoint, args.procedural_music, args.arrangement_policy))
    profile_path = args.profile or ROOT / "data/tsfm_profile.json"
    report["profile_path"] = str(profile_path.resolve()) if profile_path.is_file() else None
    report["profile_sha256"] = hashlib.sha256(profile_path.read_bytes()).hexdigest() if profile_path.is_file() else None
    if report["status"] != "passed" or not report["symbolic_backbone"]["passed"]:
        raise RuntimeError(json.dumps(report))
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == "demo":
        from .export import render_wav, write_midi, write_osu
        report["audio_export"] = render_wav(args.output / "preview.wav", bars, config, args.sample_rate)
        report["midi_export"] = write_midi(args.output / "arrangement.mid", bars, config)
        write_osu(args.output / "chart.osu", bars, config)
        (args.output / "session.json").write_text(json.dumps({"config": asdict(config), "bars": bars}, indent=2) + "\n", encoding="utf-8")
        report["exports_sha256"] = {name: hashlib.sha256((args.output / name).read_bytes()).hexdigest()
                                    for name in ("preview.wav", "arrangement.mid", "chart.osu", "session.json")}
    # The compact validation record retains the arc and style transitions.
    report["bar_statistics"] = [{"bar": b["index"], "loop": b["loop"], "section": b["section"],
                                "target_intensity": b["target_intensity"], "notes": len(b["notes"]),
                                "style": b["style"]["name"]} for b in bars]
    if any("budget_shortfall" in b.get("diagnostics", {}) for b in bars):
        report["generation_diagnostics"] = [b["diagnostics"] for b in bars]
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "bar_statistics"}, indent=2))


if __name__ == "__main__":
    main()

