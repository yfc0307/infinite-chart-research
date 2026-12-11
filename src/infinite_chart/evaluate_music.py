"""Validate trained music generation on charts sampled from the deployed chart model."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

from .core import Config, audit_bars
from .export import render_wav, write_midi, write_osu
from .music_validation import chart_fingerprint, isolated_attack_report, music_stream_audit
from .server import load_profile, resolve_generator_factory


def check_music_stream(chart_factory, music_factory, config: Config, count: int, profile: dict) -> tuple[list[dict], dict]:
    chart_generator = chart_factory(config, profile)
    arranger = music_factory(config)
    bars, expected, batches = [], [], []
    while len(bars) < count:
        start = time.perf_counter()
        source = chart_generator.next_bars(min(8, count - len(bars)))
        expected.extend(chart_fingerprint(source))
        chart_elapsed = time.perf_counter() - start
        music_start = time.perf_counter()
        bars.extend(arranger.arrange_bar(bar) for bar in source)
        music_elapsed = time.perf_counter() - music_start
        batches.append({"chart_seconds": chart_elapsed, "music_seconds": music_elapsed,
                        "combined_seconds": chart_elapsed + music_elapsed,
                        "playback_seconds": len(source) * config.seconds_per_bar})
    structural = audit_bars(bars, config)
    music = music_stream_audit(bars, config, expected)
    report = {"config": asdict(config), "bars": len(bars), "duration_seconds": len(bars) * config.seconds_per_bar,
              "chart": structural, "music": music, "batches": batches,
              "maximum_eight_bar_seconds": max(row["combined_seconds"] for row in batches),
              "combined_faster_than_playback": all(row["combined_seconds"] < row["playback_seconds"] for row in batches),
              "music_diagnostics": [bar.get("music_diagnostics", {}) for bar in bars]}
    report["passed"] = structural["status"] == "passed" and music["passed"] and report["combined_faster_than_playback"]
    return bars, report


def evaluate(checkpoint: Path, output: Path, chart_checkpoint: Path | None = None,
              long_bars: int = 384, bars_per_section: int = 16,
              arrangement_policy: str = "model_only") -> dict:
    from .learned_music import build_arranger_factory
    music_factory = build_arranger_factory(checkpoint, arrangement_policy=arrangement_policy)
    if not music_factory.policy.is_trained:
        raise ValueError("Music deployment requires a trained checkpoint")
    chart_factory = resolve_generator_factory(chart_checkpoint)
    if not getattr(getattr(chart_factory, "policy", None), "is_trained", False):
        raise ValueError("This evaluation requires the trained chart generator")
    profile = load_profile()
    output.parent.mkdir(parents=True, exist_ok=True)
    midi_dir = output.parent / "stream_midi_checks"
    midi_dir.mkdir(exist_ok=True)
    reports = []
    conditions = [(seed, 150, difficulty, 64) for seed in (20261211, 114514, 1919810) for difficulty in (1, 5, 10)]
    conditions.extend([(114514, 80, 5, 64), (114514, 200, 10, 64), (114514, 150, 10, long_bars)])
    preview_bars = None
    for seed, bpm, difficulty, count in conditions:
        config = Config(seed=seed, bpm=bpm, difficulty=difficulty, bars_per_section=bars_per_section)
        bars, report = check_music_stream(chart_factory, music_factory, config, count, profile)
        name = f"seed{seed}_bpm{bpm}_difficulty{difficulty}_bars{count}"
        report["midi"] = write_midi(midi_dir / f"{name}.mid", bars, config)
        report["isolated_attack"] = isolated_attack_report(bars, config, maximum=64)
        report["passed"] = report["passed"] and report["isolated_attack"]["passed_finite"] and report["isolated_attack"]["silent_voices"] == 0
        reports.append(report)
        print(json.dumps({"seed": seed, "bpm": bpm, "difficulty": difficulty, "bars": count,
                          "passed": report["passed"], "background_notes": report["music"]["background_events"],
                          "maximum_batch_seconds": report["maximum_eight_bar_seconds"]}), flush=True)
        if seed == 20261211 and bpm == 150 and difficulty == 5:
            preview_bars = bars
    preview = output.parent / "demo"
    preview.mkdir(exist_ok=True)
    config = Config(seed=20261211, bpm=150, difficulty=5, bars_per_section=bars_per_section)
    render_report = render_wav(preview / "preview.wav", preview_bars, config)
    midi_report = write_midi(preview / "arrangement.mid", preview_bars, config)
    write_osu(preview / "chart.osu", preview_bars, config)
    (preview / "session.json").write_text(json.dumps({"config": asdict(config), "bars": preview_bars}, indent=2) + "\n", encoding="utf-8")
    result = {"checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              "chart_generator": chart_factory.policy.provenance, "music_generator": music_factory.provenance,
              "total_generated_bars": sum(r["bars"] for r in reports),
              "total_chart_notes": sum(r["chart"]["notes"] for r in reports),
              "total_background_events": sum(r["music"]["background_events"] for r in reports),
              "deployment_gate_passed": all(r["passed"] for r in reports) and all(r["music"]["background_events"] > 0 for r in reports),
              "reports": reports, "demo_audio": render_report, "demo_midi": midi_report,
              "scope": "Generated-chart conditioning, exact symbolic alignment, MIDI feasibility and measured CPU throughput. Isolated offline attacks do not establish perceptual or hardware alignment."}
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("reports", "chart_generator", "music_generator")}, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chart-checkpoint", type=Path)
    parser.add_argument("--long-bars", type=int, default=384)
    parser.add_argument("--bars-per-section", type=int, default=16,
                        help="Use 8 to reproduce the original 32-bar-loop evaluation.")
    parser.add_argument("--arrangement-policy", choices=("model_only", "phrase_guided_v1", "phrase_guided"), default="model_only")
    args = parser.parse_args()
    if not 32 <= args.long_bars <= 4096:
        parser.error("long-bars must be between 32 and 4096")
    if not evaluate(args.checkpoint, args.output, args.chart_checkpoint, args.long_bars,
                    args.bars_per_section, args.arrangement_policy)["deployment_gate_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
