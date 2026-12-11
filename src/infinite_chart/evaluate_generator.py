"""Audit a trained chart generator before enabling it in the local player."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import statistics
import time

from .core import Config, Generator, audit_bars
from .music import arrange_bar, backbone_audit
from .server import load_profile


def check_stream(factory, config: Config, count: int, profile: dict) -> dict:
    generator = factory(config, profile)
    bars, latency = [], []
    while len(bars) < count:
        start = time.perf_counter()
        bars.extend(generator.next_bars(min(8, count - len(bars))))
        latency.append(time.perf_counter() - start)
    report = audit_bars(bars, config)
    report["config"] = asdict(config)
    report["backbone"] = backbone_audit([arrange_bar(bar, config) for bar in bars])
    previous, gaps = {}, []
    for bar in bars:
        for note in bar["notes"]:
            prior = previous.get(note["lane"])
            if prior and prior["end_tick"] > prior["tick"]:
                gaps.append(config.tick_to_seconds(note["tick"] - prior["end_tick"]) * 1000)
            previous[note["lane"]] = note
    report["hold_release_gap_min_ms"] = min(gaps) if gaps else None
    report["note_rate_hz"] = report["notes"] / report["duration_seconds"]
    report["generation_seconds"] = sum(latency)
    report["maximum_eight_bar_seconds"] = max(latency)
    report["faster_than_realtime"] = max(latency) < 8 * config.seconds_per_bar
    report["bar_diagnostics"] = [bar.get("diagnostics", {}) for bar in bars]
    return report


def evaluate(checkpoint: Path, output: Path, long_bars: int = 384, bars_per_section: int = 16) -> dict:
    from .learned import build_generator_factory
    factory = build_generator_factory(checkpoint)
    if not factory.policy.is_trained:
        raise ValueError("Deployment checks require a trained chart checkpoint with completed optimizer steps")
    profile = load_profile()
    matched = []
    for seed in (20261211, 114514, 1919810):
        for level in (1, 5, 10):
            config = Config(seed=seed, bpm=150, difficulty=level, bars_per_section=bars_per_section)
            learned = check_stream(factory, config, 64, profile)
            heuristic = check_stream(Generator, config, 64, profile)
            matched.append({"learned": learned, "heuristic": heuristic})
            print(json.dumps({"seed": seed, "difficulty": level, "status": learned["status"],
                              "notes": learned["notes"], "max_batch_seconds": learned["maximum_eight_bar_seconds"]}), flush=True)
    extra = [check_stream(factory, Config(seed=114514, bpm=bpm, difficulty=level,
                                         bars_per_section=bars_per_section), count, profile)
             for bpm, level, count in ((80, 5, 64), (200, 10, 64), (150, 10, long_bars))]
    means = {str(level): statistics.mean(p["learned"]["note_rate_hz"] for p in matched
                                        if p["learned"]["config"]["difficulty"] == level)
             for level in (1, 5, 10)}
    all_reports = [p["learned"] for p in matched] + extra
    structural = all(r["status"] == "passed" and r["backbone"]["passed"] for r in all_reports)
    density_ordered = means["1"] < means["5"] < means["10"]
    runtime = all(r["faster_than_realtime"] for r in all_reports)
    result = {"checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              "structural_checks_passed": structural, "difficulty_density_ordered": density_ordered,
              "runtime_checks_passed": runtime, "deployment_gate_passed": structural and density_ordered and runtime,
              "mean_note_rate_hz_by_difficulty": means, "matched_runs": matched, "additional_runs": extra,
              "scope": "Constraint compliance, difficulty response and CPU generation speed. No human quality evaluation."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("matched_runs", "additional_runs")}, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--long-bars", type=int, default=384)
    parser.add_argument("--bars-per-section", type=int, default=16,
                        help="Use 8 to reproduce the original 32-bar-loop evaluation.")
    args = parser.parse_args()
    if not 32 <= args.long_bars <= 4096:
        parser.error("long-bars must be between 32 and 4096")
    result = evaluate(args.checkpoint, args.output, args.long_bars, args.bars_per_section)
    if not result["deployment_gate_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
