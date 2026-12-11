"""Independent symbolic alignment checks and isolated synthesizer attack diagnostics."""
from __future__ import annotations

from collections import Counter
import math

import numpy as np

from .export import synth_voice
from .music import backbone_audit, DRUM_PITCHES


def chart_fingerprint(bars: list[dict]) -> list[tuple]:
    """Include the fields that a music generator has no authority to change."""
    return [(n["id"], n["tick"], n["end_tick"], n["lane"], n["role"], n["velocity"])
            for bar in bars for n in bar["notes"]]


def music_stream_audit(bars: list[dict], config, expected_chart: list[tuple] | None = None) -> dict:
    errors = []
    backbone = backbone_audit(bars)
    if expected_chart is not None and chart_fingerprint(bars) != expected_chart:
        errors.append("Music generation changed accepted chart events")
    background = 0
    duplicate_background = 0
    all_events = []
    background_schedule = []
    for bar in bars:
        seen = set()
        for event in sorted(bar.get("music", []), key=lambda e: not e.get("backbone", False)):
            if any(not isinstance(event.get(key), int) for key in ("tick", "end_tick", "pitch", "velocity", "program")):
                errors.append("Music event fields must be integers")
                continue
            if not bar["start_tick"] <= event["tick"] < bar["end_tick"]:
                errors.append("Music onset lies outside its owning bar")
            if event["end_tick"] <= event["tick"]:
                errors.append("Music event has a nonpositive duration")
            if event["tick"] % config.ticks_per_step or (event["end_tick"] - event["tick"]) % config.ticks_per_step:
                errors.append("Learned music events must use integer grid steps")
            if event.get("role") not in (*DRUM_PITCHES, "bass", "lead", "pad", "arp"):
                errors.append("Music event has an unsupported role")
            if not 0 <= event["pitch"] <= 127 or not 1 <= event["velocity"] <= 127 or not 0 <= event["program"] <= 127:
                errors.append("Music attributes lie outside MIDI ranges")
            identity = (event["tick"], event["role"], event["pitch"], event["program"])
            if not event.get("backbone", False):
                background += 1
                background_schedule.extend(((event["tick"], 1), (event["end_tick"], -1)))
                if event["end_tick"] > (bar["loop"] + 1) * config.bars_per_loop * config.ticks_per_bar:
                    errors.append("Background note crosses the planned loop boundary")
                if identity in seen:
                    duplicate_background += 1
            seen.add(identity)
            all_events.append(event)
    if duplicate_background:
        errors.append("Duplicate background events share an onset, role, pitch and program")
    schedule = [(e["tick"], 1) for e in all_events] + [(e["end_tick"], -1) for e in all_events]
    active = peak = 0
    for _, delta in sorted(schedule):
        active += delta
        peak = max(peak, active)
    active_background = peak_background = 0
    for _, delta in sorted(background_schedule):
        active_background += delta
        peak_background = max(peak_background, active_background)
    if peak_background > 6:
        errors.append("Background exceeds six simultaneous symbolic voices")
    musical_pitches = [e["pitch"] for e in all_events if e["role"] in ("bass", "lead", "pad", "arp")]
    return {"passed": not errors and backbone["passed"], "errors": sorted(set(errors)),
            "backbone": backbone, "music_events": len(all_events), "background_events": background,
            "duplicate_background_events": duplicate_background, "peak_symbolic_voices": peak,
            "peak_background_voices": peak_background,
            "distinct_melodic_pitches": len(set(musical_pitches)),
            "role_counts": dict(Counter(e["role"] for e in all_events)),
            "chart_events_unchanged": expected_chart is None or chart_fingerprint(bars) == expected_chart,
            "maximum_anchor_onset_error_ms": 0.0 if backbone["passed"] else None,
            "hold_end_alignment_exact": backbone["passed"],
            "scope": "Exact symbolic event correspondence. Audible attacks are measured separately."}


def isolated_attack_report(bars: list[dict], config, sample_rate: int = 24000, maximum: int = 256) -> dict:
    """Measure a declared energy threshold in isolated offline backbone voices.

    This is a synthesizer diagnostic, not a detector of perceptual onset in a mix.
    It does not calibrate the distinct Web Audio renderer or the output hardware.
    """
    events = [e for b in bars for e in b.get("music", []) if e.get("backbone", False)]
    if not events:
        return {"measured_voices": 0, "passed_finite": False}
    indices = np.unique(np.linspace(0, len(events) - 1, min(maximum, len(events)), dtype=int))
    rows = []
    for index in indices:
        event = events[int(index)]
        voice = synth_voice(event, config, sample_rate)
        if not np.isfinite(voice).all():
            raise ValueError("Synthesizer produced nonfinite audio")
        width = max(1, round(.001 * sample_rate))
        size = min(len(voice), round(.05 * sample_rate))
        chunk = np.pad(voice[:size], (0, (-size) % width)).reshape(-1, width)
        rms = np.sqrt(np.mean(chunk.astype(np.float64) ** 2, axis=1))
        threshold = .2 * float(rms.max())
        above = np.flatnonzero(rms >= threshold) if threshold > 0 else np.array([], dtype=int)
        delay = float(above[0] * width / sample_rate * 1000) if len(above) else None
        rows.append({"role": event["role"], "pitch": event["pitch"], "program": event["program"],
                     "velocity": event["velocity"], "attack_delay_ms": delay})
    groups = {}
    for role in sorted({row["role"] for row in rows}):
        values = [r["attack_delay_ms"] for r in rows if r["role"] == role and r["attack_delay_ms"] is not None]
        groups[role] = {"count": len(values), "mean_ms": float(np.mean(values)) if values else None,
                        "p95_ms": float(np.quantile(values, .95)) if values else None,
                        "max_ms": max(values) if values else None}
    values = [r["attack_delay_ms"] for r in rows if r["attack_delay_ms"] is not None]
    return {"measured_voices": len(rows), "silent_voices": len(rows) - len(values),
            "passed_finite": all(math.isfinite(v) for v in values), "sample_rate": sample_rate,
            "method": "First 1 ms RMS bin reaching 20% of maximum RMS in the first 50 ms of an isolated voice",
            "role_statistics": groups, "rows": rows,
            "scope": "Offline isolated synthesis. No full-mix, browser, device or perceptual calibration."}
