"""A procedural symbolic arranger with explicit chart-to-music provenance."""
from __future__ import annotations

import hashlib
from typing import Any

DRUM_PITCHES = {"kick": 36, "snare": 38, "hat": 42, "accent": 49, "crash": 49}


class ProceduralArranger:
    """Session-compatible adapter for the procedural comparison condition."""

    is_trained = False
    provenance = {"backend": "procedural", "is_trained": False, "training_performed": False}

    def __init__(self, config):
        self.config = config

    def arrange_bar(self, bar: dict) -> dict:
        return arrange_bar(bar, self.config)


def stable_int(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")


def arrange_bar(bar: dict, config: Any) -> dict:
    """Return a bar with a fixed backbone and independently added harmonic texture."""
    style = bar["style"]
    scale = style["scale"]
    tonic = int(style["key_midi"]) + 12
    # A four-bar minor/major-compatible diatonic progression. Notes remain in scale.
    degree = (0, 5, 3, 4)[bar["index"] % 4]
    root = tonic + scale[degree % len(scale)]
    beat = config.ticks_per_beat
    music = []
    for note in bar["notes"]:
        role = note["role"]
        if role in DRUM_PITCHES:
            pitch = DRUM_PITCHES[role]
            duration = max(beat // 8, 1)
            program = 0
        elif role == "bass":
            pitch = root - 24
            duration = note["end_tick"] - note["tick"] or beat // 2
            program = style["bass_program"]
        else:
            offset = (0, 2, 4)[stable_int(note["id"]) % 3]
            position = degree + offset
            pitch = tonic + scale[position % len(scale)] + 12 * (position // len(scale))
            duration = note["end_tick"] - note["tick"] or beat // 3
            program = style["lead_program"]
        music.append({
            "tick": note["tick"], "end_tick": note["tick"] + duration,
            "role": role, "pitch": max(24, min(96, pitch)),
            "velocity": note["velocity"], "program": program,
            "backbone": True, "chart_note_id": note["id"],
            "chart_hold": note["end_tick"] > note["tick"],
        })
    # Background texture does not prescribe additional player actions.
    for chord_degree in (degree, degree + 2, degree + 4):
        pitch = tonic - 12 + scale[chord_degree % len(scale)] + 12 * (chord_degree // len(scale))
        music.append({
            "tick": bar["start_tick"], "end_tick": bar["end_tick"],
            "role": "pad", "pitch": pitch, "velocity": 27,
            "program": style["pad_program"], "backbone": False,
        })
    if not any(n["role"] == "bass" and n["tick"] == bar["start_tick"] for n in bar["notes"]):
        music.append({
            "tick": bar["start_tick"], "end_tick": bar["start_tick"] + 2 * beat,
            "role": "bass", "pitch": max(24, root - 24), "velocity": 42,
            "program": style["bass_program"], "backbone": False,
        })
    if bar["section"] in ("buildup", "chorus"):
        for position, offset in enumerate((0, 2, 4, 2)):
            d = degree + offset
            music.append({
                "tick": bar["start_tick"] + position * beat,
                "end_tick": bar["start_tick"] + position * beat + beat // 2,
                "role": "arp", "pitch": tonic + scale[d % len(scale)] + 12 * (d // len(scale)),
                "velocity": 25, "program": style["lead_program"], "backbone": False,
            })
    return {**bar, "music": sorted(music, key=lambda e: (e["tick"], not e["backbone"], e["pitch"]))}


def backbone_audit(bars: list[dict]) -> dict:
    notes = {n["id"]: n for b in bars for n in b["notes"]}
    events = [e for b in bars for e in b.get("music", []) if e["backbone"]]
    seen = set()
    errors = []
    for event in events:
        identity = event.get("chart_note_id")
        note = notes.get(identity)
        if note is None or identity in seen:
            errors.append({"id": identity, "reason": "missing or duplicated chart identity"})
        elif event["tick"] != note["tick"] or event["role"] != note["role"]:
            errors.append({"id": identity, "reason": "backbone timing or role mismatch"})
        elif note["end_tick"] > note["tick"] and event["end_tick"] != note["end_tick"]:
            errors.append({"id": identity, "reason": "backbone hold duration mismatch"})
        seen.add(identity)
    missing = sorted(set(notes) - seen)
    return {"passed": not errors and not missing, "chart_notes": len(notes),
            "backbone_events": len(events), "errors": errors, "missing": missing,
            "scope": "Symbolic scheduling identity only. Acoustic onset accuracy is a separate measurement."}

