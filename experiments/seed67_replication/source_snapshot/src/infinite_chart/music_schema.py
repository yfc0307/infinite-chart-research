"""Shared symbolic music vocabulary and explicit transcription role estimates."""
from __future__ import annotations

BACKGROUND_SLOTS = 12
ANCHOR_SLOTS = 4
MAX_MUSIC_DURATION = 16
DRUM_FAMILY = 16
FAMILY_COUNT = 17
ROLE_NAMES = ("none", "kick", "snare", "hat", "accent", "bass", "lead", "unknown")
ROLE_INDEX = {name: index for index, name in enumerate(ROLE_NAMES)}


def instrument_family(program: int, is_drum: bool = False) -> int:
    if is_drum or program == 128:
        return DRUM_FAMILY
    if not 0 <= int(program) <= 127:
        raise ValueError("Melodic program must be in the General MIDI range")
    return int(program) // 8


def estimated_role(pitch: int, family: int) -> int:
    """Map estimated instrument/register to a coarse role, without semantic labels."""
    if not 0 <= int(pitch) <= 127 or not 0 <= int(family) < FAMILY_COUNT:
        raise ValueError("Invalid symbolic pitch or instrument family")
    if family == DRUM_FAMILY:
        if pitch in (35, 36):
            return ROLE_INDEX["kick"]
        if pitch in (37, 38, 40):
            return ROLE_INDEX["snare"]
        if pitch in (42, 44, 46):
            return ROLE_INDEX["hat"]
        return ROLE_INDEX["accent"]
    return ROLE_INDEX["bass"] if family == 4 or pitch < 48 else ROLE_INDEX["lead"]
