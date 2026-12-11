"""Deterministic loop-level style plans for procedural arrangement controls."""
from __future__ import annotations

import hashlib


STYLE_PLANS = {
    "edm": {"name": "EDM", "bass_program": 38, "lead_program": 80, "pad_program": 89,
            "groove_family": "festival dance"},
    "lofi": {"name": "LoFi", "bass_program": 33, "lead_program": 0, "pad_program": 88,
             "groove_family": "restrained hip-hop"},
    "metal": {"name": "Metal", "bass_program": 34, "lead_program": 30, "pad_program": 92,
              "groove_family": "driving kick patterns"},
    "house": {"name": "House", "bass_program": 33, "lead_program": 0, "pad_program": 89,
              "groove_family": "four-on-the-floor with offbeat hats"},
    "techno": {"name": "Techno", "bass_program": 38, "lead_program": 80, "pad_program": 91,
               "groove_family": "repeating four-on-the-floor pulse"},
    "drum_bass": {"name": "Drum & Bass", "bass_program": 39, "lead_program": 81, "pad_program": 90,
                  "groove_family": "syncopated breakbeat"},
    "trap": {"name": "Trap", "bass_program": 38, "lead_program": 81, "pad_program": 89,
             "groove_family": "half-time backbeat with hat variations"},
    "acoustic_rock": {"name": "Acoustic rock", "bass_program": 34, "lead_program": 27, "pad_program": 90,
                      "groove_family": "acoustic backbeat"},
    "jazz_brushes": {"name": "Jazz / Brushes", "bass_program": 32, "lead_program": 0, "pad_program": 88,
                     "groove_family": "light ride and brush accents"},
}
MUSIC_STYLES = ("auto", *STYLE_PLANS)


def resolve_music_style(config, bar: dict) -> dict:
    """Select once per loop without depending on request boundaries or RNG state."""
    selection = getattr(config, "music_style", "auto")
    if selection not in MUSIC_STYLES:
        raise ValueError(f"Unknown music style: {selection}")
    if selection == "auto":
        offset = int.from_bytes(hashlib.sha256(f"{config.seed}/loop-music-style".encode()).digest()[:8], "little")
        names = tuple(STYLE_PLANS)
        selected = names[(offset + int(bar["loop"])) % len(names)]
    else:
        selected = selection
    return {"id": selected, "drum_style": selected, **STYLE_PLANS[selected],
            "selection": selection, "loop": int(bar["loop"]),
            "version": "loop_music_style_v1", "source": "procedural loop plan"}
