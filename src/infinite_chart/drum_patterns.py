"""Deterministic drum grooves with a section-dependent density and emphasis.

The grids describe prominent hits. Existing chart percussion outside the grid
remains audible at a lower gain so its timing anchor is retained.
"""
from __future__ import annotations

from dataclasses import dataclass

from .core import _seed_for


DRUM_STYLES = ("edm", "lofi", "metal", "house", "techno", "drum_bass",
               "trap", "acoustic_rock", "jazz_brushes")

# Positions are sixteenth-note steps. Each family has a stable main bar and a
# related response bar, preserving repetition while allowing phrase variation.
_CHORUS = {
    "edm": (((0, 8, 10), (4, 12), (2, 6, 10, 14)),
            ((0, 6, 8), (4, 12), (2, 6, 10, 14)),
            ((0, 8, 14), (4, 12), (0, 2, 6, 8, 10, 14))),
    "lofi": (((0, 7, 10), (4, 12), (2, 6, 10, 14)),
             ((0, 6, 11), (4, 12), (2, 6, 11, 14)),
             ((0, 8, 11), (4, 12), (2, 7, 10, 14))),
    "metal": (((0, 2, 8, 10, 14), (4, 12), (0, 2, 4, 6, 8, 10, 12, 14)),
              ((0, 1, 6, 8, 9, 14), (4, 12), (0, 2, 4, 6, 8, 10, 12, 14)),
              ((0, 2, 6, 8, 10, 15), (4, 12), (0, 2, 4, 6, 8, 10, 12, 14))),
    "house": (((0, 4, 8, 12), (4, 12), (2, 6, 10, 14)),
              ((0, 4, 8, 12), (4, 12), (2, 6, 10, 14, 15)),
              ((0, 4, 8, 12, 14), (4, 12), (2, 6, 10, 14))),
    "techno": (((0, 4, 8, 12), (4, 12), (0, 2, 6, 8, 10, 14)),
               ((0, 4, 8, 12), (4, 12), (2, 3, 6, 10, 11, 14)),
               ((0, 4, 8, 12, 15), (4, 12), (2, 6, 8, 10, 14))),
    "drum_bass": (((0, 6, 10), (4, 12), (0, 2, 4, 6, 8, 10, 12, 14)),
                  ((0, 7, 10), (4, 12), (0, 2, 5, 6, 8, 10, 13, 14)),
                  ((0, 6, 11, 14), (4, 12), (0, 2, 4, 6, 8, 10, 12, 14))),
    "trap": (((0, 7, 10), (8,), (0, 2, 4, 6, 8, 10, 12, 14)),
             ((0, 3, 10, 14), (8,), (0, 2, 4, 6, 8, 10, 12, 13, 14, 15)),
             ((0, 6, 11), (8,), (0, 2, 4, 6, 7, 8, 10, 12, 14))),
    "acoustic_rock": (((0, 8, 10), (4, 12), (0, 2, 4, 6, 8, 10, 12, 14)),
                      ((0, 6, 8), (4, 12), (0, 2, 4, 6, 8, 10, 12, 14)),
                      ((0, 8, 11), (4, 12), (0, 2, 4, 6, 8, 10, 12, 14))),
    "jazz_brushes": (((0, 8), (4, 12), (2, 6, 10, 14)),
                     ((0, 10), (4, 7, 12), (2, 6, 10, 14)),
                     ((0, 8), (4, 12, 14), (2, 6, 11, 14))),
}


@dataclass(frozen=True)
class DrumPattern:
    style: str
    name: str
    hits: dict[int, tuple[str, ...]]
    main_gain: float
    support_gain: float
    fill: bool

    def roles_at(self, phase: int) -> tuple[str, ...]:
        return self.hits.get(phase, ())

    def prominent(self, role: str, phase: int) -> bool:
        return (role in self.roles_at(phase)
                or role == "accent" and "crash" in self.roles_at(phase))

    def gain(self, role: str, phase: int) -> float:
        if not self.prominent(role, phase):
            return self.support_gain
        role_gain = .60 if role == "hat" else .72 if role in ("accent", "crash") else 1.
        return round(self.main_gain * role_gain, 4)


def plan_drum_bar(config, bar: dict, drum_style: str) -> DrumPattern:
    """Create a stable per-phrase groove without consuming the model RNG."""
    if drum_style not in DRUM_STYLES:
        raise ValueError(f"Unknown drum style: {drum_style}")
    index, section = bar["index"], bar["section"]
    local = index % config.bars_per_section
    progress = local / max(1, config.bars_per_section - 1)
    # Stamina uses chorus indefinitely. Its pattern variation still follows
    # eight-bar phrases and never re-enters an intro or an outro.
    phrase = index // 8
    family = _seed_for(config.seed, f"drum-groove:{bar['loop']}:{section}:{phrase}:{drum_style}") % 3
    response = index % 4 == 3
    variant = (family + int(response)) % 3
    kicks, snares, hats = _CHORUS[drum_style][variant]
    fill = False
    if section == "intro":
        kicks, snares, hats = (0,), (), ()
        if response and family == 1:
            kicks = (0, 10)
        if response and family == 2:
            hats = (14,)
        main_gain, support_gain = .72, .12
    elif section == "buildup":
        kicks = (0,) if progress < .4 else (0, 10) if progress < .75 else kicks
        snares = (8,) if progress < .65 else (4, 12)
        hats = () if progress < .3 else (6, 14) if progress < .65 else (2, 6, 10, 14)
        main_gain, support_gain = .76 + .20 * progress, .15
        fill = response and progress >= .65
    elif section == "outro":
        if progress >= .65:
            kicks, snares, hats = (0,), (), ()
        elif progress >= .3:
            kicks, snares, hats = (0,), (8,), ()
        else:
            kicks, snares, hats = (0, 8), (4, 12), (6, 14)
        main_gain, support_gain = .85 - .30 * progress, .13 - .04 * progress
    else:
        main_gain, support_gain = 1., .20
        fill = index % 8 == 7
    rows: dict[int, list[str]] = {}
    for role, positions in (("kick", kicks), ("snare", snares), ("hat", hats)):
        for phase in positions:
            rows.setdefault(phase, []).append(role)
    if fill:
        for phase, role in ((14, "snare"), (15, "hat" if drum_style in ("trap", "house", "techno") else "snare")):
            if role not in rows.setdefault(phase, []):
                rows[phase].append(role)
    if section == "chorus" and (index % config.bars_per_section == 0):
        rows.setdefault(0, []).append("crash")
    order = {"kick": 0, "snare": 1, "hat": 2, "crash": 3, "accent": 4}
    return DrumPattern(drum_style, f"{drum_style}:{section}:{variant}{':fill' if fill else ''}",
                       {phase: tuple(sorted(set(roles), key=order.get)) for phase, roles in rows.items()},
                       round(main_gain, 4), round(support_gain, 4), fill)


def percussion_fields(config, bar: dict, pattern: DrumPattern, role: str, phase: int) -> dict:
    """Add rendering controls without editing the source note or event timing."""
    return {"drum_style": pattern.style, "drum_gain": pattern.gain(role, phase),
            "drum_variant": _seed_for(config.seed, f"drum-voice:{bar['index']}:{phase}:{role}") % 4,
            "drum_prominent": pattern.prominent(role, phase)}
