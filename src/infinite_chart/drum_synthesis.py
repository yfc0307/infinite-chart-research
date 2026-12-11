"""Original deterministic one-shot drum synthesis shared with the browser design.

The kits evoke broad production styles. They are procedural sounds, not sampled
recordings or emulations of named commercial instruments.
"""
from __future__ import annotations

from functools import lru_cache
import math

import numpy as np


# Keep this table synchronized with web/drum-synth.js. Cross-runtime tests check
# the rendered samples, so changes to either renderer cannot silently diverge.
KIT_SPECS = {
    "edm":            (48, 180, .120, .027, .22, 1.6, 185, .055, 7200, .45, .35, .030, .22),
    "lofi":           (42, 100, .080, .045, .035, 1.2, 155, .075, 2100, .65, .06, .045, .10),
    "metal":          (58, 220, .065, .014, .65, 1.8, 235, .085, 9800, .75, .00, .027, .38),
    "house":          (50, 140, .105, .025, .12, 1.2, 205, .065, 7800, .30, .68, .040, .26),
    "techno":         (43, 150, .155, .035, .28, 2.7, 175, .055, 6800, .40, .15, .025, .44),
    "drum_bass":      (62, 180, .060, .018, .43, 1.6, 270, .042, 10500, .60, .12, .022, .32),
    "trap":           (38, 130, .180, .045, .10, 1.3, 210, .038, 8800, .25, .48, .018, .18),
    "acoustic_rock":  (57, 125, .090, .032, .25, 1.1, 185, .115, 8600, .90, .00, .050, .48),
    "jazz_brushes":   (63, 105, .065, .038, .025, 1.0, 165, .125, 3400, .22, .00, .065, .08),
}
DRUM_ROLES = ("kick", "snare", "hat", "accent", "crash")
ROLE_GAIN = {"kick": .62, "snare": .30, "hat": .13, "accent": .18, "crash": .20}
SYNTHESIS_VERSION = "procedural_drum_kits_v1"


def _parameters(style: str, role: str, variant: int, sample_rate: int):
    if style not in KIT_SPECS or role not in DRUM_ROLES:
        raise ValueError("Unknown drum kit or percussion role")
    if isinstance(variant, bool) or not isinstance(variant, int) or variant not in range(4):
        raise ValueError("Drum variant must be an integer from zero to three")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or not 8000 <= sample_rate <= 96000:
        raise ValueError("Drum sample rate must be an integer from 8000 to 96000")
    values = KIT_SPECS[style]
    decay_scale = .96 + .025 * variant
    if role == "kick":
        decay = values[2] * decay_scale
    elif role == "snare":
        decay = values[7] * decay_scale
    else:
        decay = values[11] * ({"hat": 1, "accent": 3.2, "crash": 6.5}[role]) * decay_scale
    duration = min(1.4, max(.08, decay * 7 + .025))
    return values, decay, duration


def drum_duration(event: dict) -> float:
    """Return an acoustic one-shot tail length without changing symbolic duration."""
    return _parameters(event["drum_style"], event["role"], event.get("drum_variant", 0), 24000)[2]


@lru_cache(maxsize=540)
def _unit_drum(style: str, role: str, variant: int, sample_rate: int) -> np.ndarray:
    p, decay, duration = _parameters(style, role, variant, sample_rate)
    size = max(1, round(duration * sample_rate))
    data = np.empty(size, dtype=np.float32)
    detune = 1 + (variant - 1.5) * .008
    seed = (0x6D2B79F5 ^ ((tuple(KIT_SPECS).index(style) + 1) * 7919)
            ^ ((DRUM_ROLES.index(role) + 1) * 104729) ^ ((variant + 1) * 15485863)) & 0xFFFFFFFF
    # One-pole low-pass noise plus its high-pass residual permits dark brushes,
    # bright snare wires and metallic cymbals without an external DSP dependency.
    cutoff = min(.43 * sample_rate, p[8])
    alpha = 1 - math.exp(-2 * math.pi * cutoff / sample_rate)
    low = 0.
    previous_low = 0.
    phase = .12
    gain = ROLE_GAIN[role] * (.78 if style == "jazz_brushes" else 1.)
    for index in range(size):
        t = index / sample_rate
        seed ^= (seed << 13) & 0xFFFFFFFF
        seed ^= seed >> 17
        seed ^= (seed << 5) & 0xFFFFFFFF
        seed &= 0xFFFFFFFF
        noise = seed / 2147483648. - 1
        low += alpha * (noise - low)
        high = low - previous_low
        previous_low = low
        attack = min(1., (t + 1 / sample_rate) / .0004)
        ending = min(1., max(0., (duration - t) / .008))
        if role == "kick":
            frequency = detune * (p[0] + (p[1] - p[0]) * math.exp(-t / p[3]))
            phase += 2 * math.pi * frequency / sample_rate
            body = (math.sin(phase) + .10 * math.sin(2 * phase)) * math.exp(-t / decay)
            click = p[4] * high * math.exp(-t / .006)
            value = math.tanh((body + click) * p[5]) / math.tanh(p[5])
        elif role == "snare":
            frequency = p[6] * detune
            body = p[9] * (.65 * math.sin(2 * math.pi * frequency * t)
                            + .35 * math.sin(2 * math.pi * frequency * 1.47 * t)) * math.exp(-t / (decay * .75))
            envelope = math.exp(-t / decay)
            clap = sum(math.exp(-(t - offset) / (decay * .65)) for offset in (.009, .018) if t >= offset)
            texture = low if style in ("lofi", "jazz_brushes") else .35 * low + .8 * high
            value = body + texture * (envelope + p[10] * clap)
            value = math.tanh(value * min(1.6, p[5]))
        else:
            metallic = sum(math.sin(2 * math.pi * frequency * detune * t)
                           for frequency in (4211, 5987, 7823)) / 3
            texture = (.85 * low if style in ("lofi", "jazz_brushes") else .25 * low + .9 * high)
            value = (texture + p[12] * metallic) * math.exp(-t / decay)
            if role == "accent":
                value += .10 * math.sin(2 * math.pi * 680 * detune * t) * math.exp(-t / .035)
        data[index] = value * gain * attack * ending
    data.setflags(write=False)
    return data


def render_drum(event: dict, sample_rate: int) -> np.ndarray:
    """Render at the supplied velocity and drum gain, with no leading delay."""
    velocity = float(event.get("velocity", 90)) / 127
    drum_gain = float(event.get("drum_gain", 1))
    if not math.isfinite(velocity) or not 0 <= velocity <= 1:
        raise ValueError("Drum velocity must lie between zero and 127")
    if not math.isfinite(drum_gain) or not 0 < drum_gain <= 2:
        raise ValueError("Drum gain must be positive and no greater than two")
    base = _unit_drum(event["drum_style"], event["role"], event.get("drum_variant", 0), sample_rate)
    return base * np.float32(velocity * drum_gain)
