"""Explicit phrase and harmony guidance for a frozen symbolic music model.

These rules are an inference policy. They are not learned annotations or new
checkpoint capabilities. All decisions precede the accepted-history update.
"""
from __future__ import annotations

from collections import Counter
from typing import Callable

import torch

from .drum_patterns import plan_drum_bar, percussion_fields


ARRANGEMENT_POLICIES = ("model_only", "phrase_guided_v1", "phrase_guided")
POLICY_VERSION = "phrase_guided_v2"


def arrangement_provenance(name: str) -> dict:
    if name not in ARRANGEMENT_POLICIES:
        raise ValueError(f"Unknown arrangement policy: {name}")
    result = {
        "arrangement_policy": name,
        "arrangement_policy_version": POLICY_VERSION if name == "phrase_guided" else name if name == "phrase_guided_v1" else "model_only_v1",
        "arrangement_policy_training": False,
        "arrangement_policy_description": (
            "Handcrafted eight-bar harmony, two-bar motif memory, voice-leading and metrical accompaniment. "
            "Frozen model scores guide accepted pitches, durations and optional accompaniment counts."
            if name != "model_only" else "Original scale-constrained sampling from the frozen model."
        ),
    }
    if name != "model_only":
        result["learned_outputs"] = (
            "Frozen-model pitch scores, sampled bounded bass/lead accompaniment durations and optional accompaniment counts. "
            "Background rhythm, roles, sustained pad durations, harmony, motif guidance and dynamics are procedural."
        )
    if name == "phrase_guided":
        result["drum_policy"] = (
            "Section-aware prominent grooves and positive-gain supporting chart percussion. "
            "The loop music style selects a matching drum kit and groove family. "
            "All chart-linked drum onsets, releases, roles and source velocities are retained."
        )
        result["arrangement_policy_description"] += " Section-aware drum grooves and per-loop music palettes are procedural."
    return result


class PhraseGuidedPolicy:
    """Session-local melodic memory and a reproducible metrical arrangement."""

    # Two related four-bar phrases. The second phrase resolves to the tonic.
    progression = (0, 5, 3, 4, 0, 5, 4, 0)

    def __init__(self, config=None, section_drums: bool = False):
        if section_drums and config is None:
            raise ValueError("Section-aware drums require a session configuration")
        self.config, self.section_drums = config, section_drums
        self.drum_pattern = None
        self._palette = None
        self._previous: dict[str, int] = {}
        self._motif: dict[tuple[int, int], int] = {}
        self.stats: Counter = Counter()

    def begin_bar(self, bar: dict, music_plan: dict | None = None) -> None:
        style = bar["style"]
        palette = (bar["loop"], style["key_midi"], tuple(style["scale"]),
                   style["bass_program"], style["lead_program"], style["pad_program"])
        if palette != self._palette:
            self._palette = palette
            self._previous.clear()
            self._motif.clear()
        self.stats.clear()
        if self.section_drums:
            if music_plan is None:
                raise ValueError("A music style plan must precede drum arrangement")
            self.drum_pattern = plan_drum_bar(self.config, bar, music_plan["drum_style"])

    @classmethod
    def chord_degree(cls, bar: dict) -> int:
        return cls.progression[bar["index"] % 8]

    @staticmethod
    def scale_pitch(style: dict, degree: int, octave: int = 0) -> int:
        scale = style["scale"]
        return int(style["key_midi"]) + scale[degree % len(scale)] + 12 * (degree // len(scale) + octave)

    @staticmethod
    def scale_degree(style: dict, pitch: int) -> int:
        relative = pitch - int(style["key_midi"])
        octave, pitch_class = divmod(relative, 12)
        return octave * len(style["scale"]) + style["scale"].index(pitch_class)

    def pitches(self, style: dict, role: str) -> list[int]:
        key = int(style["key_midi"])
        low, high = ((key - 12, key + 7) if role == "bass" else
                     (key, key + 19) if role == "pad" else (key + 12, key + 26))
        classes = {(key + interval) % 12 for interval in style["scale"]}
        return [pitch for pitch in range(max(24, low), min(96, high) + 1)
                if pitch % 12 in classes]

    def choose_pitch(self, logits: torch.Tensor, role: str, bar: dict, phase: int,
                     sample: Callable, slot: int = 0, excluded: set[int] | None = None) -> int | None:
        style = bar["style"]
        allowed = [pitch for pitch in self.pitches(style, role) if pitch not in (excluded or set())]
        if not allowed:
            return None
        degree = self.chord_degree(bar)
        chord_classes = {self.scale_pitch(style, degree + offset) % 12 for offset in (0, 2, 4)}
        values = logits.detach().float().clone()
        # Temper extreme preference differences without replacing model rankings.
        values -= values.max()
        values = values.clamp(min=-8)
        previous = self._previous.get(role)
        motif_key = (bar["index"] % 2, phase)
        motif = self._motif.get(motif_key) if role == "lead" else None
        target = None
        if motif is not None:
            target = self.scale_pitch(style, degree + motif)
            # The response phrase varies its final figure before the resolution.
            if bar["index"] % 8 == 3 and phase >= 12:
                target = self.scale_pitch(style, degree + motif + 1)
            while target < allowed[0]:
                target += 12
            while target > allowed[-1]:
                target -= 12
            self.stats["motif_recall_requests"] += 1
        if role == "bass":
            # Root/fifth motion gives the accompaniment a stable harmonic floor.
            roots = {self.scale_pitch(style, degree) % 12}
            permitted = roots if phase % 8 == 0 else roots | {self.scale_pitch(style, degree + 4) % 12}
            allowed = [pitch for pitch in allowed if pitch % 12 in permitted]
        elif role == "pad":
            allowed = [pitch for pitch in allowed if pitch % 12 in chord_classes]
        if not allowed:
            return None
        for pitch in allowed:
            if role == "lead":
                if previous is not None:
                    distance = abs(pitch - previous)
                    values[pitch] -= .28 * distance + .55 * max(0, distance - 5)
                if pitch % 12 in chord_classes:
                    values[pitch] += 2.1 if phase % 4 == 0 else .65
                if target is not None:
                    values[pitch] += 4.2 - .8 * abs(pitch - target)
                if bar["index"] % 8 == 7 and phase >= 12:
                    tonic = int(style["key_midi"]) + 12
                    values[pitch] += 5 - .65 * abs(pitch - tonic)
                # A mild register preference keeps isolated phrases centered.
                values[pitch] -= .08 * abs(pitch - (int(style["key_midi"]) + 19))
            elif previous is not None:
                values[pitch] -= .16 * abs(pitch - previous)
            if role == "pad":
                values[pitch] -= .25 * abs(pitch - self.scale_pitch(style, degree + (0, 2, 4)[slot % 3]))
        return sample(values, allowed)

    def accept_pitch(self, pitch: int, role: str, bar: dict, phase: int) -> None:
        if role not in ("lead", "bass", "pad"):
            return
        self._previous[role] = pitch
        if role == "lead":
            key = (bar["index"] % 2, phase)
            if key in self._motif:
                self.stats["motif_recalls"] += 1
            else:
                self._motif[key] = self.scale_degree(bar["style"], pitch) - self.chord_degree(bar)
                self.stats["motif_positions_learned"] += 1

    def background_plan(self, bar: dict, phase: int, notes: list[dict]) -> tuple[list[str], int]:
        """Return permitted roles and the audible phrase scaffold's minimum count."""
        roles = []
        present = {note["role"] for note in notes}
        section = bar["section"]
        if phase == 0:
            roles.extend(["pad", "pad"])
        if phase in (0, 8) and "bass" not in present:
            roles.append("bass")
        # Shared two-bar rhythm, with space at the end of each response phrase.
        motif_steps = (2, 6, 10, 14) if bar["index"] % 2 == 0 else (0, 6, 8, 12)
        if section == "intro":
            motif_steps = (2, 10) if bar["index"] % 2 == 0 else (0, 12)
        elif section == "outro":
            motif_steps = (2, 10) if bar["index"] % 2 == 0 else (0,)
        if phase in motif_steps and "lead" not in present:
            roles.append("lead")
        if self.section_drums:
            prominent = [role for role in self.drum_pattern.roles_at(phase)
                         if role not in present and not (role == "crash" and "accent" in present)]
            # Percussion receives the first available slots. Existing chart
            # percussion supplies matching groove hits without duplication.
            roles = prominent + roles
            minimum = len(roles)
            if (section == "chorus" and self.drum_pattern.style in ("metal", "drum_bass", "trap")
                    and phase in (3, 11) and "hat" not in present and "hat" not in roles):
                roles.append("hat")
            return roles, minimum
        minimum = len(roles)
        # Optional percussion follows a recurring groove and the learned count.
        if section in ("buildup", "chorus") and phase in (2, 6, 10, 14) and "hat" not in present:
            roles.append("hat")
        if section == "chorus" and phase in (4, 12) and "snare" not in present:
            roles.append("snare")
        # A short fill marks the end of the phrase without changing chart onsets.
        if section == "chorus" and bar["index"] % 8 == 7 and phase == 15 and "hat" not in present:
            roles.append("hat")
        return roles, minimum

    def choose_duration(self, logits: torch.Tensor, role: str, bar: dict, phase: int,
                        sample: Callable) -> int:
        available = 16 - phase
        if role == "pad":
            return available
        if role in ("hat", "snare", "kick", "accent", "crash"):
            return 1
        maximum = available
        if role == "lead":
            # The fixed motif rhythm has at most four steps between attacks.
            maximum = min(maximum, 4)
        allowed_durations = sorted({min(maximum, duration) for duration in (2, 3, 4)})
        values = logits.detach().float().clone()
        if role == "bass":
            values[3] += 1.5
        return sample(values, [duration - 1 for duration in allowed_durations]) + 1

    def background_velocity(self, role: str, bar: dict) -> int:
        intensity = max(0., min(1., float(bar["target_intensity"])))
        if self.section_drums and role in ("kick", "snare", "hat", "accent", "crash"):
            return round((58 if role == "hat" else 70) + 14 * intensity)
        base, span = {"lead": (54, 26), "bass": (38, 12), "pad": (22, 8)}.get(role, (25, 12))
        return round(base + span * intensity)

    def diagnostics(self, bar: dict) -> dict:
        report = {"chord_degree": self.chord_degree(bar), "phrase_bar": bar["index"] % 8,
                "motif_positions": len(self._motif), "motif_recall_requests": self.stats["motif_recall_requests"],
                "motif_recalls": self.stats["motif_recalls"],
                "motif_positions_learned": self.stats["motif_positions_learned"]}
        if self.section_drums:
            report.update(drum_style=self.drum_pattern.style, drum_pattern=self.drum_pattern.name,
                          drum_fill=self.drum_pattern.fill,
                          planned_prominent_drum_hits=sum(map(len, self.drum_pattern.hits.values())),
                          prominent_drum_events=self.stats["prominent_drum_events"],
                          supporting_chart_drum_events=self.stats["supporting_chart_drum_events"])
        return report

    def percussion_metadata(self, role: str, bar: dict, phase: int, backbone: bool) -> dict:
        if not self.section_drums:
            return {}
        fields = percussion_fields(self.config, bar, self.drum_pattern, role, phase)
        self.stats["prominent_drum_events"] += int(fields["drum_prominent"])
        self.stats["supporting_chart_drum_events"] += int(backbone and not fields["drum_prominent"])
        return fields
