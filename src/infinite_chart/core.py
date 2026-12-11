"""Deterministic chart-first planning on an integer metrical grid.

The constraints describe a technical prototype. They are not a calibrated
player-difficulty model or a guarantee of comfort for every player.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import math
import random
from typing import Any

from .music_styles import MUSIC_STYLES


SECTIONS = ("intro", "buildup", "chorus", "outro")
HOLD_MODES = ("rice", "rice_hybrid", "ln_hybrid")
GAME_MODES = ("normal", "stamina")
ROLES = ("kick", "snare", "hat", "bass", "lead", "accent", "crash")
_STYLES = (
    {"name": "Amber Circuit", "key_midi": 48, "scale": [0, 2, 3, 5, 7, 8, 10],
     "bass_program": 38, "lead_program": 80, "pad_program": 89},
    {"name": "Glass Garden", "key_midi": 50, "scale": [0, 2, 4, 5, 7, 9, 11],
     "bass_program": 33, "lead_program": 10, "pad_program": 88},
    {"name": "Night Transit", "key_midi": 45, "scale": [0, 2, 3, 5, 7, 9, 10],
     "bass_program": 39, "lead_program": 81, "pad_program": 91},
    {"name": "Copper Steps", "key_midi": 53, "scale": [0, 2, 4, 5, 7, 9, 10],
     "bass_program": 34, "lead_program": 12, "pad_program": 90},
)


@dataclass(frozen=True)
class Config:
    seed: int = 20261211
    bpm: float = 150
    ticks_per_beat: int = 480
    beats_per_bar: int = 4
    bars_per_section: int = 16
    max_chord: int = 2
    subdivisions_per_beat: int = 4
    min_lane_interval_ms: float = 120
    max_jack_run: int = 2
    history_beats: int = 16
    max_hold_beats: int = 2
    difficulty: float = 5.0
    hold_mode: str = "rice_hybrid"
    game_mode: str = "normal"
    music_style: str = "auto"

    def __post_init__(self):
        for name in ("ticks_per_beat", "beats_per_bar", "bars_per_section",
                     "subdivisions_per_beat", "history_beats", "max_hold_beats", "max_jack_run"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")
        if self.beats_per_bar != 4:
            raise ValueError("The prototype arranger and exports support 4/4 meter only")
        if not math.isfinite(float(self.bpm)) or not 20 <= self.bpm <= 400:
            raise ValueError("bpm must be finite and between 20 and 400")
        if not 1 <= self.max_chord <= 4 or not isinstance(self.max_chord, int):
            raise ValueError("max_chord must be an integer from 1 to 4")
        if self.ticks_per_beat % self.subdivisions_per_beat:
            raise ValueError("ticks_per_beat must divide into whole subdivision ticks")
        if not math.isfinite(self.min_lane_interval_ms) or self.min_lane_interval_ms < 0:
            raise ValueError("min_lane_interval_ms must be finite and nonnegative")
        if (isinstance(self.difficulty, bool) or not isinstance(self.difficulty, (int, float))
                or not math.isfinite(self.difficulty) or not 1 <= self.difficulty <= 10):
            raise ValueError("difficulty must be a finite number from 1.0 to 10.0")
        if not isinstance(self.hold_mode, str) or self.hold_mode not in HOLD_MODES:
            raise ValueError("hold_mode must be rice, rice_hybrid or ln_hybrid")
        if not isinstance(self.game_mode, str) or self.game_mode not in GAME_MODES:
            raise ValueError("game_mode must be normal or stamina")
        if not isinstance(self.music_style, str) or self.music_style not in MUSIC_STYLES:
            raise ValueError("music_style must be auto or a supported loop style")

    @property
    def ticks_per_bar(self) -> int:
        return self.ticks_per_beat * self.beats_per_bar

    @property
    def ticks_per_step(self) -> int:
        return self.ticks_per_beat // self.subdivisions_per_beat

    @property
    def bars_per_loop(self) -> int:
        return 4 * self.bars_per_section

    @property
    def seconds_per_bar(self) -> float:
        return self.tick_to_seconds(self.ticks_per_bar)

    def tick_seconds_fraction(self, tick: int) -> Fraction:
        if not isinstance(tick, int):
            raise TypeError("tick must be an integer")
        return Fraction(tick * 60, self.ticks_per_beat) / Fraction(str(self.bpm))

    def tick_to_seconds(self, tick: int) -> float:
        return float(self.tick_seconds_fraction(tick))

    def tick_to_sample(self, tick: int, sample_rate: int = 48000) -> int:
        if not isinstance(sample_rate, int) or sample_rate <= 0:
            raise ValueError("sample_rate must be a positive integer")
        # Round the absolute rational position. No repeated float addition occurs.
        position = self.tick_seconds_fraction(tick) * sample_rate
        return (2 * position.numerator + position.denominator) // (2 * position.denominator)

    @property
    def minimum_lane_ticks(self) -> int:
        interval = (Fraction(str(self.min_lane_interval_ms)) * Fraction(str(self.bpm))
                    * self.ticks_per_beat / 60000)
        return (interval.numerator + interval.denominator - 1) // interval.denominator

    @property
    def minimum_release_ticks(self) -> int:
        """Leave a distinct grid position for release before the next lane press."""
        return max(self.ticks_per_step, self.minimum_lane_ticks)


def _seed_for(seed: int, identity: str) -> int:
    return int.from_bytes(hashlib.blake2b(f"{seed}:{identity}".encode(), digest_size=8).digest(), "big")


def _finite_number(value: Any, fallback: float) -> float:
    try:
        number = float(value)
        return number if math.isfinite(number) else fallback
    except (TypeError, ValueError):
        return fallback


def _difficulty_multiplier(difficulty: float, low: float, high: float) -> float:
    """Interpolate through level 1, the unchanged level 5, and level 10."""
    if difficulty <= 5:
        return 1.0 + (difficulty - 5) * (1.0 - low) / 4
    return 1.0 + (difficulty - 5) * (high - 1.0) / 5


class Generator:
    """A bounded-history stream whose output is independent of request batching."""

    def __init__(self, config: Config | None = None, profile: dict | None = None):
        self.config = config or Config()
        self.profile = profile or {}
        self.next_bar_index = 0
        self._history: deque[tuple[int, int]] = deque()
        self._last_onset = [-10**18] * 4
        self._occupied_until = [0] * 4
        self._previous_hand: int | None = None
        self._jack_run = [0] * 4
        self._last_group_tick: int | None = None
        train = self.profile.get("train", {})
        rates = train.get("note_rate_hz", {})
        p10 = _finite_number(rates.get("p10"), 3.0)
        p50 = _finite_number(rates.get("p50"), 5.5)
        p90 = _finite_number(rates.get("p90"), 8.0)
        # Training statistics calibrate a restricted prototype range. These bands
        # do not assign osu!mania star ratings to the generated charts.
        self.low_nps = min(2.4, max(1.0, p10 * 0.35))
        self.high_nps = min(8.0, max(self.low_nps + 2.0, 0.65 * p50 + 0.35 * p90))
        # Session difficulty scales proposals. The within-loop intensity arc and
        # all hard constraints remain fixed. This control is not an osu! star rating.
        self.density_multiplier = _difficulty_multiplier(self.config.difficulty, 0.35, 1.6)
        self.chord_multiplier = _difficulty_multiplier(self.config.difficulty, 0.20, 1.5)
        self.hold_multiplier = _difficulty_multiplier(self.config.difficulty, 0.30, 1.5)
        base_hold_probability = min(0.18, max(0.03, _finite_number(train.get("hold_ratio"), 0.12)))
        self.hold_probability = base_hold_probability * self.hold_multiplier
        if self.config.hold_mode == "rice":
            self.hold_probability = 0.0
        elif self.config.hold_mode == "ln_hybrid":
            self.hold_probability = 0.60
        self._preset_notes = 0
        self._preset_holds = 0
        raw_lanes = train.get("lane_probabilities", [0.25] * 4)
        if not isinstance(raw_lanes, (list, tuple)) or len(raw_lanes) != 4:
            raw_lanes = [0.25] * 4
        lane_values = [max(0.0, _finite_number(x, 0.25)) for x in raw_lanes]
        total = sum(lane_values)
        self._lane_prior = [x / total for x in lane_values] if total else [0.25] * 4

    def _preset_hold_choice(self) -> bool | None:
        """Choose a hold category only after a note passes onset constraints.

        LN Hybrid keeps the cumulative hold count at ceil(0.6 * accepted notes).
        Duration selection and subsequent lane occupancy remain constrained.
        Rice Hybrid preserves the original generator and sampling sequence.
        """
        if self.config.hold_mode == "rice_hybrid":
            return None
        if self.config.hold_mode == "rice":
            return False
        self._preset_notes += 1
        required = (3 * self._preset_notes + 4) // 5
        choice = self._preset_holds < required
        self._preset_holds += int(choice)
        return choice

    def plan_bar(self, index: int) -> dict:
        if not isinstance(index, int) or index < 0:
            raise ValueError("bar index must be a nonnegative integer")
        config = self.config
        loop, local_bar = divmod(index, config.bars_per_loop)
        section_index, local_section_bar = divmod(local_bar, config.bars_per_section)
        progress = local_section_bar / (config.bars_per_section - 1) if config.bars_per_section > 1 else 1.0
        intensity = (0.15, 0.20 + 0.60 * progress, 0.95, 0.80 - 0.65 * progress)[section_index]
        if config.game_mode == "stamina" and index >= 2 * config.bars_per_section:
            section_index = 2
            intensity = 0.95
        # A cyclic palette guarantees adjacent loops have different styles.
        style_index = (_seed_for(config.seed, "style") + loop) % len(_STYLES)
        style = {**_STYLES[style_index], "scale": list(_STYLES[style_index]["scale"])}
        return {"index": index, "start_tick": index * config.ticks_per_bar,
                "end_tick": (index + 1) * config.ticks_per_bar, "loop": loop,
                "section": SECTIONS[section_index], "target_intensity": round(intensity, 6),
                "style": style}

    def _available_lanes(self, tick: int) -> list[int]:
        config = self.config
        return [lane for lane in range(4)
                if self._occupied_until[lane] <= tick
                and (self._occupied_until[lane] <= self._last_onset[lane]
                     or self._last_onset[lane] < 0
                     or tick - self._occupied_until[lane] >= config.minimum_release_ticks)
                and tick - self._last_onset[lane] >= config.minimum_lane_ticks
                and self._jack_run[lane] < config.max_jack_run]

    def _choose_lane(self, available: list[int], tick: int, rng: random.Random) -> int:
        cutoff = tick - self.config.history_beats * self.config.ticks_per_beat
        while self._history and self._history[0][0] < cutoff:
            self._history.popleft()
        counts = Counter(lane for _, lane in self._history)
        hand_counts = [counts[0] + counts[1], counts[2] + counts[3]]
        # Balance and alternation are soft costs. Lane availability is hard.
        return min(available, key=lambda lane: (
            0.75 * counts[lane] + 0.40 * hand_counts[lane // 2]
            + (0.45 if lane // 2 == self._previous_hand else 0.0)
            - 0.8 * self._lane_prior[lane] + rng.random() * 1.1))

    def _role(self, step: int, member: int, bar: dict, rng: random.Random) -> str:
        if step == 0 and bar["index"] % self.config.bars_per_loop == 0 and bar["loop"] > 0:
            return "crash" if member == 0 else "bass"
        if member:
            return rng.choice(("bass", "lead", "accent"))
        subdivision = self.config.subdivisions_per_beat
        if step % subdivision == 0:
            beat = step // subdivision
            return "kick" if beat % 2 == 0 else "snare"
        if step % max(1, subdivision // 2) == 0:
            return rng.choice(("hat", "hat", "bass", "lead"))
        return rng.choice(("hat", "hat", "lead", "accent"))

    def _generate_bar(self, index: int) -> dict:
        config = self.config
        bar = self.plan_bar(index)
        rng = random.Random(_seed_for(config.seed, f"bar:{index}"))
        intensity = bar["target_intensity"]
        total_steps = config.beats_per_bar * config.subdivisions_per_beat
        target_nps = (self.low_nps + (self.high_nps - self.low_nps) * intensity) * self.density_multiplier
        requested = max(1, round(target_nps * config.seconds_per_bar + rng.uniform(-0.4, 0.4)))
        grid_stride = max(1, config.subdivisions_per_beat // 2) if intensity < 0.4 else 1
        slots = list(range(0, total_steps, grid_stride))
        # The first section uses single notes. Later chords follow the arc.
        chord_limit = 1 if bar["section"] == "intro" else config.max_chord
        chord_fraction = (0 if chord_limit == 1
                          else min(0.35, intensity * intensity * 0.4) * self.chord_multiplier)
        chords = min(len(slots), round(requested * chord_fraction / 2))
        onset_count = min(len(slots), max(1, requested - chords))
        priorities = []
        for slot in slots:
            weight = 3.0 if slot % config.subdivisions_per_beat == 0 else 1.0
            priorities.append((-math.log(max(1e-12, rng.random())) / weight, slot))
        selected = sorted(slot for _, slot in sorted(priorities)[:onset_count])
        chord_slots = set(rng.sample(selected, min(chords, len(selected))))
        notes = []
        rejected = 0
        shortened_holds = 0
        loop_end = (bar["loop"] + 1) * config.bars_per_loop * config.ticks_per_bar
        for step in selected:
            tick = bar["start_tick"] + step * config.ticks_per_step
            # A jack run consists of a lane shared by consecutive onset groups.
            # A gap exceeding one beat starts a new run.
            if self._last_group_tick is None or tick - self._last_group_tick > config.ticks_per_beat:
                self._jack_run = [0] * 4
            active = sum(end > tick for end in self._occupied_until)
            desired = 2 if step in chord_slots else 1
            desired = min(desired, chord_limit)
            allowed = max(0, min(desired, config.max_chord - active))
            rejected += desired - allowed
            group_lanes = set()
            for member in range(allowed):
                lanes = self._available_lanes(tick)
                # A lane selected at the same tick is excluded even if a caller
                # explicitly disables the minimum onset interval.
                lanes = [lane for lane in lanes if self._last_onset[lane] != tick]
                if not lanes:
                    rejected += allowed - member
                    break
                lane = self._choose_lane(lanes, tick, rng)
                role = self._role(step, member, bar, rng)
                end_tick = tick
                preset_hold = self._preset_hold_choice()
                is_hold = (role in ("bass", "lead") and rng.random() < self.hold_probability
                           if preset_hold is None else preset_hold)
                if is_hold:
                    if role not in ("bass", "lead"):
                        role = rng.choice(("bass", "lead"))
                    duration = rng.choice((config.ticks_per_beat // 2, config.ticks_per_beat,
                                           config.max_hold_beats * config.ticks_per_beat))
                    duration = max(config.ticks_per_step, duration // config.ticks_per_step * config.ticks_per_step)
                    end_tick = min(tick + duration, loop_end)
                    shortened_holds += int(end_tick < tick + duration)
                note = {"id": f"b{index}-n{len(notes)}", "tick": tick,
                        "end_tick": end_tick, "lane": lane, "role": role,
                        "velocity": min(120, max(45, round(65 + 35 * intensity + rng.randint(-8, 8))))}
                notes.append(note)
                group_lanes.add(lane)
                self._last_onset[lane] = tick
                self._occupied_until[lane] = end_tick
                self._previous_hand = lane // 2
                self._history.append((tick, lane))
            if group_lanes:
                self._jack_run = [self._jack_run[lane] + 1 if lane in group_lanes else 0
                                  for lane in range(4)]
                self._last_group_tick = tick
        cutoff = bar["end_tick"] - config.history_beats * config.ticks_per_beat
        while self._history and self._history[0][0] < cutoff:
            self._history.popleft()
        bar["notes"] = notes
        bar["diagnostics"] = {"requested_notes": requested, "realized_notes": len(notes),
                              "target_note_rate_hz": round(target_nps, 4),
                              "realized_note_rate_hz": round(len(notes) / config.seconds_per_bar, 4),
                              "rejected_note_proposals": rejected,
                              "shortened_holds_at_loop_boundary": shortened_holds,
                              "history_events": len(self._history),
                              "constraints": "lane occupancy, onset interval, jack-run limit and simultaneous-key cap",
                              "role_source": "procedural arrangement rules"}
        return bar

    def next_bars(self, count: int) -> list[dict]:
        if not isinstance(count, int) or not 1 <= count <= 4096:
            raise ValueError("count must be an integer from 1 to 4096")
        bars = []
        for _ in range(count):
            bars.append(self._generate_bar(self.next_bar_index))
            self.next_bar_index += 1
        return bars


def audit_bars(bars: list[dict], config: Config) -> dict:
    """Check the complete supplied sequence, including adjacent bar boundaries."""
    errors: list[str] = []
    notes = [note for bar in bars for note in bar["notes"]]
    by_tick: dict[int, list[dict]] = {}
    seen_ids: set[str] = set()
    previous_index = None
    style_by_loop: dict[int, dict] = {}
    section_counts: Counter[str] = Counter()
    section_bars: Counter[str] = Counter()
    lane_counts = [0] * 4
    rejected = 0
    valid_notes = []
    for bar in bars:
        index = bar["index"]
        if previous_index is not None and index != previous_index + 1:
            errors.append(f"nonconsecutive bar index {index}")
        previous_index = index
        if bar["start_tick"] != index * config.ticks_per_bar or bar["end_tick"] != (index + 1) * config.ticks_per_bar:
            errors.append(f"bar {index} has inconsistent grid boundaries")
        expected_section_index = (min(index // config.bars_per_section, 2)
                                  if config.game_mode == "stamina"
                                  else (index % config.bars_per_loop) // config.bars_per_section)
        expected_section = SECTIONS[expected_section_index]
        if bar["section"] != expected_section or bar["loop"] != index // config.bars_per_loop:
            errors.append(f"bar {index} has inconsistent plan labels")
        section_progress = ((index % config.bars_per_section) / (config.bars_per_section - 1)
                            if config.bars_per_section > 1 else 1.0)
        expected_intensity = round((0.15, 0.20 + 0.60 * section_progress, 0.95,
                                    0.80 - 0.65 * section_progress)[expected_section_index], 6)
        if bar.get("target_intensity") != expected_intensity:
            errors.append(f"bar {index} has inconsistent target intensity")
        loop = bar["loop"]
        if loop in style_by_loop and style_by_loop[loop] != bar["style"]:
            errors.append(f"style changes within loop {loop}")
        style_by_loop[loop] = bar["style"]
        section_counts[bar["section"]] += len(bar["notes"])
        section_bars[bar["section"]] += 1
        rejected += bar.get("diagnostics", {}).get("rejected_note_proposals", 0)
        for note in bar["notes"]:
            tick, end, lane = note["tick"], note["end_tick"], note["lane"]
            if note["id"] in seen_ids:
                errors.append(f"duplicate note id {note['id']}")
            seen_ids.add(note["id"])
            if not all(isinstance(x, int) for x in (tick, end, lane)):
                errors.append(f"noninteger event {note['id']}")
                continue
            if tick % config.ticks_per_step or end % config.ticks_per_step:
                errors.append(f"off-grid event {note['id']}")
            if not bar["start_tick"] <= tick < bar["end_tick"] or end < tick:
                errors.append(f"invalid event interval {note['id']}")
            if not 0 <= lane < 4:
                errors.append(f"invalid lane {note['id']}")
                continue
            if note["role"] not in ROLES:
                errors.append(f"unknown role {note['id']}")
            if end > tick and note["role"] not in ("bass", "lead"):
                errors.append(f"sustained note has percussive role {note['id']}")
            lane_counts[lane] += 1
            by_tick.setdefault(tick, []).append(note)
            valid_notes.append(note)
    last_onset = [-10**18] * 4
    occupied = [0] * 4
    chord_count = 0
    jack_run = [0] * 4
    last_group_tick = None
    observed_max_jack_run = 0
    for tick, group in sorted(by_tick.items()):
        lanes = [note["lane"] for note in group]
        active_lanes = {lane for lane, end in enumerate(occupied) if end > tick}
        if len(lanes) != len(set(lanes)):
            errors.append(f"duplicate lane at tick {tick}")
        if len(active_lanes | set(lanes)) > config.max_chord:
            errors.append(f"simultaneous-key cap exceeded at tick {tick}")
        chord_count += int(len(group) > 1)
        bar_at_tick = tick // config.ticks_per_bar
        intro_at_tick = (bar_at_tick < config.bars_per_section if config.game_mode == "stamina"
                         else bar_at_tick % config.bars_per_loop < config.bars_per_section)
        if intro_at_tick and len(group) > 1:
            errors.append(f"intro chord at tick {tick}")
        if last_group_tick is None or tick - last_group_tick > config.ticks_per_beat:
            jack_run = [0] * 4
        jack_run = [jack_run[lane] + 1 if lane in lanes else 0 for lane in range(4)]
        observed_max_jack_run = max(observed_max_jack_run, *jack_run)
        if max(jack_run) > config.max_jack_run:
            errors.append(f"jack-run limit exceeded at tick {tick}")
        last_group_tick = tick
        for note in group:
            lane = note["lane"]
            if occupied[lane] > tick:
                errors.append(f"hold collision at tick {tick}, lane {lane}")
            if (last_onset[lane] >= 0 and occupied[lane] > last_onset[lane]
                    and tick - occupied[lane] < config.minimum_release_ticks):
                errors.append(f"hold release interval violated at tick {tick}, lane {lane}")
            if tick - last_onset[lane] < config.minimum_lane_ticks:
                errors.append(f"minimum lane interval violated at tick {tick}, lane {lane}")
            last_onset[lane] = tick
            occupied[lane] = note["end_tick"]
    for loop in sorted(style_by_loop):
        if loop - 1 in style_by_loop and style_by_loop[loop] == style_by_loop[loop - 1]:
            errors.append(f"style unchanged at loop {loop}")
    duration = config.tick_to_seconds(len(bars) * config.ticks_per_bar)
    return {"status": "passed" if not errors else "failed", "errors": errors,
            "bars": len(bars), "notes": len(notes), "duration_seconds": duration,
            "loops_represented": len(style_by_loop), "lane_counts": lane_counts,
            "left_onset_share": (lane_counts[0] + lane_counts[1]) / max(1, len(notes)),
            "hold_fraction": sum(note["end_tick"] > note["tick"] for note in valid_notes) / max(1, len(valid_notes)),
            "chord_onset_fraction": chord_count / max(1, len(by_tick)),
            "maximum_jack_run": observed_max_jack_run,
            "section_note_rate_hz": {section: section_counts[section] / (count * config.seconds_per_bar)
                                      for section, count in section_bars.items()},
            "rejected_note_proposals": rejected,
            "scope": "Integer grid and explicit structural constraints, without human quality validation"}
