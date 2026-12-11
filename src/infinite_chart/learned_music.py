"""Stateful symbolic music generation with an immutable chart backbone."""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import asdict, is_dataclass
import hashlib
import math
from pathlib import Path

import torch
from torch import nn

from .core import Config, _seed_for
from .music import DRUM_PITCHES, ProceduralArranger
from .music_schema import ROLE_INDEX
from .arrangement_policy import PhraseGuidedPolicy, arrangement_provenance
from .music_styles import resolve_music_style


class LearnedMusicPolicy:
    """Shared evaluation weights with session-local accepted music history."""

    def __init__(self, source: str | Path | nn.Module, checkpoint: dict | None = None):
        path, digest = None, None
        if isinstance(source, (str, Path)):
            from .music_model import load_music_checkpoint
            path = Path(source).resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Music checkpoint does not exist: {path}")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with torch.random.fork_rng(devices=[]):
                model, checkpoint = load_music_checkpoint(path, device="cpu")
        else:
            model = source
        self.model = model.to("cpu").eval()
        self.context_steps = int(model.config.context_steps)
        if self.context_steps < 16:
            raise ValueError("Music context must cover at least one complete bar")
        self.checkpoint = checkpoint or {}
        steps = int(self.checkpoint.get("optimizer_steps", self.checkpoint.get("global_step", 0)))
        self.is_trained = bool(self.checkpoint.get("training_performed", steps > 0)) and steps > 0
        self.provenance = {
            "backend": "learned", "checkpoint_path": str(path) if path else None,
            "checkpoint_sha256": digest, "training_performed": self.is_trained,
            "is_trained": self.is_trained, "optimizer_steps": steps,
            "epoch": self.checkpoint.get("epoch"),
            "training_seed": self.checkpoint.get("seed", self.checkpoint.get("settings", {}).get("seed")),
            "prepared_dataset_sha256": self.checkpoint.get("prepared_dataset_sha256", self.checkpoint.get("dataset_sha256")),
            "model_config": asdict(model.config) if is_dataclass(model.config) else {"context_steps": self.context_steps},
            "inference_device": "cpu", "context_alignment": "bar boundary with previous accepted music",
            "chart_roles": "preserved procedural roles",
            "learned_outputs": "backbone pitches and background onset counts, pitches, durations and instrument families",
            "instrument_policy": "three planned melodic programs per loop, fixed backbone percussion assignments",
            "timing_scope": "Exact symbolic chart onsets and hold releases. Acoustic attacks are measured separately.",
        }

    @torch.inference_mode()
    def predict(self, records: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
        if records[0]["phase"] != 0:
            start = next(i for i, record in enumerate(records) if record["phase"] == 0)
            records = records[start:]
        batch = {}
        for key in records[0]:
            dtype = torch.bool if key == "previous_anchor_valid" else torch.float32 if key == "bpm" else torch.long
            batch[key] = torch.tensor([[record[key] for record in records]], dtype=dtype)
        hidden = self.model.encode(batch)[:, -1:]
        return self.model.count_head(hidden)[0, 0], hidden

    @torch.inference_mode()
    def decode(self, hidden: torch.Tensor, count: int) -> dict[str, torch.Tensor]:
        values = self.model.decode(hidden, counts=torch.tensor([[count]], dtype=torch.long))
        return {key: value[0, 0] for key, value in values.items()}


class LearnedArranger:
    """Sample constrained music without modifying chart timing or lane patterns."""

    def __init__(self, config: Config, policy: LearnedMusicPolicy, temperature: float = .9,
                 arrangement_policy: str = "model_only"):
        if config.beats_per_bar != 4 or config.subdivisions_per_beat != 4:
            raise ValueError("Learned music requires 16 steps per bar")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Music temperature must be positive and finite")
        self.config, self.policy, self.temperature = config, policy, temperature
        self.is_trained = policy.is_trained
        self.provenance = {**deepcopy(policy.provenance), **arrangement_provenance(arrangement_policy)}
        self.arrangement_policy = arrangement_policy
        self._guide = (PhraseGuidedPolicy(config, section_drums=arrangement_policy == "phrase_guided")
                       if arrangement_policy != "model_only" else None)
        self._rng = torch.Generator(device="cpu").manual_seed(_seed_for(config.seed, "learned-music-sampling") % 2**63)
        self._records = deque(maxlen=policy.context_steps - 1)
        self._previous_anchors = [[0, 0, 0] for _ in range(4)]
        self._previous_anchor_valid = [False] * 4
        self._previous_background = [[0, 0, 0] for _ in range(12)]
        self._previous_background_count = 0
        self._active_background: list[dict] = []
        self._active_anchors: list[dict] = []
        self.next_bar_index = 0

    def _sample(self, logits: torch.Tensor, allowed: list[int] | None = None) -> int:
        values = logits.detach().float().clone() / self.temperature
        if not torch.isfinite(values).all():
            raise ValueError("Music model produced nonfinite logits")
        if allowed is not None:
            mask = torch.ones_like(values, dtype=torch.bool)
            mask[allowed] = False
            values.masked_fill_(mask, -torch.inf)
        return int(torch.multinomial(torch.softmax(values, dim=-1), 1, generator=self._rng))

    @staticmethod
    def _pitches(style: dict, role: str) -> list[int]:
        classes = {(style["key_midi"] + interval) % 12 for interval in style["scale"]}
        low, high = (28, 55) if role == "bass" else (48, 88) if role == "pad" else (48, 96)
        return [pitch for pitch in range(low, high + 1) if pitch % 12 in classes]

    @staticmethod
    def _program(style: dict, role: str) -> int:
        return 0 if role in DRUM_PITCHES else int(style["bass_program"] if role == "bass"
                                                else style["pad_program"] if role == "pad" else style["lead_program"])

    @staticmethod
    def _background_role(family: int, pitch: int) -> str:
        if family == 16:
            return min(DRUM_PITCHES, key=lambda role: abs(DRUM_PITCHES[role] - pitch))
        if family == 4 or pitch < 48:
            return "bass"
        return "pad" if family in (5, 6, 11) else "lead"

    def arrange_bar(self, bar: dict) -> dict:
        if bar["index"] != self.next_bar_index:
            raise ValueError(f"Music arranger expected bar {self.next_bar_index}")
        source_bar = bar
        music_plan = None
        if self.arrangement_policy == "phrase_guided":
            music_plan = resolve_music_style(self.config, bar)
            programs = {name: music_plan[name] for name in ("bass_program", "lead_program", "pad_program")}
            bar = {**bar, "style": {**bar["style"], **programs}}
        cfg, style = self.config, bar["style"]
        if self._guide:
            self._guide.begin_bar(bar, music_plan)
        loop_end = (bar["loop"] + 1) * cfg.bars_per_loop * cfg.ticks_per_bar
        by_step = {}
        for note in bar["notes"]:
            step, remainder = divmod(note["tick"] - bar["start_tick"], cfg.ticks_per_step)
            if remainder or not 0 <= step < 16:
                raise ValueError("Chart note is outside the music step grid")
            by_step.setdefault(step, []).append(note)
        music, counts = [], {"proposed_background": 0, "accepted_background": 0,
                             "capacity_background_rejections": 0, "duplicate_background_rejections": 0}
        if self._guide:
            counts.update(planned_background_events=0, policy_added_background=0,
                          policy_suppressed_background=0, sounding_background_rejections=0)
        for phase in range(16):
            tick = bar["start_tick"] + phase * cfg.ticks_per_step
            notes = sorted(by_step.get(phase, []), key=lambda note: note["lane"])
            durations, roles = [0] * 4, [0] * 4
            for note in notes:
                lane = note["lane"]
                durations[lane] = min(8, (note["end_tick"] - note["tick"]) // cfg.ticks_per_step)
                roles[lane] = ROLE_INDEX["accent" if note["role"] == "crash" else note["role"]]
            record = {"chart_masks": sum(1 << n["lane"] for n in notes), "chart_durations": durations,
                      "chart_roles": roles, "phase": phase, "bpm": float(cfg.bpm),
                      "previous_anchors": self._previous_anchors,
                      "previous_anchor_valid": self._previous_anchor_valid,
                      "previous_background": self._previous_background,
                      "previous_background_count": self._previous_background_count}
            self._active_background = [event for event in self._active_background if event["end_tick"] > tick]
            if self._guide:
                self._active_anchors = [event for event in self._active_anchors if event["end_tick"] > tick]
            count_logits, hidden = self.policy.predict([*self._records, record])
            capacity = max(0, 6 - len(self._active_background))
            proposed_count = self._sample(count_logits)
            requested_count = proposed_count
            planned_roles = []
            if self._guide:
                planned_roles, minimum = self._guide.background_plan(bar, phase, notes)
                requested_count = max(minimum, min(proposed_count, len(planned_roles)))
                counts["planned_background_events"] += minimum
                counts["policy_added_background"] += max(0, requested_count - proposed_count)
                counts["policy_suppressed_background"] += max(0, proposed_count - requested_count)
            count = min(requested_count, capacity)
            counts["proposed_background"] += proposed_count
            counts["capacity_background_rejections"] += requested_count - count
            outputs = self.policy.decode(hidden, count)
            anchors = [[0, 0, 0] for _ in range(4)]
            anchor_valid = [False] * 4
            events = []
            for note in notes:
                lane, role = note["lane"], note["role"]
                if role in DRUM_PITCHES:
                    pitch = DRUM_PITCHES[role]
                elif self._guide:
                    pitch = self._guide.choose_pitch(outputs["anchor_pitch"][lane], role, bar, phase, self._sample)
                    if pitch is None:
                        raise ValueError("Arrangement policy has no valid backbone pitch")
                    self._guide.accept_pitch(pitch, role, bar, phase)
                else:
                    pitch = self._sample(outputs["anchor_pitch"][lane], self._pitches(style, role))
                hold = note["end_tick"] > tick
                end_tick = note["end_tick"] if hold else tick + cfg.ticks_per_step
                program = self._program(style, role)
                event = {"tick": tick, "end_tick": end_tick, "role": role, "pitch": pitch,
                         "velocity": note["velocity"], "program": program, "backbone": True,
                         "chart_note_id": note["id"], "chart_hold": hold}
                if self._guide and role in DRUM_PITCHES:
                    event.update(self._guide.percussion_metadata(role, bar, phase, backbone=True))
                events.append(event)
                if self._guide:
                    self._active_anchors.append(event)
                anchors[lane] = [pitch, min(16, (end_tick - tick) // cfg.ticks_per_step), 16 if role in DRUM_PITCHES else program // 8]
                anchor_valid[lane] = True
            background = []
            occupied = {(event["pitch"], event["program"], event["role"] in DRUM_PITCHES) for event in events}
            sounding = ({(event["pitch"], event["program"], event["role"] in DRUM_PITCHES)
                         for event in [*self._active_background, *self._active_anchors]}
                        if self._guide else set())
            for slot in range(count):
                if self._guide:
                    role = planned_roles[slot]
                    program = self._program(style, role)
                    excluded = {pitch for pitch, active_program, drum in occupied | sounding
                                if active_program == program and drum == (role in DRUM_PITCHES)}
                    pitch = (DRUM_PITCHES[role] if role in DRUM_PITCHES else
                             self._guide.choose_pitch(outputs["background_pitch"][slot], role,
                                                      bar, phase, self._sample, slot=slot, excluded=excluded))
                    if pitch is None:
                        counts["sounding_background_rejections"] += 1
                        continue
                    duration = self._guide.choose_duration(outputs["background_duration"][slot], role,
                                                           bar, phase, self._sample)
                else:
                    family = self._sample(outputs["background_family"][slot])
                    raw_pitch = self._sample(outputs["background_pitch"][slot])
                    role = self._background_role(family, raw_pitch)
                    pitch = DRUM_PITCHES[role] if role in DRUM_PITCHES else self._sample(outputs["background_pitch"][slot], self._pitches(style, role))
                    duration = self._sample(outputs["background_duration"][slot]) + 1
                end_tick = min(tick + duration * cfg.ticks_per_step, loop_end)
                program = self._program(style, role)
                identity = (pitch, program, role in DRUM_PITCHES)
                if identity in occupied:
                    counts["duplicate_background_rejections"] += 1
                    continue
                if identity in sounding:
                    counts["sounding_background_rejections"] += 1
                    continue
                occupied.add(identity)
                event = {"tick": tick, "end_tick": end_tick, "role": role, "pitch": pitch,
                         "velocity": (self._guide.background_velocity(role, bar) if self._guide
                                      else round(25 + 15 * bar["target_intensity"])), "program": program,
                         "backbone": False}
                if self._guide and role in DRUM_PITCHES:
                    event.update(self._guide.percussion_metadata(role, bar, phase, backbone=False))
                events.append(event)
                self._active_background.append(event)
                if self._guide:
                    sounding.add(identity)
                    self._guide.accept_pitch(pitch, role, bar, phase)
                background.append([pitch, (end_tick - tick) // cfg.ticks_per_step, 16 if role in DRUM_PITCHES else program // 8])
            counts["accepted_background"] += len(background)
            self._previous_anchors, self._previous_anchor_valid = anchors, anchor_valid
            self._previous_background_count = len(background)
            self._previous_background = sorted(background, key=lambda event: (event[2], event[0], event[1])) + [[0, 0, 0] for _ in range(12 - len(background))]
            self._records.append(record)
            music.extend(events)
        self.next_bar_index += 1
        counts["suppressed_background"] = (counts["proposed_background"]
                                           + counts.get("policy_added_background", 0)
                                           - counts["accepted_background"])
        return {**source_bar, **({"music_plan": music_plan} if music_plan else {}),
                "music": sorted(music, key=lambda event: (event["tick"], not event["backbone"], event["pitch"])),
                "music_diagnostics": {**counts, "backend": "learned", "history_steps": len(self._records),
                                      "active_background": len(self._active_background), "maximum_background_voices": 6,
                                      "arrangement_policy": self.arrangement_policy,
                                      "arrangement_policy_version": self.provenance["arrangement_policy_version"],
                                      **(self._guide.diagnostics(bar) if self._guide else {}),
                                      "checkpoint_sha256": self.provenance["checkpoint_sha256"]}}


def build_arranger_factory(checkpoint: str | Path, temperature: float = .9, cpu_threads: int = 2,
                           arrangement_policy: str = "model_only"):
    metadata = arrangement_provenance(arrangement_policy)
    torch.set_num_threads(cpu_threads)
    policy = LearnedMusicPolicy(checkpoint)

    def factory(config: Config) -> LearnedArranger:
        return LearnedArranger(config, policy, temperature, arrangement_policy=arrangement_policy)

    factory.policy = policy
    factory.provenance = {**deepcopy(policy.provenance), **metadata}
    return factory
