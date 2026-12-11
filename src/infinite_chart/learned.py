"""Autoregressive chart generation with shared playability constraints."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict, is_dataclass
import hashlib
import math
from pathlib import Path
import random
from typing import Callable

import torch
from torch import nn

from .chart_model import BOS_MASK, load_chart_checkpoint
from .core import Config, Generator, _seed_for


class LearnedPolicy:
    """One shared CPU model with explicit checkpoint provenance.

    A supplied model is useful for controlled tests. It is marked untrained unless
    checkpoint metadata explicitly records completed optimizer steps.
    """

    def __init__(self, source: str | Path | nn.Module, checkpoint: dict | None = None):
        path = None
        digest = None
        if isinstance(source, (str, Path)):
            path = Path(source).resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Chart checkpoint does not exist: {path}")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            # Model construction initializes parameters before loading weights.
            # Restore the caller's RNG state after that temporary initialization.
            with torch.random.fork_rng(devices=[]):
                model, checkpoint = load_chart_checkpoint(path, device="cpu")
        else:
            model = source
            checkpoint = checkpoint or {}
        self.model = model.to("cpu").eval()
        self.context_steps = int(self.model.config.context_steps)
        if self.context_steps < 1:
            raise ValueError("Chart model context must be positive")
        self.checkpoint = checkpoint or {}
        steps = int(self.checkpoint.get("optimizer_steps", self.checkpoint.get("global_step", 0)))
        self.is_trained = bool(self.checkpoint.get("training_performed", steps > 0)) and steps > 0
        model_config = asdict(model.config) if is_dataclass(model.config) else {"context_steps": self.context_steps}
        self.provenance = {
            "backend": "learned", "checkpoint_path": str(path) if path else None,
            "checkpoint_sha256": digest, "training_performed": self.is_trained,
            "is_trained": self.is_trained,
            "optimizer_steps": steps, "epoch": self.checkpoint.get("epoch"),
            "training_seed": self.checkpoint.get("seed", self.checkpoint.get("settings", {}).get("seed")),
            "prepared_dataset_sha256": self.checkpoint.get("prepared_dataset_sha256", self.checkpoint.get("dataset_sha256")),
            "model_config": model_config, "inference_device": "cpu",
            "context_alignment": "bar boundary with the actual preceding accepted step",
        }

    @torch.inference_mode()
    def predict(self, records: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict the last step from causally shifted accepted history."""
        # Training windows begin on bar boundaries. Keep the same relationship
        # between metrical phase and learned position indices after the window
        # fills, retaining the true predecessor in the first input record.
        if self.context_steps >= 16 and records[0]["phase"] != 0:
            start = next((i for i, record in enumerate(records) if record["phase"] == 0), None)
            if start is None:
                raise ValueError("Chart context contains no complete bar origin")
            records = records[start:]
        previous_masks = torch.tensor([[r["previous_mask"] for r in records]], dtype=torch.long)
        previous_durations = torch.tensor([[r["previous_durations"] for r in records]], dtype=torch.long)
        phase = torch.tensor([[r["phase"] for r in records]], dtype=torch.long)
        controls = torch.tensor([[r["controls"] for r in records]], dtype=torch.float32)
        hidden = self.model.encode(previous_masks, previous_durations, phase, controls)[:, -1:, :]
        logits = self.model.mask_head(hidden)[0, 0].float()
        if logits.shape != (16,) or not torch.isfinite(logits).all():
            raise ValueError("Chart model returned invalid onset logits")
        return logits, hidden

    @torch.inference_mode()
    def durations(self, hidden: torch.Tensor, chosen_mask: int) -> torch.Tensor:
        chosen = torch.tensor([[chosen_mask]], dtype=torch.long)
        logits = self.model.duration_logits(hidden, chosen)[0, 0].float()
        if logits.shape != (4, 9) or not torch.isfinite(logits).all():
            raise ValueError("Chart model returned invalid duration logits")
        return logits


class LearnedGenerator(Generator):
    """Sample grid positions, lane combinations and holds from a learned policy.

    The accepted stream is both the player output and the model's future context.
    Constraint masking never changes an event that has already been committed.
    """

    def __init__(self, config: Config | None, profile: dict | None, policy: LearnedPolicy,
                 temperature: float = 0.9):
        super().__init__(config, profile)
        if self.config.beats_per_bar != 4 or self.config.subdivisions_per_beat != 4:
            raise ValueError("The learned chart representation requires sixteen grid steps per 4/4 bar")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Sampling temperature must be finite and positive")
        self.policy = policy
        self.temperature = float(temperature)
        self.provenance = {**policy.provenance, "sampling_temperature": self.temperature,
                           "constraint_adapter": "integer-grid lane and hold-release masking"}
        self.is_trained = policy.is_trained
        self._sampling = torch.Generator(device="cpu")
        self._sampling.manual_seed(_seed_for(self.config.seed, "learned-sampling") % (2 ** 63))
        self._model_history: deque[dict] = deque(maxlen=policy.context_steps - 1)
        self._previous_mask = BOS_MASK
        self._previous_durations = (0, 0, 0, 0)
        self._mask_sizes = torch.tensor([mask.bit_count() for mask in range(16)], dtype=torch.float32)

    def _sample(self, logits: torch.Tensor) -> int:
        probabilities = torch.softmax(logits, dim=-1)
        return int(torch.multinomial(probabilities, 1, generator=self._sampling).item())

    def _generate_bar(self, index: int) -> dict:
        config = self.config
        bar = self.plan_bar(index)
        rng = random.Random(_seed_for(config.seed, f"learned-role:{index}"))
        intensity = bar["target_intensity"]
        target_nps = (self.low_nps + (self.high_nps - self.low_nps) * intensity) * self.density_multiplier
        requested = max(1, round(target_nps * config.seconds_per_bar))
        chord_fraction = 0.0 if bar["section"] == "intro" else min(0.35, intensity * intensity * 0.4) * self.chord_multiplier
        controls = (requested / 16, chord_fraction, self.hold_probability)
        loop_end = (bar["loop"] + 1) * config.bars_per_loop * config.ticks_per_bar
        notes = []
        raw_invalid_mass = []
        budget_invalid_mass = []
        forced_empty = 0
        constraint_forced_empty = 0
        budget_exhausted = 0
        masked_candidates = 0

        for step in range(16):
            tick = bar["start_tick"] + step * config.ticks_per_step
            cutoff = tick - config.history_beats * config.ticks_per_beat
            while self._history and self._history[0][0] < cutoff:
                self._history.popleft()
            if self._last_group_tick is None or tick - self._last_group_tick > config.ticks_per_beat:
                self._jack_run = [0] * 4
            record = {"previous_mask": self._previous_mask,
                      "previous_durations": self._previous_durations,
                      "phase": step, "controls": controls}
            raw_logits, hidden = self.policy.predict([*self._model_history, record])
            raw_logits = raw_logits / self.temperature
            raw_probabilities = torch.softmax(raw_logits, dim=-1)

            available_mask = sum(1 << lane for lane in self._available_lanes(tick))
            active = sum(end > tick for end in self._occupied_until)
            maximum = min(config.max_chord - active, 1 if bar["section"] == "intro" else config.max_chord)
            legal = torch.tensor([mask & ~available_mask == 0 and mask.bit_count() <= maximum
                                  for mask in range(16)], dtype=torch.bool)
            # EMPTY remains legal even if an invalid external state blocks all lanes.
            legal[0] = True
            remaining = max(0, requested - len(notes))
            within_budget = self._mask_sizes <= remaining
            allowed = legal & within_budget
            raw_invalid_mass.append(float(raw_probabilities[~legal].sum()))
            budget_invalid_mass.append(float(raw_probabilities[legal & ~within_budget].sum()))
            masked_candidates += int((~legal).sum())
            constraint_forced_empty += int(not legal[1:].any())
            budget_exhausted += int(remaining == 0)
            forced_empty += int(not allowed[1:].any())

            # Feedback corrects accumulated budget error while keeping learned
            # phase preferences and stochastic timing choices visible.
            expected_remaining = requested / 16 * (16 - step)
            budget_bias = max(-3.0, min(3.0, 1.5 * math.log((remaining + 0.5) / (expected_remaining + 0.5))))
            logits = raw_logits + self._mask_sizes * budget_bias
            counts = Counter(lane for _, lane in self._history)
            lane_mean = sum(counts.values()) / 4
            hands = (counts[0] + counts[1], counts[2] + counts[3])
            hand_mean = sum(hands) / 2
            balance_cost = [sum(0.04 * (counts[lane] - lane_mean) + 0.03 * (hands[lane // 2] - hand_mean)
                                for lane in range(4) if mask & (1 << lane)) for mask in range(16)]
            logits = logits - torch.tensor(balance_cost, dtype=torch.float32)
            logits = logits.masked_fill(~allowed, -torch.inf)
            mask = self._sample(logits)
            durations = [0, 0, 0, 0]
            group_lanes = [lane for lane in range(4) if mask & (1 << lane)]
            if group_lanes:
                duration_logits = self.policy.durations(hidden, mask) / self.temperature
                longest = min(8, config.max_hold_beats * config.subdivisions_per_beat,
                              (loop_end - tick) // config.ticks_per_step)
                for member, lane in enumerate(group_lanes):
                    duration_options = duration_logits[lane].clone()
                    duration_options[longest + 1:] = -torch.inf
                    preset_hold = self._preset_hold_choice()
                    if preset_hold is True:
                        duration_options[0] = -torch.inf
                    elif preset_hold is False:
                        duration_options[1:] = -torch.inf
                    duration = self._sample(duration_options)
                    durations[lane] = duration
                    end = tick + duration * config.ticks_per_step
                    role = self._role(step, member, bar, rng)
                    if duration and role not in ("bass", "lead"):
                        role = rng.choice(("bass", "lead"))
                    note = {"id": f"b{index}-n{len(notes)}", "tick": tick, "end_tick": end,
                            "lane": lane, "role": role,
                            "velocity": min(120, max(45, round(65 + 35 * intensity + rng.randint(-8, 8))))}
                    notes.append(note)
                    self._last_onset[lane] = tick
                    self._occupied_until[lane] = end
                    self._previous_hand = lane // 2
                    self._history.append((tick, lane))
                self._jack_run = [self._jack_run[lane] + 1 if lane in group_lanes else 0 for lane in range(4)]
                self._last_group_tick = tick
            self._model_history.append(record)
            self._previous_mask = mask
            self._previous_durations = tuple(durations)

        cutoff = bar["end_tick"] - config.history_beats * config.ticks_per_beat
        while self._history and self._history[0][0] < cutoff:
            self._history.popleft()
        bar["notes"] = notes
        bar["diagnostics"] = {
            "backend": "learned", "checkpoint_sha256": self.policy.provenance["checkpoint_sha256"],
            "requested_notes": requested, "realized_notes": len(notes),
            "budget_shortfall": max(0, requested - len(notes)),
            "target_note_rate_hz": round(target_nps, 4),
            "realized_note_rate_hz": round(len(notes) / config.seconds_per_bar, 4),
            "controls": list(controls), "mean_raw_invalid_probability": sum(raw_invalid_mass) / 16,
            "mean_budget_masked_probability": sum(budget_invalid_mass) / 16,
            "forced_empty_steps": forced_empty, "constraint_forced_empty_steps": constraint_forced_empty,
            "budget_exhausted_steps": budget_exhausted, "masked_constraint_candidates": masked_candidates,
            "rejected_note_proposals": 0, "proposal_policy": "illegal probabilities masked before sampling",
            "history_events": len(self._history), "model_context_steps": len(self._model_history),
            "constraints": "lane occupancy, release clearance, onset interval, jack-run limit and simultaneous-key cap",
            "role_source": "procedural arrangement rules", "training_performed": self.is_trained,
        }
        return bar


def build_generator_factory(checkpoint: str | Path, temperature: float = 0.9,
                            cpu_threads: int = 2) -> Callable[[Config, dict], LearnedGenerator]:
    """Load one shared model for local sessions without changing global RNG state."""
    if not isinstance(cpu_threads, int) or cpu_threads < 1:
        raise ValueError("CPU thread count must be a positive integer")
    torch.set_num_threads(cpu_threads)
    policy = LearnedPolicy(checkpoint)

    def factory(config: Config, profile: dict) -> LearnedGenerator:
        return LearnedGenerator(config, profile, policy, temperature)

    factory.policy = policy
    factory.provenance = policy.provenance
    return factory
