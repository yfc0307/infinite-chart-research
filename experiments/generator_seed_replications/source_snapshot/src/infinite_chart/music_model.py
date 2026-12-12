"""Causal chart-conditioned symbolic music with fixed chart anchor slots."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from .chart_model import file_sha256
from .music_schema import (ANCHOR_SLOTS, BACKGROUND_SLOTS, FAMILY_COUNT,
                           MAX_MUSIC_DURATION, ROLE_NAMES)

PITCHES = 128
LOSS_WEIGHTS = {"count": 1.0, "anchor_pitch": 1.0, "anchor_duration": .3,
                "anchor_family": .3, "background_pitch": 1.0,
                "background_duration": .3, "background_family": .3}
ARRAY_SHAPES = {"chart_masks": (), "chart_durations": (4,), "chart_roles": (4,),
                "phase": (), "anchors": (ANCHOR_SLOTS, 3),
                "anchor_valid": (ANCHOR_SLOTS,), "background": (BACKGROUND_SLOTS, 3),
                "background_count": ()}


@dataclass(frozen=True)
class MusicModelConfig:
    d_model: int = 128
    n_layers: int = 3
    n_heads: int = 4
    feedforward: int = 384
    dropout: float = .1
    context_steps: int = 128

    @property
    def context_length(self) -> int:
        return self.context_steps

    def __post_init__(self):
        if self.d_model < 1 or self.n_heads < 1 or self.d_model % self.n_heads:
            raise ValueError("Model width must be divisible by the positive head count")
        if self.n_layers < 1 or self.feedforward < 1 or self.context_steps < 1:
            raise ValueError("Model dimensions must be positive")
        if not 0 <= self.dropout < 1:
            raise ValueError("Dropout must be in [0,1)")


class MusicTransformer(nn.Module):
    """Predict music from current chart conditions and past accepted music.

    Chart timing is a supplied condition. Target music never enters encode().
    The background attributes can be conditioned on a supplied or sampled count.
    """

    def __init__(self, config: MusicModelConfig | None = None):
        super().__init__()
        self.config = config or MusicModelConfig()
        c = self.config
        self.chart_mask_embedding = nn.Embedding(16, c.d_model)
        self.chart_duration_embeddings = nn.ModuleList(nn.Embedding(9, c.d_model) for _ in range(4))
        self.chart_role_embeddings = nn.ModuleList(nn.Embedding(len(ROLE_NAMES), c.d_model) for _ in range(4))
        self.phase_embedding = nn.Embedding(16, c.d_model)
        self.position_embedding = nn.Embedding(c.context_steps, c.d_model)
        self.bpm_projection = nn.Sequential(nn.Linear(1, c.d_model), nn.GELU(), nn.Linear(c.d_model, c.d_model))
        self.previous_pitch_embedding = nn.Embedding(PITCHES, c.d_model)
        self.previous_duration_embedding = nn.Embedding(MAX_MUSIC_DURATION + 1, c.d_model)
        self.previous_family_embedding = nn.Embedding(FAMILY_COUNT, c.d_model)
        self.previous_slot_embedding = nn.Embedding(ANCHOR_SLOTS + BACKGROUND_SLOTS, c.d_model)
        self.previous_count_embedding = nn.Embedding(ANCHOR_SLOTS + BACKGROUND_SLOTS + 1, c.d_model)
        self.input_dropout = nn.Dropout(c.dropout)
        self.layers = nn.ModuleList(nn.TransformerEncoderLayer(
            d_model=c.d_model, nhead=c.n_heads, dim_feedforward=c.feedforward,
            dropout=c.dropout, activation="gelu", batch_first=True, norm_first=True)
            for _ in range(c.n_layers))
        self.norm = nn.LayerNorm(c.d_model)
        self.count_head = nn.Linear(c.d_model, BACKGROUND_SLOTS + 1)
        self.background_count_embedding = nn.Embedding(BACKGROUND_SLOTS + 1, c.d_model)
        self.anchor_queries = nn.Embedding(ANCHOR_SLOTS, c.d_model)
        self.background_queries = nn.Embedding(BACKGROUND_SLOTS, c.d_model)
        self.anchor_decoder = nn.Sequential(nn.Linear(c.d_model, c.d_model), nn.GELU())
        self.background_decoder = nn.Sequential(nn.Linear(c.d_model, c.d_model), nn.GELU())
        self.anchor_pitch_head = nn.Linear(c.d_model, PITCHES)
        self.anchor_duration_head = nn.Linear(c.d_model, MAX_MUSIC_DURATION)
        self.anchor_family_head = nn.Linear(c.d_model, FAMILY_COUNT)
        self.background_pitch_head = nn.Linear(c.d_model, PITCHES)
        self.background_duration_head = nn.Linear(c.d_model, MAX_MUSIC_DURATION)
        self.background_family_head = nn.Linear(c.d_model, FAMILY_COUNT)
        self.register_buffer("causal_mask", torch.triu(torch.ones(c.context_steps, c.context_steps, dtype=torch.bool), diagonal=1), persistent=False)

    def encode(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        masks = batch["chart_masks"]
        length = masks.shape[1]
        if not 1 <= length <= self.config.context_steps:
            raise ValueError("Sequence exceeds the configured causal context")
        positions = torch.arange(length, device=masks.device)
        events = torch.cat((batch["previous_anchors"], batch["previous_background"]), dim=-2)
        background_present = (torch.arange(BACKGROUND_SLOTS, device=masks.device)
                              < batch["previous_background_count"][..., None])
        present = torch.cat((batch["previous_anchor_valid"].bool(), background_present), dim=-1)
        event_hidden = (self.previous_pitch_embedding(events[..., 0])
                        + self.previous_duration_embedding(events[..., 1])
                        + self.previous_family_embedding(events[..., 2])
                        + self.previous_slot_embedding.weight)
        previous_count = present.sum(-1)
        previous = (event_hidden * present[..., None]).sum(-2) / previous_count.clamp_min(1)[..., None].sqrt()
        chart_attributes = sum(embedding(batch["chart_durations"][..., lane])
                               for lane, embedding in enumerate(self.chart_duration_embeddings)) / 2
        chart_attributes = chart_attributes + sum(embedding(batch["chart_roles"][..., lane])
                                                   for lane, embedding in enumerate(self.chart_role_embeddings)) / 2
        bpm = batch["bpm"].float()
        if bpm.ndim == 1:
            bpm = bpm[:, None].expand(-1, length)
        hidden = (self.chart_mask_embedding(masks) + chart_attributes + previous
                  + self.previous_count_embedding(previous_count)
                  + self.phase_embedding(batch["phase"])
                  + self.position_embedding(positions)[None]
                  + self.bpm_projection((bpm / 200.0)[..., None]))
        hidden = self.input_dropout(hidden)
        for layer in self.layers:
            hidden = layer(hidden, src_mask=self.causal_mask[:length, :length], is_causal=True)
        return self.norm(hidden)

    def decode(self, hidden: torch.Tensor, counts: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        count_logits = self.count_head(hidden)
        counts = count_logits.argmax(-1) if counts is None else counts
        anchor_hidden = self.anchor_decoder(hidden[..., None, :] + self.anchor_queries.weight)
        background_hidden = self.background_decoder(
            hidden[..., None, :] + self.background_queries.weight
            + self.background_count_embedding(counts)[..., None, :])
        return {"anchor_pitch": self.anchor_pitch_head(anchor_hidden),
                "anchor_duration": self.anchor_duration_head(anchor_hidden),
                "anchor_family": self.anchor_family_head(anchor_hidden),
                "background_count": count_logits,
                "background_pitch": self.background_pitch_head(background_hidden),
                "background_duration": self.background_duration_head(background_hidden),
                "background_family": self.background_family_head(background_hidden)}

    def forward(self, batch: dict[str, torch.Tensor], counts: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        return self.decode(self.encode(batch), counts)


def loss_terms(logits: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Normalize each attribute over observed labels, ignoring absent slots."""
    valid = batch["valid"].bool()
    anchor_active = batch["anchor_valid"].bool() & valid[..., None]
    background_active = ((torch.arange(BACKGROUND_SLOTS, device=valid.device)
                          < batch["background_count"][..., None]) & valid[..., None])
    count_ce = F.cross_entropy(logits["background_count"].transpose(1, 2),
                              batch["background_count"], reduction="none")
    result = {"count_ce": count_ce, "count_sum": (count_ce * valid).sum(),
              "count_count": valid.sum(), "anchor_active": anchor_active,
              "background_active": background_active}
    for group, active in (("anchor", anchor_active), ("background", background_active)):
        target = batch["anchors" if group == "anchor" else "background"]
        for index, attribute in enumerate(("pitch", "duration", "family")):
            name = group + "_" + attribute
            labels = target[..., index]
            if attribute == "duration":
                labels = (labels - 1).clamp_min(0)
            ce = F.cross_entropy(logits[name].reshape(-1, logits[name].shape[-1]),
                                 labels.reshape(-1), reduction="none").reshape_as(labels)
            result[name + "_ce"] = ce
            result[name + "_sum"] = (ce * active).sum()
            result[name + "_count"] = active.sum()
    loss = logits["background_count"].sum() * 0
    for name, weight in LOSS_WEIGHTS.items():
        result[name + "_loss"] = result[name + "_sum"] / result[name + "_count"].clamp_min(1)
        loss = loss + weight * result[name + "_loss"]
    result["loss"] = loss
    return result


def pitch_histograms(pitches: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    """Count pitch multiplicities at each frame for slot-order-independent metrics."""
    result = torch.zeros(*pitches.shape[:-1], PITCHES, dtype=torch.long, device=pitches.device)
    return result.scatter_add_(-1, pitches, active.long())


def zero_chart_conditions(batch: dict) -> dict:
    """Remove current chart inputs while preserving teacher-forced music history."""
    result = dict(batch)
    for name in ("chart_masks", "chart_durations", "chart_roles"):
        result[name] = torch.zeros_like(batch[name])
    return result


class MusicWindowDataset(Dataset):
    """Verify paired caches and expose windows confined to their source segment."""

    def __init__(self, root: Path, split: str, context_steps: int = 128,
                 stride: int | None = None, verify_hashes: bool = True):
        root = Path(root)
        self.manifest_path = root / "dataset.json"
        self.manifest_sha256 = file_sha256(self.manifest_path)
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("schema_version") != 1 or self.manifest.get("kind") != "music":
            raise ValueError("Unsupported paired music dataset schema")
        self.context_steps = context_steps
        self.split = split
        stride = context_steps if stride is None else stride
        if not 1 <= stride <= context_steps:
            raise ValueError("Window stride must be between one and the context length")
        owners = {key: {} for key in ("song_id", "recording_id", "chart_id")}
        for entry in self.manifest["segments"]:
            if entry["split"] not in ("train", "val", "test"):
                raise ValueError("Unknown source split")
            for key, values in owners.items():
                identity = entry[key]
                if identity in values and values[identity] != entry["split"]:
                    raise ValueError(f"Source {key} crosses dataset splits: {identity}")
                values[identity] = entry["split"]
        self.segments = []
        self.windows = []
        for entry in self.manifest["segments"]:
            if entry["split"] != split:
                continue
            path = root / entry["path"]
            if verify_hashes and file_sha256(path) != entry["sha256"]:
                raise ValueError(f"Paired music segment changed: {path}")
            with np.load(path, allow_pickle=False) as source:
                arrays = {name: np.array(source[name], copy=True) for name in ARRAY_SHAPES}
            self._validate(arrays, entry, path)
            index = len(self.segments)
            self.segments.append({**arrays, "bpm": float(entry["bpm"]), "song_id": entry["song_id"],
                                  "chart_id": entry["chart_id"], "recording_id": entry["recording_id"]})
            self.windows.extend((index, start) for start in range(0, entry["steps"], stride))
        if not self.windows:
            raise ValueError(f"No paired music windows in split {split}")
        if file_sha256(self.manifest_path) != self.manifest_sha256:
            raise RuntimeError("The music manifest changed while loading")

    @staticmethod
    def _validate(arrays: dict, entry: dict, path: Path) -> None:
        size = entry["steps"]
        if size < 1 or not np.isfinite(entry["bpm"]) or entry["bpm"] <= 0:
            raise ValueError(f"Invalid segment size or tempo: {path}")
        for name, shape in ARRAY_SHAPES.items():
            if arrays[name].shape != (size, *shape):
                raise ValueError(f"Invalid {name} shape in {path}")
            if arrays[name].dtype.kind not in "uib":
                raise ValueError(f"Noninteger symbolic data in {path}/{name}")
        for name, maximum in (("chart_masks", 15), ("chart_durations", 8), ("chart_roles", len(ROLE_NAMES) - 1),
                              ("phase", 15), ("background_count", BACKGROUND_SLOTS), ("anchor_valid", 1)):
            if (arrays[name] < 0).any() or (arrays[name] > maximum).any():
                raise ValueError(f"Out-of-range {name} in {path}")
        chart_active = ((arrays["chart_masks"][:, None] >> np.arange(4)) & 1).astype(bool)
        if (arrays["anchor_valid"].astype(bool) & ~chart_active).any():
            raise ValueError(f"Anchor exists without a chart onset in {path}")
        if (arrays["chart_durations"][~chart_active] != 0).any() or (arrays["chart_roles"][~chart_active] != 0).any():
            raise ValueError(f"Inactive chart lanes have nonzero attributes in {path}")
        for name, active in (("anchors", arrays["anchor_valid"].astype(bool)),
                             ("background", np.arange(BACKGROUND_SLOTS) < arrays["background_count"][:, None])):
            events = arrays[name]
            if (events[..., 0] > 127).any() or (events[..., 2] >= FAMILY_COUNT).any() or (events < 0).any():
                raise ValueError(f"Invalid {name} pitch or family in {path}")
            durations = events[..., 1]
            if (durations[active] < 1).any() or (durations[active] > MAX_MUSIC_DURATION).any():
                raise ValueError(f"Invalid active {name} duration in {path}")
            if (events[~active] != 0).any():
                raise ValueError(f"Inactive {name} slots must be zero in {path}")

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict:
        segment_index, start = self.windows[index]
        segment = self.segments[segment_index]
        size = min(self.context_steps, len(segment["phase"]) - start)
        result = {}
        for name, shape in ARRAY_SHAPES.items():
            dtype = np.bool_ if name == "anchor_valid" else np.int64
            value = np.zeros((self.context_steps, *shape), dtype=dtype)
            value[:size] = segment[name][start:start + size]
            result[name] = torch.from_numpy(value)
        for name in ("anchors", "anchor_valid", "background", "background_count"):
            value = torch.zeros_like(result[name])
            value[1:size] = result[name][:size - 1]
            if start:
                value[0] = torch.as_tensor(segment[name][start - 1].copy())
            result["previous_" + name] = value
        result["valid"] = torch.arange(self.context_steps) < size
        result["bpm"] = torch.full((self.context_steps,), segment["bpm"], dtype=torch.float32)
        result["song_id"] = segment["song_id"]
        result["chart_id"] = segment["chart_id"]
        result["recording_id"] = segment["recording_id"]
        return result


def load_music_checkpoint(path: Path, device: str | torch.device = "cpu") -> tuple[MusicTransformer, dict]:
    checkpoint = torch.load(Path(path), map_location=device, weights_only=False)
    if checkpoint.get("checkpoint_schema") != 1 or checkpoint.get("model_kind") != "chart_conditioned_music":
        raise ValueError("Unsupported music checkpoint schema")
    model = MusicTransformer(MusicModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, checkpoint
