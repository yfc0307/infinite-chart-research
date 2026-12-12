"""Causal chart-step model with joint lane patterns and conditional hold lengths."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

BOS_MASK = 16
MASKS = 16
DURATIONS = 9
CONTROL_NAMES = ("notes_per_grid_step", "chord_onset_fraction", "hold_start_fraction")


@dataclass(frozen=True)
class ModelConfig:
    d_model: int = 128
    n_layers: int = 3
    n_heads: int = 4
    feedforward: int = 384
    dropout: float = 0.1
    context_steps: int = 128

    @property
    def context_length(self) -> int:
        return self.context_steps

    def __post_init__(self):
        if self.d_model <= 0 or self.n_heads <= 0 or self.d_model % self.n_heads:
            raise ValueError("Model width must be divisible by the positive head count")
        if self.n_layers < 1 or self.feedforward < 1 or self.context_steps < 1:
            raise ValueError("Model dimensions must be positive")
        if not 0 <= self.dropout < 1:
            raise ValueError("Dropout must be in [0,1)")


class ChartTransformer(nn.Module):
    """Predict an onset mask, then hold lengths conditioned on that mask.

    Inputs describe the previous accepted chart step and current metrical phase
    and controls. No current or future target event enters the onset predictor.
    """

    def __init__(self, config: ModelConfig | None = None):
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config
        self.mask_embedding = nn.Embedding(MASKS + 1, c.d_model)
        self.duration_embeddings = nn.ModuleList(nn.Embedding(DURATIONS, c.d_model) for _ in range(4))
        self.phase_embedding = nn.Embedding(16, c.d_model)
        self.position_embedding = nn.Embedding(c.context_steps, c.d_model)
        self.control_projection = nn.Sequential(nn.Linear(3, c.d_model), nn.GELU(), nn.Linear(c.d_model, c.d_model))
        # Construct each layer independently to avoid cloned initial weights.
        self.layers = nn.ModuleList(nn.TransformerEncoderLayer(
            d_model=c.d_model, nhead=c.n_heads, dim_feedforward=c.feedforward,
            dropout=c.dropout, activation="gelu", batch_first=True, norm_first=True)
            for _ in range(c.n_layers))
        self.input_dropout = nn.Dropout(c.dropout)
        self.norm = nn.LayerNorm(c.d_model)
        self.mask_head = nn.Linear(c.d_model, MASKS)
        self.chosen_mask_embedding = nn.Embedding(MASKS, c.d_model)
        self.duration_head = nn.Sequential(nn.Linear(c.d_model, c.d_model), nn.GELU(),
                                           nn.Linear(c.d_model, 4 * DURATIONS))
        self.register_buffer("causal_mask", torch.triu(torch.ones(c.context_steps, c.context_steps, dtype=torch.bool), diagonal=1), persistent=False)

    def encode(self, previous_masks: torch.Tensor, previous_durations: torch.Tensor,
               phase: torch.Tensor, controls: torch.Tensor) -> torch.Tensor:
        length = previous_masks.shape[1]
        if not 1 <= length <= self.config.context_steps:
            raise ValueError("Sequence exceeds the configured causal context")
        positions = torch.arange(length, device=previous_masks.device)
        duration = sum(embedding(previous_durations[..., lane]) for lane, embedding in enumerate(self.duration_embeddings)) / 2
        hidden = (self.mask_embedding(previous_masks) + duration + self.phase_embedding(phase)
                  + self.position_embedding(positions)[None] + self.control_projection(controls.float()))
        hidden = self.input_dropout(hidden)
        causal = self.causal_mask[:length, :length]
        for layer in self.layers:
            hidden = layer(hidden, src_mask=causal, is_causal=True)
        return self.norm(hidden)

    def duration_logits(self, hidden: torch.Tensor, chosen_masks: torch.Tensor) -> torch.Tensor:
        return self.duration_head(hidden + self.chosen_mask_embedding(chosen_masks)).reshape(*hidden.shape[:-1], 4, DURATIONS)

    def forward(self, previous_masks: torch.Tensor, previous_durations: torch.Tensor,
                phase: torch.Tensor, controls: torch.Tensor,
                target_masks: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encode(previous_masks, previous_durations, phase, controls)
        mask_logits = self.mask_head(hidden)
        chosen = mask_logits.argmax(dim=-1) if target_masks is None else target_masks
        return mask_logits, self.duration_logits(hidden, chosen)


def loss_terms(mask_logits: torch.Tensor, duration_logits: torch.Tensor,
               target_masks: torch.Tensor, target_durations: torch.Tensor,
               valid: torch.Tensor) -> dict[str, torch.Tensor]:
    """Ignore padding and score duration classes only for actual note onsets."""
    mask_ce = F.cross_entropy(mask_logits.transpose(1, 2), target_masks, reduction="none")
    duration_ce = F.cross_entropy(duration_logits.reshape(-1, DURATIONS), target_durations.reshape(-1), reduction="none").reshape_as(target_durations)
    lanes = torch.arange(4, device=target_masks.device)
    onset = ((target_masks[..., None] >> lanes) & 1).bool() & valid[..., None]
    mask_sum = (mask_ce * valid).sum()
    duration_sum = (duration_ce * onset).sum()
    mask_count = valid.sum()
    duration_count = onset.sum()
    mask_loss = mask_sum / mask_count.clamp_min(1)
    duration_loss = duration_sum / duration_count.clamp_min(1)
    return {"loss": mask_loss + 0.5 * duration_loss, "mask_loss": mask_loss,
            "duration_loss": duration_loss, "mask_sum": mask_sum,
            "duration_sum": duration_sum, "mask_count": mask_count,
            "duration_count": duration_count, "mask_ce": mask_ce,
            "duration_ce": duration_ce, "onset": onset}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ChartWindowDataset(Dataset):
    """Preload one source split and make windows that never cross segments."""

    def __init__(self, root: Path, split: str, context_steps: int = 128,
                 stride: int | None = None, verify_hashes: bool = True):
        root = Path(root)
        self.manifest_path = root / "dataset.json"
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("schema_version") != 1:
            raise ValueError("Unsupported chart dataset schema")
        self.manifest_sha256 = file_sha256(self.manifest_path)
        self.split = split
        self.context_steps = context_steps
        stride = context_steps if stride is None else stride
        if not 1 <= stride <= context_steps:
            raise ValueError("Window stride must be between one and the context length")
        self.segments = []
        self.windows = []
        for entry in self.manifest["segments"]:
            if entry["split"] != split:
                continue
            path = Path(entry["path"])
            if not path.is_absolute():
                path = root / path
            expected_hash = entry.get("sha256", entry.get("cache_sha256"))
            if verify_hashes and expected_hash and file_sha256(path) != expected_hash:
                raise ValueError(f"Training segment changed: {path}")
            with np.load(path, allow_pickle=False) as source:
                arrays = {name: np.array(source[name], copy=True) for name in ("masks", "durations", "controls", "phase")}
            length = len(arrays["masks"])
            if (length != entry["steps"] or arrays["durations"].shape != (length, 4)
                    or arrays["controls"].shape != (length, 3) or arrays["phase"].shape != (length,)):
                raise ValueError(f"Invalid training segment shapes: {path}")
            if (not np.isin(arrays["masks"], np.arange(16)).all()
                    or not np.isin(arrays["durations"], np.arange(9)).all()
                    or not np.isin(arrays["phase"], np.arange(16)).all()
                    or not np.isfinite(arrays["controls"]).all()):
                raise ValueError(f"Invalid training segment values: {path}")
            index = len(self.segments)
            self.segments.append({**arrays, "song_id": entry["song_id"], "chart_id": entry["chart_id"]})
            self.windows.extend((index, start) for start in range(0, length, stride))
        if not self.windows:
            raise ValueError(f"No windows in source split {split}")

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict:
        segment_index, start = self.windows[index]
        segment = self.segments[segment_index]
        size = min(self.context_steps, len(segment["masks"]) - start)
        target_masks = np.zeros(self.context_steps, dtype=np.int64)
        target_durations = np.zeros((self.context_steps, 4), dtype=np.int64)
        previous_masks = np.full(self.context_steps, BOS_MASK, dtype=np.int64)
        previous_durations = np.zeros((self.context_steps, 4), dtype=np.int64)
        phase = np.zeros(self.context_steps, dtype=np.int64)
        controls = np.zeros((self.context_steps, 3), dtype=np.float32)
        valid = np.arange(self.context_steps) < size
        target_masks[:size] = segment["masks"][start:start + size]
        target_durations[:size] = segment["durations"][start:start + size]
        phase[:size] = segment["phase"][start:start + size]
        controls[:size] = segment["controls"][start:start + size]
        previous_masks[1:size] = target_masks[:size - 1]
        previous_durations[1:size] = target_durations[:size - 1]
        if start:
            previous_masks[0] = segment["masks"][start - 1]
            previous_durations[0] = segment["durations"][start - 1]
        return {"previous_masks": torch.from_numpy(previous_masks),
                "previous_durations": torch.from_numpy(previous_durations),
                "phase": torch.from_numpy(phase), "controls": torch.from_numpy(controls),
                "target_masks": torch.from_numpy(target_masks),
                "target_durations": torch.from_numpy(target_durations),
                "valid": torch.from_numpy(valid), "song_id": segment["song_id"]}


def load_chart_checkpoint(path: Path, device: str | torch.device = "cpu") -> tuple[ChartTransformer, dict]:
    """Load an explicitly supplied local training checkpoint."""
    checkpoint = torch.load(Path(path), map_location=device, weights_only=False)
    if checkpoint.get("checkpoint_schema") != 1:
        raise ValueError("Unsupported chart checkpoint schema")
    model = ChartTransformer(ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, checkpoint
