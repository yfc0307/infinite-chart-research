"""Audio and file helpers used by the isolated transcription adapter."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import numpy as np

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def decode_audio(path, sample_rate=24000):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg must be on PATH for audio decoding")
    result = subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0",
                             "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "pipe:1"],
                            capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace"))
    waveform = np.frombuffer(result.stdout, dtype="<f4").copy()
    if not waveform.size or not np.isfinite(waveform).all():
        raise ValueError("Empty or nonfinite decoded audio")
    return waveform


def pool_frames(features, times, duration, pool_seconds=0.25):
    """Time-bin pooling with explicit handling of tiny final bins and no padding."""
    n = max(1, int(math.ceil(duration / pool_seconds)))
    indices = np.minimum((times / pool_seconds).astype(np.int64), n - 1)
    sums = np.zeros((n, features.shape[1]), dtype=np.float32)
    count = np.zeros(n, dtype=np.int64)
    np.add.at(sums, indices, features.astype(np.float32))
    np.add.at(count, indices, 1)
    centers = (np.arange(n) * pool_seconds + np.minimum((np.arange(n) + 1) * pool_seconds, duration)) / 2
    for index in np.flatnonzero(count == 0):
        nearest = int(np.argmin(np.abs(times - centers[index])))
        sums[index] = features[nearest]
        count[index] = 1
    return sums / count[:, None].astype(np.float32), centers.astype(np.float32)

def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]

def normalize_split(split):
    return "validation" if split == "val" else split
