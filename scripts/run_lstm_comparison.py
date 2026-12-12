"""Run the frozen LSTM entry point with explicit tensor and CUDA cleanup."""
from __future__ import annotations

import gc
from pathlib import Path
import sys
import traceback

import torch

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))

from infinite_chart.lstm_music_comparison import main as frozen_main


def cleanup_runtime():
    gc.collect()
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    gc.collect()


def run(entrypoint=None):
    entrypoint = frozen_main if entrypoint is None else entrypoint
    try:
        entrypoint()
    except BaseException:
        try:
            cleanup_runtime()
        except BaseException as cleanup_error:
            print("Runtime cleanup also failed. The original exception is preserved.", file=sys.stderr)
            traceback.print_exception(type(cleanup_error), cleanup_error, cleanup_error.__traceback__, file=sys.stderr)
        raise
    else:
        cleanup_runtime()


if __name__ == "__main__":
    run()
