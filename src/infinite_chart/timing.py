"""Diagnostic onset matching and bounded rigid-translation checks.

No chart realignment is enabled in the default shared-clock renderer.
"""
from __future__ import annotations

import math
import numpy as np


def onset_error_report(reference: list[dict], observed: list[dict], window_ms: float = 120,
                       max_translation_ms: float = 25) -> dict:
    """Greedy one-to-one role-aware matching with explicit unmatched counts.

    Inputs are {time: seconds, role: string}. This is an engineering diagnostic,
    not an acoustic detector and not an optimal bipartite matching algorithm.
    """
    if not math.isfinite(window_ms) or window_ms <= 0 or not math.isfinite(max_translation_ms) or max_translation_ms < 0:
        raise ValueError("Matching window must be positive and translation cap nonnegative")
    for event in reference + observed:
        if not math.isfinite(event["time"]):
            raise ValueError("Nonfinite onset time")
    candidates = []
    for i, ref in enumerate(reference):
        for j, obs in enumerate(observed):
            delta = 1000 * (obs["time"] - ref["time"])
            if ref["role"] == obs["role"] and abs(delta) <= window_ms:
                candidates.append((abs(delta), i, j, delta))
    used_r, used_o, errors = set(), set(), []
    for _, i, j, delta in sorted(candidates):
        if i not in used_r and j not in used_o:
            used_r.add(i)
            used_o.add(j)
            errors.append(delta)
    result = {"reference_onsets": len(reference), "observed_onsets": len(observed),
              "matched": len(errors), "unmatched_reference": len(reference) - len(errors),
              "unmatched_observed": len(observed) - len(errors),
              "matching": "greedy one-to-one within role", "window_ms": window_ms}
    if not errors:
        return {**result, "timing": None, "translation_ms": None}
    array = np.asarray(errors)
    # Mean removes systematic signed offset under this squared-error diagnostic.
    translation = float(np.clip(array.mean(), -max_translation_ms, max_translation_ms))
    residual = array - translation
    return {**result, "translation_ms": translation,
            "timing": {"signed_mean_ms": float(array.mean()), "signed_std_ms": float(array.std()),
                       "signed_p05_ms": float(np.quantile(array, .05)), "signed_p95_ms": float(np.quantile(array, .95)),
                       "absolute_p95_ms": float(np.quantile(np.abs(array), .95)),
                       "residual_mean_ms": float(residual.mean()), "residual_std_ms": float(residual.std()),
                       "residual_absolute_p95_ms": float(np.quantile(np.abs(residual), .95))}}


def check_rigid_translation(previous: list[dict], candidate: list[dict], following: list[dict],
                            config, delta_ms: float, cap_ms: float = 25) -> dict:
    """Check same-lane seams before a hypothetical constant candidate shift.

    Canonical tick events are never mutated. A passing result covers only the
    stated onset/hold seam checks, not all playability or absolute-grid properties.
    """
    if not math.isfinite(delta_ms) or not math.isfinite(cap_ms) or cap_ms < 0:
        raise ValueError("Invalid shift or cap")
    errors = []
    if abs(delta_ms) > cap_ms:
        errors.append("translation exceeds the configured engineering cap")
    combined = []
    for notes, offset in ((previous, 0), (candidate, delta_ms / 1000), (following, 0)):
        for note in notes:
            combined.append((config.tick_to_seconds(note["tick"]) + offset,
                             config.tick_to_seconds(note["end_tick"]) + offset, note["lane"]))
    last = {}
    for start, end, lane in sorted(combined):
        if start < 0:
            errors.append("shift crosses playback origin")
        if lane in last:
            prior_start, prior_end = last[lane]
            if start < prior_end - 1e-10:
                errors.append("same-lane hold collision at a boundary")
            if (start - prior_start) * 1000 < config.min_lane_interval_ms - 1e-8:
                errors.append("same-lane onset interval below the configured limit")
        last[lane] = (start, end)
    return {"passed": not errors, "errors": errors, "delta_ms": delta_ms,
            "absolute_grid_preserved": delta_ms == 0,
            "applied": False, "scope": "Hypothetical hold and onset seam checks only"}

