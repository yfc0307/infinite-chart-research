"""Extract the pinned MuScriptor score inputs with audited failure recovery.

This command writes note-event caches for new reproduction runs. It does not
extract acoustic embeddings or hidden states, and does not modify source audio.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from infinite_chart.data import file_sha256, read_jsonl
from _amt.amt import (CODE_REVISION, CONFIG_GIT_BLOB_SHA1, MODEL_ID, MODEL_REVISION,
                      WEIGHTS_SHA256, MuScriptorBackend, _atomic_npz, check_amt,
                      validate_note_events)
from _amt.status_io import atomic_json
from prepare_sources import canonical_song, selection


def selected_recordings(path: Path, recording_id: str | None, limit: int | None) -> list[dict]:
    rows = read_jsonl(path)
    expected, _ = selection()
    required = {r["audio_file_id"]: r for r in expected}
    if len({r["recording_id"] for r in rows}) != len(rows) or {r["recording_id"] for r in rows} != set(required):
        raise ValueError("Recording manifest must contain the exact released recording set")
    for row in rows:
        ref = required[row["recording_id"]]
        if (row["audio_sha256"] != ref["audio_sha256"] or row["split"] != ref["split"]
                or canonical_song(row["split_group_id"]) != canonical_song(ref["song_id"])):
            raise ValueError(f"Released recording identity differs: {row['recording_id']}")
    rows = sorted(rows, key=lambda row: row["recording_id"])
    if recording_id:
        rows = [row for row in rows if row["recording_id"] == recording_id]
        if not rows:
            raise ValueError("Unknown --recording-id")
    return rows[:limit] if limit else rows


def settings(args) -> dict:
    return {"amt": {"model_id": MODEL_ID, "revision": MODEL_REVISION,
                    "code_revision": CODE_REVISION, "source_dir": str(args.muscriptor_source.resolve()),
                    "weights_path": str(args.weights.resolve()), "device": args.device,
                    "dtype": "float32", "download": False, "strict_eos": True,
                    "num_threads": args.threads}}


def check_files(args) -> dict:
    weight = args.weights.resolve()
    config_path = weight.with_name("config.json")
    config = config_path.read_bytes()
    blob = hashlib.sha1(b"blob " + str(len(config)).encode() + b"\0" + config).hexdigest()
    if file_sha256(weight) != WEIGHTS_SHA256 or blob != CONFIG_GIT_BLOB_SHA1:
        raise ValueError("MuScriptor weight/config hashes differ from the pinned model revision")
    result = check_amt(settings(args))
    if not result["ready"]:
        raise RuntimeError(result.get("reason", "MuScriptor prerequisites are unavailable"))
    result["pinned_file_hashes_verified"] = True
    return result


def matched_cache(path: Path, row: dict, fingerprint: dict) -> bool:
    if not path.is_file():
        return False
    with np.load(path, allow_pickle=False) as cache:
        metadata = json.loads(str(cache["metadata"].item()))
        if metadata.get("audio_sha256") != row["audio_sha256"] or metadata.get("extractor_fingerprint") != fingerprint:
            raise ValueError(f"Existing cache identity or extraction settings differ: {path}")
        if metadata.get("status") != "ok":
            return False
        validate_note_events(cache["note_events"], float(cache["duration"]))
    return True


def transcribe_with_recovery(backend, waveform: np.ndarray, output: Path, rid: str) -> tuple[dict, dict]:
    import torch
    from _amt.amt_constraints import constrained_generation
    from _amt.amt_recovery import events_to_recovered_notes, generation_budget, RecoveryRejected
    try:
        return backend.extract(waveform, ("S",)), {"route": "primary", "attempts": []}
    except (RuntimeError, ValueError) as primary_error:
        if isinstance(primary_error, torch.cuda.OutOfMemoryError):
            raise
        failure = {"error_type": type(primary_error).__name__, "message": str(primary_error)}
    routes = [(4000, True), (8000, True)] if "did not emit EOS" in failure["message"] else [(2000, False)]
    attempts = []
    duration = len(waveform) / 16000
    for budget, constrained in routes:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        trace_path = output / "traces" / f"{rid}_{budget}_{stamp}.json.gz"
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace = {"recording_id": rid, "budget": budget, "constrained": constrained,
                 "duration": duration, "primary_failure": failure}
        try:
            with torch.inference_mode(), generation_budget(backend.transcriber, budget) as tokens:
                trace["generation"] = tokens
                with (constrained_generation(backend.transcriber) if constrained else nullcontext({})) as constraints:
                    trace["constraints"] = constraints
                    events = backend.transcriber.transcribe((torch.from_numpy(waveform), 16000),
                        use_sampling=False, prelude_forcing=True, batch_size=1, no_eos_is_ok=False)
                    notes, diagnostic = events_to_recovered_notes(events, duration, backend.transcriber._program_for_instrument)
            if len(tokens["chunks"]) != math.ceil(duration / 5) or not all(chunk["eos_emitted"] for chunk in tokens["chunks"]):
                raise ValueError("A transcription chunk lacks EOS")
            trace.update(status="ok", note_diagnostics=diagnostic)
            with gzip.open(trace_path, "wt", encoding="utf-8") as handle:
                json.dump(trace, handle, allow_nan=False)
            compact = {key: value for key, value in diagnostic.items() if key != "raw_rows"}
            compact.update(token_budget=budget, constrained=constrained, all_chunks_emitted_eos=True)
            lineage = {"route": "constrained_greedy_recovery" if constrained else "bounded_negative_interval_quarantine",
                       "primary_failure": failure, "attempts": attempts,
                       "trace_path": trace_path.relative_to(output).as_posix(), "trace_sha256": file_sha256(trace_path)}
            return {"note_events": notes, "duration": duration, "diagnostics": compact}, lineage
        except (RuntimeError, ValueError) as error:
            if isinstance(error, torch.cuda.OutOfMemoryError):
                raise
            trace.update(status="failed", error_type=type(error).__name__, message=str(error))
            if isinstance(error, RecoveryRejected):
                trace["note_diagnostics"] = error.diagnostics
            with gzip.open(trace_path, "wt", encoding="utf-8") as handle:
                json.dump(trace, handle, allow_nan=False)
            attempts.append({"budget": budget, "constrained": constrained, "error_type": type(error).__name__, "message": str(error)})
    raise RuntimeError(json.dumps({"primary_failure": failure, "attempts": attempts}))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, required=True, help="Prepared sources/artifacts/processed/recordings.jsonl")
    parser.add_argument("--muscriptor-source", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True, help="Pinned model.safetensors with adjacent config.json")
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced/transcriptions")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--recording-id")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.threads < 1 or (args.limit is not None and args.limit < 1):
        parser.error("threads and limit must be positive")
    rows = selected_recordings(args.recordings, args.recording_id, args.limit)
    if args.check_only:
        print(json.dumps({**check_files(args), "recordings_selected": len(rows), "model_loaded": False}, indent=2))
        return 0
    from _amt.utils import decode_audio
    from _amt.amt_recovery import RECOVERY_POLICY
    output = args.output.resolve()
    if output == args.recordings.resolve().parent or output in args.recordings.resolve().parents:
        raise ValueError("Extraction output must be separate from source metadata")
    backend = MuScriptorBackend(settings(args))
    fingerprint = {**backend.fingerprint, "release_score_wrapper_sha256": file_sha256(Path(__file__)),
                   "recovery_policy": RECOVERY_POLICY, "requested_views": ["S"]}
    output.mkdir(parents=True, exist_ok=True)
    extraction = output / "extraction.json"
    if extraction.is_file() and json.loads(extraction.read_text(encoding="utf-8"))["fingerprint"] != fingerprint:
        raise ValueError("Extraction settings changed. Choose a new output directory.")
    atomic_json(extraction, {"fingerprint": fingerprint, "source_recordings_sha256": file_sha256(args.recordings)})
    report = {"status": "running", "selected": len(rows), "completed": 0, "resumed": 0, "failures": [],
              "scope": "New score extraction using the pinned primary and recovery rules. Historical cache bytes are not asserted."}
    started = time.monotonic()
    for row in rows:
        rid = row["recording_id"]
        path = output / "scores" / f"{rid}.npz"
        if matched_cache(path, row, fingerprint):
            report["resumed"] += 1
            continue
        report["current_recording"] = rid
        atomic_json(output / "status.json", report)
        try:
            audio = Path(row["audio_path"])
            if file_sha256(audio) != row["audio_sha256"]:
                raise ValueError("Source audio bytes differ from the released identity")
            waveform = decode_audio(audio, 16000)
            result, lineage = transcribe_with_recovery(backend, waveform, output, rid)
            metadata = {"status": "ok", "recording_id": rid, "audio_sha256": row["audio_sha256"],
                        "extractor_fingerprint": fingerprint, "diagnostics": result["diagnostics"], "recovery": lineage}
            _atomic_npz(path, note_events=result["note_events"], duration=np.asarray(result["duration"], np.float64),
                        metadata=np.asarray(json.dumps(metadata, allow_nan=False)))
            report["completed"] += 1
            print(json.dumps({"recording_id": rid, "status": "ok", "notes": len(result["note_events"]), "route": lineage["route"]}), flush=True)
        except Exception as error:
            report["failures"].append({"recording_id": rid, "error_type": type(error).__name__, "message": str(error)})
            print(json.dumps(report["failures"][-1]), flush=True)
        atomic_json(output / "status.json", report)
    report.update(status="complete" if not report["failures"] else "incomplete", elapsed_seconds=time.monotonic() - started)
    report.pop("current_recording", None)
    atomic_json(output / "status.json", report)
    print(json.dumps(report, indent=2))
    return 0 if not report["failures"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
