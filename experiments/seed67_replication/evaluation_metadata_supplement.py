"""Add the evaluator's precision policy without changing prediction content."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import torch

CONDITIONS = ("music_history", "chart_structure")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def runtime():
    available = torch.cuda.is_available()
    return {"selected_device_auto": "cuda" if available else "cpu", "cuda_available": available,
            "cuda_bf16_supported": bool(available and torch.cuda.is_bf16_supported()),
            "device_name": torch.cuda.get_device_name() if available else "CPU",
            "torch_version": torch.__version__, "cuda_version": torch.version.cuda}


def metrics_literal(text):
    start = text.index('"metrics":') + len('"metrics":')
    start += len(text[start:]) - len(text[start:].lstrip())
    value, end = json.JSONDecoder().raw_decode(text[start:])
    return value, text[start:start + end].encode("utf-8")


def freeze(root):
    target = root / "evaluation_metadata_protocol.json"
    if target.exists():
        raise FileExistsError("Metadata protocol already exists")
    selected = read(root / "selected_before_test.json")
    evidence = runtime()
    if evidence["selected_device_auto"] != "cuda" or not evidence["cuda_bf16_supported"]:
        raise ValueError("Runtime does not match the CUDA BF16 evaluation setting")
    checkpoints = {}
    for condition in CONDITIONS:
        entry = next(item for item in selected["models"][condition]["runs"] if item["seed"] == 67)
        config = read(entry["config_path"])
        if sha(entry["checkpoint"]) != entry["checkpoint_sha256"]:
            raise ValueError("Selected checkpoint changed")
        if config["precision"] != "bfloat16" or config["torch_version"] != evidence["torch_version"] or config["device_name"] != evidence["device_name"]:
            raise ValueError("Recorded runtime configuration differs")
        checkpoints[condition] = {"checkpoint_sha256": entry["checkpoint_sha256"],
                                 "config_sha256": entry["config_sha256"], "checkpoint_precision": config["precision"]}
    protocol = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                "source_sha256": sha(__file__), "selection_sha256": sha(root / "selected_before_test.json"),
                "conditions": list(CONDITIONS), "runtime_evidence": evidence, "checkpoints": checkpoints,
                "policy": "The unchanged evaluator selects auto device and enables bfloat16 autocast when CUDA, BF16 support and checkpoint precision agree",
                "scope": "Metadata-only repair of the missing outer precision field. All prediction metrics and their literal JSON bytes are retained",
                "test_evaluated": False}
    write(target, protocol)


def enrich(root, split, allow_test=False):
    if split == "test" and not allow_test:
        raise ValueError("Test metadata access requires --allow-test")
    protocol_path = root / "evaluation_metadata_protocol.json"
    protocol = read(protocol_path)
    if protocol["source_sha256"] != sha(__file__) or protocol["selection_sha256"] != sha(root / "selected_before_test.json"):
        raise ValueError("Metadata source or selected checkpoints changed")
    if runtime() != protocol["runtime_evidence"]:
        raise ValueError("Runtime differs from the frozen metadata evidence")
    sidecar = root / f"evaluation_metadata_{split}.json"
    if sidecar.exists():
        raise FileExistsError("Metadata enrichment already recorded")
    records = []
    for condition in CONDITIONS:
        path = root / f"{condition}_seed67/{split}.json"
        raw = path.with_name(f"{split}.raw.json")
        if raw.exists():
            raise FileExistsError("Raw report already exists")
        original_bytes = path.read_bytes()
        text = original_bytes.decode("utf-8")
        result = json.loads(text)
        if result["checkpoint_sha256"] != protocol["checkpoints"][condition]["checkpoint_sha256"] or result["selection_sha256"] != protocol["selection_sha256"] or result["split"] != split:
            raise ValueError("Report does not match frozen selection")
        if "precision" in result or "metadata_provenance" in result:
            raise ValueError("Report already has precision metadata")
        metrics, literal = metrics_literal(text)
        added = {"precision": "bfloat16", "metadata_provenance": sidecar.name}
        enriched_text = text.rstrip()[:-1].rstrip() + ",\n" + json.dumps(added, indent=2)[2:-2] + "\n}\n"
        enriched = json.loads(enriched_text)
        enriched_metrics, enriched_literal = metrics_literal(enriched_text)
        if metrics != enriched_metrics or literal != enriched_literal:
            raise ValueError("Prediction metric content changed")
        if {k: v for k, v in enriched.items() if k not in added} != result:
            raise ValueError("Non-metadata report field changed")
        raw.write_bytes(original_bytes)
        path.write_bytes(enriched_text.encode("utf-8"))
        records.append({"condition": condition, "raw_path": raw.relative_to(root).as_posix(),
                        "raw_sha256": sha(raw), "enriched_path": path.relative_to(root).as_posix(),
                        "enriched_sha256": sha(path), "added_fields": added,
                        "metrics_literal_sha256": hashlib.sha256(literal).hexdigest(),
                        "metrics_values_and_bytes_unchanged": True})
    write(sidecar, {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                   "split": split, "protocol_sha256": sha(protocol_path), "records": records})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "enrich"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--allow-test", action="store_true")
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.root)
    else:
        enrich(args.root, args.split, args.allow_test)
