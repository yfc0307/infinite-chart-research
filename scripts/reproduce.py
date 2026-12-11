"""Verify released artifacts and reproduce chart-first generation experiments."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8-sig").splitlines() if x.strip()]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def checkpoint(kind):
    metadata = read(ROOT / f"artifacts/{kind}_training/active_model.json")
    path = ROOT / metadata["checkpoint"]
    if digest(path) != metadata["sha256"]:
        raise ValueError(f"Checkpoint hash mismatch: {path}")
    return path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(output):
    provenance = read(ROOT / "experiments/package_provenance.json")
    for item in provenance:
        require(digest(ROOT / item["packaged"]) == item["packaged_sha256"],
                f"Changed packaged reference file: {item['packaged']}")
    charts = lines(ROOT / "data/charts.jsonl")
    recordings = lines(ROOT / "data/recordings.jsonl")
    groups = read(ROOT / "data/song_splits.json")["groups"]
    require((len(charts), len(recordings), len(groups)) == (1067, 794, 780), "Unexpected corpus counts")
    require(len({r['chart_id'] for r in charts}) == len(charts), "Duplicate chart identities")
    require(len({r['recording_id'] for r in recordings}) == len(recordings), "Duplicate recording identities")
    song_split = {g["song_id"]: g["split"] for g in groups}
    rec_by_id = {r["recording_id"]: r for r in recordings}
    for row in charts + recordings:
        require(song_split[row["song_id"]] == row["split"], "Song crossed a fixed split")
    for row in charts:
        rec = rec_by_id[row["recording_id"]]
        require((row["song_id"], row["split"]) == (rec["song_id"], rec["split"]), "Chart/audio partition mismatch")
    ids = [int(x) for x in (ROOT / "data/beatmap_ids.txt").read_text().splitlines()]
    require(ids == sorted({r["beatmap_id"] for r in charts}), "Beatmap ID inventory differs")
    run_checks = {}
    for kind, epochs in (("chart", 12), ("music", 20)):
        folder = ROOT / f"experiments/reference/{kind}"
        summary, test = read(folder / "summary.json"), read(folder / "test.json")
        history = lines(folder / "history.jsonl")
        best = min(history, key=lambda r: r["validation"]["loss"])
        path = checkpoint(kind)
        require(len(history) == epochs and best["epoch"] == summary["best_epoch"] == test["epoch"], "Selected epoch differs")
        history_metrics = {k: v for k, v in best["validation"].items() if k != "seconds"}
        reloaded_metrics = {k: v for k, v in summary["best_validation"].items() if k != "seconds"}
        require(history_metrics == reloaded_metrics, "Best validation metrics differ")
        require(digest(path) == summary["checkpoint_sha256"]["best.pt"] == test["checkpoint_sha256"], "Reference checkpoint differs")
        require(test["split"] == "test" and test["used_for_checkpoint_selection"] is False, "Test selection metadata differs")
        for metrics in (summary["best_validation"], test["metrics"]):
            if kind == "chart":
                precision, recall = metrics["onset_precision"], metrics["onset_recall"]
                f1 = 2 * precision * recall / (precision + recall)
                require(math.isclose(f1, metrics["onset_f1"], rel_tol=1e-10), "Chart F1 inconsistent with precision and recall")
            else:
                stats = metrics["background_pitch_onset"]
                f1 = 2 * stats["true_positive"] / (2 * stats["true_positive"] + stats["false_positive"] + stats["false_negative"])
                require(math.isclose(f1, stats["f1"], rel_tol=1e-10), "Music F1 inconsistent with saved counts")
        run_checks[kind] = {"selected_epoch": best["epoch"], "checkpoint_sha256": digest(path)}
    music = read(ROOT / "experiments/reference/music/generation.json")
    require(music["deployment_gate_passed"] and all(r["passed"] for r in music["reports"]), "Reference generation audit did not pass")
    require(sum(r["bars"] for r in music["reports"]) == music["total_generated_bars"] == 1088, "Generated bar total differs")
    require(sum(r["chart"]["notes"] for r in music["reports"]) == music["total_chart_notes"] == 11227, "Generated note total differs")
    report = {"status": "passed", "verified_reference_files": len(provenance), "charts": len(charts),
              "recordings": len(recordings), "songs": len(groups), "runs": run_checks,
              "scope": "Asset integrity and consistency of saved reference results. No inference or retraining is performed."}
    save(output / "verification.json", report)
    print(json.dumps(report, indent=2))


def summarize(output):
    verify(output)
    rows = []
    for kind in ("chart", "music"):
        folder = ROOT / f"experiments/reference/{kind}"
        summary, test = read(folder / "summary.json"), read(folder / "test.json")
        for split, metrics in (("validation", summary["best_validation"]), ("test", test["metrics"])):
            f1 = metrics["onset_f1"] if kind == "chart" else metrics["background_pitch_onset"]["f1"]
            rows.append({"model": kind, "split": split, "loss": metrics["loss"], "f1": f1, "f1_percent": 100 * f1})
    output.mkdir(parents=True, exist_ok=True)
    with (output / "prediction_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    body = "# Recorded prediction results\n\nReconstructed from saved experiment reports.\n\n| Model | Split | Loss | F1 |\n|---|---|---:|---:|\n"
    body += "".join(f"| {r['model']} | {r['split']} | {r['loss']:.4f} | {r['f1_percent']:.2f}% |\n" for r in rows)
    body += "\nChart F1 measures lane onsets. Music F1 measures accompaniment pitch onsets. Both use teacher forcing.\n"
    (output / "prediction_results.md").write_text(body, encoding="utf-8")
    print(body)


def run(module, arguments, dry_run=False):
    command = [sys.executable, "-m", module, *map(str, arguments)]
    print("Command:", subprocess.list2cmdline(command), flush=True)
    if dry_run:
        return
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    subprocess.run(command, cwd=ROOT, env=environment, check=True)


def audit(output, quick):
    verify(output)
    output.mkdir(parents=True, exist_ok=True)
    if quick:
        from infinite_chart.core import Config
        from infinite_chart.evaluate_music import check_music_stream
        from infinite_chart.server import load_profile, resolve_arranger_factory, resolve_generator_factory
        config = Config(seed=20261211, bpm=150, difficulty=5, bars_per_section=8)
        _, report = check_music_stream(resolve_generator_factory(), resolve_arranger_factory(), config, 8, load_profile())
        save(output / "quick_generation.json", report)
        require(report["chart"]["status"] == "passed" and report["music"]["passed"], "Quick structural/alignment audit failed")
        print(json.dumps({"bars": report["bars"], "chart_status": report["chart"]["status"],
                          "symbolic_music_passed": report["music"]["passed"],
                          "faster_than_playback": report["combined_faster_than_playback"]}, indent=2))
        return
    run("infinite_chart.evaluate_generator", ["--checkpoint", checkpoint("chart"), "--output", output / "chart_generation.json",
                                             "--long-bars", "384", "--bars-per-section", "8"])
    run("infinite_chart.evaluate_music", ["--checkpoint", checkpoint("music"), "--chart-checkpoint", checkpoint("chart"),
                                         "--output", output / "music_generation.json", "--long-bars", "384", "--bars-per-section", "8"])


def train(prepared, output, model, device, smoke, dry_run):
    models = ("chart", "music") if model == "both" else (model,)
    for kind in models:
        require((prepared / f"{kind}_data" / "dataset.json").is_file(), f"Prepare {kind} data first: {prepared / f'{kind}_data'}")
        target = output / kind
        require(not target.exists() or not any(target.iterdir()), f"Choose a new training output directory: {target}")
    for kind in models:
        settings = read(ROOT / f"experiments/reference/{kind}/config.json")
        target = output / kind
        args = ["train", "--data", prepared / f"{kind}_data", "--output", target, "--device", device]
        for key in ("seed", "epochs", "batch_size", "lr", "weight_decay", "patience", "context", "d_model", "layers", "heads", "feedforward", "dropout", "threads"):
            args.extend(["--" + key.replace("_", "-"), settings[key]])
        if smoke:
            args.extend(["--smoke", "--smoke-steps", "10"])
        run(f"infinite_chart.train_{kind}", args, dry_run)
        if not smoke:
            run(f"infinite_chart.train_{kind}", ["evaluate", "--data", prepared / f"{kind}_data", "--checkpoint", target / "best.pt",
                                                "--split", "test", "--output", target / "test.json", "--device", device], dry_run)
            if kind == "music":
                run("infinite_chart.train_music", ["ablate", "--data", prepared / f"{kind}_data", "--checkpoint", target / "best.pt",
                                                   "--output", target / "conditioning_ablation.json", "--device", device], dry_run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("verify", "summarize", "audit"):
        child = commands.add_parser(name)
        child.add_argument("--output", type=Path, default=ROOT / "reproduced")
        if name == "audit":
            child.add_argument("--quick", action="store_true")
    child = commands.add_parser("train")
    child.add_argument("--prepared", type=Path, default=ROOT / "prepared")
    child.add_argument("--output", type=Path, default=ROOT / "runs/reproduction")
    child.add_argument("--model", choices=("chart", "music", "both"), default="both")
    child.add_argument("--device", default="auto")
    child.add_argument("--smoke", action="store_true")
    child.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.command == "verify":
        verify(args.output.resolve())
    elif args.command == "summarize":
        summarize(args.output.resolve())
    elif args.command == "audit":
        audit(args.output.resolve(), args.quick)
    else:
        train(args.prepared.resolve(), args.output.resolve(), args.model, args.device, args.smoke, args.dry_run)


if __name__ == "__main__":
    main()
