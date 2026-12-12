"""Check recorded training controls against the frozen Transformer experiment."""
from pathlib import Path
import hashlib
import json
import math


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
REFERENCE = PROJECT / "artifacts/conditioning_comparison_20261211"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    previous = read(REFERENCE / "protocol.json")
    current = read(ROOT / "protocol.json")
    checks = []

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)

    check("prepared dataset matches", current["dataset_sha256"] == previous["dataset_sha256"])
    check("training controls match", current["training"] == previous["training"])
    check("shared model configuration matches", current["model_config"] == previous["model_config"])
    for name, expected in previous["source_sha256"].items():
        check(f"original source preserved: {name}", digest(PROJECT / "src/infinite_chart" / name) == expected)
    runs = []
    for seed in (20261211, 114514, 1919810):
        folder = ROOT / f"lstm_seed{seed}"
        original = REFERENCE / f"chart_structure_seed{seed}"
        config = read(folder / "config.json")
        other = read(original / "config.json")
        summary = read(folder / "summary.json")
        for key in [*current["training"], "seed", "variant", "dataset_sha256", "train_windows",
                    "val_windows", "model_config", "loss_weights", "precision", "device_name"]:
            check(f"seed {seed} matched {key}", config[key] == other[key])
        check(f"seed {seed} completed", summary["state"] == "complete" and not summary["smoke"])
        check(f"seed {seed} checkpoint reload", summary["checkpoint_reload_verified"])
        check(f"seed {seed} no test selection", summary["test_evaluated"] is False)
        records = [json.loads(line) for line in (folder / "history.jsonl").read_text().splitlines()]
        original_records = [json.loads(line) for line in (original / "history.jsonl").read_text().splitlines()]
        check(f"seed {seed} full epoch budget", len(records) == summary["epochs_completed"] == 20)
        check(f"seed {seed} full update budget", summary["global_step"] == 5100)
        for row, baseline in zip(records, original_records):
            check(f"seed {seed} epoch {row['epoch']} learning-rate/update schedule",
                  all(row[key] == baseline[key] for key in ("epoch", "global_step", "lr")))
            check(f"seed {seed} epoch {row['epoch']} finite losses",
                  math.isfinite(row["train_batch_mean_loss"]) and math.isfinite(row["validation"]["loss"]))
        check(f"seed {seed} validation selected epoch",
              summary["best_epoch"] == min(records, key=lambda row: row["validation"]["loss"])["epoch"])
        check(f"seed {seed} selected checkpoint hash",
              digest(folder / "best.pt") == summary["checkpoint_sha256"]["best.pt"])
        runs.append({"seed": seed, "best_epoch": summary["best_epoch"],
                     "updates": summary["global_step"], "seconds": summary["elapsed_seconds"],
                     "parameters": summary["parameter_count"],
                     "observed_temporal_dtypes": config["observed_temporal_dtypes"]})
    report = {"passed": True, "checks": len(checks), "check_names": checks, "runs": runs,
              "source_split_seed": 20261202,
              "dataset_sha256": current["dataset_sha256"],
              "scope": "Recorded controls, learning-rate schedules, validation selection and source integrity. This audit does not access test data."}
    (ROOT / "training_match_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": True, "checks": len(checks), "runs": runs}, indent=2))


if __name__ == "__main__":
    main()
