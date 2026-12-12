"""Check generation records and recompute manuscript quantities independently."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    project = root.parents[1]
    folder = root / "generation"
    read = lambda name: json.loads((folder / name).read_text(encoding="utf-8"))
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    protocol, chart, music = (read(name) for name in ("protocol.json", "chart.json", "music.json"))
    guided, probe = read("guided.json"), read("probe.json")
    for record in protocol["checkpoints"].values():
        assert record["training_seed"] == 67
        assert sha(project / record["path"]) == record["sha256"]
    for name, expected in protocol["source_sha256"].items():
        assert sha(project / "src/infinite_chart" / name) == expected
    assert sha(project / "data/tsfm_profile.json") == protocol["profile_sha256"]
    for report in (chart, music, guided, probe):
        assert report["passed"]
        assert report["protocol_sha256"] == sha(folder / "protocol.json")
    rows = [item["learned"] for item in chart["matched_runs"]] + chart["additional_runs"]
    assert len(rows) == len(music["reports"]) == 12
    assert protocol["sampling_seeds"] == chart["sampling_seeds"] == music["sampling_seeds"] == [67, 114514, 1919810]
    for c, m, setting in zip(rows, music["reports"], protocol["model_only_conditions"]):
        assert c["config"] == m["config"] == setting["config"]
        assert m["bars"] == setting["bars"]
        assert c["notes"] == m["chart"]["notes"] == m["music"]["backbone"]["chart_notes"] == m["music"]["backbone"]["backbone_events"]
        assert c["status"] == "passed" and m["chart"]["status"] == "passed"
        assert m["music"]["chart_events_unchanged"] and m["music"]["hold_end_alignment_exact"]
        assert m["music"]["maximum_anchor_onset_error_ms"] == 0
        assert not m["music"]["errors"] and not m["music"]["backbone"]["missing"]
        assert m["isolated_attack"]["silent_voices"] == 0 and m["isolated_attack"]["passed_finite"]
        assert m["midi"]["melodic_events_preserved"]
    diagnostics = [d for row in rows for d in row["bar_diagnostics"]]
    notes = sum(row["notes"] for row in rows)
    bars = sum(row["bars"] for row in music["reports"])
    assert notes == music["total_chart_notes"] and bars == music["total_generated_bars"] == 1088
    means = {str(level): statistics.mean(row["note_rate_hz"] for row in rows[:9]
                                        if row["config"]["difficulty"] == level) for level in (1, 5, 10)}
    assert means == chart["mean_note_rate_hz_by_difficulty"]
    assert means["1"] < means["5"] < means["10"]
    assert music["preview_audio"]["clipped_pcm_samples"] == music["preview_audio"]["truncated_voice_samples"] == 0
    quantities = {
        "chart_notes": notes, "bars": bars,
        "requested_chart_notes": sum(d["requested_notes"] for d in diagnostics),
        "mean_raw_invalid_probability_percent": 100 * statistics.mean(d["mean_raw_invalid_probability"] for d in diagnostics),
        "note_rate_hz_by_difficulty": means,
        "background_events": music["total_background_events"],
        "maximum_batch_seconds": max(row["maximum_eight_bar_seconds"] for row in music["reports"]),
        "maximum_generation_to_playback_ratio": max(b["combined_seconds"] / b["playback_seconds"] for row in music["reports"] for b in row["batches"]),
        "longest_stream_seconds": max(row["duration_seconds"] for row in music["reports"]),
        "isolated_voices": sum(row["isolated_attack"]["measured_voices"] for row in music["reports"]),
        "maximum_isolated_attack_ms": max(v["attack_delay_ms"] for row in music["reports"] for v in row["isolated_attack"]["rows"]),
        "probe_observed_loss": probe["metrics"]["loss"],
        "probe_zeroed_loss": probe["zero_chart_metrics"]["loss"],
        "guided_primary_summary": guided["primary_summary"],
    }
    assert probe["checkpoint_sha256"] == protocol["checkpoints"]["music"]["sha256"] and probe["split"] == "val"
    assert guided["primary_seed_count"] == 3 and len(guided["conditions"]) == 4
    assert sorted(row["config"]["seed"] for row in guided["conditions"] if row["primary_comparison"]) == [67, 114514, 1919810]
    assert guided["checkpoint_sha256"] == {key: value["sha256"] for key, value in protocol["checkpoints"].items()}
    primary = [row for row in guided["conditions"] if row["primary_comparison"]]
    for row in guided["conditions"]:
        assert row["matched_chart_and_style"] and row["passed"]
        for arm in row["arms"].values():
            assert arm["passed"] and arm["music_audit"]["chart_events_unchanged"]
            assert arm["music_audit"]["maximum_anchor_onset_error_ms"] == 0
            assert arm["music_audit"]["hold_end_alignment_exact"]
    for metric, arms in guided["primary_summary"].items():
        for arm, recorded in arms.items():
            if arm == "paired_learned_minus_rules":
                values = [r["arms"]["learned"]["metrics"][metric] - r["arms"]["rules_only"]["metrics"][metric]
                          for r in primary if all(r["arms"][a]["metrics"][metric] is not None for a in ("learned", "rules_only"))]
            else:
                values = [r["arms"][arm]["metrics"][metric] for r in primary if r["arms"][arm]["metrics"][metric] is not None]
            assert recorded["n"] == len(values)
            if values:
                assert math.isclose(recorded["mean"], statistics.mean(values), abs_tol=1e-12)
            if len(values) > 1:
                assert math.isclose(recorded["sample_standard_deviation"], statistics.stdev(values), abs_tol=1e-12)
    quantities["guided_chart_notes"] = sum(row["chart_audit"]["notes"] for row in guided["conditions"])
    result = {"passed": True, "checked_at_utc": datetime.now(timezone.utc).isoformat(),
              "source_sha256": {name: sha(folder / name) for name in ("protocol.json", "chart.json", "music.json", "guided.json", "probe.json")},
              "manuscript_quantities": quantities,
              "scope": "Independent count, identity and arithmetic checks of recorded generation audits. No new generation or perceptual judgments."}
    if args.output:
        if args.output.exists():
            raise FileExistsError(args.output)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
