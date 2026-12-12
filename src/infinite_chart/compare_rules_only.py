"""Compare learned and rules-only music within the same phrase-guided pipeline."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import html
import json
import math
from pathlib import Path
import statistics
import time

import torch

from .compare_arrangements import structural_diagnostics
from .core import Config, audit_bars
from .export import render_wav, write_midi, write_osu
from .learned import build_generator_factory
from .learned_music import LearnedArranger, LearnedMusicPolicy
from .music import DRUM_PITCHES
from .music_validation import chart_fingerprint, music_stream_audit
from .server import load_profile


PROTOCOL_VERSION = "matched_rules_only_music_v1"
RULES_POLICY_VERSION = "uniform_scores_fixed_optional_counts_v1"


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def _file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


class RulesOnlyPolicy:
    """Fixed score provider with no model object, weights or prediction calls."""

    context_steps = 128
    is_trained = False

    def __init__(self, config: Config):
        self.config = config
        self.steps = 0
        self.decode_calls = 0
        self.provenance = {
            "backend": "rules_only_music", "checkpoint_path": None, "checkpoint_sha256": None,
            "is_trained": False, "training_performed": False, "optimizer_steps": 0,
            "rules_policy_version": RULES_POLICY_VERSION,
            "prediction_scores": "Uniform zero logits for pitch, duration and instrument family. No music model is loaded or called by this policy.",
            "optional_count_rule": "One proposed event at phases 3 and 11 in chorus, zero elsewhere. Shared arrangement rules still supply their mandatory events and capacity limits.",
            "history_usage": "The shared arranger records accepted music. This fixed score provider does not read its musical content.",
            "context_steps": self.context_steps,
        }

    def section(self, step: int) -> str:
        bar_index = step // 16
        if self.config.game_mode == "stamina" and bar_index >= 2 * self.config.bars_per_section:
            return "chorus"
        return ("intro", "buildup", "chorus", "outro")[(bar_index // self.config.bars_per_section) % 4]

    def predict(self, records: list[dict]):
        phase = records[-1]["phase"]
        if phase != self.steps % 16:
            raise ValueError("Rules-only policy received a nonconsecutive metrical phase")
        proposed = int(self.section(self.steps) == "chorus" and phase in (3, 11))
        # At the declared temperature 0.9 these finite float32 logits produce an
        # exact point mass, without violating the shared sampler's finite check.
        count = torch.full((13,), -1000., dtype=torch.float32)
        count[proposed] = 1000.
        self.steps += 1
        return count, torch.zeros((1, 1, 1), dtype=torch.float32)

    def decode(self, hidden: torch.Tensor, count: int):
        if not 0 <= count <= 12:
            raise ValueError("Invalid accompaniment count")
        self.decode_calls += 1
        return {f"{prefix}_{attribute}": torch.zeros((slots, size), dtype=torch.float32)
                for prefix, slots in (("anchor", 4), ("background", 12))
                for attribute, size in (("pitch", 128), ("duration", 16), ("family", 17))}


class RulesOnlyArranger(LearnedArranger):
    """Use the shared constraints with truthful rules-only output provenance."""

    def __init__(self, config: Config, temperature: float = .9):
        policy = RulesOnlyPolicy(config)
        super().__init__(config, policy, temperature=temperature, arrangement_policy="phrase_guided")
        self.provenance.update({
            "backend": "rules_only_music", "learned_outputs": "None for the music component",
            "arrangement_policy_description": "The same phrase_guided_v2 harmony, motif, groove, style, dynamics and voice constraints with uniform attribute scores and fixed optional-count proposals.",
            "matched_shared_arranger": "LearnedArranger phrase_guided_v2", "music_model_calls": 0,
        })

    def arrange_bar(self, bar: dict) -> dict:
        result = super().arrange_bar(bar)
        result["music_diagnostics"] = {**result["music_diagnostics"], "backend": "rules_only_music",
                                        "rules_policy_version": RULES_POLICY_VERSION,
                                        "music_model_calls": 0}
        return result


class CountedLearnedPolicy(LearnedMusicPolicy):
    """Record actual inference calls without changing frozen model outputs."""

    def __init__(self, checkpoint: Path):
        super().__init__(checkpoint)
        self.predict_calls = 0
        self.decode_calls = 0

    def predict(self, records: list[dict]):
        self.predict_calls += 1
        return super().predict(records)

    def decode(self, hidden: torch.Tensor, count: int):
        self.decode_calls += 1
        return super().decode(hidden, count)


def _entropy(values: list[int]) -> float | None:
    if not values:
        return None
    counts = Counter(values)
    return -sum((count / len(values)) * math.log2(count / len(values)) for count in counts.values())


def diagnostics(bars: list[dict], config: Config) -> dict:
    shared = structural_diagnostics(bars, config)
    melodic = [event for bar in bars for event in bar["music"] if event["role"] not in DRUM_PITCHES]
    signatures = []
    for bar in bars:
        signatures.append(tuple(sorted((event["tick"] - bar["start_tick"], event["end_tick"] - event["tick"],
                                        event["role"], event["pitch"])
                                       for event in bar["music"] if event["role"] not in DRUM_PITCHES)))
    duration = len(bars) * config.seconds_per_bar
    shared["diversity"] = {
        "melodic_events": len(melodic), "melodic_events_per_second": len(melodic) / duration,
        "distinct_melodic_pitches": len({event["pitch"] for event in melodic}),
        "pitch_class_entropy_bits": _entropy([event["pitch"] % 12 for event in melodic]),
        "unique_melodic_bar_signatures": len(set(signatures)),
        "unique_melodic_bar_fraction": len(set(signatures)) / len(signatures),
        "definition": "Melodic event pitch-class entropy and exact per-bar signatures of relative onset, duration, role and pitch. These measures describe variety, not quality.",
    }
    shared["background_duration_mean_steps"] = statistics.mean(
        (event["end_tick"] - event["tick"]) / config.ticks_per_step
        for bar in bars for event in bar["music"] if not event["backbone"])
    return shared


def selected_metrics(values: dict) -> dict:
    return {
        "lead_median_interval_semitones": values["lead_contour"]["median_absolute_interval_semitones"],
        "lead_mean_interval_semitones": values["lead_contour"]["mean_absolute_interval_semitones"],
        "lead_octave_jump_fraction": values["lead_contour"]["octave_or_larger_fraction"],
        "two_bar_pitch_class_recurrence": values["two_bar_recurrence"]["pitch_class_match_fraction"],
        "background_events_per_second": values["background_events_per_second"],
        "background_duration_mean_steps": values["background_duration_mean_steps"],
        "melodic_events_per_second": values["diversity"]["melodic_events_per_second"],
        "distinct_melodic_pitches": values["diversity"]["distinct_melodic_pitches"],
        "pitch_class_entropy_bits": values["diversity"]["pitch_class_entropy_bits"],
        "unique_melodic_bar_fraction": values["diversity"]["unique_melodic_bar_fraction"],
    }


def summarize(rows: list[dict]) -> dict:
    primary = [row for row in rows if row["primary_comparison"]]
    result = {}
    names = tuple(primary[0]["arms"]["learned"]["metrics"])
    for name in names:
        result[name] = {}
        for arm in ("rules_only", "learned"):
            samples = [row["arms"][arm]["metrics"][name] for row in primary
                       if row["arms"][arm]["metrics"][name] is not None]
            result[name][arm] = {"n": len(samples), "mean": statistics.mean(samples) if samples else None,
                                 "sample_standard_deviation": statistics.stdev(samples) if len(samples) > 1 else None}
        deltas = [row["arms"]["learned"]["metrics"][name] - row["arms"]["rules_only"]["metrics"][name]
                  for row in primary if all(row["arms"][arm]["metrics"][name] is not None for arm in ("learned", "rules_only"))]
        result[name]["paired_learned_minus_rules"] = {"n": len(deltas), "mean": statistics.mean(deltas) if deltas else None,
                                                      "sample_standard_deviation": statistics.stdev(deltas) if len(deltas) > 1 else None}
    return result


def _html(report: dict) -> str:
    cards = []
    for row in report["conditions"]:
        seconds = row["config"]["bars_per_section"] * row["config"]["beats_per_bar"] * 60 / row["config"]["bpm"]
        sections = ("Intro", "Buildup", "Chorus", "Outro") if row["config"]["game_mode"] == "normal" else ("Intro", "Buildup", "Chorus")
        jumps = "".join(f'<button data-case="{row["id"]}" data-seconds="{index * seconds}">{name}</button>'
                        for index, name in enumerate(sections))
        players = []
        for arm, label in (("rules_only", "Rules-only music"), ("learned", "Frozen learned music")):
            path = html.escape(row["arms"][arm]["files"]["wav"], quote=True)
            players.append(f'<div><h3>{label}</h3><audio controls preload="metadata" data-case="{row["id"]}" src="{path}"></audio><p><a href="{path}">Download WAV</a></p></div>')
        label = f'Seed {row["config"]["seed"]} · {row["config"]["bpm"]:g} BPM · {row["config"]["game_mode"]}'
        cards.append(f'<section><h2>{label}</h2><p>{row["bars"]} bars · {"Primary comparison" if row["primary_comparison"] else "Boundary check"} · Same chart and fixed timing anchors</p><div class="jumps">{jumps}</div><div class="pair">{"".join(players)}</div></section>')
    return '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Rules-only and learned music comparison</title><style>
body{margin:0;background:#111923;color:#e4edf3;font:16px/1.6 system-ui,sans-serif}main{max-width:1080px;margin:auto;padding:30px 24px}h1{font-size:30px;line-height:1.25}h2{font-size:21px}h3{font-size:16px}p{color:#bccbd7}a{color:#92dcba}section{padding:20px;margin:22px 0;border:1px solid #344759;border-radius:12px;background:#182330}.pair{display:grid;grid-template-columns:1fr 1fr;gap:24px}audio{width:100%}.jumps{display:flex;gap:8px}button{color:#e4edf3;background:#2b4054;border:1px solid #547086;border-radius:6px;padding:8px 14px;cursor:pointer}@media(max-width:650px){.pair{grid-template-columns:1fr}main{padding:20px 12px}}
</style></head><body><main><h1>Rules-only and frozen learned music</h1><p>Both music arms use the same chart, seed, loop style, phrase guidance, drum groove, timing anchors and synthesizer. The rules-only music arm replaces every model-derived score with uniform attribute scores and a fixed metrical count rule. Chart generation uses the same frozen chart model in both arms.</p><p>The comparison protocol and source hashes were saved before generation. These previews have no listener ratings. Automatic measurements describe output structure and do not establish musical preference.</p><label><input type="checkbox" id="sync" checked>Keep the same playback position when switching the two arms</label>''' + "".join(cards) + '''<p><a href="protocol.json">Frozen comparison protocol</a> · <a href="report.json">Validation and descriptive measurements</a></p><p>WAVs use the same renderer gain and soft limiter with no independent loudness normalization.</p></main><script>
const players=Array.from(document.querySelectorAll('audio'));let previous=null;
players.forEach(player=>player.addEventListener('play',()=>{if(previous&&previous!==player&&previous.dataset.case===player.dataset.case&&document.getElementById('sync').checked)player.currentTime=previous.currentTime;players.forEach(other=>{if(other!==player)other.pause();});previous=player;}));
document.querySelectorAll('[data-seconds]').forEach(button=>button.addEventListener('click',()=>{players.filter(player=>player.dataset.case===button.dataset.case).forEach(player=>{const seek=()=>{player.currentTime=Number(button.dataset.seconds);};if(player.readyState>=1)seek();else player.addEventListener('loadedmetadata',seek,{once:true});});}));
</script></body></html>'''


def compare(*, chart_checkpoint: Path, music_checkpoint: Path, output: Path,
            seeds: tuple[int, ...] | list[int] = (20261211, 114514, 1919810), bars: int = 64,
            include_boundary: bool = True, sample_rate: int = 24000, cpu_threads: int = 2,
            profile_path: Path | None = None) -> dict:
    if len(seeds) != len(set(seeds)) or not seeds or bars < 64:
        raise ValueError("Use distinct seeds and at least one full 64-bar loop")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new output directory to preserve the frozen protocol and prior results")
    output.mkdir(parents=True, exist_ok=True)
    conditions = [{"id": f"seed{seed}", "primary_comparison": True, "bars": bars,
                   "config": asdict(Config(seed=seed, bpm=150, difficulty=5, bars_per_section=16,
                                           music_style="auto", game_mode="normal", hold_mode="rice_hybrid"))}
                  for seed in seeds]
    if include_boundary:
        conditions.append({"id": "stamina_boundary", "primary_comparison": False, "bars": 64,
                           "config": asdict(Config(seed=114514, bpm=280, difficulty=10, bars_per_section=16,
                                                   music_style="auto", game_mode="stamina", hold_mode="ln_hybrid"))})
    source_names = ("compare_rules_only.py", "compare_arrangements.py", "learned_music.py", "arrangement_policy.py",
                    "music_styles.py", "drum_patterns.py", "drum_synthesis.py", "core.py", "learned.py", "export.py")
    source_hashes = {name: _file_digest(Path(__file__).with_name(name)) for name in source_names}
    checkpoint_hashes = {"chart": _file_digest(chart_checkpoint), "music": _file_digest(music_checkpoint)}
    profile = load_profile(profile_path)
    profile_hash = _digest(profile)
    protocol = {
        "protocol_version": PROTOCOL_VERSION, "written_before_generation_utc": datetime.now(timezone.utc).isoformat(),
        "conditions": conditions, "arrangement_policy": "phrase_guided", "arrangement_policy_version": "phrase_guided_v2",
        "temperature": .9, "rules_only_version": RULES_POLICY_VERSION,
        "arms": {"learned": "Frozen music model scores passed through phrase_guided_v2",
                 "rules_only": "Zero attribute logits and fixed count proposals passed through the identical phrase_guided_v2 implementation"},
        "rules_only_count": "One proposed event at chorus phases 3 and 11, zero at every other phase. Mandatory groove, harmony and melody events are supplied identically by the shared arranger.",
        "shared_controls": ["One generated source chart per condition", "Seed", "Chart roles and velocities", "Style plan",
                            "Harmony and motif rules", "Drum patterns and timbres", "Voice and duplicate constraints", "Renderer and gain"],
        "metrics": ["backbone lead interval distribution", "two-bar pitch-class recurrence at shared lead positions",
                    "background onset density and duration", "melodic pitch diversity and pitch-class entropy", "exact melodic bar-signature diversity"],
        "aggregation": "Primary three-seed condition means and sample standard deviations, plus paired learned-minus-rules differences. Boundary conditions are excluded. No inferential significance test or quality ranking is performed.",
        "checkpoint_sha256": checkpoint_hashes, "source_sha256": source_hashes, "profile_sha256": profile_hash,
        "sample_rate": sample_rate, "cpu_threads": cpu_threads, "human_evaluation_performed": False,
        "interpretation": "Complete music-decoding pipeline comparison with a shared frozen chart generator. It does not isolate pitch alone, because model-derived duration and optional-count scores are also removed.",
    }
    _save(output / "protocol.json", protocol)
    protocol_hash = _file_digest(output / "protocol.json")
    chart_factory = build_generator_factory(chart_checkpoint, cpu_threads=cpu_threads)
    learned_policy = CountedLearnedPolicy(music_checkpoint)
    if not chart_factory.policy.is_trained or not learned_policy.is_trained:
        raise ValueError("This comparison requires the trained frozen reference models")
    results = []
    for condition in conditions:
        config = Config(**condition["config"])
        source = chart_factory(config, profile).next_bars(condition["bars"])
        source_hash, fingerprint = _digest(source), chart_fingerprint(source)
        chart_check = audit_bars(source, config)
        if chart_check["status"] != "passed":
            raise RuntimeError("Source chart failed its structural audit")
        folder = output / condition["id"]
        folder.mkdir()
        _save(folder / "chart.json", {"config": asdict(config), "bars": source})
        arms = {}
        for name in ("rules_only", "learned"):
            model_predict_before, model_decode_before = learned_policy.predict_calls, learned_policy.decode_calls
            arranger = RulesOnlyArranger(config) if name == "rules_only" else LearnedArranger(config, learned_policy, arrangement_policy="phrase_guided")
            start = time.perf_counter()
            arranged = [arranger.arrange_bar(bar) for bar in deepcopy(source)]
            elapsed = time.perf_counter() - start
            source_projection = [{key: candidate[key] for key in original} for candidate, original in zip(arranged, source)]
            unchanged = _digest(source_projection) == source_hash and _digest(source) == source_hash
            audit = music_stream_audit(arranged, config, fingerprint)
            if not unchanged or not audit["passed"]:
                raise RuntimeError(f"Matched timing audit failed: {condition['id']}/{name}")
            arm_dir = folder / name
            arm_dir.mkdir()
            audio = render_wav(arm_dir / "preview.wav", arranged, config, sample_rate)
            midi = write_midi(arm_dir / "arrangement.mid", arranged, config)
            write_osu(arm_dir / "chart.osu", arranged, config)
            _save(arm_dir / "session.json", {"config": asdict(config), "provenance": arranger.provenance, "bars": arranged})
            structure = diagnostics(arranged, config)
            files = {key: str((arm_dir / filename).relative_to(output)).replace("\\", "/")
                     for key, filename in (("wav", "preview.wav"), ("midi", "arrangement.mid"), ("chart", "chart.osu"), ("session", "session.json"))}
            model_predict_calls = learned_policy.predict_calls - model_predict_before
            model_decode_calls = learned_policy.decode_calls - model_decode_before
            calls_valid = ((model_predict_calls == model_decode_calls == 0) if name == "rules_only"
                           else model_predict_calls == model_decode_calls == condition["bars"] * 16)
            arms[name] = {"provenance": deepcopy(arranger.provenance), "music_policy_is_trained": arranger.is_trained,
                          "music_training_performed_during_comparison": False,
                          "source_chart_sha256": _digest(source_projection), "chart_events_sha256": _digest(chart_fingerprint(arranged)),
                          "music_events_sha256": _digest([bar["music"] for bar in arranged]),
                          "music_plan_sha256": _digest([bar["music_plan"] for bar in arranged]),
                          "music_audit": audit, "generation_seconds": elapsed, "audio": audio, "midi": midi,
                          "structure": structure, "metrics": selected_metrics(structure), "files": files,
                          "file_sha256": {key: _file_digest(output / relative) for key, relative in files.items()},
                          "music_model_predict_calls": model_predict_calls, "music_model_decode_calls": model_decode_calls,
                          "rules_provider_calls": arranger.policy.steps if name == "rules_only" else 0,
                          "passed": audit["passed"] and unchanged and calls_valid and audio["clipped_pcm_samples"] == 0
                                    and audio["truncated_voice_samples"] == 0 and midi["melodic_events_preserved"]}
            print(json.dumps({"condition": condition["id"], "arm": name, "passed": arms[name]["passed"],
                              "generation_seconds": round(elapsed, 3)}), flush=True)
        paired = (arms["learned"]["source_chart_sha256"] == arms["rules_only"]["source_chart_sha256"]
                  and arms["learned"]["file_sha256"]["chart"] == arms["rules_only"]["file_sha256"]["chart"]
                  and arms["learned"]["music_plan_sha256"] == arms["rules_only"]["music_plan_sha256"])
        result = {**condition, "source_chart_sha256": source_hash, "chart_audit": chart_check,
                  "matched_chart_and_style": paired, "arms": arms,
                  "passed": paired and all(arm["passed"] for arm in arms.values())}
        _save(folder / "report.json", result)
        results.append(result)
    unchanged_weights = checkpoint_hashes == {"chart": _file_digest(chart_checkpoint), "music": _file_digest(music_checkpoint)}
    unchanged_sources = source_hashes == {name: _file_digest(Path(__file__).with_name(name)) for name in source_names}
    unchanged_profile = profile_hash == _digest(load_profile(profile_path))
    report = {"protocol_version": PROTOCOL_VERSION, "protocol_sha256": protocol_hash,
              "protocol_unchanged": protocol_hash == _file_digest(output / "protocol.json"),
              "checkpoint_sha256": checkpoint_hashes, "checkpoints_unchanged": unchanged_weights,
              "source_sha256": source_hashes, "sources_unchanged": unchanged_sources,
              "profile_unchanged": unchanged_profile, "conditions": results,
              "primary_summary": summarize(results), "primary_seed_count": len(seeds),
              "human_evaluation_performed": False, "listening_quality_measured": False,
              "scope": "Automatic structural measurements under matched charts and shared arrangement rules. Differences cannot establish musical preference or generator superiority.",
              "passed": unchanged_weights and unchanged_sources and unchanged_profile and all(row["passed"] for row in results)}
    report["passed"] = report["passed"] and report["protocol_unchanged"]
    _save(output / "report.json", report)
    (output / "index.html").write_text(_html(report), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chart-checkpoint", type=Path, required=True)
    parser.add_argument("--music-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261211, 114514, 1919810])
    parser.add_argument("--bars", type=int, default=64)
    parser.add_argument("--skip-boundary", action="store_true")
    parser.add_argument("--sample-rate", type=int, default=24000)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--profile-path", type=Path)
    args = vars(parser.parse_args())
    args["include_boundary"] = not args.pop("skip_boundary")
    report = compare(**args)
    print(json.dumps({"passed": report["passed"], "conditions": len(report["conditions"]), "output": str(args["output"].resolve())}), flush=True)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
