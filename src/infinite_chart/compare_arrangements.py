"""Render paired arrangement previews from identical frozen-model charts."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
import hashlib
import html
import json
from pathlib import Path
import statistics
import time

from .core import Config, audit_bars
from .export import render_wav, write_midi, write_osu
from .learned import build_generator_factory
from .learned_music import LearnedArranger, LearnedMusicPolicy
from .music_validation import chart_fingerprint, music_stream_audit
from .server import load_profile
from .music_styles import MUSIC_STYLES
from .arrangement_policy import ARRANGEMENT_POLICIES


def _digest(value) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _source_projection(arranged: list[dict], source: list[dict]) -> list[dict]:
    """Compare every source bar field, including the plan and note attributes."""
    if len(arranged) != len(source):
        raise ValueError("Arrangement changed the number of chart bars")
    return [{key: candidate[key] for key in original} for candidate, original in zip(arranged, source)]


def _lead_positions(bar: dict) -> dict[int, int]:
    """Select the highest backbone lead pitch at each onset for one contour."""
    result = {}
    for event in bar.get("music", []):
        if event.get("backbone") and event["role"] == "lead":
            offset = event["tick"] - bar["start_tick"]
            result[offset] = max(event["pitch"], result.get(offset, -1))
    return result


def structural_diagnostics(bars: list[dict], config: Config) -> dict:
    """Describe output structure without treating it as a listening-quality score."""
    intervals, pitches = [], []
    previous_pitch = previous_palette = None
    for bar in bars:
        palette = (bar["loop"], _digest(bar["style"]))
        if palette != previous_palette:
            previous_pitch = None
        for _, pitch in sorted(_lead_positions(bar).items()):
            pitches.append(pitch)
            if previous_pitch is not None:
                intervals.append(abs(pitch - previous_pitch))
            previous_pitch = pitch
        previous_palette = palette

    compared = matched = available = bar_pairs = 0
    by_index = {bar["index"]: bar for bar in bars}
    for bar in bars:
        if bar["index"] % 4 not in (0, 1):
            continue
        other = by_index.get(bar["index"] + 2)
        if (other is None or other["loop"] != bar["loop"] or other["section"] != bar["section"]
                or other["style"] != bar["style"]):
            continue
        first, second = _lead_positions(bar), _lead_positions(other)
        common = first.keys() & second.keys()
        bar_pairs += 1
        available += len(first.keys() | second.keys())
        compared += len(common)
        matched += sum(first[position] % 12 == second[position] % 12 for position in common)

    background = [event for bar in bars for event in bar.get("music", []) if not event.get("backbone")]
    lead = {
        "onset_groups": len(pitches), "pitch_min": min(pitches) if pitches else None,
        "pitch_max": max(pitches) if pitches else None, "successive_intervals": len(intervals),
        "median_absolute_interval_semitones": statistics.median(intervals) if intervals else None,
        "mean_absolute_interval_semitones": statistics.mean(intervals) if intervals else None,
        "octave_or_larger_intervals": sum(interval >= 12 for interval in intervals),
        "octave_or_larger_fraction": sum(interval >= 12 for interval in intervals) / len(intervals) if intervals else None,
        "definition": "Highest backbone lead pitch at each onset, with consecutive intervals within the same loop palette",
    }
    recurrence = {
        "bar_pairs": bar_pairs, "positions_present_in_either_bar": available,
        "positions_present_in_both_bars": compared, "matching_pitch_classes": matched,
        "common_position_coverage": compared / available if available else None,
        "pitch_class_match_fraction": matched / compared if compared else None,
        "definition": "Compare bars 1 with 3 and 2 with 4 in each four-bar group within a section and palette, using the highest backbone lead pitch at shared onset positions",
        "interpretation": "Exact pitch-class recurrence is descriptive. Chord-relative motif variations can change pitch class, and repeated notes alone do not establish coherent phrasing.",
    }
    duration = len(bars) * config.seconds_per_bar
    return {
        "lead_contour": lead, "two_bar_recurrence": recurrence,
        "background_events": len(background), "background_events_per_second": len(background) / duration,
        "background_role_counts": dict(Counter(event["role"] for event in background)),
        "scope": "Structural diagnostics of these generated streams. They do not measure musical enjoyment or generalize to unseen seeds.",
    }


def _comparison_html(report: dict) -> str:
    cards = []
    for row in report["comparisons"]:
        seed = row["config"]["seed"]
        section_seconds = row["config"]["bars_per_section"] * row["config"]["beats_per_bar"] * 60 / row["config"]["bpm"]
        section_names = ("Intro", "Buildup", "Chorus", "Outro") if row["config"]["game_mode"] == "normal" else ("Intro", "Buildup", "Chorus")
        jumps = "".join(f'<button type="button" data-jump-seed="{seed}" data-seconds="{index * section_seconds:.6f}">{name} {int(index * section_seconds) // 60}:{int(index * section_seconds) % 60:02}</button>'
                        for index, name in enumerate(section_names) if index * section_seconds < row["duration_seconds"])
        columns = []
        policy_labels = {"model_only": "original decoding", "phrase_guided_v1": "phrase-guided v1", "phrase_guided": "loop-style arrangement"}
        for name in ("before", "after"):
            label = f"{name.title()} · {policy_labels[row['variants'][name]['arrangement_policy']]}"
            relative = row["variants"][name]["files"]["wav"]
            columns.append(f'''<div class="variant"><h3>{label}</h3>
<audio controls preload="metadata" data-pair="{seed}" src="{html.escape(relative, quote=True)}"></audio>
<p><a href="{html.escape(relative, quote=True)}" download>WAV</a> ·
<a href="{html.escape(row['variants'][name]['files']['midi'], quote=True)}" download>MIDI</a> ·
<a href="{html.escape(row['variants'][name]['files']['session'], quote=True)}">Events</a></p></div>''')
        cards.append(f'''<section><h2>Seed {seed}</h2><p>{row['bars']} bars · {row['duration_seconds']:.1f} seconds ·
{row['config']['bpm']:g} BPM · Difficulty {row['config']['difficulty']:g} · {html.escape(row['config']['game_mode'])}</p>
<div class="jumps" aria-label="Jump both versions to a section">{jumps}</div><div class="pair">{''.join(columns)}</div><p class="audit">Identical chart: {str(row['identical_source_chart']).lower()} ·
Exact chart-linked onsets and hold releases: {str(all(v['music_audit']['passed'] for v in row['variants'].values())).lower()}</p></section>''')
    return '''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Arrangement listening comparison</title><style>
body{font:16px/1.6 system-ui,sans-serif;background:#101720;color:#e5edf2;margin:0}main{max-width:1080px;margin:auto;padding:32px 24px}
h1{font-size:30px;line-height:1.25}h2{font-size:21px}h3{font-size:16px}p{color:#bbcad6}a{color:#91d8ba}
section{background:#17212e;border:1px solid #344455;border-radius:12px;padding:20px;margin:24px 0}.pair{display:grid;grid-template-columns:1fr 1fr;gap:24px}
audio{width:100%;min-width:0}.audit{font-size:13px}.intro{max-width:850px}label{display:block;margin:20px 0}input{margin-right:8px}
.jumps{display:flex;gap:8px;flex-wrap:wrap}button{background:#263749;color:#e5edf2;border:1px solid #4b6478;border-radius:6px;padding:7px 12px;cursor:pointer}button:hover{background:#344d62}
@media(max-width:650px){.pair{grid-template-columns:1fr}main{padding:20px 12px}}
</style></head><body><main><h1>Arrangement listening comparison</h1>
<p class="intro">Each pair uses the same generated chart, seed, frozen checkpoints and synthesizer. The after version applies explicit phrase and harmony rules during music decoding. No model retraining is involved.</p>
<p class="intro">Listen for a recognizable recurring melody, smoother pitch movement, a consistent groove and clear phrase endings. These previews use the offline prototype synthesizer. The browser player has a different renderer.</p>
<label><input type="checkbox" id="sync" checked>Continue at the same time when switching between the two versions of a seed</label>
''' + "".join(cards) + '''<p>Both versions use the same fixed renderer gain and soft limiter. Their loudness is not normalized independently. Changes in accompaniment can change perceived loudness.</p>
<p><a href="report.json">Alignment checks and structural diagnostics</a></p></main>
<script>
const players=Array.from(document.querySelectorAll('audio'));
let previous=null;
players.forEach(player=>player.addEventListener('play',()=>{
  if(previous&&previous!==player&&previous.dataset.pair===player.dataset.pair&&document.getElementById('sync').checked){
    const position=previous.currentTime;
    if(Number.isFinite(position))player.currentTime=position;
  }
  players.forEach(other=>{if(other!==player)other.pause();});
  previous=player;
}));
document.querySelectorAll('[data-jump-seed]').forEach(button=>button.addEventListener('click',()=>{
  players.filter(player=>player.dataset.pair===button.dataset.jumpSeed).forEach(player=>{
    const seek=()=>{player.currentTime=Number(button.dataset.seconds);};
    if(player.readyState>=1)seek();else player.addEventListener('loadedmetadata',seek,{once:true});
  });
}));
</script></body></html>'''


def compare(*, music_checkpoint: Path, chart_checkpoint: Path, output: Path,
            seeds: list[int] | tuple[int, ...] = (20261211, 114514, 1919810), bars: int = 64,
            bpm: float = 150, difficulty: float = 5, bars_per_section: int = 16,
            game_mode: str = "normal", hold_mode: str = "rice_hybrid", temperature: float = .9,
            sample_rate: int = 24000, cpu_threads: int = 2, profile_path: Path | None = None,
            music_style: str = "auto", before_policy: str = "model_only", after_policy: str = "phrase_guided") -> dict:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide at least one distinct seed")
    if not 8 <= bars <= 512:
        raise ValueError("Preview bars must be between 8 and 512")
    if before_policy not in ARRANGEMENT_POLICIES or after_policy not in ARRANGEMENT_POLICIES:
        raise ValueError("Unknown comparison arrangement policy")
    checkpoint_hashes = {"chart": _file_digest(chart_checkpoint), "music": _file_digest(music_checkpoint)}
    chart_factory = build_generator_factory(chart_checkpoint, cpu_threads=cpu_threads)
    policy = LearnedMusicPolicy(music_checkpoint)
    if not chart_factory.policy.is_trained or not policy.is_trained:
        raise ValueError("Paired previews require trained frozen chart and music checkpoints")
    profile = load_profile(profile_path)
    output.mkdir(parents=True, exist_ok=True)
    comparisons = []
    for seed in seeds:
        cfg = Config(seed=seed, bpm=bpm, difficulty=difficulty, bars_per_section=bars_per_section,
                     game_mode=game_mode, hold_mode=hold_mode, music_style=music_style)
        chart_generator = chart_factory(cfg, profile)
        source = chart_generator.next_bars(bars)
        fingerprint = chart_fingerprint(source)
        source_hash = _digest(source)
        chart_audit = audit_bars(source, cfg)
        if chart_audit["status"] != "passed":
            raise RuntimeError(f"Source chart failed structural checks for seed {seed}")
        seed_dir = output / f"seed{seed}"
        seed_dir.mkdir(exist_ok=True)
        _write_json(seed_dir / "chart.json", {"config": asdict(cfg), "bars": source})
        variants = {}
        for name, arrangement_policy in (("before", before_policy), ("after", after_policy)):
            directory = seed_dir / name
            directory.mkdir(exist_ok=True)
            arranger = LearnedArranger(cfg, policy, temperature=temperature, arrangement_policy=arrangement_policy)
            start = time.perf_counter()
            arranged = [arranger.arrange_bar(bar) for bar in deepcopy(source)]
            elapsed = time.perf_counter() - start
            source_view_hash = _digest(_source_projection(arranged, source))
            music_audit = music_stream_audit(arranged, cfg, fingerprint)
            if source_view_hash != source_hash or _digest(source) != source_hash or not music_audit["passed"]:
                raise RuntimeError(f"Chart/music preservation checks failed for seed {seed}, {name}: {music_audit}")
            audio_report = render_wav(directory / "preview.wav", arranged, cfg, sample_rate=sample_rate)
            midi_report = write_midi(directory / "arrangement.mid", arranged, cfg)
            write_osu(directory / "chart.osu", arranged, cfg)
            _write_json(directory / "session.json", {"config": asdict(cfg), "provenance": arranger.provenance, "bars": arranged})
            files = {key: str((directory / filename).relative_to(output)).replace("\\", "/")
                     for key, filename in (("wav", "preview.wav"), ("midi", "arrangement.mid"),
                                           ("session", "session.json"), ("osu", "chart.osu"))}
            variants[name] = {
                "arrangement_policy": arrangement_policy, "provenance": deepcopy(arranger.provenance),
                "chart_sha256": source_view_hash, "chart_events_sha256": _digest(chart_fingerprint(arranged)),
                "music_events_sha256": _digest([bar["music"] for bar in arranged]),
                "generation_seconds": elapsed, "music_audit": music_audit,
                "audio": audio_report, "midi": midi_report,
                "structure": structural_diagnostics(arranged, cfg), "files": files,
                "file_sha256": {key: _file_digest(output / relative) for key, relative in files.items()},
                "passed": music_audit["passed"] and audio_report["clipped_pcm_samples"] == 0
                          and audio_report["truncated_voice_samples"] == 0 and midi_report["melodic_events_preserved"],
            }
            print(json.dumps({"seed": seed, "variant": name, "bars": bars, "passed": variants[name]["passed"],
                              "generation_seconds": round(elapsed, 3), "wav": files["wav"]}), flush=True)
        row = {"config": asdict(cfg), "bars": bars, "duration_seconds": bars * cfg.seconds_per_bar,
               "chart_audit": chart_audit, "source_chart_sha256": source_hash,
               "source_chart_events_sha256": _digest(fingerprint),
               "source_chart_file": str((seed_dir / "chart.json").relative_to(output)).replace("\\", "/"),
               "identical_source_chart": all(variant["chart_sha256"] == source_hash for variant in variants.values()),
               "identical_osu_chart": variants["before"]["file_sha256"]["osu"] == variants["after"]["file_sha256"]["osu"],
               "variants": variants}
        row["passed"] = row["identical_source_chart"] and row["identical_osu_chart"] and all(v["passed"] for v in variants.values())
        comparisons.append(row)
    after_hashes = {"chart": _file_digest(chart_checkpoint), "music": _file_digest(music_checkpoint)}
    source_files = ("compare_arrangements.py", "learned_music.py", "arrangement_policy.py", "export.py",
                    "music_styles.py", "drum_patterns.py", "drum_synthesis.py", "core.py", "learned.py")
    result = {
        "format_version": 1, "checkpoint_sha256": checkpoint_hashes,
        "checkpoint_hashes_unchanged": checkpoint_hashes == after_hashes,
        "chart_checkpoint": str(chart_checkpoint.resolve()), "music_checkpoint": str(music_checkpoint.resolve()),
        "chart_generator": chart_factory.policy.provenance, "music_generator": policy.provenance,
        "source_sha256": {name: _file_digest(Path(__file__).with_name(name)) for name in source_files},
        "profile_sha256": _digest(profile), "temperature": temperature, "cpu_threads": cpu_threads,
        "sample_rate": sample_rate, "comparisons": comparisons,
        "passed": checkpoint_hashes == after_hashes and all(row["passed"] for row in comparisons),
        "comparison_design": "Charts are sampled once per seed and deep-copied into two session-local arrangers. Each starts with the same music RNG seed and frozen weights. Decoding policies can consume random samples differently.",
        "audio_comparison": "Identical offline synthesizer, fixed gain and soft limiter. No independent loudness normalization. Chart-linked symbolic timing is exact. Renderer attacks and output hardware are separate from symbolic alignment.",
        "scope": "Paired listening previews and structural verification. These examples do not establish preference or musical quality without listening evaluation.",
    }
    _write_json(output / "report.json", result)
    (output / "index.html").write_text(_comparison_html(result), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--music-checkpoint", type=Path, required=True)
    parser.add_argument("--chart-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261211, 114514, 1919810])
    parser.add_argument("--bars", type=int, default=64)
    parser.add_argument("--bpm", type=float, default=150)
    parser.add_argument("--difficulty", type=float, default=5)
    parser.add_argument("--bars-per-section", type=int, default=16)
    parser.add_argument("--game-mode", choices=("normal", "stamina"), default="normal")
    parser.add_argument("--hold-mode", choices=("rice", "rice_hybrid", "ln_hybrid"), default="rice_hybrid")
    parser.add_argument("--temperature", type=float, default=.9)
    parser.add_argument("--sample-rate", type=int, default=24000)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--profile-path", type=Path)
    parser.add_argument("--music-style", choices=MUSIC_STYLES, default="auto")
    parser.add_argument("--before-policy", choices=ARRANGEMENT_POLICIES, default="model_only")
    parser.add_argument("--after-policy", choices=ARRANGEMENT_POLICIES, default="phrase_guided")
    args = parser.parse_args()
    result = compare(**vars(args))
    print(json.dumps({"passed": result["passed"], "pairs": len(result["comparisons"]), "output": str(args.output.resolve())}), flush=True)
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
