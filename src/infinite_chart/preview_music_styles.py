"""Render all loop music styles and their drums on one frozen generated chart."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, replace
import hashlib
import html
import json
from pathlib import Path
import time

from .core import Config, audit_bars
from .export import render_wav, write_midi, write_osu
from .learned import build_generator_factory
from .learned_music import LearnedArranger, LearnedMusicPolicy
from .music import DRUM_PITCHES
from .music_styles import STYLE_PLANS
from .music_validation import chart_fingerprint, music_stream_audit
from .server import load_profile


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def drum_statistics(bars: list[dict]) -> dict:
    results = {}
    for section in ("intro", "buildup", "chorus", "outro"):
        selected = [bar for bar in bars if bar["section"] == section]
        events = [event for bar in selected for event in bar["music"] if event["role"] in DRUM_PITCHES]
        guided = any("drum_prominent" in event for event in events)
        prominent = sum(bool(event.get("drum_prominent")) for event in events) if guided else None
        results[section] = {
            "bars": len(selected), "percussion_events": len(events),
            "role_counts": dict(Counter(event["role"] for event in events)),
            "prominent_events": prominent,
            "prominent_events_per_bar": prominent / len(selected) if guided and selected else None,
            "support_events": len(events) - prominent if guided else None,
            "mean_effective_velocity": (sum(event["velocity"] * event.get("drum_gain", 1.) for event in events) / len(events)
                                        if events else None),
        }
    return results


def comparison_html(report: dict) -> str:
    seconds = report["config"]["bars_per_section"] * report["config"]["beats_per_bar"] * 60 / report["config"]["bpm"]
    jumps = "".join(f'<button type="button" data-seek="{index * seconds:.6f}">{name} {index * seconds:.1f}s</button>'
                    for index, name in enumerate(("Intro", "Buildup", "Chorus", "Outro")))
    cards = []
    for row in report["previews"]:
        source = row["files"]
        columns = []
        for key, label in (("full_mix", "Full music"), ("drums_only", "Drums only")):
            path = html.escape(source[key], quote=True)
            columns.append(f'<div><h3>{label}</h3><audio controls preload="metadata" src="{path}" aria-label="{html.escape(row["name"])} {label.lower()}"></audio><p><a href="{path}" download>Download WAV</a></p></div>')
        description = ("Previous phrase-guided decoding, before section drum patterns and the new style plans."
                       if row["id"] == "baseline" else STYLE_PLANS[row["id"]]["groove_family"] + ".")
        cards.append(f'<section><h2>{html.escape(row["name"])}</h2><p>{html.escape(description)}</p>'
                     f'<div class="players">{"".join(columns)}</div><p class="detail"><a href="{html.escape(source["midi"], quote=True)}">MIDI</a> · '
                     f'<a href="{html.escape(source["session"], quote=True)}">Event JSON</a> · Chart unchanged and timing checks passed</p></section>')
    return '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Loop music styles and section drums</title><style>
body{margin:0;background:#101720;color:#e4edf2;font:16px/1.6 system-ui,sans-serif}main{max-width:1080px;margin:auto;padding:32px 24px}
h1{font-size:30px;line-height:1.25}h2{font-size:22px;margin:0 0 8px}h3{font-size:15px;margin:12px 0}p{color:#bacbd7}a{color:#94ddbd}
section{background:#17212e;border:1px solid #344759;border-radius:12px;padding:20px;margin:22px 0}.players{display:grid;grid-template-columns:1fr 1fr;gap:24px}
audio{width:100%;min-width:0}.detail{font-size:13px}.jumps{display:flex;flex-wrap:wrap;gap:8px;margin:16px 0}button{background:#293e51;color:#e4edf2;border:1px solid #516d83;border-radius:6px;padding:8px 12px;cursor:pointer}
label{display:block;margin:14px 0}input{margin-right:8px}.intro{max-width:920px}@media(max-width:650px){main{padding:20px 12px}.players{grid-template-columns:1fr}}
</style></head><body><main><h1>Loop music styles and section drums</h1>
<p class="intro">All versions use one identical chart and the same frozen checkpoints, generation seed and tempo. Each new version selects its loop music style first, then uses the corresponding instrument palette, drum sounds and groove. The sound kits are original procedural synthesis.</p>
''' + f'<p class="intro">Seed {report["config"]["seed"]} · {report["bars"]} bars · {report["config"]["bpm"]:g} BPM · Difficulty {report["config"]["difficulty"]:g}. These previews use {report["config"]["bars_per_section"]}-bar sections for a shorter comparison. The player keeps its 16-bar sections.</p>' + '''
<p class="intro">Compare the sparse intro, developing buildup, fuller chorus and thinning outro. Quiet supporting percussion retains chart-linked events outside the prominent groove. Drums-only audio uses the same events and gain as the full mix.</p>
<label><input type="checkbox" id="sync" checked>Keep the same playback position when switching styles or between full music and drums</label>
<div class="jumps" aria-label="Jump every player to a section">''' + jumps + '''</div>''' + "".join(cards) + '''
<p>All WAVs use the same offline renderer and fixed soft limiter. They are not independently loudness-normalized. MIDI retains timing and scaled drum velocity, while custom kit timbres are specific to WAV and browser playback.</p>
<p><a href="report.json">Generation, alignment and integrity report</a></p></main><script>
const players=Array.from(document.querySelectorAll('audio'));
let previous=null;
players.forEach(player=>player.addEventListener('play',()=>{
  if(previous&&previous!==player&&document.getElementById('sync').checked)player.currentTime=previous.currentTime;
  players.forEach(other=>{if(other!==player)other.pause();});previous=player;
}));
document.querySelectorAll('[data-seek]').forEach(button=>button.addEventListener('click',()=>{
  players.forEach(player=>{const seek=()=>{player.currentTime=Number(button.dataset.seek);};
    if(player.readyState>=1)seek();else player.addEventListener('loadedmetadata',seek,{once:true});});
}));
</script></body></html>'''


def generate(*, chart_checkpoint: Path, music_checkpoint: Path, output: Path,
             seed: int = 20261211, bpm: float = 150, difficulty: float = 5,
             bars_per_section: int = 8, sample_rate: int = 24000,
             profile_path: Path | None = None, cpu_threads: int = 2) -> dict:
    if not 1 <= bars_per_section <= 32:
        raise ValueError("Preview sections must contain one to 32 bars")
    config = Config(seed=seed, bpm=bpm, difficulty=difficulty, bars_per_section=bars_per_section,
                    hold_mode="rice_hybrid", game_mode="normal", music_style="auto")
    count = config.bars_per_loop
    model_paths = {"chart": chart_checkpoint, "music": music_checkpoint}
    model_hashes = {name: file_digest(path) for name, path in model_paths.items()}
    chart_factory = build_generator_factory(chart_checkpoint, cpu_threads=cpu_threads)
    music_policy = LearnedMusicPolicy(music_checkpoint)
    if not chart_factory.policy.is_trained or not music_policy.is_trained:
        raise ValueError("The style comparison requires trained frozen chart and music models")
    profile = load_profile(profile_path)
    profile_hash = digest(profile)
    source = chart_factory(config, profile).next_bars(count)
    expected = chart_fingerprint(source)
    source_hash = digest(source)
    chart_check = audit_bars(source, config)
    if chart_check["status"] != "passed":
        raise RuntimeError("The shared preview chart failed structural validation")
    output.mkdir(parents=True, exist_ok=True)
    save(output / "chart.json", {"config": asdict(config), "bars": source})
    previews = []
    conditions = [("baseline", "Previous phrase-guided version", "phrase_guided_v1", "auto")]
    conditions += [(key, plan["name"], "phrase_guided", key) for key, plan in STYLE_PLANS.items()]
    for identity, name, policy_name, selected_style in conditions:
        folder = output / identity
        folder.mkdir(exist_ok=True)
        active_config = replace(config, music_style=selected_style)
        arranger = LearnedArranger(active_config, music_policy, arrangement_policy=policy_name)
        start = time.perf_counter()
        arranged = [arranger.arrange_bar(bar) for bar in deepcopy(source)]
        generation_seconds = time.perf_counter() - start
        source_projection = [{key: bar[key] for key in original} for bar, original in zip(arranged, source)]
        unchanged = digest(source_projection) == source_hash and digest(source) == source_hash
        audit = music_stream_audit(arranged, active_config, expected)
        if not unchanged or not audit["passed"]:
            raise RuntimeError(f"Chart or music alignment failed for {identity}: {audit}")
        drums = [{**bar, "music": [event for event in bar["music"] if event["role"] in DRUM_PITCHES]} for bar in arranged]
        full_audio = render_wav(folder / "full_mix.wav", arranged, active_config, sample_rate)
        drum_audio = render_wav(folder / "drums_only.wav", drums, active_config, sample_rate)
        midi = write_midi(folder / "arrangement.mid", arranged, active_config)
        write_osu(folder / "chart.osu", arranged, active_config, audio_filename="full_mix.wav")
        save(folder / "session.json", {"config": asdict(active_config), "provenance": arranger.provenance, "bars": arranged})
        files = {key: str((folder / filename).relative_to(output)).replace("\\", "/")
                 for key, filename in (("full_mix", "full_mix.wav"), ("drums_only", "drums_only.wav"),
                                       ("midi", "arrangement.mid"), ("session", "session.json"), ("chart", "chart.osu"))}
        audio_passed = all(report["clipped_pcm_samples"] == 0 and report["truncated_voice_samples"] == 0
                           for report in (full_audio, drum_audio))
        row = {"id": identity, "name": name, "arrangement_policy": policy_name, "config": asdict(active_config),
               "provenance": deepcopy(arranger.provenance), "chart_unchanged": unchanged,
               "chart_sha256": digest(source_projection), "chart_events_sha256": digest(chart_fingerprint(arranged)),
               "music_audit": audit, "generation_seconds": generation_seconds,
               "full_mix_audio": full_audio, "drums_only_audio": drum_audio, "midi": midi,
               "section_drums": drum_statistics(arranged), "files": files,
               "file_sha256": {key: file_digest(output / path) for key, path in files.items()},
               "passed": unchanged and audit["passed"] and audio_passed and midi["melodic_events_preserved"]}
        previews.append(row)
        print(json.dumps({"style": identity, "passed": row["passed"], "chart_notes": audit["backbone"]["chart_notes"],
                          "generation_seconds": round(generation_seconds, 3)}), flush=True)
    hashes_unchanged = all(file_digest(model_paths[name]) == value for name, value in model_hashes.items())
    profile_unchanged = digest(load_profile(profile_path)) == profile_hash
    source_names = ("preview_music_styles.py", "music_styles.py", "drum_patterns.py", "drum_synthesis.py",
                    "arrangement_policy.py", "learned_music.py", "core.py", "learned.py", "export.py")
    report = {"format_version": 1, "config": asdict(config), "bars": count, "duration_seconds": count * config.seconds_per_bar,
              "preview_section_length_note": "These previews use eight-bar sections by default. The player retains sixteen-bar sections.",
              "shared_source_chart_sha256": source_hash, "shared_chart_events_sha256": digest(expected), "chart_audit": chart_check,
              "checkpoint_sha256": model_hashes, "checkpoint_hashes_unchanged": hashes_unchanged,
              "profile_sha256": profile_hash, "profile_unchanged": profile_unchanged,
              "training_or_transcription_caches_read": False, "training_or_transcription_caches_modified": False,
              "source_sha256": {name: file_digest(Path(__file__).with_name(name)) for name in source_names},
              "web_drum_synthesis_sha256": file_digest(Path(__file__).resolve().parents[2] / "web/drum-synth.js"),
              "previews": previews,
              "identical_exported_charts": len({row["file_sha256"]["chart"] for row in previews}) == 1,
              "comparison_design": "The chart is sampled once. Each arranger receives an identical copy, seed and frozen weights. Style plans and decoding can consume random samples differently.",
              "audio_scope": "Original procedural kit synthesis with fixed renderer gain and soft limiter. Full mixes and drum-only files are not independently loudness-normalized. Kit samples agree between Python and JavaScript, while pitched synthesizers differ.",
              "interpretation": "These examples demonstrate the implemented style and section controls. Alignment and structural diagnostics do not establish musical enjoyment.",
              "passed": hashes_unchanged and profile_unchanged and all(row["passed"] for row in previews)}
    report["passed"] = report["passed"] and report["identical_exported_charts"]
    save(output / "report.json", report)
    (output / "index.html").write_text(comparison_html(report), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chart-checkpoint", type=Path, required=True)
    parser.add_argument("--music-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--bpm", type=float, default=150)
    parser.add_argument("--difficulty", type=float, default=5)
    parser.add_argument("--bars-per-section", type=int, default=8)
    parser.add_argument("--sample-rate", type=int, default=24000)
    parser.add_argument("--profile-path", type=Path)
    parser.add_argument("--cpu-threads", type=int, default=2)
    args = parser.parse_args()
    report = generate(**vars(args))
    print(json.dumps({"passed": report["passed"], "previews": len(report["previews"]), "output": str(args.output.resolve())}), flush=True)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
