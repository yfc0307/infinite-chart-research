"""Portable MIDI, osu!mania and deterministic synthesized-audio exports."""
from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

import numpy as np

from .music import DRUM_PITCHES, stable_int


def _vlq(value: int) -> bytes:
    if value < 0:
        raise ValueError("MIDI delta cannot be negative")
    result = [value & 127]
    while value > 127:
        value >>= 7
        result.insert(0, 128 | (value & 127))
    return bytes(result)


def write_midi(path: Path, bars: list[dict], config) -> dict:
    """Preserve melodic events using independent MIDI voices when pitches overlap.

    Standard MIDI has one percussion channel. Simultaneous equal drum pitches
    share one trigger, and overlapping equal drum pitches are retriggered. These
    percussion-only changes are counted in the returned report.
    """
    tempo = round(60_000_000 / config.bpm)
    tracks = []
    events = [e for b in bars for e in b["music"]]
    end_tick = max([b["end_tick"] for b in bars] + [e["end_tick"] for e in events] + [0])
    meta = [(0, 0, b"\xff\x51\x03" + tempo.to_bytes(3, "big")),
            (0, 1, b"\xff\x58\x04\x04\x02\x18\x08")]
    chart_notes = {n["id"]: n for b in bars for n in b.get("notes", [])}
    melodic_channels = tuple(c for c in range(16) if c != 9)
    active = {c: [] for c in melodic_channels}
    programs = {c: None for c in melodic_channels}
    messages_by_channel = {}
    melodic_events = [e for e in events if e["role"] not in DRUM_PITCHES]
    for event in sorted(melodic_events, key=lambda e: (e["tick"], not e.get("backbone", False),
                                                      e["role"], e["pitch"], e.get("chart_note_id", ""))):
        tick, end, pitch = event["tick"], event["end_tick"], event["pitch"]
        if tick < 0 or end <= tick:
            raise ValueError("MIDI events require a nonnegative onset and a positive duration")
        note = chart_notes.get(event.get("chart_note_id"), {})
        lane = note.get("lane", 0)
        if event.get("backbone"):
            if lane not in range(4):
                raise ValueError("Backbone lane must identify one of the four chart lanes")
            preferred = lane if event["role"] == "bass" else 4 + lane
        else:
            preferred = {"bass": 8, "pad": 10, "arp": 11}.get(event["role"], 12)
        if preferred not in melodic_channels:
            raise ValueError("Backbone lane must identify one of the four chart lanes")
        for channel in melodic_channels:
            active[channel] = [a for a in active[channel] if a["end_tick"] > tick]
        candidates = (preferred,) + tuple(c for c in melodic_channels if c != preferred)
        channel = next((c for c in candidates
                        if all(a["pitch"] != pitch and a["program"] == event["program"]
                               for a in active[c])), None)
        if channel is None:
            raise ValueError(f"Lossless melodic MIDI export exceeds 15 channels at tick {tick}")
        messages = messages_by_channel.setdefault(channel, [])
        if programs[channel] != event["program"]:
            messages.append((tick, 1, bytes([0xC0 | channel, event["program"]])))
            programs[channel] = event["program"]
        messages.append((tick, 2, bytes([0x90 | channel, pitch, event["velocity"]])))
        messages.append((end, 0, bytes([0x80 | channel, pitch, 0])))
        active[channel].append(event)

    percussion = [e for e in events if e["role"] in DRUM_PITCHES]
    merged = {}
    kit_events = velocity_adjustments = velocity_clamps = 0
    rendered_kits = set()
    for event in percussion:
        if event["tick"] < 0 or event["end_tick"] <= event["tick"]:
            raise ValueError("MIDI events require a nonnegative onset and a positive duration")
        encoded_event = event
        if event.get("drum_style"):
            drum_gain = float(event.get("drum_gain", 1))
            if not math.isfinite(drum_gain) or not 0 < drum_gain <= 2:
                raise ValueError("Drum gain must be positive and no greater than two")
            scaled_velocity = round(event["velocity"] * drum_gain)
            encoded_velocity = max(1, min(127, scaled_velocity))
            kit_events += 1
            velocity_adjustments += int(encoded_velocity != event["velocity"])
            velocity_clamps += int(scaled_velocity != encoded_velocity)
            rendered_kits.add(event["drum_style"])
            encoded_event = {**event, "velocity": encoded_velocity}
        key = (event["tick"], event["pitch"])
        if key not in merged:
            merged[key] = dict(encoded_event)
        else:
            merged[key]["velocity"] = max(merged[key]["velocity"], encoded_event["velocity"])
            merged[key]["end_tick"] = max(merged[key]["end_tick"], event["end_tick"])
    percussion_shortened = 0
    next_onset = {}
    for event in sorted(merged.values(), key=lambda e: (e["tick"], e["pitch"]), reverse=True):
        tick, pitch, end = event["tick"], event["pitch"], event["end_tick"]
        encoded_end = min(end, next_onset.get(pitch, end))
        percussion_shortened += int(encoded_end != end)
        next_onset[pitch] = tick
        messages = messages_by_channel.setdefault(9, [])
        messages.append((tick, 2, bytes([0x99, pitch, event["velocity"]])))
        messages.append((encoded_end, 0, bytes([0x89, pitch, 0])))
    all_tracks = [meta]
    for channel, messages in sorted(messages_by_channel.items()):
        name = ("percussion" if channel == 9 else f"melodic voice {channel + 1}").encode("ascii")
        all_tracks.append([(0, -2, b"\xff\x03" + _vlq(len(name)) + name)] + messages)
    for messages in all_tracks:
        previous = 0
        payload = bytearray()
        for tick, priority, message in sorted(messages, key=lambda x: (x[0], x[1])):
            payload += _vlq(tick - previous) + message
            previous = tick
        payload += _vlq(max(0, end_tick - previous)) + b"\xff\x2f\x00"
        tracks.append(b"MTrk" + struct.pack(">I", len(payload)) + payload)
    path.write_bytes(b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), config.ticks_per_beat) + b"".join(tracks))
    actual_bpm = 60_000_000 / tempo
    return {"tracks": len(tracks), "tempo_microseconds_per_beat": tempo, "encoded_bpm": actual_bpm,
            "requested_bpm": config.bpm, "bpm_quantization_error": actual_bpm - config.bpm,
            "melodic_source_events": len(melodic_events),
            "melodic_backbone_events": sum(bool(e.get("backbone")) for e in melodic_events),
            "melodic_events_preserved": True,
            "melodic_preservation_scope": "Every symbolic melodic onset, pitch, velocity and duration is preserved",
            "channels_used_zero_based": sorted(messages_by_channel),
            "percussion_source_events": len(percussion), "percussion_encoded_events": len(merged),
            "percussion_simultaneous_events_merged": len(percussion) - len(merged),
            "percussion_note_durations_shortened": percussion_shortened,
            "percussion_kit_events": kit_events, "percussion_drum_styles": sorted(rendered_kits),
            "percussion_velocity_adjustments": velocity_adjustments,
            "percussion_velocity_clamps": velocity_clamps,
            "percussion_kit_policy": "Kit-event drum_gain is encoded into MIDI velocity, bounded to 1 through 127. "
                                     "Custom procedural kit timbres are available in WAV and browser playback. "
                                     "Standard MIDI uses the playback device's General MIDI percussion sounds.",
            "percussion_policy": "Channel 9 merges equal-pitch simultaneous triggers and ends an overlapping "
                                 "equal-pitch drum note at its next trigger. Distinct percussion onset times "
                                 "are preserved. JSON and WAV retain every source event."}


def write_osu(path: Path, bars: list[dict], config, audio_filename: str = "preview.wav") -> None:
    header = f"""osu file format v14

[General]
AudioFilename: {audio_filename}
PreviewTime: 0
Mode: 3

[Metadata]
Title:Infinite-Chart prototype
Artist:Infinite-Chart symbolic arrangement
Creator:Infinite-Chart
Version:Generated seed {config.seed}
Source:Infinite-Chart
Tags:generated research prototype 4k

[Difficulty]
HPDrainRate:5
CircleSize:4
OverallDifficulty:5
ApproachRate:5
SliderMultiplier:1.4
SliderTickRate:1

[TimingPoints]
0,{60000 / config.bpm:.10f},4,2,1,60,1,0

[HitObjects]
"""
    lines = []
    for bar in bars:
        for note in bar["notes"]:
            start = round(config.tick_to_seconds(note["tick"]) * 1000)
            end = round(config.tick_to_seconds(note["end_tick"]) * 1000)
            x = 64 + 128 * note["lane"]
            if end > start:
                lines.append(f"{x},192,{start},128,0,{end}:0:0:0:0:")
            else:
                lines.append(f"{x},192,{start},1,0,0:0:0:0:")
    path.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")


def _voice_duration(event: dict, config) -> tuple[float, float]:
    role = event["role"]
    if role in DRUM_PITCHES and event.get("drum_style"):
        from .drum_synthesis import drum_duration
        return drum_duration(event), 0
    duration = config.tick_to_seconds(event["end_tick"] - event["tick"])
    pitched_duration = duration if event.get("chart_hold") and event.get("backbone") else max(.06, duration)
    duration = {"kick": .30, "snare": .20, "hat": .075, "crash": .60, "accent": .32}.get(role, pitched_duration)
    release = .08 if role in ("pad", "bass", "lead", "arp") else 0
    return duration, release


def synth_voice(event: dict, config, sample_rate: int) -> np.ndarray:
    """Render one simple procedural voice. This is a prototype synthesizer."""
    role = event["role"]
    if role in DRUM_PITCHES and event.get("drum_style"):
        from .drum_synthesis import render_drum
        return render_drum(event, sample_rate)
    duration, release = _voice_duration(event, config)
    size = max(1, round((duration + release) * sample_rate))
    t = np.arange(size, dtype=np.float64) / sample_rate
    rng = np.random.default_rng(stable_int(f"{event['tick']}/{event['pitch']}/{role}"))
    if role == "kick":
        phase = 2 * np.pi * (48 * t + 72 * .035 * (1 - np.exp(-t / .035)))
        voice = np.sin(phase) * np.exp(-t / .07)
    elif role in ("snare", "hat", "crash", "accent"):
        noise = rng.uniform(-1, 1, size)
        noise = np.concatenate(([0.], np.diff(noise))) * .5
        decay = {"snare": .045, "hat": .018, "crash": .19, "accent": .09}[role]
        voice = noise * np.exp(-t / decay)
        if role == "snare":
            voice += .35 * np.sin(2 * np.pi * 185 * t) * np.exp(-t / .045)
    else:
        f = 440 * 2 ** ((event["pitch"] - 69) / 12)
        phase = 2 * np.pi * f * t
        program = event.get("program", 0)
        harmonic = .12 + .055 * (program % 5)
        voice = np.sin(phase) + harmonic * np.sin(2 * phase) + .08 * np.sin(3 * phase)
        attack = .06 if role == "pad" else .003
        envelope = np.minimum(1, t / attack)
        envelope *= np.minimum(1, np.maximum(0, (duration + release - t) / max(release, .001)))
        if role in ("lead", "arp"):
            envelope *= .45 + .55 * np.exp(-t / .18)
        voice *= envelope
    gain = {"kick": .45, "snare": .24, "hat": .18, "bass": .20,
            "lead": .17, "arp": .11, "pad": .075, "crash": .17, "accent": .20}.get(role, .15)
    return (voice * gain * event["velocity"] / 100).astype(np.float32)


def render_wav(path: Path, bars: list[dict], config, sample_rate: int = 24000) -> dict:
    """Accumulate events at absolute sample offsets, including tails across bar seams."""
    if not 8000 <= sample_rate <= 96000:
        raise ValueError("sample_rate must be between 8000 and 96000")
    final_tick = max([b["end_tick"] for b in bars] + [0])
    scheduled = []
    for bar in bars:
        for event in bar["music"]:
            start = config.tick_to_sample(event["tick"], sample_rate)
            if start < 0:
                raise ValueError("Event falls before the export origin")
            duration, release = _voice_duration(event, config)
            frames = max(1, round((duration + release) * sample_rate))
            scheduled.append((event, start, frames))
    latest_voice_end = max([start + frames for _, start, frames in scheduled] + [0])
    total = max(config.tick_to_sample(final_tick, sample_rate) + sample_rate, latest_voice_end)
    output = np.zeros(total, np.float32)
    max_error = 0.0
    count = 0
    for event, start, frames in scheduled:
        voice = synth_voice(event, config, sample_rate)
        if len(voice) != frames:
            raise RuntimeError("Voice length changed after export allocation")
        output[start:start+frames] += voice
        max_error = max(max_error, abs(start / sample_rate - config.tick_to_seconds(event["tick"])))
        count += 1
    peak = float(np.max(np.abs(output)))
    # A fixed soft limiter avoids a different gain per export window.
    limited = np.tanh(output)
    pcm = np.round(limited * 32700).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())
    return {"sample_rate": sample_rate, "seconds": total / sample_rate, "events": count,
            "pre_limiter_peak": peak, "output_peak": float(np.max(np.abs(limited))),
            "clipped_pcm_samples": int(np.count_nonzero(np.abs(pcm.astype(np.int32)) >= 32767)),
            "truncated_voice_samples": 0, "latest_voice_end_seconds": latest_voice_end / sample_rate,
            "maximum_scheduling_rounding_error_ms": max_error * 1000,
            "timing_scope": "Scheduling quantization, not detected or perceived attack accuracy",
            "renderer": "procedural additive and noise synthesizer"}

