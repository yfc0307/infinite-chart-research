# Phrase-guided music arrangement

The player uses `phrase_guided_v2` around the frozen music Transformer. The policy introduces recurring melodic figures, shared harmony and a metrical accompaniment. A [loop-level music style](music_styles.md) now selects the instrument palette, drum kit and section-dependent groove. The checkpoint is unchanged. These musical rules are explicit inference controls.

## Musical structure

An eight-bar progression follows zero-based scale degrees `0, 5, 3, 4, 0, 5, 4, 0`. Bass notes use roots and fifths, and sustained pads use chord tones. Lead sampling favors chord tones on strong beats, nearby pitches and a tonic ending in the final bar. Its register extends from 12 to 26 semitones above the palette's base key, subject to the scale.

The policy remembers a two-bar melodic figure by metrical position. It recalls the stored chord-relative degrees over later bars, with a response variation and a closing cadence. The memory persists across playback refills and resets when the loop palette changes. Chart-linked lead events and background melody share the same melodic history across lanes.

The background adds two sustained chord tones at a bar's start, bass on selected strong beats and a recurring melodic rhythm. Intro and outro use fewer melodic attacks. Buildup and chorus permit additional percussion on selected subdivisions, with a short fill at a phrase ending. The learned count prediction controls optional events. A procedural minimum supplies the harmonic and melodic structure when the model proposes too little accompaniment.

The model's pitch scores remain part of guided sampling. Large pitch movements receive a penalty, and extreme score differences are bounded before the musical preferences are applied. Durations use a restricted metrical set. Background lead velocity is stronger than the pad layer so the recurring figure remains audible. Background events are limited to six simultaneous voices, and a new background event cannot retrigger an identical voice that is still sounding. Background additions can be suppressed by these constraints.

## Timing and provenance

Every accepted chart note retains its identifier, lane, role, velocity and onset tick. A chart hold also fixes the corresponding music event's release tick. The policy changes melodic pitches and background accompaniment. All music remains on the same integer grid.

Guidance occurs before the accepted events enter the model's autoregressive history. Each session owns its motif memory, active-note ledger and random generator. Provenance records the decoding policy and its version separately from the checkpoint. Per-bar diagnostics count proposed, added, suppressed and accepted accompaniment events.

`model_only` preserves the original scale-constrained sampling. Historical training and generation results remain associated with that decoding policy. `phrase_guided_v1` preserves the first melodic arrangement policy and its original drum treatment. The library arranger and the `demo`, `validate` and `evaluate_music` commands retain their original `model_only` default. The interactive player defaults to `phrase_guided`.

## Run and compare

After installing the project, select either player policy:

```bash
python -m infinite_chart.cli serve --arrangement-policy phrase_guided
python -m infinite_chart.cli serve --arrangement-policy model_only
```

The standalone demo also accepts `python demo.py --arrangement-policy model_only`.

Generate paired listening previews:

```bash
python -m infinite_chart.compare_arrangements --chart-checkpoint artifacts/chart_training/deployed/chart_transformer_seed20261211_v2.pt --music-checkpoint artifacts/music_training/deployed/music_transformer_seed20261211.pt --output reproduced/arrangement_comparison --seeds 20261211 114514 1919810 --bars 64
```

Open `reproduced/arrangement_comparison/index.html`, or serve the comparison locally with audio seeking support:

```bash
python -m infinite_chart.preview_server --directory reproduced/arrangement_comparison --port 8767
```

Visit `http://127.0.0.1:8767`. Each seed has before and after WAV, MIDI and event JSON files. Section buttons seek both versions, and switching players can preserve the playback position.

Each chart is generated once and copied into both arrangers. Both versions start from the same seed and frozen checkpoints. Different policies can consume random draws differently. The audio uses the same offline synthesizer, fixed gain and soft limiter. The files are not independently loudness-normalized. Changes in accompaniment and dynamics can therefore change perceived loudness.

The comparison report records full-chart hashes, exported chart equality, checkpoint and source hashes, symbolic alignment, MIDI preservation, clipping checks and melodic-motion diagnostics. These checks establish reproducibility and structural properties. Listening is needed to assess phrasing and enjoyment. The browser synthesizer differs from the offline preview renderer.

## Recorded preview comparison

The initial three-seed comparison uses `phrase_guided_v1`, 64 bars at 150 BPM, difficulty 5 and Rice Hybrid. All pairs preserve their source charts and pass the symbolic alignment, MIDI preservation and clipping checks. No checkpoint weights were changed. Pass `--after-policy phrase_guided_v1` to reproduce this version with the comparison command.

| Seed | Median lead interval before / after | Octave-sized or larger transitions before / after |
|---|---:|---:|
| 20261211 | 9 / 3.5 semitones | 37 / 1 |
| 114514 | 7 / 5 semitones | 23 / 3 |
| 1919810 | 5 / 3 semitones | 19 / 3 |

These intervals use the highest chart-linked lead pitch at each onset and compare consecutive onsets within the same palette. The guided examples have fewer large pitch transitions under this diagnostic. The values describe these three previews and do not establish listening preference.

The [earlier policy validation report](../experiments/arrangement_policy_validation.json) preserves the recorded `phrase_guided_v1` checks. The [music style validation report](../experiments/drum_style_validation.json) documents the `phrase_guided_v2` update.
