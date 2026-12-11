# Loop music styles and drums

The player chooses a music style at the start of each loop. That plan selects the drum kit, groove family and bass, lead and pad programs before the frozen music model is decoded. **Auto** varies the style between loops using the session seed. Selecting a named style keeps it fixed throughout the session. Tempo stays at the player's selected value.

## Styles

| Style | Drum sound and groove direction |
|---|---|
| EDM | Punchy electronic kick, bright snare and dance-oriented kick variations |
| LoFi | Darker, softer drums and restrained hip-hop patterns |
| Metal | Short, pronounced kick attacks, a strong snare and denser kick patterns |
| House | Rounded electronic kick, clap-like snare texture, four-on-the-floor pulse and offbeat hats |
| Techno | Longer, more saturated kick and repeating pulse with hat variations |
| Drum & Bass | Tight kick and snare, bright hats and syncopated breakbeat patterns |
| Trap | Deeper, longer kick, sharp snare, half-time backbeat and hat variations |
| Acoustic rock | More tonal drum bodies and a steady acoustic-style backbeat |
| Jazz / Brushes | Soft kick, filtered brush-like snare texture and light cymbal accents |

The style palette draws on the electronic and acoustic kit families described by [Roland](https://www.roland.com/us/products/td-25/) and the electronic layering approaches in its [hybrid-drum guide](https://www.roland.com/global/promos/hybrid_drums/electronic/). [Ableton's Trap Drums description](https://www.ableton.com/en/packs/trap-drums/) also illustrates the distinct kick, snare and hi-hat treatment of that style. The implementation contains original procedural sounds. No audio from those products is bundled.

## Section development

The prominent drum pattern begins with a sparse kick-led intro. Later intro bars can add a small response. Buildup introduces a snare, then more kick and hat activity. Chorus uses the selected style's fuller groove and occasional phrase-ending fills. Outro progressively removes parts and reduces emphasis. Stamina keeps the chorus treatment after its initial intro and buildup.

Each style has several related groove templates. A deterministic phrase choice establishes repetition, and response bars and fills introduce variation. The eight positions in a simple example correspond to eighth notes in a four-beat bar. The implementation uses sixteen sixteenth-note positions for additional detail.

Every chart-linked event remains present at its original tick, and each hold retains its release tick. A chart percussion note outside the prominent pattern plays as a quieter supporting hit with positive gain. A coincident chart hit carries the main accent without adding a duplicate. The source chart's role, velocity, lane and timing fields remain unchanged.

Background voice limits and duplicate suppression still apply. A planned background drum can be suppressed when the same voice is occupied by a chart hold. Diagnostics therefore report planned prominent hits, realized prominent events and supporting chart drum events separately.

## Sound and timing

Each kit varies oscillator pitch, pitch decay, tonal body, noise filtering, transient strength, saturation and decay. Four deterministic variations avoid an identical sound on every hit. Browser playback caches generated one-shot buffers. The offline WAV renderer uses matching synthesis parameters and waveforms.

The kits are style-inspired synthesizers. They are not recordings of acoustic kits or commercial drum machines. All generated event onsets retain the existing straight metrical grid. Jazz and LoFi presets do not introduce swing or timing drift. MIDI exports preserve event timing and encode drum gain through percussion velocity, while the custom kit timbres are specific to the WAV and browser renderers.

## Use and reproduction

Choose **Music style** before starting a player session. Stop to change the selection. The active loop style appears with the current musical palette in Debug view.

`phrase_guided` now selects policy version `phrase_guided_v2`. The prior melodic arrangement is available as `phrase_guided_v1`, and `model_only` retains the original learned sampling. No checkpoint is retrained by changing the policy.

```bash
python -m infinite_chart.cli serve --arrangement-policy phrase_guided
python -m infinite_chart.cli demo --loops 1 --arrangement-policy phrase_guided --music-style house --output reproduced/house
python -m infinite_chart.cli serve --arrangement-policy phrase_guided_v1
```

The tests cover source-chart preservation, exact timing, accepted-history consistency, seeded variation, section development, synthesis parity between Python and JavaScript, bounded waveforms and legacy output preservation. These checks do not establish listening preference or genre authenticity.

Generate a listening showcase on one shared chart:

```bash
python -m infinite_chart.preview_music_styles --chart-checkpoint artifacts/chart_training/deployed/chart_transformer_seed20261211_v2.pt --music-checkpoint artifacts/music_training/deployed/music_transformer_seed20261211.pt --output reproduced/music_styles
python -m infinite_chart.preview_server --directory reproduced/music_styles --port 8768
```

The showcase contains the prior arrangement and all nine styles, with full mixes and isolated drum tracks. Its default 32-bar preview uses eight-bar sections. The player retains sixteen-bar sections. The page supports section jumps and switching tracks at the same playback position.

## Recorded validation

The runtime audit covers 432 bars across eleven conditions. It checks all nine named styles and Auto in Stamina at 80 and 280 BPM. All 3,368 chart-linked onsets and hold endings remain exact. The slowest measured eight-bar chart-and-music batch took 0.792 seconds on the development machine. The Python suite passed 194 tests and 178 subtests, with one platform-dependent symlink test skipped. All 24 frontend tests passed.

Across the nine named-style runtime cases, realized prominent drum hits average 1.0 to 1.25 per intro bar, 5.25 to 6.125 during buildup, 9.125 to 16.125 during chorus and 3.125 during outro. Outro activity tapers within the section. These counts exclude quiet supporting anchors and describe the tested seed and configurations.

The prior `phrase_guided_v1` path reproduces all 933 music events in its 64-bar reference and the previous WAV byte-for-byte. Frozen checkpoint hashes remain unchanged. Historical training and prediction results are preserved separately from these procedural arrangement checks.

The [portable validation report](../experiments/drum_style_validation.json) contains the recorded checks and ten-version preview comparison. Preview media are generated locally and are not bundled in the repository.
