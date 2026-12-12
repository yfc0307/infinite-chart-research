# Baseline comparison plan

This document records the comparison protocol adopted on 11 December 2026 and the preceding baseline assessment. The matched neural training and empirical reference implementations are now available. Recorded experiments, source caches and packaged checkpoints remain unchanged. The current summaries use seeds 67, 114514 and 1919810. The seed-67 extension preserves the adopted training settings and fixed song assignments. Earlier experiment records remain available with their recorded seed sets. Later sections retain design alternatives for future experiments.

## Adopted automatic comparison

The two Transformer input conditions share the event representation, output heads, objectives and song partitions:

| Condition | Explicit chart inputs | Other predictor inputs |
|---|---|---|
| `chart_structure` | Current onset mask and four lane durations. All explicit role inputs are zero. | Reference previous music, metrical phase, window position and tempo |
| `music_history` | Mask, durations and roles are all zero. | The identical reference previous music, phase, position and tempo |

Roles are omitted from both models. This isolates the addition of masks and durations without transcription-derived role information. It does not require a new chart-to-role labeling rule. The role-conditioned music Transformer uses the same three training seeds and remains a separate input condition. Its results are recorded in the [generator replication summary](generator_replication_results.md).

Both models retain the unchanged 647,247-parameter `MusicTransformer`. Omitted categorical inputs select constant embedding row zero. Those embeddings remain trainable, so zeroing removes varying input information without changing the declared architecture. Unused rows remain present in the parameter count. Reference previous music retains anchor slots and validity. Accordingly, `music_history` means no explicit chart inputs, while its previous music can still reflect earlier chart events.

`explicit_input_batch` creates a shallow input copy. Prepared targets, chart-onset counts, matched-anchor loss masks, accompaniment counts and reference histories are preserved for loss and evaluation. The same evaluator records additive sufficient statistics for every song and reproduces the shared aggregate metric definitions.

The training budget is 20 epochs and at most 5,100 optimizer updates, with batch size 64, 128-frame context, stride 64 in training and 128 during validation. AdamW uses a peak learning rate of 0.0003 and weight decay 0.01. A 5% warmup precedes cosine decay to 10% of the peak. Gradient clipping is 1.0. Checkpoints minimize validation weighted loss with a minimum improvement of 0.00001 and patience four epochs. Each role-free condition uses seeds 67, 114514 and 1919810 with equal weight in the reported means. Seed-matched pairs receive the same initialization and training-window shuffle seed.

The implementation freezes method settings and source hashes in `artifacts/conditioning_comparison_20261211/protocol.json` before training. Every epoch verifies those hashes and the prepared-data manifest. The full comparison protocol, including empirical predictors and any output-policy experiment, is frozen before supplementary test evaluation. Test data are not used for checkpoint or smoothing selection.

The empirical reference fits unique training frames once. The unconditional version estimates corpus frequencies. The structure-conditioned version estimates anchor attributes by hold/tap status, phase and lane, accompaniment count by phase and onset count, and accompaniment attributes by reference count, phase and slot. Hierarchical backoff uses global smoothing 0.5 and validation-selected strength from 1, 10 and 100. A separately labeled role-conditioned reference quantifies prediction possible from transcription-derived inputs. It is excluded from the primary role-free model comparison.

The initial structure-conditioned maximum-probability count prediction selects zero accompaniment events in every observed validation context. Its pitch-onset F1 is consequently zero despite nontrivial attribute probabilities. The uncalibrated distribution and this maximum-probability result are retained. A separate calibrated condition adds the same logit bias to every positive count class, leaving count zero unchanged. The bias grid is 0, 0.5, 1, 2 and 3. It is fixed before the calibration evaluation, and validation pitch-onset F1 selects the bias, with ties favoring the smaller value. Calibration does not refit the attribute distributions or repeat the smoothing search. Cross-entropy normalizes the adjusted count logits, so its reported count loss corresponds to the calibrated probabilities. Validation selects bias 3 for this condition. All calibration choices precede test evaluation.

The preceding commands reproduce the archived experiment with its recorded seed set. The [current reproduction guide](seed67_reproduction.md) covers seeds 67, 114514 and 1919810. Archived comparison commands:

```bash
python -m infinite_chart.conditioning_comparison freeze
python -m infinite_chart.conditioning_comparison suite
```

The suite writes per-epoch logs, selected checkpoints, validation metrics and per-song sufficient statistics. It does not evaluate the test partition. The final `evaluate_music_comparisons` orchestrator freezes the selected neural, empirical and calibrated checkpoints together with the analysis protocol and source hashes before evaluating validation and test data. The separate evaluation command also requires an explicit test flag. Checkpoint type metadata prevents these research models from being mistaken for checkpoints packaged with the local player.

Automatic tests verify that both models ignore changed role inputs, the history condition ignores changed current masks and durations, the structure condition responds to those fields, prepared target masks remain intact, and the new evaluator agrees with the shared evaluator. Per-song statistics reconstruct the aggregate metrics and support song-level resampling.

All six neural training runs completed 20 epochs and 5,100 optimizer updates. Validation selected epoch 20 in every run, and checkpoint reloads reproduced validation loss. The prepared-data and frozen method hashes remained unchanged. The table summarizes validation mean and sample standard deviation across the three training seeds. Accuracy and F1 are percentages. These validation summaries are recorded in `artifacts/conditioning_comparison_20261211/neural_validation_summary.json`.

| Condition | Weighted loss | Accompaniment pitch-onset F1 | Anchor pitch accuracy |
|---|---:|---:|---:|
| Chart structure | 5.3602 ± 0.0183 | 46.07 ± 0.34 | 52.54 ± 0.17 |
| Music history without explicit chart inputs | 5.8886 ± 0.0164 | 44.53 ± 0.16 | 43.42 ± 0.15 |

The result indicates additional predictive information in masks and durations given the shared reference music history. It concerns teacher-forced symbolic targets. The comparison does not establish free-generation listening quality.

## Added trained LSTM baseline

The architecture comparison replaces the chart-structure Transformer's temporal stack with a three-layer unidirectional LSTM. All chart inputs, embeddings, prediction heads, loss weights and target masks remain shared. The recurrent state starts at zero for each 128-frame window. A linear projection maps recurrent outputs back to the shared 128-dimensional head input.

Hidden width 142 minimizes the absolute parameter-count difference over integer widths 1 through 512. This gives 648,815 parameters, compared with 647,247 for the Transformer. The width is selected from parameter counts without using prediction results. The shared stem and prediction heads have identical initial weights for each matched seed. A separately seeded data loader preserves the same training-window order.

The training seeds are 67, 114514 and 1919810. The published source split remains unchanged. The LSTM uses the same prepared targets, 20-epoch and 5,100-update budget, batch size, optimizer, learning-rate schedule, clipping and validation selection rule described above. Both architectures use the same CUDA bfloat16 autocast policy. The installed cuDNN backend produces float16 recurrent outputs for the LSTM and bfloat16 outputs after its projection. This observed backend behavior is recorded in each run's configuration.

The new implementation and analysis are frozen separately in `artifacts/lstm_comparison_20261211`. Transformer and empirical comparison modules and records are preserved. The analysis reuses their per-song sufficient statistics and adds the LSTM results. Prior Transformer and empirical test results had already been observed when this extension was designed. LSTM checkpoint selection uses validation data, and its selected checkpoints and analysis are frozen before its test evaluation.

The manuscript and summary tables report means with sample standard deviations across three training seeds. Their paired-difference panel reports the mean and sample standard deviation of the three seed-paired differences. Empirical references are fitted once and appear as single values. The frozen supporting analysis retains the recorded song-bootstrap confidence intervals. Each bootstrap draw resamples whole songs jointly across predictors and training seeds, pools sufficient statistics, recomputes each metric and averages over trained replicates.

## What needs comparison

The current study demonstrates a working chart-first generation pipeline, conditional prediction on held-out songs and compliance with explicit timing and occupancy rules. These findings have different evidence requirements.

| Claim or question | Suitable evidence | Current status |
|---|---|---|
| Accepted chart onsets and hold endings remain fixed | Adapter inspection and invariant checks across generated streams | Supported by the existing generation audits |
| Training learns useful symbolic prediction | Held-out performance against a simple predictor fitted only to training data | Improvement over random initialization is reported, but a meaningful fitted reference is missing |
| Explicit chart information improves music prediction | Separately trained models with and without the relevant information | The current test-time zeroing probe measures input sensitivity |
| Temporal architecture affects symbolic prediction | A matched recurrent model with the same representation and output heads | Included in the added LSTM comparison |
| The learned model adds value to the guided player | A rules-only condition using the same adapter, style plan and renderer | Untested |
| Generated music is enjoyable or stylistically convincing | Evidence beyond the automatic checks in this protocol | Not established by the available measurements |

A baseline is therefore useful for the learned-prediction and conditioning findings. A baseline is not required to establish a deterministic timing invariant. A rules-only renderer can also preserve those timestamps. Exact alignment cannot demonstrate that the neural model creates better music.

The untrained validation column is a useful optimization sanity check. It does not establish value over corpus frequencies or a simpler trained system. The zeroing probe removes chart masks, durations and roles from a model trained to receive them. Its loss increase shows sensitivity to an unfamiliar input configuration. It does not estimate the performance of a model trained without those inputs.

## Comparison rationale and extension options

The first comparison should target the music stage, because chart-conditioned music is the central objective. Freeze each source chart before producing any music variant. Chart generation should not differ between music conditions.

### 1. A conditional empirical predictor

Fit categorical distributions from the existing music training partition. Use validation data only to choose smoothing and backoff strength. Do not refit the selected distributions on validation or test data.

For anchor attributes, condition on the information available to every method in that experiment, beginning with role and metrical phase. Add lane identity only if the same input is available to the learned model. For accompaniment, estimate count by metrical phase and chart onset count. Estimate slot attributes with the same reference count supplied in the existing attribute evaluation. Use smoothed backoff to progressively simpler distributions when a conditioning cell has little training support.

Report both an unconditional training-frequency reference and the conditional version. The conditional version is the substantive baseline. It tests whether temporal modeling improves on local conditional frequencies and exposes how much anchor accuracy follows from role labels. Probabilities permit the same cross-entropy computation as the neural model. Maximum-probability predictions permit the same accuracy, count-error and pitch-onset metrics.

The empirical baseline can share the existing inference adapter for free-generation checks. Sampling must use its fitted distributions, with no access to reference test attributes. A prior that has no dependence on previous music should be described accordingly.

### 2. A separately trained model without explicit chart inputs

Train the existing music Transformer with chart masks, lane durations and role embeddings disabled throughout training, validation and generation. Keep tempo, phase, window position, preceding music and the prediction heads. Preserve the same targets and target-validity masks for scoring.

Call this condition **music history without explicit chart inputs**. Previous music includes anchor-slot identity and validity, so its history can still contain information about past chart events. It is not independent of every trace of chart history. The current chart must remain external to the predictor when the common output adapter places requested anchors.

This comparison addresses the practical contribution of supplying current chart information after both models have adapted to their inputs. It complements the existing frozen-model zeroing probe. It does not isolate the contribution of lane structure from role information.

### 3. An optional comparison with procedural roles

The existing training roles derive from matched transcription pitch and instrument labels. They contain target-related side information that is unavailable when a new chart is generated. This is documented in the manuscript, and it directly affects the interpretation of a new baseline.

The adopted comparison removes explicit roles from both models. A future extension could derive roles using the same chart-only procedural rule during training, validation and inference. That extension requires a defined role rule for the source charts and should use an additional cache or view while preserving recorded targets and checkpoints. Its full and reduced-input models should share that setting.

Add a **roles-only** model if the contribution of chart pattern structure is a central claim. It receives the same procedural roles, phase, tempo and music history, but no explicit mask or duration embeddings. Its role sequence can itself reveal event presence, so it is a test of added explicit chart fields beyond the chosen role representation. A further onset-only model can distinguish the availability of event times from lane and hold information.

A matched comparison using the existing transcription-derived roles is still useful for interpreting the role-conditioned prediction table. Label that experiment as an information-rich transcription-target setting. Give the conditional empirical predictor exactly the same roles. Do not compare a target-role model against a baseline denied those roles and attribute the entire difference to sequence modeling.

The adopted first phase implements the conditional empirical predictor and separately trained models with and without masks and durations. Roles are absent in both neural conditions. A roles-only model becomes useful in a later role-conditioned framework if the paper claims that lane patterns and holds add predictive information beyond those role cues.

## Optional comparisons for broader claims

### A matched recurrent model

A causal LSTM provides the architectural reference adopted above. It retains the chart inputs, preceding-event embedding, anchor and accompaniment heads, loss terms and context length. Only the temporal Transformer stack is replaced. Recurrent width is selected from parameter counts before prediction results are inspected.

This is a task-adapted LSTM baseline. It should not be described as a reproduction of PerformanceRNN. Music Transformer used a recurrent reference for temporal music modeling, providing methodological precedent for this comparison. Its original task and event vocabulary differ from this project. [Music Transformer paper](https://openreview.net/pdf?id=rJe4ShAcF7)

The architectural comparison complements the chart-input ablation. Both use the same role-free information setting. Their prediction scores do not measure musical enjoyment.

### A rules-only guided arranger

For the interactive player, compare the full guided policy against the same policy with all learned logits removed. Keep the progression, motif memory, style selection, drum templates, instrument palette, source charts, seeds and timing constraints fixed.

Define the removed model contributions explicitly:

1. Replace learned pitch scores with a fixed distribution over legal notes. The existing chord, register, motif and voice-leading rules then act on that distribution.
2. Use the same mandatory accompaniment plan in both conditions.
3. Use a predeclared deterministic optional-event schedule in both conditions when testing only learned pitch value.
4. Run a separate complete-pipeline comparison if learned accompaniment count is also being tested. In its rules-only condition, derive optional counts from a fixed section and phase rule. Do not retain the learned count head under a rules-only label.
5. Apply the same duplicate checks, active-voice limits, hold-ending rules and renderer to every condition.

The existing `ProceduralArranger` is a starting point, but it is not already a matched baseline. Its percussion branch uses a fixed duration even when the chart event is a hold, and it lacks the learned arranger's persistent six-voice accompaniment ledger. It needs a common adapter before any constraint-matched comparison.

Use symbolic measures to describe differences in pitch movement, repeated motifs, event density, harmony and diversity. These statistics do not order musical quality. Audio comparisons should use identical renderers and disclose gain or loudness treatment. The proposed study remains fully automatic and does not require additional annotations or participant recruitment. Conclusions should concern predictive accuracy, structure, diversity, constraints and efficiency. Musical enjoyment remains outside the available evidence.

### Chart-stage references

The manuscript already includes a procedural chart comparator for density response. That is sufficient for the narrow observation that both controls increase density. To interpret chart prediction accuracy, add an empirical onset-mask transition predictor conditioned on phase and requested bar statistics. Fit its duration distribution on active training lanes. Keep empty-frame accuracy alongside lane-onset F1 so sparsity is visible.

A chart LSTM becomes useful if the paper emphasizes the learned chart architecture. The same input controls and feasibility adapter must apply. Neither lower mask loss nor higher density agreement alone establishes better playability or chart quality.

## Shared protocol

Preserve the existing source song assignments and prepared targets. The current music subset contains 602 training, 77 validation and 74 test songs. All variants should evaluate the same retained windows, matched-anchor labels and accompaniment targets. Song identity is the unit for uncertainty analysis because bars, charts and recordings from the same song are dependent.

For neural comparisons, use the current 128-frame context, batch size 64, loss weights, AdamW schedule and maximum 5,100 optimizer updates. Select checkpoints by validation weighted loss using the same stopping rule. Record actual updates, selected epochs and parameter counts. Architectural variants can use a small, equally budgeted validation-only learning-rate search if the fixed optimizer setting is unsuitable. An intentionally undertrained baseline is not informative.

Use training seeds 67, 114514 and 1919810 for each learned condition. Report mean and standard deviation across training seeds. Report paired song-level differences with bootstrap confidence intervals. Fix bootstrap details before test analysis. The generator replication summary records training time for all three seeds. These observed runtimes are descriptive measurements on the development machine.

The primary prediction table should include weighted loss, per-head negative log-likelihood, accompaniment count error, accompaniment pitch-onset F1 and matched-anchor pitch accuracy. Keep attribute metrics conditioned on reference presence clearly labeled. Instrument-family and anchor-duration accuracy are secondary because the generator's adapter chooses those properties from chart and role policies during local generation.

Evaluate raw predictor outputs before the arrangement policy when measuring model prediction. Evaluate complete outputs through an identical adapter when testing free generation. Report exact anchor preservation, valid chart occupancy, duplicate suppression and throughput separately from learned prediction metrics. Shared constraints should produce similar alignment scores by design.

Freeze the protocol before new test runs. The existing test results have already been inspected, so these tests are supplementary evaluations on an existing benchmark. New hyperparameters and method selection should use validation data. A fresh held-out song collection would be needed for a completely untouched confirmatory test.

## External methods investigated

These methods provide useful related work and possible additional comparisons. None supplies the same four-lane chart-to-multitrack-symbolic interface without adaptation.

| Method | Available material and interface | Suitability |
|---|---|---|
| FIGARO | Official training and generation code, pretrained checkpoints, multitrack symbolic output from bar-level descriptions | The closest external symbolic option. Descriptions would need to come only from permitted chart controls. Target-MIDI descriptions expose information unavailable from a chart. Lane and hold anchors require an adaptation. |
| Music SketchNet | Official code and saved models for pitch/rhythm-controlled monophonic inpainting | Relevant to rhythmic control. A monophonic subtask would be needed, losing simultaneous chart anchors and multitrack accompaniment. |
| Compound Word Transformer | Official symbolic-generation implementation. Its README releases unconditional code and lists the conditional lead-sheet code as work in progress | Useful representation reference. A chart-conditioned comparison would be an adapted implementation. |
| JASCO | Official pretrained 400M and 1B audio models with chord and drum controls, producing ten-second clips | A plausible external audio demonstration after rendering charts as a controlled drum guide. Its large pretraining corpus, output domain and short clips prevent a matched symbolic prediction comparison. |
| Music ControlNet | Official paper and examples describe melody, dynamics and beat/downbeat control over audio | Related work on temporal control. No runnable official release was identified from the official project page inspected for this assessment. |
| MoMu-Diffusion | Official project page describes paired human-motion and audio latent generation | Relevant to action/music correspondence. Skeleton motion and audio representations differ substantially from discrete lane actions and symbolic score slots. |

The external-method assessment follows the released primary sources:

- [FIGARO official repository](https://github.com/dvruette/figaro) provides code, pretrained-model download instructions and an unconditional decoder reference.
- [Music SketchNet official repository](https://github.com/RetroCirce/Music-SketchNet) describes monophonic rhythm and pitch control with an inpainting pipeline.
- [Compound Word Transformer official README](https://github.com/YatingMusic/compound-word-transformer) identifies the released unconditional code and the status of its conditional pipeline.
- [JASCO official documentation](https://github.com/facebookresearch/audiocraft/blob/main/docs/JASCO.md) lists released models, ten-second output and approximately 16,000 hours of pretraining music.
- [Music ControlNet official project page](https://musiccontrolnet.github.io/web/) provides the paper and controlled-generation examples.
- [MoMu-Diffusion official project page](https://momu-diffusion.github.io/) describes its motion/music latent framework.

For the present paper, matched empirical and trained conditioning baselines offer the clearest evidence at the lowest implementation cost. A large external audio model is an optional application comparison. It cannot replace the experiments that isolate the information and learning choices inside the framework.
