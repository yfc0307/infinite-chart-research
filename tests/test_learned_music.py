"""Independent state, chart identity and renderer checks for learned music."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch import nn

from infinite_chart.cli import generated_bars
from infinite_chart.core import Config, Generator, audit_bars
from infinite_chart.export import _voice_duration, synth_voice, write_midi
from infinite_chart.learned_music import LearnedArranger, LearnedMusicPolicy, ProceduralArranger, build_arranger_factory
from infinite_chart.music import backbone_audit
from infinite_chart.music_model import MusicModelConfig, MusicTransformer
from infinite_chart.music_schema import ROLE_INDEX
from infinite_chart.server import Sessions, resolve_arranger_factory


class BiasedMusicModel(nn.Module):
    """Propose excessive background counts, duplicates and long durations."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(context_steps=128)
        self.inputs = []

    def encode(self, batch):
        self.inputs.append({key: value.clone() for key, value in batch.items()})
        return torch.zeros(1, batch["phase"].shape[1], 4)

    def count_head(self, hidden):
        values = torch.full((*hidden.shape[:2], 13), -1000.)
        values[..., 12] = 1000
        return values

    def decode(self, hidden, counts=None):
        result = {}
        for name, slots in (("anchor", 4), ("background", 12)):
            for attribute, classes, selected in (("pitch", 128, 60), ("duration", 16, 15), ("family", 17, 11)):
                logits = torch.full((*hidden.shape[:2], slots, classes), -1000.)
                logits[..., selected] = 1000
                result[f"{name}_{attribute}"] = logits
        return result


def policy():
    return LearnedMusicPolicy(BiasedMusicModel())


def test_constrained_music_preserves_chart_and_retains_only_accepted_history(tmp_path):
    cfg = Config(seed=114514, bpm=200, difficulty=10, bars_per_section=2)
    source = Generator(cfg).next_bars(16)
    original = deepcopy(source)
    shared = policy()
    arranger = LearnedArranger(cfg, shared)
    bars = [arranger.arrange_bar(bar) for bar in source]
    assert source == original
    assert [bar["notes"] for bar in bars] == [bar["notes"] for bar in original]
    assert backbone_audit(bars)["passed"]
    assert audit_bars(bars, cfg)["status"] == "passed"
    assert len(arranger._records) == 127
    background = [event for bar in bars for event in bar["music"] if not event["backbone"]]
    assert background
    for bar in bars:
        loop_end = (bar["loop"] + 1) * cfg.bars_per_loop * cfg.ticks_per_bar
        classes = {(bar["style"]["key_midi"] + interval) % 12 for interval in bar["style"]["scale"]}
        for event in bar["music"]:
            if event["role"] in ("bass", "lead", "pad"):
                assert event["pitch"] % 12 in classes
            if not event["backbone"]:
                assert event["end_tick"] <= loop_end
        diagnostics = bar["music_diagnostics"]
        assert diagnostics["proposed_background"] == diagnostics["accepted_background"] + diagnostics["suppressed_background"]
        assert diagnostics["capacity_background_rejections"] > 0
    for tick in {event["tick"] for event in background}:
        assert sum(event["tick"] <= tick < event["end_tick"] for event in background) <= 6
    groups = {}
    for bar in bars:
        for event in bar["music"]:
            groups.setdefault(event["tick"], []).append(event)
    for step, batch in enumerate(shared.model.inputs):
        assert torch.equal(batch["phase"][0], torch.arange(batch["phase"].shape[1]) % 16)
        assert batch["phase"].shape[1] <= 128
        prior = groups.get((step - 1) * cfg.ticks_per_step, [])
        assert int(batch["previous_background_count"][0, -1]) == sum(not event["backbone"] for event in prior)
        assert int(batch["previous_anchor_valid"][0, -1].sum()) == sum(event["backbone"] for event in prior)
    report = write_midi(tmp_path / "music.mid", bars, cfg)
    assert report["melodic_events_preserved"]


def test_real_model_api_is_reproducible_and_separate_from_global_rng():
    torch.set_num_threads(2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        model = MusicTransformer(MusicModelConfig(d_model=16, n_heads=2, n_layers=1, feedforward=32, dropout=0))
    shared = LearnedMusicPolicy(model)
    cfg = Config(seed=12, bars_per_section=1)
    source = Generator(cfg).next_bars(12)
    first, second = LearnedArranger(cfg, shared), LearnedArranger(cfg, shared)
    state = torch.random.get_rng_state().clone()
    expected = [first.arrange_bar(bar) for bar in source]
    assert torch.equal(state, torch.random.get_rng_state())
    actual = [second.arrange_bar(bar) for bar in source[:4]]
    torch.rand(17)
    actual.extend(second.arrange_bar(bar) for bar in source[4:])
    assert actual == expected
    assert backbone_audit(actual)["passed"]


def test_session_retry_does_not_advance_arranger_and_cli_reports_separate_training():
    shared = policy()
    created = []

    def factory(config):
        arranger = LearnedArranger(config, shared)
        created.append(arranger)
        return arranger

    sessions = Sessions({}, arranger_factory=factory)
    initial = sessions.create(22, 150)
    assert initial["arranger"]["backend"] == "learned"
    first = sessions.next(initial["session_id"], 3, 16)
    assert created[0].next_bar_index == 19
    retry = sessions.next(initial["session_id"], 3, 16)
    assert first == retry
    assert created[0].next_bar_index == 19
    expected, report = generated_bars(Config(seed=22), 19, {}, arranger_factory=factory)
    assert initial["bars"] + first["bars"] == expected
    assert report["chart_training_performed"] is False
    assert report["music_training_performed"] is False
    assert report["arranger"]["backend"] == "learned"


def test_role_mapping_and_short_cross_bar_hold_are_exact():
    cfg = Config(bpm=400)
    bar = Generator(cfg).plan_bar(0)
    bar["notes"] = [{"id": "hold", "tick": 1800, "end_tick": 1920, "lane": 0, "role": "bass", "velocity": 90},
                    {"id": "crash", "tick": 0, "end_tick": 0, "lane": 1, "role": "crash", "velocity": 90}]
    shared = policy()
    arranged = LearnedArranger(cfg, shared).arrange_bar(bar)
    hold = next(event for event in arranged["music"] if event.get("chart_note_id") == "hold")
    assert hold["chart_hold"] is True
    assert hold["end_tick"] == 1920
    assert _voice_duration(hold, cfg) == (.0375, .08)
    voice = synth_voice(hold, cfg, 24000)
    assert len(voice) == round((.0375 + .08) * 24000)
    assert np.isfinite(voice).all()
    assert shared.model.inputs[0]["chart_roles"][0, 0, 1] == ROLE_INDEX["accent"]
    assert shared.model.inputs[-1]["chart_roles"][0, -1, 0] == ROLE_INDEX["bass"]


def test_accepted_background_history_uses_family_pitch_duration_slot_order():
    class VariedModel(BiasedMusicModel):
        def decode(self, hidden, counts=None):
            output = super().decode(hidden, counts)
            for slot, pitch, family in ((0, 40, 4), (1, 72, 0)):
                output["background_pitch"][..., slot, :] = -1000
                output["background_pitch"][..., slot, pitch] = 1000
                output["background_family"][..., slot, :] = -1000
                output["background_family"][..., slot, family] = 1000
            return output

    cfg = Config()
    bar = Generator(cfg).plan_bar(0)
    bar["notes"] = []
    bar["style"] = {"name": "test", "key_midi": 48, "scale": list(range(12)),
                    "bass_program": 33, "lead_program": 10, "pad_program": 88}
    shared = LearnedMusicPolicy(VariedModel())
    LearnedArranger(cfg, shared).arrange_bar(bar)
    first_previous = shared.model.inputs[1]["previous_background"][0, -1]
    assert first_previous[:3].tolist() == [[72, 16, 1], [40, 16, 4], [60, 16, 11]]


def test_new_loop_boundary_clips_background_and_preserves_chart_hold_release():
    cfg = Config(bpm=200)
    for index in (31, cfg.bars_per_loop - 1):
        bar = Generator(cfg).plan_bar(index)
        # Keep the forced pitch legal so duplicate filtering leaves room for
        # additional long proposals after the first step of the bar.
        bar["style"] = {**bar["style"], "key_midi": 48, "scale": list(range(12))}
        bar["notes"] = [{"id": "boundary-hold", "tick": bar["end_tick"] - cfg.ticks_per_step,
                         "end_tick": bar["end_tick"], "lane": 0, "role": "bass", "velocity": 80}]
        arranger = LearnedArranger(cfg, policy())
        arranger.next_bar_index = index
        arranged = arranger.arrange_bar(bar)
        assert arranged["notes"] == bar["notes"]
        anchor = next(event for event in arranged["music"] if event["backbone"])
        assert anchor["end_tick"] == bar["end_tick"]
        assert anchor["chart_hold"]
        background = [event for event in arranged["music"] if not event["backbone"]]
        assert background
        if index == 31:
            assert any(event["end_tick"] > bar["end_tick"] for event in background)
        else:
            assert all(event["end_tick"] <= cfg.bars_per_loop * cfg.ticks_per_bar for event in background)
            assert any(event["end_tick"] - event["tick"] < 16 * cfg.ticks_per_step for event in background)


def test_music_checkpoint_provenance_and_activation_hash(tmp_path):
    cfg = MusicModelConfig(d_model=16, n_heads=2, n_layers=1, feedforward=32, dropout=0)
    model = MusicTransformer(cfg)
    checkpoint = tmp_path / "model.pt"
    torch.save({"checkpoint_schema": 1, "model_kind": "chart_conditioned_music", "model_config": asdict(cfg),
                "model_state": model.state_dict(), "optimizer_steps": 2, "training_performed": True}, checkpoint)
    state = torch.random.get_rng_state().clone()
    factory = build_arranger_factory(checkpoint)
    assert torch.equal(state, torch.random.get_rng_state())
    assert factory.policy.is_trained
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert factory.policy.provenance["checkpoint_sha256"] == digest
    deployment = tmp_path / "artifacts/music_training"
    deployment.mkdir(parents=True)
    active = deployment / "active_model.json"
    active.write_text(json.dumps({"checkpoint": "model.pt", "sha256": digest}))
    with patch("infinite_chart.server.ROOT", tmp_path):
        assert resolve_arranger_factory().policy.is_trained
        assert resolve_arranger_factory(procedural=True) is ProceduralArranger
        active.write_text(json.dumps({"checkpoint": "model.pt", "sha256": "changed"}))
        with pytest.raises(ValueError, match="missing or has changed"):
            resolve_arranger_factory()
        with pytest.raises(ValueError, match="Choose"):
            resolve_arranger_factory(checkpoint, procedural=True)


def test_browser_short_hold_releases_at_the_canonical_tick():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is needed for the browser envelope regression")
    app = Path(__file__).resolve().parents[1] / "web/app.js"
    script = r'''
const fs = require("fs"), vm = require("vm"), assert = require("assert");
const source = fs.readFileSync(process.argv[1], "utf8");
const body = source.slice(source.indexOf("  function pitched("), source.indexOf("  function schedule("));
const calls = [];
function param() { return {setValueAtTime:(v,t)=>calls.push(["set",v,t]), linearRampToValueAtTime:(v,t)=>calls.push(["linear",v,t]), exponentialRampToValueAtTime:(v,t)=>calls.push(["exp",v,t])}; }
function part() { return {connect(){}, frequency:param(), Q:{}, gain:param()}; }
const context = {Math, Number, audio:{createOscillator:part, createBiquadFilter:part, createGain:part}, master:{}, tickSeconds:t=>t*60/(200*480), sourceLife:(s,n,t,d)=>calls.push(["life",t,d])};
vm.createContext(context);
vm.runInContext(body + '; pitched({role:"lead",pitch:60,program:1,tick:0,end_tick:120,backbone:true,chart_hold:true},2,0.9);', context);
assert(calls.some(row=>row[0]==="set" && Math.abs(row[2]-2.075)<1e-10));
const life = calls.find(row=>row[0]==="life");
assert(Math.abs(life[2]-(.075+.09+.015))<1e-10);
'''
    result = subprocess.run([node, "-e", script, str(app)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
