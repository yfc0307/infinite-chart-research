from copy import deepcopy

from infinite_chart.core import Config, Generator
from infinite_chart.music import arrange_bar
from infinite_chart.music_validation import chart_fingerprint, music_stream_audit, isolated_attack_report


def test_alignment_audit_catches_chart_mutation_and_shifted_anchor():
    config = Config()
    source = Generator(config).next_bars(2)
    expected = chart_fingerprint(source)
    bars = [arrange_bar(bar, config) for bar in source]
    # Procedural texture may intentionally duplicate a bass pitch, so inspect the anchor result.
    assert music_stream_audit(bars, config, expected)["backbone"]["passed"]
    shifted = deepcopy(bars)
    anchor = next(e for e in shifted[0]["music"] if e["backbone"])
    anchor["tick"] += 1
    assert not music_stream_audit(shifted, config, expected)["passed"]
    changed = deepcopy(bars)
    changed[0]["notes"][0]["lane"] = (changed[0]["notes"][0]["lane"] + 1) % 4
    assert not music_stream_audit(changed, config, expected)["chart_events_unchanged"]


def test_attack_diagnostic_reports_its_isolated_voice_scope():
    config = Config()
    bars = [arrange_bar(bar, config) for bar in Generator(config).next_bars(2)]
    result = isolated_attack_report(bars, config, maximum=8)
    assert result["passed_finite"] and result["silent_voices"] == 0
    assert result["measured_voices"] == min(8, sum(len(b["notes"]) for b in bars))
    assert "isolated" in result["scope"]


def test_independent_background_cap_grid_and_loop_checks():
    config = Config()
    source = Generator(config).next_bars(1)
    bars = [arrange_bar(source[0], config)]
    bars[0]["music"] = [e for e in bars[0]["music"] if e["backbone"]]
    for pitch in range(60, 67):
        bars[0]["music"].append({"tick": 0, "end_tick": config.ticks_per_step,
                                 "role": "pad", "pitch": pitch, "velocity": 30,
                                 "program": 88, "backbone": False})
    report = music_stream_audit(bars, config)
    assert report["peak_background_voices"] == 7
    assert "Background exceeds six simultaneous symbolic voices" in report["errors"]
    bars[0]["music"][-1]["end_tick"] = config.bars_per_loop * config.ticks_per_bar + 1
    report = music_stream_audit(bars, config)
    assert "Background note crosses the planned loop boundary" in report["errors"]
    assert "Learned music events must use integer grid steps" in report["errors"]
