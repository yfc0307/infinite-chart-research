"""Music deployment preflight must reject either untrained component."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from infinite_chart.evaluate_music import evaluate


def test_untrained_music_is_rejected_before_chart_loading_or_generation():
    music_factory = SimpleNamespace(policy=SimpleNamespace(is_trained=False))
    with patch("infinite_chart.learned_music.build_arranger_factory", return_value=music_factory), \
            patch("infinite_chart.evaluate_music.resolve_generator_factory") as chart_loader, \
            patch("infinite_chart.evaluate_music.load_profile") as profile, \
            patch("infinite_chart.evaluate_music.check_music_stream") as generate:
        with pytest.raises(ValueError, match="Music deployment requires a trained checkpoint"):
            evaluate(Path("untrained-music.pt"), Path("unused-music-report.json"))
        chart_loader.assert_not_called()
        profile.assert_not_called()
        generate.assert_not_called()


def test_trained_music_does_not_bypass_untrained_chart_rejection():
    music_factory = SimpleNamespace(policy=SimpleNamespace(is_trained=True))
    chart_factory = SimpleNamespace(policy=SimpleNamespace(is_trained=False))
    with patch("infinite_chart.learned_music.build_arranger_factory", return_value=music_factory), \
            patch("infinite_chart.evaluate_music.resolve_generator_factory", return_value=chart_factory), \
            patch("infinite_chart.evaluate_music.load_profile") as profile, \
            patch("infinite_chart.evaluate_music.check_music_stream") as generate:
        with pytest.raises(ValueError, match="requires the trained chart generator"):
            evaluate(Path("trained-music.pt"), Path("unused-music-report.json"))
        profile.assert_not_called()
        generate.assert_not_called()
