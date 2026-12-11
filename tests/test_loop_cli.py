"""The demo command supports the longer loop and explicit historical reproduction."""
from unittest.mock import patch

import pytest

from infinite_chart.cli import main


@pytest.mark.parametrize("arguments,expected_bars", [([], 64), (["--bars-per-section", "8"], 32)])
def test_one_demo_loop_uses_the_selected_section_length(arguments, expected_bars):
    class CapturedConfiguration(Exception):
        pass

    def capture(config, count, *args):
        assert count == expected_bars
        assert config.bars_per_loop == expected_bars
        assert config.bpm == 150
        raise CapturedConfiguration

    with patch("sys.argv", ["infinite-chart", "demo", "--loops", "1", "--heuristic", "--procedural-music", *arguments]), \
            patch("infinite_chart.cli.load_profile", return_value={}), \
            patch("infinite_chart.cli.generated_bars", side_effect=capture):
        with pytest.raises(CapturedConfiguration):
            main()
