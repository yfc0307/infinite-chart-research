"""Deployment checks must not label an untrained policy ready for use."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from infinite_chart.evaluate_generator import evaluate


class DeploymentGateTests(unittest.TestCase):
    def test_untrained_checkpoint_is_rejected_before_generation(self):
        factory = SimpleNamespace(policy=SimpleNamespace(is_trained=False))
        with patch("infinite_chart.learned.build_generator_factory", return_value=factory), \
                patch("infinite_chart.evaluate_generator.load_profile") as profile, \
                patch("infinite_chart.evaluate_generator.check_stream") as generate:
            with self.assertRaisesRegex(ValueError, "trained chart checkpoint"):
                evaluate(Path("untrained.pt"), Path("unused-report.json"))
            profile.assert_not_called()
            generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
