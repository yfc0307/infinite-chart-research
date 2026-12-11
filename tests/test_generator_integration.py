from pathlib import Path
import json
import tempfile
from unittest.mock import patch

import pytest

from infinite_chart.core import Config, Generator
from infinite_chart.cli import generated_bars
from infinite_chart.server import Sessions, resolve_generator_factory


def test_session_and_export_use_the_injected_generator():
    created = []

    def factory(config, profile):
        generator = Generator(config, profile)
        generator.provenance = {"backend": "test-policy", "is_trained": True}
        generator.is_trained = True
        created.append(config)
        return generator

    response = Sessions({}, generator_factory=factory).create(42, 150, 3.7)
    assert response["generator"]["backend"] == "test-policy"
    assert created[0].difficulty == 3.7
    _, report = generated_bars(Config(seed=42), 2, {}, generator_factory=factory)
    assert report["training_performed"] is True
    assert report["generator"]["backend"] == "test-policy"
    assert len(created) == 2


def test_changed_activated_checkpoint_fails_before_loading():
    temporary_root = Path(__file__).resolve().parents[1] / "artifacts/test_tmp"
    temporary_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=temporary_root) as folder:
        root = Path(folder)
        deployment = root / "artifacts/chart_training"
        deployment.mkdir(parents=True)
        (deployment / "model.pt").write_bytes(b"changed bytes")
        (deployment / "active_model.json").write_text(json.dumps({
            "checkpoint": "artifacts/chart_training/model.pt", "sha256": "invalid"}), encoding="utf-8")
        with patch("infinite_chart.server.ROOT", root):
            with pytest.raises(ValueError, match="missing or has changed"):
                resolve_generator_factory()
            assert resolve_generator_factory(heuristic=True) is Generator
