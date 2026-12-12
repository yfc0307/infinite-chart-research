"""Check the public runner's cleanup and failure-propagation behavior."""
import importlib.util
from pathlib import Path
from unittest.mock import patch

import pytest


PATH = Path(__file__).resolve().parents[1] / "scripts/run_lstm_comparison.py"
SPEC = importlib.util.spec_from_file_location("packaged_lstm_runner", PATH)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def test_cleanup_uses_the_verified_cuda_order():
    calls = []
    with patch.object(runner.gc, "collect", side_effect=lambda: calls.append("gc")), \
            patch.object(runner.torch.cuda, "is_initialized", return_value=True), \
            patch.object(runner.torch.cuda, "synchronize", side_effect=lambda: calls.append("synchronize")), \
            patch.object(runner.torch.cuda, "empty_cache", side_effect=lambda: calls.append("empty_cache")):
        runner.cleanup_runtime()
    assert calls == ["gc", "synchronize", "empty_cache", "gc"]


def test_cpu_cleanup_does_not_initialize_cuda():
    with patch.object(runner.gc, "collect") as collect, \
            patch.object(runner.torch.cuda, "is_initialized", return_value=False), \
            patch.object(runner.torch.cuda, "synchronize") as synchronize, \
            patch.object(runner.torch.cuda, "empty_cache") as empty_cache:
        runner.cleanup_runtime()
    assert collect.call_count == 2
    synchronize.assert_not_called()
    empty_cache.assert_not_called()


def test_original_exception_survives_a_cleanup_error(capsys):
    original = ValueError("model execution failed")

    def fail():
        raise original

    with patch.object(runner, "cleanup_runtime", side_effect=RuntimeError("cleanup failed")):
        with pytest.raises(ValueError) as caught:
            runner.run(fail)
    assert caught.value is original
    assert "cleanup failed" in capsys.readouterr().err


def test_successful_execution_propagates_cleanup_errors():
    with patch.object(runner, "cleanup_runtime", side_effect=RuntimeError("cleanup failed")):
        with pytest.raises(RuntimeError, match="cleanup failed"):
            runner.run(lambda: None)
