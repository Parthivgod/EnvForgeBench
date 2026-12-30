"""Targeted tests for the shared Kaggle generation adapter."""

from __future__ import annotations

import importlib.util
import pathlib

MODULE_PATH = (
    pathlib.Path(__file__).resolve().parents[1] / "kaggle" / "shared_src" / "envforge_kaggle.py"
)


def load_shared_module():
    """Load the shared Kaggle module without requiring a live SDK model."""
    spec = importlib.util.spec_from_file_location("envforge_kaggle_test", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeLLM:
    """Capture prompt calls made by the Kaggle adapter."""

    name = "fake-model"

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def prompt(self, message: str, **kwargs) -> str:
        """Record a prompt invocation and return a deterministic response."""
        self.calls.append((message, kwargs))
        return "response"


def test_kbench_backend_applies_frozen_output_cap() -> None:
    module = load_shared_module()
    llm = FakeLLM()
    backend = module.KbenchBackend(llm)

    assert backend.generate("prompt", system="system") == "response"
    assert llm.calls == [
        (
            "system\n\nprompt",
            {"extra_api_params": {"max_tokens": 4096}},
        )
    ]
