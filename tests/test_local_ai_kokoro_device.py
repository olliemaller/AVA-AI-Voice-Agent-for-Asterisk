"""A locally stored Kokoro model must use the GPU when one is available, like the HuggingFace path."""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import pytest

LOCAL_AI_DIR = str(Path(__file__).resolve().parents[1] / "local_ai_server")


class _FakeKModel:
    instances: list["_FakeKModel"] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.device = "cpu"
        self.evaluated = False
        _FakeKModel.instances.append(self)

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        self.evaluated = True
        return self


class _FakeKPipeline:
    def __init__(self, lang_code, model=None, repo_id=None):
        self.model = model


@pytest.fixture
def backend_module(monkeypatch, tmp_path):
    kokoro = types.ModuleType("kokoro")
    kokoro.KPipeline = _FakeKPipeline
    kokoro_model = types.ModuleType("kokoro.model")
    kokoro_model.KModel = _FakeKModel
    monkeypatch.setitem(sys.modules, "kokoro", kokoro)
    monkeypatch.setitem(sys.modules, "kokoro.model", kokoro_model)
    if LOCAL_AI_DIR not in sys.path:
        sys.path.insert(0, LOCAL_AI_DIR)
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "kokoro-v1_0.pth").write_bytes(b"")
    _FakeKModel.instances.clear()
    return importlib.import_module("tts_backends"), tmp_path


def _fake_torch(monkeypatch, cuda: bool):
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: cuda)
    monkeypatch.setitem(sys.modules, "torch", torch)


@pytest.mark.parametrize("cuda, expected", [(True, "cuda"), (False, "cpu")])
def test_local_model_follows_available_device(backend_module, monkeypatch, cuda, expected):
    mod, model_dir = backend_module
    _fake_torch(monkeypatch, cuda)
    backend = mod.KokoroTTSBackend(model_path=str(model_dir))
    assert backend.initialize() is True
    (model,) = _FakeKModel.instances
    assert model.device == expected
    assert model.evaluated is True
    assert backend.pipeline.model is model


class _RecordingPipeline:
    def __init__(self):
        self.voices = []

    def __call__(self, text, voice=None):
        self.voices.append(voice)
        return iter(())


@pytest.mark.parametrize("have_file", [True, False])
def test_local_voice_file_used_when_present(backend_module, have_file):
    mod, model_dir = backend_module
    (model_dir / "voices").mkdir()
    if have_file:
        (model_dir / "voices" / "af_heart.pt").write_bytes(b"")
    backend = mod.KokoroTTSBackend(voice="af_heart", model_path=str(model_dir))
    backend._initialized = True
    backend.pipeline = _RecordingPipeline()
    backend.synthesize("Hello")
    expected = str(model_dir / "voices" / "af_heart.pt") if have_file else "af_heart"
    assert backend.pipeline.voices == [expected]
