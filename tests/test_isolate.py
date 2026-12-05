import sys
import types
from pathlib import Path

import numpy as np

from sumikoe.isolate import MODEL_ID, InworldIsolator
from tests.media import write_wav


def test_real_isolator_uses_the_offline_inworld_api(tmp_path, monkeypatch):
    seen: dict[str, object] = {}

    class FakeVoiceIsolator:
        def __init__(self, model, device=None, mode="offline"):
            seen["model"] = model
            seen["device"] = device
            seen["mode"] = mode

        def isolate(self, wav, sample_rate):
            seen["samples"] = int(np.asarray(wav).shape[-1])
            seen["sr"] = sample_rate
            return np.asarray(wav) * 0.5

    module = types.ModuleType("inworld.voice_isolation")
    module.VoiceIsolator = FakeVoiceIsolator

    def load_audio(path: str):
        return np.ones(160, dtype=np.float32), 48000

    def save_audio(path: str, wav, sample_rate: int, subtype: str = "FLOAT") -> None:
        seen["saved"] = (Path(path).name, sample_rate, subtype, float(np.max(wav)))

    module.load_audio = load_audio
    module.save_audio = save_audio
    package = types.ModuleType("inworld")
    package.voice_isolation = module
    monkeypatch.setitem(sys.modules, "inworld", package)
    monkeypatch.setitem(sys.modules, "inworld.voice_isolation", module)

    src = write_wav(tmp_path / "in.wav", np.zeros(160, dtype=np.float32))
    InworldIsolator(device="cpu").isolate(src, tmp_path / "out.wav")

    assert seen["model"] == MODEL_ID == "inworld/voice-isolator"
    assert seen["mode"] == "offline"
    assert seen["device"] == "cpu"
    assert seen["saved"][1:] == (48000, "FLOAT", 0.5)
