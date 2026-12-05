"""Inworld Voice Isolator, offline, before any stem separation.

The public API is::

    from inworld import voice_isolation
    isolator = voice_isolation.VoiceIsolator("inworld/voice-isolator")
    voice = isolator.isolate(wav, sample_rate)

Weights download from Hugging Face on first use. Device selection is the
library's own when ``device`` is omitted: CUDA, then Apple Metal, then CPU.
"""

from __future__ import annotations

from pathlib import Path

from sumikoe.audioio import load_any, save_wav
from sumikoe.errors import SumikoeError

MODEL_ID = "inworld/voice-isolator"


class InworldIsolator:
    """Lazy loader so importing Sumikoe does not download weights."""

    name = "inworld"

    def __init__(self, device: str | None = None) -> None:
        self.device = device
        self._model = None

    def isolate(self, src: Path, dest: Path) -> None:
        model = self._load()
        voice_isolation = _module()
        wav, sample_rate = voice_isolation.load_audio(str(src))
        voice = model.isolate(wav, sample_rate)
        voice_isolation.save_audio(str(dest), voice, sample_rate, subtype="FLOAT")

    def _load(self):
        if self._model is not None:
            return self._model
        voice_isolation = _module()
        kwargs: dict[str, object] = {"mode": "offline"}
        if self.device:
            kwargs["device"] = self.device
        try:
            self._model = voice_isolation.VoiceIsolator(MODEL_ID, **kwargs)
        except Exception as exc:
            raise SumikoeError(
                ja=f"Voice Isolator を読み込めませんでした: {exc}",
                en=f"Could not load the Voice Isolator: {exc}",
            ) from None
        return self._model


class MockIsolator:
    """Copy the audio through. Used by tests and by the UI demo without weights."""

    name = "mock"

    def isolate(self, src: Path, dest: Path) -> None:
        audio, sample_rate = load_any(src)
        save_wav(dest, audio, sample_rate, subtype="FLOAT")


def _module():
    try:
        from inworld import voice_isolation
    except ImportError:
        raise SumikoeError(
            ja=(
                "Inworld Voice Isolator が入っていません。"
                " `pip install 'sumikoe[isolate]'` を実行するか、モックに切り替えてください。"
            ),
            en=(
                "Inworld Voice Isolator is not installed. "
                "Run `pip install 'sumikoe[isolate]'`, or turn on the isolator mock."
            ),
        ) from None
    return voice_isolation
