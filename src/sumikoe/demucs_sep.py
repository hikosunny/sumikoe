"""Local Demucs vocal stem. Imported models stay inside the functions.

``htdemucs`` (and ``htdemucs_ft``) separate drums, bass, other, and vocals.
Keeping the vocals stem is the vocal / no-vocal split: no-vocal would be the
sum of the other stems. Demucs runs at its own rate (44.1 kHz for these
models). The isolator writes 48 kHz; ``separate_tensor`` resamples, and the
rest of the pipeline resamples again on export.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from sumikoe.audioio import load_any, save_wav
from sumikoe.errors import SumikoeError
from sumikoe.selector import resolve_demucs_model


def pick_torch_device(requested: str | None) -> str:
    """``auto`` uses CUDA, then Apple Metal, then CPU. An explicit device is kept."""
    if requested in ("cpu", "cuda", "mps"):
        return requested
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def _load_separator(model: str, device: str):
    try:
        from demucs.api import Separator
    except ImportError:
        raise SumikoeError(
            ja=(
                "Demucs が入っていません。"
                " `pip install 'sumikoe[demucs]'` を実行するか、Demucs のモックを使ってください。"
            ),
            en=(
                "Demucs is not installed. "
                "Run `pip install 'sumikoe[demucs]'`, or turn on the Demucs mock."
            ),
        ) from None
    try:
        return Separator(model=model, device=device, shifts=1, split=True, progress=False)
    except Exception as exc:
        raise SumikoeError(
            ja=f"Demucs のモデルを読み込めませんでした: {exc}",
            en=f"Could not load the Demucs model: {exc}",
        ) from None


def _to_model_input(audio: np.ndarray):
    """Channel-first float32 tensor. Demucs wants ``(channels, samples)``."""
    import torch

    y = np.asarray(audio, dtype=np.float32)
    if y.ndim == 1:
        y = y[:, None]
    return torch.from_numpy(np.ascontiguousarray(y.T))


def audio_from_stem(stem) -> np.ndarray:
    """``(samples, channels)`` float32 from a Demucs stem."""
    if hasattr(stem, "detach"):
        stem = stem.detach().float().cpu().numpy()
    arr = np.asarray(stem, dtype=np.float32)
    if arr.ndim == 1:
        return arr[:, None]
    if arr.shape[0] <= 8 and (arr.ndim == 1 or arr.shape[0] < arr.shape[-1]):
        return np.ascontiguousarray(np.transpose(arr))
    return arr


class DemucsSeparator:
    """Two-stem vocal separation via the vocals stem of htdemucs or htdemucs_ft."""

    name = "demucs"
    backend = "demucs"

    def __init__(self, model: str | None = None, device: str | None = "auto") -> None:
        self.model_name = resolve_demucs_model(model)
        self.device = device or "auto"
        self._separator = None

    def separate(
        self,
        src: Path,
        dest: Path,
        mode: str = "dme",
        *,
        duration_sec: float | None = None,
        on_progress=None,
    ) -> None:
        del mode, duration_sec
        started = time.perf_counter()
        if on_progress is not None:
            on_progress("demucs", "start", 0.0, self.model_name)
        if self._separator is None:
            device = pick_torch_device(self.device)
            self._separator = _load_separator(self.model_name, device)
        audio, sample_rate = load_any(src)
        waveform = _to_model_input(audio)
        try:
            _origin, stems = self._separator.separate_tensor(waveform, int(sample_rate))
        except SumikoeError:
            raise
        except Exception as exc:
            raise SumikoeError(
                ja=f"Demucs の分離に失敗しました: {exc}",
                en=f"Demucs separation failed: {exc}",
            ) from None
        if "vocals" not in stems:
            found = ", ".join(str(name) for name in stems)
            raise SumikoeError(
                ja=f"Demucs の結果に vocals がありません（{found}）。",
                en=f"Demucs did not return a vocals stem (got {found}).",
            )
        vocals = audio_from_stem(stems["vocals"])
        rate = int(getattr(self._separator, "samplerate", sample_rate))
        save_wav(dest, vocals, rate, subtype="FLOAT")
        if on_progress is not None:
            on_progress("demucs", "done", time.perf_counter() - started, "")


class MockDemucs:
    """Pass audio through so tests and the UI can run without the model weights."""

    name = "mock"
    backend = "demucs"
    model_name = "mock"

    def separate(
        self,
        src: Path,
        dest: Path,
        mode: str = "dme",
        *,
        duration_sec: float | None = None,
        on_progress=None,
    ) -> None:
        del mode, duration_sec
        if on_progress is not None:
            on_progress("demucs", "start", 0.0, "mock")
            on_progress("demucs", "done", 0.0, "")
        audio, sample_rate = load_any(src)
        save_wav(dest, audio, sample_rate, subtype="FLOAT")
