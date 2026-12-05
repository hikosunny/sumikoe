"""Tiny synthetic media for tests. Not a fixture of anyone's voice."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf


def write_wav(path: Path, audio: np.ndarray, sample_rate: int = 48000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.asarray(audio, dtype=np.float32)
    sf.write(path, data, sample_rate, subtype="PCM_16")
    return path


def dialogue_bursts(sample_rate: int = 48000, bursts: int = 6, burst_sec: float = 0.8, gap_sec: float = 0.4) -> np.ndarray:
    """Loud noise bursts separated by real silence. Enough for one training clip."""
    rng = np.random.default_rng(0)
    pieces: list[np.ndarray] = []
    for _ in range(bursts):
        n = int(burst_sec * sample_rate)
        pieces.append(rng.uniform(-0.25, 0.25, n).astype(np.float32))
        pieces.append(np.zeros(int(gap_sec * sample_rate), dtype=np.float32))
    return np.concatenate(pieces)


def tone(sample_rate: int, seconds: float, freq: float, amplitude: float = 0.4) -> np.ndarray:
    t = np.linspace(0, seconds, int(sample_rate * seconds), endpoint=False)
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def ffmpeg(*args: str) -> None:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg missing")
    result = subprocess.run([exe, "-hide_banner", "-nostdin", "-y", *args], check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError((result.stderr or "")[-800:])


def _mux(before_output: list[str], dest: Path) -> None:
    errors: list[str] = []
    for codec in ("libx264", "mpeg4"):
        try:
            ffmpeg(*before_output, "-c:v", codec, "-pix_fmt", "yuv420p", str(dest))
            return
        except RuntimeError as exc:
            errors.append(str(exc))
    raise RuntimeError(" ".join(errors)[-800:])


def mux_video(audio: Path, dest: Path, *, audio_codec: str = "pcm_s16le") -> None:
    duration = _wav_seconds(audio)
    _mux(
        [
            "-f",
            "lavfi",
            "-i",
            f"color=c=black:s=160x120:r=8:d={duration + 0.2:.2f}",
            "-i",
            str(audio),
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:a",
            audio_codec,
            "-shortest",
        ],
        dest,
    )


def mux_two_streams(quiet: Path, loud: Path, dest: Path) -> None:
    duration = max(_wav_seconds(quiet), _wav_seconds(loud))
    _mux(
        [
            "-f",
            "lavfi",
            "-i",
            f"color=c=black:s=160x120:r=8:d={duration + 0.2:.2f}",
            "-i",
            str(quiet),
            "-i",
            str(loud),
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-map",
            "2:a",
            "-c:a",
            "aac",
            "-shortest",
        ],
        dest,
    )


def _wav_seconds(path: Path) -> float:
    info = sf.info(str(path))
    return float(info.duration)
