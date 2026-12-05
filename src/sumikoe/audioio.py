"""Load, save, and resample audio. Video is decoded with ffmpeg."""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from sumikoe.errors import SumikoeError

WORKING_SR = 48000
WIN_MS = 20.0
HOP_MS = 10.0

VIDEO_SUFFIXES = {
    ".mp4",
    ".m4v",
    ".mkv",
    ".mov",
    ".webm",
    ".avi",
    ".mpeg",
    ".mpg",
    ".ts",
    ".wmv",
}
AUDIO_SUFFIXES = {
    ".wav",
    ".flac",
    ".mp3",
    ".m4a",
    ".aac",
    ".ogg",
    ".opus",
    ".wma",
    ".aiff",
    ".aif",
    ".caf",
}


def tool(name: str) -> str:
    found = shutil.which(name)
    if not found:
        raise SumikoeError(
            ja=f"{name} が見つかりません。ffmpeg をインストールしてください。",
            en=f"{name} was not found. Install ffmpeg and make sure it is on PATH.",
        )
    return found


def is_video(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_SUFFIXES


def as_channels(audio: np.ndarray) -> np.ndarray:
    """Return float32 audio shaped ``(samples, channels)``."""
    y = np.nan_to_num(np.asarray(audio, dtype=np.float32))
    if y.ndim == 1:
        return y[:, None]
    if y.ndim != 2:
        raise SumikoeError(
            ja=f"音声の形が想定外です: {y.shape}",
            en=f"Unexpected audio shape: {y.shape}",
        )
    return y


def to_mono_1d(audio: np.ndarray) -> np.ndarray:
    y = as_channels(audio).astype(np.float64)
    return y.mean(axis=1)


def load_wav(path: Path) -> tuple[np.ndarray, int]:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return np.asarray(data, dtype=np.float32), int(sr)


def load_any(path: Path) -> tuple[np.ndarray, int]:
    """Read an audio file, falling back to ffmpeg when libsndfile cannot."""
    try:
        return load_wav(path)
    except Exception:
        wav = decode_with_ffmpeg(path)
        try:
            return load_wav(wav)
        finally:
            wav.unlink(missing_ok=True)


def save_wav(path: Path, audio: np.ndarray, sample_rate: int, *, subtype: str = "PCM_16") -> None:
    y = as_channels(audio)
    if subtype.startswith("PCM") and y.size:
        peak = float(np.max(np.abs(y)))
        if peak > 1.0:
            y = y / np.float32(peak)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y, sample_rate, subtype=subtype)


def resample_audio(audio: np.ndarray, orig_sr: int, new_sr: int) -> np.ndarray:
    y = as_channels(audio)
    if orig_sr == new_sr or y.shape[0] == 0:
        return y
    factor = math.gcd(int(orig_sr), int(new_sr))
    up = int(new_sr) // factor
    down = int(orig_sr) // factor
    out = signal.resample_poly(y, up, down, axis=0)
    return np.asarray(out, dtype=np.float32)


def frame_rms(mono: np.ndarray, sample_rate: int, win_ms: float = WIN_MS, hop_ms: float = HOP_MS) -> np.ndarray:
    y = np.asarray(mono, dtype=np.float64)
    if y.size == 0:
        return np.zeros(0, dtype=np.float64)
    win = max(1, int(sample_rate * win_ms / 1000))
    hop = max(1, int(sample_rate * hop_ms / 1000))
    if y.size < win:
        return np.array([math.sqrt(float(np.mean(y * y)) + 1e-20)])
    count = 1 + (y.size - win) // hop
    strides = (y.strides[0] * hop, y.strides[0])
    frames = np.lib.stride_tricks.as_strided(y, shape=(count, win), strides=strides)
    return np.sqrt(np.mean(frames * frames, axis=1) + 1e-20)


def rms_dbfs(audio: np.ndarray) -> float:
    mono = to_mono_1d(audio)
    if mono.size == 0:
        return -120.0
    rms = math.sqrt(float(np.mean(mono * mono)) + 1e-20)
    return float(20.0 * math.log10(rms))


def normalize_rms(audio: np.ndarray, target_dbfs: float, peak_db: float = -1.0) -> np.ndarray:
    y = as_channels(audio)
    mono = to_mono_1d(y)
    rms = math.sqrt(float(np.mean(mono * mono)) + 1e-20)
    if rms < 1e-8:
        return y
    target = 10 ** (target_dbfs / 20.0)
    out = y * np.float32(target / rms)
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    limit = 10 ** (peak_db / 20.0)
    if peak > limit > 0:
        out = out * np.float32(limit / peak)
    return np.asarray(out, dtype=np.float32)


def fade(audio: np.ndarray, sample_rate: int, ms: float = 10.0) -> np.ndarray:
    y = as_channels(audio).copy()
    n = int(sample_rate * ms / 1000)
    if n <= 1 or y.shape[0] < 2 * n:
        return y
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
    y[:n] *= ramp
    y[-n:] *= ramp[::-1]
    return y


def probe_duration(path: Path) -> float | None:
    ffprobe = tool("ffprobe")
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=nw=1:nk=1",
            str(path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    text = result.stdout.strip()
    if result.returncode != 0 or not text or text == "N/A":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def has_audio_stream(path: Path) -> bool:
    ffprobe = tool("ffprobe")
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            str(path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    return bool(result.stdout.strip())


def decode_with_ffmpeg(src: Path, dest: Path | None = None, sample_rate: int | None = None) -> Path:
    """Decode any media file to a PCM WAV. ``dest`` is a temp file when omitted."""
    ffmpeg = tool("ffmpeg")
    if dest is None:
        dest = src.with_suffix(".decoded.wav")
        # Keep the temp next to the source only when we own that folder.
        dest = Path(str(src) + ".sumikoe-decode.wav")
    cmd = [ffmpeg, "-hide_banner", "-nostdin", "-y", "-i", str(src), "-vn", "-c:a", "pcm_s16le"]
    if sample_rate:
        cmd.extend(["-ar", str(sample_rate)])
    cmd.append(str(dest))
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if result.returncode != 0 or not dest.exists():
        tail = (result.stderr or "").strip().splitlines()[-6:]
        detail = " ".join(tail)[-500:]
        raise SumikoeError(
            ja=f"音声の読み込みに失敗しました: {detail}",
            en=f"Could not decode audio: {detail}",
        )
    return dest


def extract_audio(src: Path, dest: Path, *, sample_rate: int = WORKING_SR, stream_index: int = 0) -> Path:
    """Pull one audio stream from audio or video into a 48 kHz PCM WAV.

    Channel count is kept (mono stays mono, stereo stays stereo) so a later
    Gaudio pass can use the stereo image when isolation is skipped. The
    Voice Isolator itself mixes to mono.
    """
    if stream_index < 0:
        raise SumikoeError(
            ja="音声トラック番号は 0 以上にしてください。",
            en="The audio stream index must be 0 or greater.",
        )
    if not src.is_file():
        raise SumikoeError(
            ja=f"ファイルがありません: {src}",
            en=f"File not found: {src}",
        )
    if not has_audio_stream(src):
        raise SumikoeError(
            ja=f"音声トラックがありません: {src.name}",
            en=f"No audio stream in {src.name}",
        )
    ffmpeg = tool("ffmpeg")
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-nostdin",
        "-y",
        "-i",
        str(src),
        "-map",
        f"0:a:{stream_index}",
        "-vn",
        "-c:a",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        str(dest),
    ]
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if result.returncode != 0 or not dest.exists():
        tail = (result.stderr or "").strip().splitlines()[-8:]
        detail = " ".join(tail)[-500:]
        raise SumikoeError(
            ja=f"音声の抽出に失敗しました（トラック {stream_index}）: {detail}",
            en=f"Could not extract audio stream {stream_index}: {detail}",
        )
    return dest
