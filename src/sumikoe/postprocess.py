"""Cut separated dialogue into clone-training clips.

Defaults assume spoken lines, not songs: split on sentence-length pauses,
keep clips about 3–15 seconds, and drop a clip when the quietest part is
still nearly as loud as the loudest part (a music or effects bed that
separation did not remove).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from sumikoe.audioio import fade, frame_rms, normalize_rms, resample_audio, rms_dbfs, to_mono_1d
from sumikoe.errors import SumikoeError


@dataclass
class PostConfig:
    min_sec: float = 3.0
    max_sec: float = 15.0
    target_sec: float = 8.0
    pause_ms: float = 350.0
    pad_ms: float = 80.0
    relative_silence_db: float = 30.0
    min_contrast_db: float = 6.0
    loudness_dbfs: float = -20.0
    sample_rate: int = 44100
    mono: bool = True

    def validate(self) -> None:
        if self.min_sec <= 0 or self.max_sec <= 0:
            raise SumikoeError(
                ja="クリップの長さは 0 より大きくしてください。",
                en="Clip lengths must be greater than zero.",
            )
        if self.min_sec > self.max_sec:
            raise SumikoeError(
                ja="最短クリップが最長より長くなっています。",
                en="The minimum clip length is longer than the maximum.",
            )
        if not self.min_sec <= self.target_sec <= self.max_sec:
            raise SumikoeError(
                ja="目安の長さは最短と最長のあいだにしてください。",
                en="The target length must sit between the minimum and the maximum.",
            )
        if self.pause_ms < 0 or self.pad_ms < 0:
            raise SumikoeError(
                ja="無音の長さと余白は 0 以上にしてください。",
                en="Pause and padding must be zero or positive.",
            )
        if not 8000 <= int(self.sample_rate) <= 96000:
            raise SumikoeError(
                ja="サンプルレートは 8000 から 96000 のあいだにしてください。",
                en="Sample rate must be between 8000 and 96000.",
            )


@dataclass
class RenderedClip:
    start_sec: float
    end_sec: float
    audio: np.ndarray
    contrast_db: float
    loudness_dbfs: float
    sample_rate: int


@dataclass
class Rejection:
    start_sec: float
    end_sec: float
    reason: str
    contrast_db: float | None = None


@dataclass
class RenderResult:
    clips: list[RenderedClip] = field(default_factory=list)
    rejected: list[Rejection] = field(default_factory=list)
    trimmed_sec: float = 0.0


def pause_contrast_db(audio: np.ndarray, sample_rate: int) -> float:
    """How many dB the loud frames sit above the quiet frames.

    Speech with real gaps scores high. A leftover music or effects bed lifts
    the quiet frames, so the number collapses. This is an energy check, not
    a classifier: heavily compressed dialogue with almost no dynamics can
    score low too. Set the threshold to 0 to keep those clips.
    """
    mono = to_mono_1d(audio)
    if mono.size == 0:
        return 0.0
    levels = frame_rms(mono, sample_rate)
    if levels.size == 0:
        return 0.0
    hi = float(np.percentile(levels, 80))
    lo = float(np.percentile(levels, 20))
    if hi < 1e-6:
        return 0.0
    return float(20.0 * math.log10(hi / max(lo, 1e-8)))


def _true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    if mask.size == 0:
        return []
    padded = np.concatenate([[False], mask, [False]])
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return [(int(a), int(b)) for a, b in zip(starts, ends)]


def speech_regions(audio: np.ndarray, sample_rate: int, cfg: PostConfig) -> list[tuple[int, int]]:
    """Utterances split on pauses at least ``pause_ms`` long.

    Shorter dips (word gaps, breaths) stay inside the utterance so a sentence
    is not shredded.
    """
    mono = to_mono_1d(audio)
    if mono.size == 0:
        return []
    levels = frame_rms(mono, sample_rate)
    if levels.size == 0:
        return []
    peak = float(np.max(levels))
    if peak < 1e-5:
        return []
    relative = peak * (10 ** (-cfg.relative_silence_db / 20.0))
    threshold = max(relative, 1e-4)
    hop = max(1, int(sample_rate * 10 / 1000))
    win = max(1, int(sample_rate * 20 / 1000))
    mask = np.zeros(mono.size, dtype=bool)
    for index, loud in enumerate(levels >= threshold):
        if not loud:
            continue
        start = index * hop
        end = min(mono.size, start + win)
        mask[start:end] = True
    runs = _true_runs(mask)
    if not runs:
        return []
    min_pause = int(cfg.pause_ms * sample_rate / 1000)
    merged: list[tuple[int, int]] = [runs[0]]
    for start, end in runs[1:]:
        prev_start, prev_end = merged[-1]
        if start - prev_end < min_pause:
            merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))
    min_utt = int(0.2 * sample_rate)
    return [(a, b) for a, b in merged if b - a >= min_utt]


def _snap_cut(mono: np.ndarray, pos: int, sample_rate: int, radius_ms: float = 250.0) -> int:
    radius = int(sample_rate * radius_ms / 1000)
    win = max(1, int(sample_rate * 0.01))
    lo = max(0, pos - radius)
    hi = min(mono.size - win, pos + radius)
    if hi <= lo:
        return int(np.clip(pos, 0, max(0, mono.size - 1)))
    best = pos
    best_energy = None
    step = max(1, win // 2)
    for index in range(lo, hi, step):
        window = mono[index : index + win]
        energy = float(np.dot(window, window))
        if best_energy is None or energy < best_energy:
            best_energy = energy
            best = index
    return best


def split_long(start: int, end: int, mono: np.ndarray, sample_rate: int, cfg: PostConfig) -> list[tuple[int, int]]:
    """Break one long run into pieces no longer than ``max_sec``.

    Interior cuts prefer a nearby quiet sample so a vowel is less likely to
    be sliced in half. If snapping would exceed the max, the even split is kept.
    """
    dur = end - start
    max_n = max(1, int(round(cfg.max_sec * sample_rate)))
    pieces_n = max(1, int(math.ceil(dur / max_n)))
    if pieces_n == 1:
        return [(start, end)]
    step = dur / pieces_n
    even = []
    for index in range(pieces_n):
        a = start + int(round(index * step))
        b = start + int(round((index + 1) * step))
        if b > a:
            even.append((a, b))
    cuts = [start]
    floor = int(0.3 * sample_rate)
    for index in range(1, pieces_n):
        nominal = start + int(round(index * step))
        snapped = _snap_cut(mono, nominal, sample_rate)
        snapped = min(max(snapped, cuts[-1] + floor), end - floor)
        cuts.append(snapped)
    cuts.append(end)
    snapped_pieces = [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] > cuts[i]]
    if any(b - a > max_n for a, b in snapped_pieces):
        return even
    return snapped_pieces


def pack_regions(
    regions: list[tuple[int, int]],
    mono: np.ndarray,
    sample_rate: int,
    cfg: PostConfig,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Group utterances into clips. Returns ``(kept, too_short)`` without padding."""
    max_n = int(round(cfg.max_sec * sample_rate))
    min_n = int(round(cfg.min_sec * sample_rate))
    target_n = int(round(cfg.target_sec * sample_rate))
    pieces: list[tuple[int, int]] = []
    for start, end in regions:
        if end - start > max_n:
            pieces.extend(split_long(start, end, mono, sample_rate, cfg))
        else:
            pieces.append((start, end))
    groups: list[list[tuple[int, int]]] = []
    current: list[tuple[int, int]] = []
    for piece in pieces:
        if not current:
            current = [piece]
            continue
        if piece[1] - current[0][0] > max_n:
            groups.append(current)
            current = [piece]
            continue
        current.append(piece)
        if piece[1] - current[0][0] >= target_n:
            groups.append(current)
            current = []
    if current:
        groups.append(current)
    kept: list[tuple[int, int]] = []
    short: list[tuple[int, int]] = []
    for group in groups:
        span = (group[0][0], group[-1][1])
        if span[1] - span[0] < min_n:
            short.append(span)
        else:
            kept.append(span)
    return kept, short


def render(audio: np.ndarray, sample_rate: int, cfg: PostConfig) -> RenderResult:
    """Trim on pauses, drop a loud residual bed, normalize, and resample."""
    cfg.validate()
    y = np.asarray(audio, dtype=np.float32)
    if y.ndim == 1:
        y = y[:, None]
    if y.ndim != 2:
        raise SumikoeError(
            ja=f"音声の形が想定外です: {y.shape}",
            en=f"Unexpected audio shape: {y.shape}",
        )
    mono = to_mono_1d(y)
    regions = speech_regions(y, sample_rate, cfg)
    kept, shorts = pack_regions(regions, mono, sample_rate, cfg)
    result = RenderResult()
    for start, end in shorts:
        result.rejected.append(Rejection(start / sample_rate, end / sample_rate, "too_short", None))
    pad = int(round(cfg.pad_ms * sample_rate / 1000))
    total = y.shape[0]
    quiet = 10 ** (-50 / 20)
    for start, end in kept:
        contrast = pause_contrast_db(y[start:end], sample_rate)
        if cfg.min_contrast_db > 0 and contrast < cfg.min_contrast_db:
            result.rejected.append(
                Rejection(start / sample_rate, end / sample_rate, "residual_bed", contrast)
            )
            continue
        cut_start = max(0, start - pad)
        cut_end = min(total, end + pad)
        clip = y[cut_start:cut_end]
        if cfg.mono and clip.shape[1] > 1:
            clip = clip.mean(axis=1, keepdims=True).astype(np.float32)
        peak = float(np.max(np.abs(clip))) if clip.size else 0.0
        if peak < quiet:
            result.rejected.append(
                Rejection(cut_start / sample_rate, cut_end / sample_rate, "too_quiet", contrast)
            )
            continue
        clip = resample_audio(clip, sample_rate, cfg.sample_rate)
        clip = fade(clip, cfg.sample_rate, 10)
        clip = normalize_rms(clip, cfg.loudness_dbfs)
        result.clips.append(
            RenderedClip(
                start_sec=cut_start / sample_rate,
                end_sec=cut_end / sample_rate,
                audio=clip,
                contrast_db=contrast,
                loudness_dbfs=rms_dbfs(clip),
                sample_rate=cfg.sample_rate,
            )
        )
    result.trimmed_sec = trimmed_silence_sec(y.shape[0] / sample_rate, result)
    return result


def trimmed_silence_sec(source_sec: float, result: RenderResult) -> float:
    """Silence cut out of the file, not clips rejected for length or a leftover bed.

    A pause that stays inside a clip is not counted. A span listed in
    ``rejected`` is not counted either.
    """
    spans = [(clip.start_sec, clip.end_sec) for clip in result.clips]
    spans.extend((item.start_sec, item.end_sec) for item in result.rejected)
    kept = _union_length(spans)
    return max(0.0, float(source_sec) - kept)


def _union_length(spans: list[tuple[float, float]]) -> float:
    ordered = sorted((start, end) for start, end in spans if end > start)
    if not ordered:
        return 0.0
    total = 0.0
    cur_start, cur_end = ordered[0]
    for start, end in ordered[1:]:
        if start <= cur_end:
            cur_end = max(cur_end, end)
        else:
            total += cur_end - cur_start
            cur_start, cur_end = start, end
    total += cur_end - cur_start
    return total


def export_whole(audio: np.ndarray, sample_rate: int, cfg: PostConfig) -> RenderedClip:
    """Used when clip-splitting is skipped: one normalized file, no bed check."""
    cfg.validate()
    y = np.asarray(audio, dtype=np.float32)
    if y.ndim == 1:
        y = y[:, None]
    if cfg.mono and y.shape[1] > 1:
        y = y.mean(axis=1, keepdims=True).astype(np.float32)
    contrast = pause_contrast_db(y, sample_rate)
    y = resample_audio(y, sample_rate, cfg.sample_rate)
    y = fade(y, cfg.sample_rate, 10)
    y = normalize_rms(y, cfg.loudness_dbfs)
    duration = y.shape[0] / cfg.sample_rate if cfg.sample_rate else 0.0
    return RenderedClip(
        start_sec=0.0,
        end_sec=duration,
        audio=y,
        contrast_db=contrast,
        loudness_dbfs=rms_dbfs(y),
        sample_rate=cfg.sample_rate,
    )
