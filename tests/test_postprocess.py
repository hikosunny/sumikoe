import numpy as np

from sumikoe.postprocess import PostConfig, pause_contrast_db, render, speech_regions, split_long


SR = 16000


def _cfg(**kwargs) -> PostConfig:
    base = dict(min_sec=3, max_sec=15, target_sec=8, pause_ms=350, sample_rate=SR, min_contrast_db=6)
    base.update(kwargs)
    return PostConfig(**base)


def _bursts(count, burst_sec, gap_sec, level=0.25) -> np.ndarray:
    """Noise with short dips inside each burst, then a real sentence gap.

    The dips keep a single utterance from looking like a flat music bed.
    They are much shorter than ``pause_ms``, so they do not split the line.
    """
    rng = np.random.default_rng(1)
    pieces = []
    on = int(0.07 * SR)
    off = int(0.04 * SR)
    cycle = on + off
    for _ in range(count):
        n = int(burst_sec * SR)
        noise = rng.uniform(-level, level, n).astype(np.float32)
        envelope = np.zeros(n, dtype=np.float32)
        cursor = 0
        while cursor < n:
            envelope[cursor : cursor + on] = 1.0
            cursor += cycle
        pieces.append(noise * envelope)
        pieces.append(np.zeros(int(gap_sec * SR), dtype=np.float32))
    return np.concatenate(pieces)


def test_sentence_gaps_split_and_short_gaps_do_not():
    split = speech_regions(_bursts(2, 1.0, 0.5), SR, _cfg())
    bridged = speech_regions(_bursts(2, 1.0, 0.1), SR, _cfg())

    assert len(split) == 2
    assert len(bridged) == 1


def test_pack_respects_min_and_max():
    audio = _bursts(2, 2.0, 0.5)
    short_max = render(audio, SR, _cfg(min_sec=1, max_sec=3, target_sec=2))
    long_max = render(audio, SR, _cfg(min_sec=1, max_sec=15, target_sec=8))

    assert len(short_max.clips) == 2
    assert len(long_max.clips) == 1
    for clip in short_max.clips:
        assert 1 <= (clip.end_sec - clip.start_sec) <= 3.2


def test_long_run_snaps_toward_a_pause():
    silence_at = int(3.0 * SR)
    gap = int(0.4 * SR)
    rng = np.random.default_rng(2)
    mono = rng.uniform(-0.2, 0.2, int(6 * SR)).astype(np.float32)
    mono[silence_at : silence_at + gap] = 0
    pieces = split_long(0, mono.size, mono, SR, _cfg(max_sec=4, min_sec=1))

    assert len(pieces) == 2
    cut = pieces[0][1] / SR
    assert 2.6 < cut < 3.5


def test_residual_bed_is_dropped_and_clean_dialogue_is_kept():
    clean = _bursts(4, 1.0, 0.4)
    bed = np.random.default_rng(3).uniform(-0.2, 0.2, int(6 * SR)).astype(np.float32)

    assert pause_contrast_db(clean, SR) > 12
    assert pause_contrast_db(bed, SR) < 4

    kept = render(clean, SR, _cfg(min_sec=2, max_sec=15, target_sec=8))
    dropped = render(bed, SR, _cfg(min_sec=2, max_sec=15, target_sec=8))

    assert kept.clips
    assert not dropped.clips
    assert dropped.rejected
    assert all(item.reason == "residual_bed" for item in dropped.rejected)


def test_trimmed_silence_is_separate_from_rejected_clips():
    packed = render(_bursts(2, 2.0, 0.5), SR, _cfg(min_sec=1, max_sec=15, target_sec=8))
    bed = np.random.default_rng(9).uniform(-0.2, 0.2, int(4 * SR)).astype(np.float32)
    dropped = render(bed, SR, _cfg(min_sec=2, max_sec=15, target_sec=8))

    assert packed.clips
    assert packed.trimmed_sec > 0.25
    assert not packed.rejected
    assert dropped.rejected
    assert not dropped.clips
    assert dropped.trimmed_sec < 0.35


def test_too_short_line_is_rejected():
    audio = _bursts(1, 0.6, 0.2)
    result = render(audio, SR, _cfg(min_sec=3, max_sec=15, target_sec=8))

    assert not result.clips
    assert result.rejected[0].reason == "too_short"


def test_loudness_lands_near_the_target():
    audio = _bursts(4, 1.0, 0.4, level=0.02)
    result = render(audio, SR, _cfg(min_sec=2, loudness_dbfs=-20))

    assert result.clips
    for clip in result.clips:
        assert abs(clip.loudness_dbfs - (-20)) < 1.5
        assert clip.sample_rate == SR
        assert clip.audio.shape[1] == 1


def test_contrast_zero_keeps_a_flat_bed():
    bed = np.random.default_rng(4).uniform(-0.2, 0.2, int(4 * SR)).astype(np.float32)
    result = render(bed, SR, _cfg(min_sec=2, max_sec=15, min_contrast_db=0))

    assert result.clips
    assert not any(item.reason == "residual_bed" for item in result.rejected)
