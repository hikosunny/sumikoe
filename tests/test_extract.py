import numpy as np
import pytest

from sumikoe.audioio import extract_audio, load_wav, rms_dbfs
from sumikoe.errors import SumikoeError
from tests.media import dialogue_bursts, mux_two_streams, mux_video, tone, write_wav


def test_wav_and_video_extract_keep_the_dialogue(tmp_path):
    audio = dialogue_bursts()
    wav = write_wav(tmp_path / "dialogue.wav", audio)
    extracted = extract_audio(wav, tmp_path / "from-wav.wav")
    data, sample_rate = load_wav(extracted)
    assert sample_rate == 48000
    assert data.shape[0] > sample_rate

    mkv = tmp_path / "episode.mkv"
    mp4 = tmp_path / "episode.mp4"
    try:
        mux_video(wav, mkv, audio_codec="pcm_s16le")
        mux_video(wav, mp4, audio_codec="aac")
    except RuntimeError as exc:
        pytest.skip(f"ffmpeg could not mux a video: {exc}")

    for video in (mkv, mp4):
        out = extract_audio(video, tmp_path / f"{video.stem}-audio.wav")
        decoded, rate = load_wav(out)
        assert rate == 48000
        assert decoded.shape[0] > rate
        assert rms_dbfs(decoded) > -40


def test_audio_stream_index_selects_the_track(tmp_path):
    quiet = write_wav(tmp_path / "quiet.wav", np.zeros(48000, dtype=np.float32))
    loud = write_wav(tmp_path / "loud.wav", tone(48000, 1.0, 440, 0.5))
    video = tmp_path / "dual.mp4"
    try:
        mux_two_streams(quiet, loud, video)
    except RuntimeError as exc:
        pytest.skip(f"ffmpeg could not mux two streams: {exc}")

    first = extract_audio(video, tmp_path / "first.wav", stream_index=0)
    second = extract_audio(video, tmp_path / "second.wav", stream_index=1)
    assert rms_dbfs(load_wav(first)[0]) < rms_dbfs(load_wav(second)[0]) - 10


def test_missing_audio_is_an_error(tmp_path):
    silent_video = tmp_path / "picture.mkv"
    from tests.media import ffmpeg

    try:
        ffmpeg("-f", "lavfi", "-i", "color=c=black:s=160x120:r=8:d=0.4", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(silent_video))
    except RuntimeError as exc:
        pytest.skip(str(exc))

    with pytest.raises(SumikoeError) as caught:
        extract_audio(silent_video, tmp_path / "none.wav")
    assert "audio" in caught.value.en.lower() or "音声" in caught.value.ja
