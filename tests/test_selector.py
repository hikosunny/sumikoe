import numpy as np
import pytest

from sumikoe.demucs_sep import DemucsSeparator, audio_from_stem
from sumikoe.errors import SumikoeError
from sumikoe.pipeline import Pipeline
from sumikoe.postprocess import PostConfig
from sumikoe.selector import resolve_demucs_model, resolve_separator
from tests.media import dialogue_bursts, write_wav


def test_separator_defaults_to_demucs_without_a_key_and_gaudio_with_one():
    assert resolve_separator(None, has_api_key=False) == "demucs"
    assert resolve_separator(None, has_api_key=True) == "gaudio"
    assert resolve_separator("demucs", has_api_key=True) == "demucs"
    assert resolve_separator("gaudio", has_api_key=False) == "gaudio"


def test_separator_env_overrides_the_key_rule(monkeypatch):
    monkeypatch.setenv("SUMIKOE_SEPARATOR", "demucs")
    assert resolve_separator(None, has_api_key=True) == "demucs"
    monkeypatch.setenv("SUMIKOE_SEPARATOR", "gaudio")
    assert resolve_separator(None, has_api_key=False) == "gaudio"


def test_unknown_separator_and_model_are_rejected():
    with pytest.raises(SumikoeError):
        resolve_separator("spleeter", has_api_key=False)
    with pytest.raises(SumikoeError):
        resolve_demucs_model("not-a-model")
    assert resolve_demucs_model(None) == "htdemucs"
    assert resolve_demucs_model("htdemucs_ft") == "htdemucs_ft"


def test_demucs_model_env(monkeypatch):
    monkeypatch.setenv("SUMIKOE_DEMUCS_MODEL", "htdemucs_ft")
    assert resolve_demucs_model(None) == "htdemucs_ft"
    assert resolve_demucs_model("htdemucs") == "htdemucs"


def test_demucs_keeps_the_vocals_stem_and_reports_progress(tmp_path, monkeypatch):
    seen = {}

    class FakeSeparator:
        samplerate = 44100

        def separate_tensor(self, wav, sample_rate):
            seen["sample_rate"] = sample_rate
            seen["shape"] = tuple(wav.shape)
            vocals = np.full((2, 64), 0.2, dtype=np.float32)
            other = np.zeros((2, 64), dtype=np.float32)
            return wav, {"vocals": vocals, "drums": other, "bass": other, "other": other}

    monkeypatch.setattr("sumikoe.demucs_sep._load_separator", lambda model, device: FakeSeparator())
    monkeypatch.setattr(
        "sumikoe.demucs_sep._to_model_input",
        lambda audio: np.asarray(audio, dtype=np.float32).T,
    )
    src = write_wav(tmp_path / "iso48.wav", np.zeros(4800, dtype=np.float32), 48000)
    events = []
    DemucsSeparator(model="htdemucs", device="cpu").separate(
        src,
        tmp_path / "vocals.wav",
        on_progress=lambda *item: events.append(item),
    )

    assert seen["sample_rate"] == 48000
    assert seen["shape"][0] < seen["shape"][-1]
    from sumikoe.audioio import load_wav

    audio, rate = load_wav(tmp_path / "vocals.wav")
    assert rate == 44100
    assert audio.shape[1] == 2
    assert events[0][0] == "demucs" and events[0][1] == "start"
    assert events[-1][0] == "demucs" and events[-1][1] == "done"
    stem = audio_from_stem(np.ones((2, 8), dtype=np.float32))
    assert stem.shape == (8, 2)


def test_pipeline_uses_the_demucs_mock_instead_of_gaudio(tmp_path):
    from sumikoe.demucs_sep import MockDemucs

    src = write_wav(tmp_path / "scene.wav", dialogue_bursts())
    events = []
    dataset = Pipeline(
        output_dir=tmp_path / "out",
        post=PostConfig(min_sec=2, max_sec=15, target_sec=8),
        separator=MockDemucs(),
        on_stage=events.append,
    ).run([src])
    done = [event.stage for event in events if event.phase == "done"]
    assert "demucs" in done
    assert "gaudio_upload" not in done
    assert dataset.previews[0].separator_backend == "demucs"
    assert dataset.clips
