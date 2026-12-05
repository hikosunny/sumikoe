import json
import zipfile

import numpy as np
import soundfile as sf

from sumikoe.audioio import load_wav, save_wav
from sumikoe.pipeline import Pipeline
from sumikoe.postprocess import PostConfig
from tests.media import dialogue_bursts, write_wav


def test_order_is_isolate_then_gaudio_then_clips(tmp_path):
    src = write_wav(tmp_path / "scene.wav", dialogue_bursts())
    events: list[str] = []

    class Isolator:
        name = "custom"

        def isolate(self, source, dest):
            events.append("isolate")
            audio, sample_rate = load_wav(source)
            save_wav(dest, audio * 0.5, sample_rate, subtype="FLOAT")

    class Separator:
        name = "custom"

        def separate(self, source, dest, mode, duration_sec=None):
            events.append(f"gaudio:{mode}")
            audio, sample_rate = load_wav(source)
            # Isolation already halved the peaks. This must not see the raw file.
            assert float(np.max(np.abs(audio))) < 0.2
            save_wav(dest, audio, sample_rate, subtype="FLOAT")

    dataset = Pipeline(
        output_dir=tmp_path / "out",
        post=PostConfig(min_sec=2, max_sec=15, target_sec=8, min_contrast_db=6),
        isolator=Isolator(),
        separator=Separator(),
    ).run([src])

    assert events == ["isolate", "gaudio:dme"]
    assert dataset.clips
    assert dataset.zip_path is not None
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["options"]["gaudio_product"] == "gsep_dme_dtrack_v1"
    assert "api_key" not in json.dumps(manifest)
    with zipfile.ZipFile(dataset.zip_path) as archive:
        names = set(archive.namelist())
    assert "CONSENT.txt" in names
    assert "manifest.json" in names
    assert any(name.startswith("wavs/") for name in names)
    saved = sf.read(tmp_path / "out" / dataset.clips[0].path)
    assert abs(saved[0].shape[0] / saved[1] - dataset.clips[0].duration_sec) < 0.05


def test_stages_can_be_skipped_and_the_key_is_not_written(tmp_path, monkeypatch):
    secret = "super-secret-key-xyz"
    monkeypatch.setenv("GAUDIO_API_KEY", secret)
    src = write_wav(tmp_path / "scene.wav", dialogue_bursts())
    events: list[str] = []

    class Separator:
        name = "custom"

        def separate(self, source, dest, mode, duration_sec=None):
            events.append(mode)
            audio, sample_rate = load_wav(source)
            save_wav(dest, audio, sample_rate, subtype="FLOAT")

    out = tmp_path / "out"
    dataset = Pipeline(
        output_dir=out,
        post=PostConfig(min_sec=2, max_sec=15, target_sec=8),
        gaudio_mode="vocal",
        skip_isolate=True,
        separator=Separator(),
    ).run([src])

    assert events == ["vocal"]
    assert dataset.clips
    blob = "\n".join(path.read_text(encoding="utf-8", errors="ignore") for path in out.rglob("*") if path.suffix in {".json", ".csv", ".txt"})
    assert secret not in blob


def test_long_stem_is_shortened_and_prefix_wins(tmp_path):
    src = write_wav(tmp_path / f"{'ab12' * 16}.wav", dialogue_bursts())
    shortened = Pipeline(
        output_dir=tmp_path / "short",
        post=PostConfig(min_sec=2, max_sec=15, target_sec=8),
    ).run([src])
    named = Pipeline(
        output_dir=tmp_path / "named",
        post=PostConfig(min_sec=2, max_sec=15, target_sec=8),
        prefix="scene",
    ).run([src])

    assert shortened.clips[0].id.startswith("ab12" * 6)
    assert "ab12" * 7 not in shortened.clips[0].id
    assert named.clips[0].id == "scene_0001"
    assert shortened.trimmed_silence_sec > 0


def test_progress_names_each_stage(tmp_path):
    src = write_wav(tmp_path / "scene.wav", dialogue_bursts())
    events = []
    Pipeline(
        output_dir=tmp_path / "out",
        post=PostConfig(min_sec=2, max_sec=15, target_sec=8),
        on_stage=events.append,
    ).run([src])

    done = [event.stage for event in events if event.phase == "done"]
    assert done == ["extract", "isolate", "gaudio_upload", "gaudio_wait", "gaudio_download", "clip"]
    assert all(event.elapsed >= 0 for event in events)


def test_batch_of_two_files(tmp_path):
    one = write_wav(tmp_path / "a.wav", dialogue_bursts())
    two = write_wav(tmp_path / "b.wav", dialogue_bursts())
    dataset = Pipeline(
        output_dir=tmp_path / "out",
        post=PostConfig(min_sec=2, max_sec=15, target_sec=8),
    ).run([one, two])

    sources = {clip.source for clip in dataset.clips}
    assert sources == {"a.wav", "b.wav"}
