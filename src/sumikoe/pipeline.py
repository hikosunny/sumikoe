"""Isolate, then separate dialogue, then cut clips.

The order is fixed. Stages can be skipped. They are not reordered: isolation
first removes noise and reverb while keeping timbre and breaths, and Gaudio
DME then pulls dialogue out of music and effects.
"""

from __future__ import annotations

import re
import shutil
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from sumikoe.audioio import AUDIO_SUFFIXES, VIDEO_SUFFIXES, extract_audio, load_any, probe_duration, save_wav
from sumikoe.errors import SumikoeError
from sumikoe.gaudio import MODES, MockGaudio
from sumikoe.isolate import MockIsolator
from sumikoe.manifest import ClipRecord, Manifest, RejectRecord, write_manifest
from sumikoe.postprocess import PostConfig, export_whole, render

CONSENT_TXT = """澄み声 / Sumikoe
権利と同意がある声だけをクローンしてください。このデータセットを作った人が、利用権と話者の同意を確認する必要があります。澄み声はその確認をしません。

Only clone voices you have the rights and consent to use. The person who built this dataset is responsible for those rights. Sumikoe does not check them.
"""


@dataclass
class SourcePreview:
    source: str
    media: Path
    extracted: Path | None = None
    isolated: Path | None = None
    separated: Path | None = None
    ran_isolate: bool = False
    ran_gaudio: bool = False
    ran_post: bool = False
    gaudio_mocked: bool = False
    isolate_mocked: bool = False
    error_ja: str | None = None
    error_en: str | None = None


@dataclass
class Dataset:
    output_dir: Path
    clips: list[ClipRecord] = field(default_factory=list)
    rejected: list[RejectRecord] = field(default_factory=list)
    previews: list[SourcePreview] = field(default_factory=list)
    zip_path: Path | None = None
    manifest_path: Path | None = None
    failures: list[tuple[str, str, str]] = field(default_factory=list)


def safe_stem(path: Path) -> str:
    stem = re.sub(r"[^\w.-]+", "_", path.stem, flags=re.UNICODE).strip("._")
    return stem or "audio"


def _accept(path: Path) -> None:
    suffix = path.suffix.lower()
    if suffix not in VIDEO_SUFFIXES and suffix not in AUDIO_SUFFIXES:
        raise SumikoeError(
            ja=f"未対応の形式です: {path.name}",
            en=f"Unsupported format: {path.name}",
        )


@dataclass
class Pipeline:
    output_dir: Path
    post: PostConfig = field(default_factory=PostConfig)
    gaudio_mode: str = "dme"
    skip_isolate: bool = False
    skip_gaudio: bool = False
    skip_post: bool = False
    audio_stream: int = 0
    isolator: object | None = None
    separator: object | None = None
    on_stage: object | None = None

    def __post_init__(self) -> None:
        if self.gaudio_mode not in MODES:
            raise SumikoeError(
                ja=f"未知の Gaudio モードです: {self.gaudio_mode}",
                en=f"Unknown Gaudio mode: {self.gaudio_mode}",
            )
        self.post.validate()
        if self.isolator is None and not self.skip_isolate:
            self.isolator = MockIsolator()
        if self.separator is None and not self.skip_gaudio:
            self.separator = MockGaudio()

    def run(self, inputs: list[Path]) -> Dataset:
        if not inputs:
            raise SumikoeError(
                ja="ファイルが指定されていません。",
                en="No input files were given.",
            )
        out = self.output_dir
        wavs = out / "wavs"
        work = out / "work"
        if wavs.exists():
            shutil.rmtree(wavs)
        if work.exists():
            shutil.rmtree(work)
        wavs.mkdir(parents=True, exist_ok=True)
        work.mkdir(parents=True, exist_ok=True)
        dataset = Dataset(output_dir=out)
        seen: dict[str, int] = {}
        for src in inputs:
            preview = SourcePreview(source=src.name, media=src)
            dataset.previews.append(preview)
            try:
                _accept(src)
                self._one(src, work, wavs, dataset, preview, seen)
            except SumikoeError as exc:
                preview.error_ja = exc.ja
                preview.error_en = exc.en
                dataset.failures.append((src.name, exc.ja, exc.en))
        manifest = Manifest(
            clips=dataset.clips,
            rejected=dataset.rejected,
            sources=[item.source for item in dataset.previews],
            options=self._public_options(),
        )
        json_path, _, _ = write_manifest(manifest, out)
        dataset.manifest_path = json_path
        dataset.zip_path = self._zip(out)
        return dataset

    def _public_options(self) -> dict[str, object]:
        separator = self.separator
        isolator = self.isolator
        return {
            "order": ["extract", "isolate", "gaudio", "post"],
            "gaudio_mode": self.gaudio_mode,
            "gaudio_product": MODES[self.gaudio_mode]["product"],
            "skip_isolate": self.skip_isolate,
            "skip_gaudio": self.skip_gaudio,
            "skip_post": self.skip_post,
            "isolate": getattr(isolator, "name", "skipped" if self.skip_isolate else "custom"),
            "gaudio": getattr(separator, "name", "skipped" if self.skip_gaudio else "custom"),
            "audio_stream": self.audio_stream,
            "min_sec": self.post.min_sec,
            "max_sec": self.post.max_sec,
            "target_sec": self.post.target_sec,
            "pause_ms": self.post.pause_ms,
            "min_contrast_db": self.post.min_contrast_db,
            "loudness_dbfs": self.post.loudness_dbfs,
            "sample_rate": self.post.sample_rate,
            "mono": self.post.mono,
        }

    def _stage(self, name: str) -> None:
        if callable(self.on_stage):
            self.on_stage(name)

    def _one(
        self,
        src: Path,
        work: Path,
        wavs: Path,
        dataset: Dataset,
        preview: SourcePreview,
        seen: dict[str, int],
    ) -> None:
        stem = safe_stem(src)
        seen[stem] = seen.get(stem, 0) + 1
        if seen[stem] > 1:
            stem = f"{stem}_{seen[stem]}"
        folder = work / stem
        folder.mkdir(parents=True, exist_ok=True)
        self._stage(f"extract:{src.name}")
        extracted = extract_audio(
            src,
            folder / "00_extracted.wav",
            stream_index=self.audio_stream,
        )
        preview.extracted = extracted
        current = extracted
        duration = probe_duration(extracted)

        if not self.skip_isolate:
            self._stage(f"isolate:{src.name}")
            isolated = folder / "01_isolated.wav"
            self.isolator.isolate(current, isolated)  # type: ignore[union-attr]
            preview.isolated = isolated
            preview.ran_isolate = True
            preview.isolate_mocked = getattr(self.isolator, "name", "") == "mock"
            current = isolated

        if not self.skip_gaudio:
            self._stage(f"gaudio:{src.name}")
            upload = folder / "01b_upload.wav"
            audio, sample_rate = load_any(current)
            save_wav(upload, audio, sample_rate, subtype="PCM_16")
            separated = folder / "02_separated.wav"
            self.separator.separate(  # type: ignore[union-attr]
                upload,
                separated,
                self.gaudio_mode,
                duration_sec=duration,
            )
            preview.separated = separated
            preview.ran_gaudio = True
            preview.gaudio_mocked = getattr(self.separator, "name", "") == "mock"
            current = separated

        self._stage(f"post:{src.name}")
        audio, sample_rate = load_any(current)
        if self.skip_post:
            rendered = [export_whole(audio, sample_rate, self.post)]
            rejected = []
            preview.ran_post = False
        else:
            outcome = render(audio, sample_rate, self.post)
            rendered = outcome.clips
            rejected = outcome.rejected
            preview.ran_post = True
        for index, clip in enumerate(rendered, start=1):
            clip_id = f"{stem}_{index:04d}"
            rel = f"wavs/{clip_id}.wav"
            dest = wavs / f"{clip_id}.wav"
            save_wav(dest, clip.audio, clip.sample_rate, subtype="PCM_16")
            channels = 1 if clip.audio.ndim == 1 else int(clip.audio.shape[1])
            duration_sec = clip.audio.shape[0] / clip.sample_rate
            dataset.clips.append(
                ClipRecord(
                    id=clip_id,
                    source=src.name,
                    path=rel,
                    start_sec=clip.start_sec,
                    end_sec=clip.end_sec,
                    duration_sec=duration_sec,
                    sample_rate=clip.sample_rate,
                    channels=channels,
                    pause_contrast_db=clip.contrast_db,
                    loudness_dbfs=clip.loudness_dbfs,
                )
            )
        for item in rejected:
            dataset.rejected.append(
                RejectRecord(
                    source=src.name,
                    start_sec=item.start_sec,
                    end_sec=item.end_sec,
                    reason=item.reason,
                    pause_contrast_db=item.contrast_db,
                )
            )

    def _zip(self, out: Path) -> Path:
        zip_path = out / "dataset.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("CONSENT.txt", CONSENT_TXT)
            for name in ("manifest.json", "manifest.csv", "rejected.csv"):
                archive.write(out / name, arcname=name)
            wavs = out / "wavs"
            for wav in sorted(wavs.glob("*.wav")):
                archive.write(wav, arcname=f"wavs/{wav.name}")
        return zip_path
