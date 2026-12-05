"""Isolate, then separate dialogue, then cut clips.

The order is fixed. Stages can be skipped. They are not reordered: isolation
first removes noise and reverb while keeping timbre and breaths, and Gaudio
DME then pulls dialogue out of music and effects.
"""

from __future__ import annotations

import inspect
import re
import shutil
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from sumikoe.audioio import AUDIO_SUFFIXES, VIDEO_SUFFIXES, extract_audio, load_any, probe_duration, save_wav
from sumikoe.errors import SumikoeError
from sumikoe.gaudio import MODES, MockGaudio
from sumikoe.isolate import MockIsolator
from sumikoe.manifest import ClipRecord, Manifest, RejectRecord, write_manifest
from sumikoe.postprocess import PostConfig, export_whole, render
from sumikoe.progress import STEPS, STEM_LIMIT, StageEvent, uses_cpu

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
    separator_backend: str = "gaudio"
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
    trimmed_silence_sec: float = 0.0
    timings: list[StageEvent] = field(default_factory=list)


def clip_stem(path: Path, prefix: str | None = None, limit: int = STEM_LIMIT) -> str:
    """A short file-name stem. Long hashes are cut to ``limit`` characters."""
    raw = prefix.strip() if prefix and prefix.strip() else path.stem
    stem = re.sub(r"[^\w.-]+", "_", raw, flags=re.UNICODE).strip("._-")
    stem = stem[:limit].strip("._-")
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
    prefix: str | None = None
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
        self._open_timings: list[StageEvent] = []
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
        dataset.timings = list(self._open_timings)
        manifest = Manifest(
            clips=dataset.clips,
            rejected=dataset.rejected,
            sources=[item.source for item in dataset.previews],
            options=self._public_options(),
            trimmed_silence_sec=round(dataset.trimmed_silence_sec, 3),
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
            "separator": getattr(separator, "backend", "gaudio" if not self.skip_gaudio else "skipped"),
            "demucs_model": getattr(separator, "model_name", ""),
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
            "prefix": self.prefix or "",
        }

    def _emit(self, event: StageEvent) -> None:
        if event.phase == "done":
            self._open_timings.append(event)
        if callable(self.on_stage):
            self.on_stage(event)

    def _begin(self, source: str, stage: str, *, warn: str = "", audio_sec: float | None = None) -> float:
        self._emit(StageEvent(source, stage, "start", warn=warn, audio_sec=audio_sec))
        return time.perf_counter()

    def _finish(self, source: str, stage: str, started: float) -> None:
        self._emit(StageEvent(source, stage, "done", elapsed=time.perf_counter() - started))

    def _one(
        self,
        src: Path,
        work: Path,
        wavs: Path,
        dataset: Dataset,
        preview: SourcePreview,
        seen: dict[str, int],
    ) -> None:
        stem = clip_stem(src, self.prefix)
        seen[stem] = seen.get(stem, 0) + 1
        if seen[stem] > 1:
            stem = f"{stem}_{seen[stem]}"
        folder = work / stem
        folder.mkdir(parents=True, exist_ok=True)
        started = self._begin(src.name, "extract")
        extracted = extract_audio(
            src,
            folder / "00_extracted.wav",
            stream_index=self.audio_stream,
        )
        self._finish(src.name, "extract", started)
        preview.extracted = extracted
        current = extracted
        duration = probe_duration(extracted)

        if not self.skip_isolate:
            warn = ""
            mocked = getattr(self.isolator, "name", "") == "mock"
            device = getattr(self.isolator, "device", None)
            if not mocked and uses_cpu(device):
                warn = "cpu4x"
            started = self._begin(src.name, "isolate", warn=warn, audio_sec=duration)
            self.isolator.isolate(current, isolated := folder / "01_isolated.wav")  # type: ignore[union-attr]
            self._finish(src.name, "isolate", started)
            preview.isolated = isolated
            preview.ran_isolate = True
            preview.isolate_mocked = mocked
            current = isolated

        if not self.skip_gaudio:
            upload = folder / "01b_upload.wav"
            audio, sample_rate = load_any(current)
            save_wav(upload, audio, sample_rate, subtype="PCM_16")
            separated = folder / "02_separated.wav"
            self._separate(upload, separated, duration, src.name)
            preview.separated = separated
            preview.ran_gaudio = True
            preview.separator_backend = getattr(self.separator, "backend", "gaudio")
            preview.gaudio_mocked = getattr(self.separator, "name", "") == "mock"
            current = separated

        started = self._begin(src.name, "clip")
        audio, sample_rate = load_any(current)
        if self.skip_post:
            rendered = [export_whole(audio, sample_rate, self.post)]
            rejected = []
            preview.ran_post = False
        else:
            outcome = render(audio, sample_rate, self.post)
            rendered = outcome.clips
            rejected = outcome.rejected
            dataset.trimmed_silence_sec += outcome.trimmed_sec
            preview.ran_post = True
        self._finish(src.name, "clip", started)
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

    def _separate(self, upload: Path, separated: Path, duration: float | None, source_name: str) -> None:
        def on_progress(stage: str, phase: str, elapsed: float, detail: str = "") -> None:
            if stage not in STEPS:
                return
            self._emit(
                StageEvent(
                    source=source_name,
                    stage=stage,
                    phase=phase,
                    elapsed=elapsed,
                    detail=detail if phase == "tick" else "",
                )
            )

        kwargs: dict[str, object] = {"duration_sec": duration}
        separate = self.separator.separate  # type: ignore[union-attr]
        if _accepts(separate, "on_progress"):
            kwargs["on_progress"] = on_progress
        separate(upload, separated, self.gaudio_mode, **kwargs)


def _accepts(fn: object, name: str) -> bool:
    try:
        signature = inspect.signature(fn)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    for param in signature.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == name:
            return True
    return False
