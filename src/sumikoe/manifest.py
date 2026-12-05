"""CSV and JSON manifests. The API key is not a field and must not be added."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from sumikoe import __version__


@dataclass
class ClipRecord:
    id: str
    source: str
    path: str
    start_sec: float
    end_sec: float
    duration_sec: float
    sample_rate: int
    channels: int
    pause_contrast_db: float
    loudness_dbfs: float


@dataclass
class RejectRecord:
    source: str
    start_sec: float
    end_sec: float
    reason: str
    pause_contrast_db: float | None


@dataclass
class Manifest:
    clips: list[ClipRecord] = field(default_factory=list)
    rejected: list[RejectRecord] = field(default_factory=list)
    options: dict[str, object] = field(default_factory=dict)
    sources: list[str] = field(default_factory=list)
    trimmed_silence_sec: float = 0.0

    def to_dict(self) -> dict:
        return {
            "tool": "sumikoe",
            "version": __version__,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "consent": (
                "Only clone voices you have the rights and consent to use. "
                "権利と同意がある声だけを使ってください。"
            ),
            "trimmed_silence_sec": self.trimmed_silence_sec,
            "options": self.options,
            "sources": self.sources,
            "clips": [asdict(clip) for clip in self.clips],
            "rejected": [asdict(item) for item in self.rejected],
        }


def write_manifest(manifest: Manifest, directory: Path) -> tuple[Path, Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "manifest.json"
    csv_path = directory / "manifest.csv"
    rejected_path = directory / "rejected.csv"
    json_path.write_text(
        json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "id",
                "source",
                "path",
                "start_sec",
                "end_sec",
                "duration_sec",
                "sample_rate",
                "channels",
                "pause_contrast_db",
                "loudness_dbfs",
            ],
        )
        writer.writeheader()
        for clip in manifest.clips:
            row = asdict(clip)
            row["start_sec"] = round(clip.start_sec, 3)
            row["end_sec"] = round(clip.end_sec, 3)
            row["duration_sec"] = round(clip.duration_sec, 3)
            row["pause_contrast_db"] = round(clip.pause_contrast_db, 2)
            row["loudness_dbfs"] = round(clip.loudness_dbfs, 2)
            writer.writerow(row)
    with rejected_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["source", "start_sec", "end_sec", "reason", "pause_contrast_db"],
        )
        writer.writeheader()
        for item in manifest.rejected:
            writer.writerow(
                {
                    "source": item.source,
                    "start_sec": round(item.start_sec, 3),
                    "end_sec": round(item.end_sec, 3),
                    "reason": item.reason,
                    "pause_contrast_db": ""
                    if item.pause_contrast_db is None
                    else round(item.pause_contrast_db, 2),
                }
            )
    return json_path, csv_path, rejected_path
