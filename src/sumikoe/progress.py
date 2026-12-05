"""Stage events printed by the CLI and shown in the UI while a file runs."""

from __future__ import annotations

import sys
from dataclasses import dataclass

from sumikoe.device import describe_device
from sumikoe.i18n import t

STEM_LIMIT = 24

STEPS = (
    "extract",
    "isolate",
    "demucs",
    "gaudio_upload",
    "gaudio_wait",
    "gaudio_download",
    "clip",
)


@dataclass(frozen=True)
class StageEvent:
    source: str
    stage: str
    phase: str
    elapsed: float = 0.0
    detail: str = ""
    audio_sec: float | None = None
    warn: str = ""


def uses_cpu(device: str | None) -> bool:
    """True when this isolate run will sit on the CPU."""
    if device in ("cuda", "mps"):
        return False
    if device == "cpu":
        return True
    return describe_device().startswith("cpu")


def format_event(lang: str, event: StageEvent) -> str:
    label = t(lang, f"stage_{event.stage}")
    head = f"{event.source}: {label}"
    if event.phase == "start":
        line = f"{head}…"
        if event.warn == "cpu4x":
            if event.audio_sec and event.audio_sec > 0:
                line += " " + t(lang, "cpu_warn").format(
                    audio=event.audio_sec,
                    expect=event.audio_sec * 4,
                )
            else:
                line += " " + t(lang, "cpu_warn_short")
        return line
    if event.phase == "tick":
        extra = f" {event.detail}" if event.detail else ""
        return f"{head}{extra} ({event.elapsed:.0f}s)"
    return f"{head} {event.elapsed:.1f}s"


def print_event(lang: str, event: StageEvent, file=None) -> None:
    print(format_event(lang, event), file=file or sys.stdout, flush=True)


def progress_fraction(event: StageEvent) -> float:
    try:
        index = STEPS.index(event.stage)
    except ValueError:
        return 0.05
    bump = {"start": 0.15, "tick": 0.55, "done": 1.0}.get(event.phase, 0.3)
    return min(0.99, (index + bump) / len(STEPS))


def timing_line(lang: str, events: list[StageEvent]) -> str:
    parts = [
        f"{t(lang, f'stage_{event.stage}')} {event.elapsed:.1f}s"
        for event in events
        if event.phase == "done"
    ]
    return " · ".join(parts)
