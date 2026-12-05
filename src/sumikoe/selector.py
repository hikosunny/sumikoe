"""Choose Gaudio or Demucs for the stage after the Voice Isolator.

Explicit ``--separator`` wins, then ``SUMIKOE_SEPARATOR``, then the key:
Gaudio when ``GAUDIO_API_KEY`` is available, otherwise local Demucs.
Demucs is free and needs no account. Gaudio is the paid API.
"""

from __future__ import annotations

import os

from sumikoe.errors import SumikoeError

SEPARATORS = ("demucs", "gaudio")
DEMUCS_MODELS = ("htdemucs", "htdemucs_ft")
SEPARATOR_ENV = "SUMIKOE_SEPARATOR"
DEMUCS_MODEL_ENV = "SUMIKOE_DEMUCS_MODEL"


def resolve_separator(explicit: str | None, *, has_api_key: bool) -> str:
    """Return ``demucs`` or ``gaudio`` without reading or logging the key itself."""
    chosen = (explicit or "").strip().lower()
    if not chosen:
        chosen = os.environ.get(SEPARATOR_ENV, "").strip().lower()
    if chosen:
        if chosen not in SEPARATORS:
            raise SumikoeError(
                ja=f"未知の分離器です: {chosen}。demucs か gaudio を指定してください。",
                en=f"Unknown separator: {chosen}. Use demucs or gaudio.",
            )
        return chosen
    return "gaudio" if has_api_key else "demucs"


def resolve_demucs_model(explicit: str | None) -> str:
    """``htdemucs`` unless ``--demucs-model`` or ``SUMIKOE_DEMUCS_MODEL`` says otherwise."""
    chosen = (explicit or "").strip()
    if not chosen:
        chosen = os.environ.get(DEMUCS_MODEL_ENV, "").strip() or "htdemucs"
    if chosen not in DEMUCS_MODELS:
        allowed = ", ".join(DEMUCS_MODELS)
        raise SumikoeError(
            ja=f"未知の Demucs モデルです: {chosen}。使えるのは {allowed} です。",
            en=f"Unknown Demucs model: {chosen}. Choose one of {allowed}.",
        )
    return chosen
