"""API key lookup. The key is never logged."""

from __future__ import annotations

import os
from pathlib import Path

ENV_NAME = "GAUDIO_API_KEY"


def redact(text: str, *secrets: str | None) -> str:
    """Replace every secret value in ``text`` with a placeholder."""
    cleaned = text
    for secret in secrets:
        if secret:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned


def _dotenv_value(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        if key.strip() != ENV_NAME:
            continue
        token = value.strip().strip('"').strip("'")
        return token or None
    return None


def resolve_api_key(explicit: str | None, *, dotenv: Path | None = None) -> str | None:
    """Return the key from the argument, the environment, or ``.env``.

    Priority is the explicit value, then ``GAUDIO_API_KEY``, then a ``.env``
    file in the current directory. Empty strings count as missing.
    """
    if explicit is not None and explicit.strip():
        return explicit.strip()
    env = os.environ.get(ENV_NAME, "").strip()
    if env:
        return env
    path = dotenv if dotenv is not None else Path.cwd() / ".env"
    return _dotenv_value(path)


def key_status(*, dotenv: Path | None = None) -> str:
    """Say whether a key is available, without revealing it."""
    if os.environ.get(ENV_NAME, "").strip():
        return "set"
    path = dotenv if dotenv is not None else Path.cwd() / ".env"
    if _dotenv_value(path):
        return "set (.env)"
    return "missing"
