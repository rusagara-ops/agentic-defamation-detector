from __future__ import annotations

import os
from pathlib import Path


def _load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def load_api_keys() -> None:
    candidates = [
        Path.home() / "spectralens" / ".env",
        Path.home() / "yale-hacks" / ".env",
        Path.cwd() / ".env",
    ]
    for p in candidates:
        _load_env_file(p)


ANTHROPIC_MODEL = "claude-sonnet-4-5"
ANTHROPIC_FAST_MODEL = "claude-haiku-4-5"
WHISPER_MODEL = "whisper-1"
