from __future__ import annotations

import shutil
import wave
from pathlib import Path
from typing import Any, Dict


def run(source_media: Path, output_path: Path) -> Dict[str, Any]:
    """Extract / prepare audio for downstream transcription.

    Expects a PCM wav source (typically already extracted from a video with
    ffmpeg). This agent performs the media-preparation phase: validate the
    source, copy it to `data/audio.wav`, and report metadata the
    transcription agent needs.
    """
    if not source_media.exists():
        raise FileNotFoundError(f"Source media not found: {source_media}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if source_media.resolve() != output_path.resolve():
        shutil.copyfile(source_media, output_path)

    info: Dict[str, Any] = {
        "source": str(source_media),
        "output": str(output_path),
        "bytes": output_path.stat().st_size,
    }

    try:
        with wave.open(str(output_path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            info.update(
                {
                    "sample_rate_hz": rate,
                    "channels": wf.getnchannels(),
                    "sample_width_bytes": wf.getsampwidth(),
                    "duration_seconds": round(frames / rate, 2) if rate else None,
                }
            )
    except wave.Error:
        info["note"] = "Non-PCM wav; downstream tool will handle decoding."

    return info
