from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from openai import OpenAI

from ..config import WHISPER_MODEL


def run(audio_path: Path, transcript_output: Path, fallback_transcript: Path | None = None) -> Dict[str, Any]:
    """Transcribe the extracted audio via OpenAI Whisper API.

    Whisper's HTTP upload limit is 25 MB. If the file exceeds the limit or
    the API call fails, and a fallback transcript is provided, the agent
    reuses the fallback transcript and records the provenance.
    """
    transcript_output.parent.mkdir(parents=True, exist_ok=True)
    size_mb = audio_path.stat().st_size / (1024 * 1024)

    info: Dict[str, Any] = {
        "audio": str(audio_path),
        "audio_size_mb": round(size_mb, 2),
        "model": WHISPER_MODEL,
    }

    if size_mb <= 25:
        try:
            client = OpenAI()
            with audio_path.open("rb") as fh:
                resp = client.audio.transcriptions.create(
                    model=WHISPER_MODEL,
                    file=fh,
                    response_format="text",
                )
            text = resp if isinstance(resp, str) else getattr(resp, "text", str(resp))
            transcript_output.write_text(text.strip() + "\n")
            info.update({"provenance": "whisper_api", "chars": len(text)})
            return info
        except Exception as exc:  # noqa: BLE001 - fall through to fallback
            info["whisper_error"] = str(exc)[:300]
    else:
        info["skipped_whisper"] = f"file {size_mb:.1f} MB exceeds 25 MB limit"

    if fallback_transcript and fallback_transcript.exists():
        text = fallback_transcript.read_text().strip()
        transcript_output.write_text(text + "\n")
        info.update(
            {
                "provenance": "fallback_transcript",
                "fallback_source": str(fallback_transcript),
                "chars": len(text),
            }
        )
        return info

    raise RuntimeError(
        "Agent 3 could not transcribe audio and no fallback transcript was provided."
    )
