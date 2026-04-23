from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

from anthropic import Anthropic

from ..config import ANTHROPIC_MODEL
from ._retry import call_with_retry


SYSTEM_PROMPT = (
    "You are Agent 4 in a multi-agent defamation-detection system. Your job "
    "is to screen a transcript for DEFAMATION CANDIDATES: statements that "
    "could plausibly damage the reputation of a specific person or group. "
    "Err on the side of inclusion: surface anything a reasonable reviewer "
    "would want to examine, including accusations of crimes, dishonesty, "
    "professional incompetence, sexual misconduct, moral turpitude, or "
    "assertions that a named party fabricated/lied/abused/committed fraud. "
    "Do NOT classify yet; just flag candidates with a short reason."
)

USER_PROMPT_TEMPLATE = """TRANSCRIPT (from a documentary about the Depp v. Heard defamation trial):
---
{transcript}
---

Return ONLY a JSON array inside a ```json code fence. Each element must be an object:
{{"statement": "<verbatim sentence from the transcript>", "reason": "<one-line reason it could damage reputation>"}}

Rules:
- Copy statements verbatim from the transcript (trim only leading/trailing whitespace and punctuation).
- Include anything that names a person and asserts or implies wrongdoing, or that asserts a disputed factual claim about their conduct.
- Also include statements where the speaker is accusing or denying wrongdoing about themselves or another party.
- Exclude pure narration, questions to the jury that contain no accusation, and generic commentary about media/fame that names no one.
- Cap at 20 candidates; prioritize the strongest."""


def _extract_json_array(text: str) -> List[Dict[str, Any]]:
    fence = re.search(r"```json\s*(.+?)```", text, re.DOTALL)
    payload = fence.group(1).strip() if fence else text.strip()
    start = payload.find("[")
    end = payload.rfind("]")
    if start == -1 or end == -1:
        raise ValueError("Agent 4 response did not contain a JSON array.")
    return json.loads(payload[start : end + 1])


def run(transcript_text: str, output_path: Path) -> List[Dict[str, Any]]:
    client = Anthropic()
    resp = call_with_retry(
        client,
        model=ANTHROPIC_MODEL,
        max_tokens=4000,
        system=SYSTEM_PROMPT,
        messages=[
            {"role": "user", "content": USER_PROMPT_TEMPLATE.format(transcript=transcript_text)}
        ],
    )
    text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
    candidates = _extract_json_array(text)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(candidates, indent=2))
    return candidates
