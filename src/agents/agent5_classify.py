from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

from anthropic import Anthropic

from ..config import ANTHROPIC_MODEL
from ._retry import call_with_retry


SYSTEM_PROMPT = (
    "You are Agent 5 in a multi-agent defamation-detection system. Your job "
    "is to classify each candidate statement as 'defamatory' or "
    "'non-defamatory'. You will be given a reference dataset of 20 real "
    "examples from Agent 1 to ground your labels. Apply the doctrine the "
    "dataset illustrates: defamatory statements assert a false fact about a "
    "specific person/group that damages reputation; opinion, hyperbole, "
    "true statements, and generic commentary are typically not defamatory. "
    "Return a structured JSON array with initial_label, confidence, and a "
    "short rationale for each candidate."
)

USER_PROMPT_TEMPLATE = """REFERENCE DATASET (from Agent 1):
```json
{dataset}
```

CANDIDATES to classify (from Agent 4):
```json
{candidates}
```

For each candidate, produce an object:
{{"statement": "<verbatim>", "initial_label": "defamatory" | "non-defamatory",
  "confidence": <float 0-1>, "rationale": "<1-2 sentence reasoning grounded in the reference dataset>"}}

Return ONLY a JSON array inside a ```json code fence, in the same order as the candidates."""


def _extract_json_array(text: str) -> List[Dict[str, Any]]:
    fence = re.search(r"```json\s*(.+?)```", text, re.DOTALL)
    payload = fence.group(1).strip() if fence else text.strip()
    start = payload.find("[")
    end = payload.rfind("]")
    if start == -1 or end == -1:
        raise ValueError("Agent 5 response did not contain a JSON array.")
    return json.loads(payload[start : end + 1])


def run(
    dataset: List[Dict[str, Any]],
    candidates: List[Dict[str, Any]],
    output_path: Path,
) -> List[Dict[str, Any]]:
    if not candidates:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("[]")
        return []

    client = Anthropic()
    resp = call_with_retry(
        client,
        model=ANTHROPIC_MODEL,
        max_tokens=6000,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": USER_PROMPT_TEMPLATE.format(
                    dataset=json.dumps(dataset, indent=2),
                    candidates=json.dumps(candidates, indent=2),
                ),
            }
        ],
    )
    text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
    classifications = _extract_json_array(text)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(classifications, indent=2))
    return classifications
