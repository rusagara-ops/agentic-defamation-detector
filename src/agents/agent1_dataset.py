from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

from anthropic import Anthropic

from ..config import ANTHROPIC_MODEL
from ._retry import call_with_retry


SYSTEM_PROMPT = (
    "You are Agent 1 in a multi-agent legal analysis system. Your job is to "
    "construct a labeled dataset of exactly 20 statements drawn from real, "
    "publicly reported legal cases. You MUST use the web_search tool to find "
    "actual cases where courts or credible news sources treated specific "
    "statements as defamatory or as NOT defamatory (opinion, true, privileged, "
    "non-actionable, or successfully defended). Do not invent statements; each "
    "statement must be traceable to a real source."
)

USER_PROMPT = """Build a dataset of exactly 20 statements:
- 10 DEFAMATORY statements (statements that a court or settlement treated as defamatory, or that were widely reported as the basis of a successful defamation claim)
- 10 NON-DEFAMATORY statements (statements that a court treated as opinion, true, privileged, or otherwise not actionable; or a defamation case the defendant won)

Each entry must contain:
- "statement": the statement itself (paraphrased short and precise; remove names of private individuals if needed but keep public-figure names)
- "label": "defamatory" or "non-defamatory"
- "source_note": a short note identifying the case or source (case name, year, outlet, and URL)

Use web_search as many times as needed to find real cases. Draw from landmark and recent cases such as: New York Times v. Sullivan, Hustler v. Falwell, Milkovich v. Lorain Journal, Depp v. Heard, Dominion v. Fox, E. Jean Carroll v. Trump, Palin v. New York Times, Elon Musk "pedo guy" case, Rebel Wilson v. Bauer Media, Cardi B v. Tasha K, Alex Jones Sandy Hook, etc.

When you finish searching, output ONLY a single JSON array inside a ```json code fence, with exactly 20 objects and no additional commentary before or after. The array must have 10 defamatory and 10 non-defamatory entries."""


def _extract_json_array(text: str) -> List[Dict[str, Any]]:
    fence = re.search(r"```json\s*(.+?)```", text, re.DOTALL)
    payload = fence.group(1).strip() if fence else text.strip()
    start = payload.find("[")
    end = payload.rfind("]")
    if start == -1 or end == -1:
        raise ValueError("Agent 1 response did not contain a JSON array.")
    return json.loads(payload[start : end + 1])


def run(output_path: Path, max_search_uses: int = 10) -> List[Dict[str, Any]]:
    client = Anthropic()
    messages = [{"role": "user", "content": USER_PROMPT}]
    tools = [
        {
            "type": "web_search_20250305",
            "name": "web_search",
            "max_uses": max_search_uses,
        }
    ]

    while True:
        resp = call_with_retry(
            client,
            model=ANTHROPIC_MODEL,
            max_tokens=8000,
            system=SYSTEM_PROMPT,
            tools=tools,
            messages=messages,
        )
        messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason != "tool_use":
            break
        # Server-executed web_search already returns results in the response;
        # we just need another turn until the model stops calling tools.
        messages.append(
            {
                "role": "user",
                "content": "Continue. When done searching, emit the final JSON array only.",
            }
        )

    final_text = "".join(
        b.text for b in resp.content if getattr(b, "type", None) == "text"
    )
    dataset = _extract_json_array(final_text)

    if len(dataset) != 20:
        raise ValueError(f"Expected 20 entries, got {len(dataset)}.")
    defam = sum(1 for e in dataset if e.get("label") == "defamatory")
    nondefam = sum(1 for e in dataset if e.get("label") == "non-defamatory")
    if defam != 10 or nondefam != 10:
        raise ValueError(
            f"Expected 10/10 split; got {defam} defamatory, {nondefam} non-defamatory."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(dataset, indent=2))
    return dataset
