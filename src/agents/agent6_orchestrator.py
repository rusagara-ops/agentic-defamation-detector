from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from anthropic import Anthropic

from ..config import ANTHROPIC_FAST_MODEL, ANTHROPIC_MODEL
from . import agent1_dataset, agent2_audio, agent3_transcribe, agent4_candidates, agent5_classify
from ._retry import call_with_retry as _call_with_retry


ORCHESTRATOR_SYSTEM = (
    "You are Agent 6, the orchestrator of a six-agent defamation-detection "
    "system. You coordinate Agents 1-5 by calling them as tools in a sensible "
    "order, then you will separately run an adversarial review over Agent 5's "
    "classifications. For the orchestration phase, call the tools in this "
    "order: run_agent1 (build dataset), run_agent2 (extract audio), "
    "run_agent3 (transcribe audio), run_agent4 (extract candidates from the "
    "transcript), run_agent5 (classify candidates with the dataset). After "
    "all five succeed, respond with a JSON summary of artifact paths inside a "
    "```json code fence and stop. Do not do the classification work yourself "
    "in this phase."
)


def _orchestration_tools() -> List[Dict[str, Any]]:
    return [
        {
            "name": "run_agent1",
            "description": "Build the 20-statement labeled dataset via internet search.",
            "input_schema": {"type": "object", "properties": {}, "required": []},
        },
        {
            "name": "run_agent2",
            "description": "Extract/prepare the documentary audio for transcription.",
            "input_schema": {"type": "object", "properties": {}, "required": []},
        },
        {
            "name": "run_agent3",
            "description": "Transcribe the extracted audio into text.",
            "input_schema": {"type": "object", "properties": {}, "required": []},
        },
        {
            "name": "run_agent4",
            "description": "Screen the transcript and return defamation candidate statements.",
            "input_schema": {"type": "object", "properties": {}, "required": []},
        },
        {
            "name": "run_agent5",
            "description": "Classify the Agent 4 candidates using the Agent 1 dataset.",
            "input_schema": {"type": "object", "properties": {}, "required": []},
        },
    ]


def _extract_json_array(text: str) -> List[Dict[str, Any]]:
    fence = re.search(r"```json\s*(.+?)```", text, re.DOTALL)
    payload = fence.group(1).strip() if fence else text.strip()
    start = payload.find("[")
    end = payload.rfind("]")
    if start == -1 or end == -1:
        raise ValueError("Response did not contain a JSON array.")
    return json.loads(payload[start : end + 1])


class Orchestrator:
    def __init__(self, data_dir: Path, source_media: Path, fallback_transcript: Optional[Path]):
        self.client = Anthropic()
        self.data_dir = data_dir
        self.source_media = source_media
        self.fallback_transcript = fallback_transcript

        self.dataset_path = data_dir / "dataset.json"
        self.audio_path = data_dir / "audio.wav"
        self.transcript_path = data_dir / "transcript.txt"
        self.candidates_path = data_dir / "candidates.json"
        self.initial_path = data_dir / "initial_classifications.json"
        self.reviewed_path = data_dir / "reviewed_classifications.json"
        self.trace_path = data_dir / "orchestration_trace.json"
        self.notes_path = data_dir / "orchestration_notes.md"

        self.dataset: List[Dict[str, Any]] = []
        self.candidates: List[Dict[str, Any]] = []
        self.initial: List[Dict[str, Any]] = []
        self.transcript_text: str = ""
        self.trace: List[Dict[str, Any]] = []

    def _dispatch(self, name: str) -> Dict[str, Any]:
        if name == "run_agent1":
            self.dataset = agent1_dataset.run(self.dataset_path)
            defam = sum(1 for e in self.dataset if e.get("label") == "defamatory")
            return {
                "dataset_path": str(self.dataset_path),
                "count": len(self.dataset),
                "defamatory": defam,
                "non_defamatory": len(self.dataset) - defam,
            }
        if name == "run_agent2":
            return agent2_audio.run(self.source_media, self.audio_path)
        if name == "run_agent3":
            info = agent3_transcribe.run(
                self.audio_path, self.transcript_path, self.fallback_transcript
            )
            self.transcript_text = self.transcript_path.read_text()
            info["transcript_path"] = str(self.transcript_path)
            return info
        if name == "run_agent4":
            self.candidates = agent4_candidates.run(self.transcript_text, self.candidates_path)
            return {
                "candidates_path": str(self.candidates_path),
                "count": len(self.candidates),
            }
        if name == "run_agent5":
            self.initial = agent5_classify.run(
                self.dataset, self.candidates, self.initial_path
            )
            return {
                "initial_path": str(self.initial_path),
                "count": len(self.initial),
            }
        raise ValueError(f"Unknown tool: {name}")

    def run_pipeline(self, max_turns: int = 12) -> Dict[str, Any]:
        messages: List[Dict[str, Any]] = [
            {
                "role": "user",
                "content": (
                    "Run the full multi-agent defamation-detection pipeline. "
                    "Call run_agent1 through run_agent5 in order. Return the "
                    "artifact paths summary when done."
                ),
            }
        ]
        tools = _orchestration_tools()

        for _ in range(max_turns):
            resp = _call_with_retry(
                self.client,
                model=ANTHROPIC_MODEL,
                max_tokens=2000,
                system=ORCHESTRATOR_SYSTEM,
                tools=tools,
                messages=messages,
            )
            messages.append({"role": "assistant", "content": resp.content})

            if resp.stop_reason != "tool_use":
                text = "".join(
                    b.text for b in resp.content if getattr(b, "type", None) == "text"
                )
                return {"final_text": text}

            tool_results = []
            for block in resp.content:
                if getattr(block, "type", None) != "tool_use":
                    continue
                try:
                    output = self._dispatch(block.name)
                    self.trace.append(
                        {"tool": block.name, "status": "ok", "output": output}
                    )
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": json.dumps(output),
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    err = str(exc)[:400]
                    self.trace.append(
                        {"tool": block.name, "status": "error", "error": err}
                    )
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "is_error": True,
                            "content": err,
                        }
                    )
            messages.append({"role": "user", "content": tool_results})

        return {"final_text": "(max turns reached without stop)"}

    def adversarial_review(self) -> List[Dict[str, Any]]:
        if not self.initial:
            self.reviewed_path.write_text("[]")
            return []

        numbered = [
            {"id": i, **item} for i, item in enumerate(self.initial)
        ]
        challenges = self._batch_challenge(numbered)
        defenses = self._batch_defend(numbered, challenges)
        judgments = self._batch_judge(numbered, challenges, defenses)

        reviewed: List[Dict[str, Any]] = []
        for item in numbered:
            i = item["id"]
            j = judgments.get(i, {"revised_label": item["initial_label"], "review_note": ""})
            reviewed.append(
                {
                    "statement": item["statement"],
                    "initial_label": item["initial_label"],
                    "initial_confidence": item.get("confidence"),
                    "initial_rationale": item.get("rationale"),
                    "challenge": challenges.get(i, ""),
                    "defense": defenses.get(i, ""),
                    "revised_label": j["revised_label"],
                    "review_note": j["review_note"],
                    "changed": j["revised_label"] != item["initial_label"],
                }
            )

        self.reviewed_path.write_text(json.dumps(reviewed, indent=2))
        return reviewed

    def _batch_call(self, system: str, user: str, max_tokens: int = 4000) -> str:
        resp = _call_with_retry(
            self.client,
            model=ANTHROPIC_FAST_MODEL,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(
            b.text for b in resp.content if getattr(b, "type", None) == "text"
        ).strip()

    @staticmethod
    def _parse_keyed_json(text: str) -> Dict[int, Any]:
        fence = re.search(r"```json\s*(.+?)```", text, re.DOTALL)
        payload = fence.group(1).strip() if fence else text.strip()
        start = payload.find("[")
        end = payload.rfind("]")
        if start == -1 or end == -1:
            raise ValueError("Expected JSON array in response.")
        arr = json.loads(payload[start : end + 1])
        return {int(obj["id"]): obj for obj in arr}

    def _batch_challenge(self, items: List[Dict[str, Any]]) -> Dict[int, str]:
        system = (
            "You are the CHALLENGER in an adversarial review of defamation "
            "classifications. For each item, write the strongest possible "
            "argument AGAINST the current label. Consider whether the "
            "statement is protected opinion, hyperbole, substantially true, "
            "privileged, lacks a specific target, or is a question/hedge "
            "rather than an assertion of fact. Return ONLY a JSON array in a "
            "```json fence, one object per input: "
            '{"id": <int>, "challenge": "<2-3 sentences>"}'
        )
        user = json.dumps(
            [
                {
                    "id": i["id"],
                    "statement": i["statement"],
                    "initial_label": i["initial_label"],
                    "rationale": i.get("rationale", ""),
                }
                for i in items
            ],
            indent=2,
        )
        text = self._batch_call(system, user, max_tokens=4000)
        parsed = self._parse_keyed_json(text)
        return {i: obj.get("challenge", "") for i, obj in parsed.items()}

    def _batch_defend(
        self, items: List[Dict[str, Any]], challenges: Dict[int, str]
    ) -> Dict[int, str]:
        system = (
            "You are the DEFENDER in an adversarial review. For each item, "
            "defend the initial label against the challenge, or explicitly "
            "concede where the challenge is correct. Anchor arguments in "
            "defamation doctrine (false factual assertion, specific target, "
            "reputational harm, opinion privilege). Return ONLY a JSON array "
            'in a ```json fence: {"id": <int>, "defense": "<2-3 sentences>"}'
        )
        user = json.dumps(
            [
                {
                    "id": i["id"],
                    "statement": i["statement"],
                    "initial_label": i["initial_label"],
                    "rationale": i.get("rationale", ""),
                    "challenge": challenges.get(i["id"], ""),
                }
                for i in items
            ],
            indent=2,
        )
        text = self._batch_call(system, user, max_tokens=4000)
        parsed = self._parse_keyed_json(text)
        return {i: obj.get("defense", "") for i, obj in parsed.items()}

    def _batch_judge(
        self,
        items: List[Dict[str, Any]],
        challenges: Dict[int, str],
        defenses: Dict[int, str],
    ) -> Dict[int, Dict[str, str]]:
        system = (
            "You are the final JUDGE. For each item you see the initial label, "
            "the challenge, and the defense. Decide the revised label "
            "('defamatory' or 'non-defamatory'). Return ONLY a JSON array in a "
            "```json fence: "
            '{"id": <int>, "revised_label": "defamatory"|"non-defamatory", '
            '"review_note": "<one sentence>"}'
        )
        user = json.dumps(
            [
                {
                    "id": i["id"],
                    "statement": i["statement"],
                    "initial_label": i["initial_label"],
                    "challenge": challenges.get(i["id"], ""),
                    "defense": defenses.get(i["id"], ""),
                }
                for i in items
            ],
            indent=2,
        )
        text = self._batch_call(system, user, max_tokens=4000)
        parsed = self._parse_keyed_json(text)
        out: Dict[int, Dict[str, str]] = {}
        for i, obj in parsed.items():
            label = obj.get("revised_label", "")
            if label not in ("defamatory", "non-defamatory"):
                label = items[i]["initial_label"]
            out[i] = {"revised_label": label, "review_note": obj.get("review_note", "")}
        return out

    def write_notes(self, pipeline_summary: str, reviewed: List[Dict[str, Any]]) -> None:
        changed = sum(1 for r in reviewed if r["changed"])
        self.trace_path.write_text(json.dumps(self.trace, indent=2))
        notes = [
            "# Orchestration Notes",
            "",
            "## Architecture",
            "",
            "Agent 6 is implemented as a Claude tool-use orchestrator. It "
            "exposes Agents 1-5 as named tools (`run_agent1` ... `run_agent5`) "
            "and drives the pipeline by issuing tool calls; each tool result "
            "is appended to the conversation so the orchestrator can observe "
            "agent outputs before deciding the next step. After the pipeline "
            "completes, Agent 6 runs an adversarial review: for every "
            "classification, a CHALLENGER attacks the label, a DEFENDER "
            "defends or concedes, and a JUDGE issues a revised label with a "
            "short note. All three roles are separate LLM calls so the review "
            "is genuinely adversarial rather than a single-pass self-critique.",
            "",
            "## Tool-use flow",
            "",
            "1. `run_agent1` builds the reference dataset via web search "
            "(Anthropic's server-side `web_search_20250305` tool).",
            "2. `run_agent2` normalizes the source documentary audio for "
            "transcription.",
            "3. `run_agent3` transcribes the audio with OpenAI Whisper "
            "(falling back to a supplied validated transcript if the upload "
            "exceeds Whisper's 25 MB limit).",
            "4. `run_agent4` asks Claude to flag defamation candidates from "
            "the transcript.",
            "5. `run_agent5` classifies those candidates using Agent 1's "
            "dataset as few-shot grounding.",
            "",
            "## Adversarial review",
            "",
            f"The review examined {len(reviewed)} initial classifications; "
            f"{changed} were revised after the challenge/defense exchange. "
            "The full challenge and defense transcripts are preserved in "
            "`reviewed_classifications.json` alongside the revised labels.",
            "",
            "## Artifacts",
            "",
            "- `dataset.json` — Agent 1 (20 labeled statements with source notes)",
            "- `audio.wav` — Agent 2 (normalized documentary audio)",
            "- `transcript.txt` — Agent 3 (transcript of the audio)",
            "- `candidates.json` — Agent 4 (flagged statements)",
            "- `initial_classifications.json` — Agent 5 (initial labels)",
            "- `reviewed_classifications.json` — Agent 6 (final labels + "
            "challenge/defense trace)",
            "- `orchestration_trace.json` — Agent 6 (tool-call log)",
            "",
            "## Orchestrator final message",
            "",
            "```",
            pipeline_summary.strip() or "(no final message)",
            "```",
        ]
        self.notes_path.write_text("\n".join(notes))


def run(
    data_dir: Path,
    source_media: Path,
    fallback_transcript: Optional[Path],
) -> Dict[str, Any]:
    orch = Orchestrator(data_dir, source_media, fallback_transcript)
    pipeline_result = orch.run_pipeline()
    reviewed = orch.adversarial_review()
    orch.write_notes(pipeline_result.get("final_text", ""), reviewed)
    return {
        "dataset": orch.dataset_path,
        "transcript": orch.transcript_path,
        "candidates": orch.candidates_path,
        "initial": orch.initial_path,
        "reviewed": orch.reviewed_path,
        "trace": orch.trace_path,
        "notes": orch.notes_path,
    }
