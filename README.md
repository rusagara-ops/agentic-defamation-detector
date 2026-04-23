# Agentic Defamation Detector

A multi-agent system that screens long-form video or audio for statements that
could plausibly be defamatory, grounds its labels in real case law, and runs
an adversarial review pass over its own output.

The orchestrator uses Claude's tool-use API to drive five specialist agents,
then stages a challenger / defender / judge exchange that revises weak
classifications. Case law is fetched live through the web-search tool, so the
reference dataset tracks what courts and juries have actually treated as
defamatory rather than hand-picked examples.

## Architecture

| Agent | Role | Implementation |
|-------|------|----------------|
| 1 | Build a labeled reference dataset (10 defamatory + 10 non-defamatory real statements) | `src/agents/agent1_dataset.py` — Claude + `web_search_20250305` |
| 2 | Prepare the input audio | `src/agents/agent2_audio.py` — validates and normalizes a PCM wav |
| 3 | Transcribe the audio | `src/agents/agent3_transcribe.py` — OpenAI Whisper API, with an optional validated-transcript fallback for oversized uploads |
| 4 | Screen the transcript for defamation candidates | `src/agents/agent4_candidates.py` — Claude |
| 5 | Classify each candidate against the Agent 1 dataset | `src/agents/agent5_classify.py` — Claude, few-shot on the dataset |
| 6 | Orchestrate 1–5 and run the adversarial review | `src/agents/agent6_orchestrator.py` — Claude tool-use; separate challenger / defender / judge calls |

Agent 6 exposes Agents 1–5 as named tools (`run_agent1` … `run_agent5`) and
drives the pipeline by issuing tool calls. After the pipeline completes it
runs the adversarial loop: for every classification, a **challenger** writes
the strongest attack on the label, a **defender** responds, and a **judge**
issues a revised label with a short note. The three roles are separate LLM
calls so the review is genuinely adversarial rather than a single-pass
self-critique.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export ANTHROPIC_API_KEY=sk-ant-...
export OPENAI_API_KEY=sk-...
```

## Run

```bash
python -m src.main \
    --audio path/to/source.wav \
    --fallback-transcript path/to/transcript.txt \
    --data-dir data
```

`--fallback-transcript` is optional but useful when the source audio is
larger than the 25 MB Whisper upload limit; Agent 3 uses it instead of
failing.

## Tests

Smoke tests run without an API key and check the shape of the artifacts in
`data/` (20/10-10 dataset balance, matching statement order between initial
and reviewed classifications, etc.):

```bash
pip install -r requirements-dev.txt
pytest tests/
```

## Outputs (all in `--data-dir`)

- `dataset.json` — Agent 1 reference dataset, 20 rows with `statement` / `label` / `source_note`
- `audio.wav` — Agent 2 normalized input
- `transcript.txt` — Agent 3 transcript
- `candidates.json` — Agent 4 flagged statements with per-candidate reasons
- `initial_classifications.json` — Agent 5 initial labels + rationale
- `reviewed_classifications.json` — Agent 6 final labels with the full challenge / defense / judge trace
- `orchestration_trace.json` — Agent 6 tool-call log
- `orchestration_notes.md` — human-readable explanation of how the orchestrator managed the interaction

## Example run

The `data/` directory in this repo contains a complete example run against a
short Depp-v.-Heard trial documentary. The 26 MB source audio itself isn't
committed, but every downstream artifact (dataset, transcript, candidates,
classifications, reviewed classifications, orchestration notes) is — so you
can read exactly what each agent produced and how the adversarial review
revised labels.

## Models

| Stage | Model | Why |
|-------|-------|-----|
| Orchestrator tool calls (Agent 6 phase 1) | `claude-sonnet-4-5` | Needs reliable tool-use + long-context coordination |
| Dataset web search (Agent 1) | `claude-sonnet-4-5` + `web_search_20250305` | Server-side search with citations |
| Candidate extraction (Agent 4) | `claude-sonnet-4-5` | One pass over the transcript; quality matters more than speed |
| Classification (Agent 5) | `claude-sonnet-4-5` | Few-shot grounded on the Agent 1 dataset |
| Adversarial review (Agent 6 phase 2) | `claude-haiku-4-5` | Three role calls (challenger / defender / judge) per batch; fast and cheap |
| Transcription (Agent 3) | `whisper-1` (OpenAI) | Only audio path needed |

All model IDs are set in `src/config.py`; swap them out in one place.

## How the adversarial review works

Agent 5 emits an initial label + rationale for every candidate. Agent 6 then
sends all initial classifications to three separate LLM roles:

1. **Challenger** — argues the strongest attack on each label (protected
   opinion, hyperbole, substantial truth, absence of a named target,
   rhetorical question, privilege).
2. **Defender** — defends the label or concedes where the challenge is
   correct, anchoring to doctrine (false factual assertion, specific target,
   reputational harm vs. opinion privilege).
3. **Judge** — decides the final label with a one-sentence note.

Running the three roles as independent calls keeps the critique genuinely
adversarial instead of collapsing into a single model hedging with itself.

## License

MIT.
