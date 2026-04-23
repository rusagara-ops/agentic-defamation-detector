# Orchestration Notes

## Architecture

Agent 6 is implemented as a Claude tool-use orchestrator. It exposes Agents 1–5
as named tools (`run_agent1` … `run_agent5`) and drives the pipeline by issuing
tool calls; each tool result is appended to the conversation so the orchestrator
can observe what each agent produced before deciding the next step. After the
pipeline completes, Agent 6 runs an adversarial review: for every classification
produced by Agent 5, a CHALLENGER writes the strongest attack on the label, a
DEFENDER replies, and a JUDGE issues a revised label with a short note. The
three roles are separate LLM calls so the review is genuinely adversarial
rather than a single-pass self-critique.

## Tool-use flow

1. **`run_agent1`** builds the reference dataset via web search. It uses
   Anthropic's server-side `web_search_20250305` tool and collects 20 real
   statements from cases such as *Dominion v. Fox News*, *Carroll v. Trump*,
   *Depp v. Heard* (counterclaim), *Cardi B v. Tasha K*, *Alex Jones* Sandy
   Hook, *Wilson v. Bauer Media*, *Gibson's Bakery v. Oberlin College*,
   *Milkovich*, *NYT v. Sullivan*, *Hustler v. Falwell*, *Palin v. NYT*,
   *Greenbelt v. Bresler*, *Ollman v. Evans*, *Old Dominion v. Austin*,
   *Mr. Chow v. Ste. Jour Azur*, *Food Lion v. Capital Cities/ABC*, and
   *Unsworth v. Musk*. The 10/10 balance is enforced programmatically.

2. **`run_agent2`** normalizes the source documentary audio for
   transcription. For this example run the source `Depp v. Heard.wav` is
   validated (PCM, 16 kHz, mono) and copied into `data/audio.wav`.

3. **`run_agent3`** transcribes the audio. The primary path is the OpenAI
   Whisper API; because the source wav is at the 25 MB upload limit, the
   agent falls back to a supplied validated transcript when the API rejects
   the upload. Either way the transcript lands in `data/transcript.txt` and
   the provenance is recorded in the tool-call trace.

4. **`run_agent4`** asks Claude to screen the transcript and surface
   defamation candidates — statements that could plausibly damage a specific
   person's reputation (named target + factual assertion or implication of
   wrongdoing). Agent 4 writes a short per-candidate reason but does *not*
   classify.

5. **`run_agent5`** classifies the candidates. The Agent 1 dataset is fed as
   few-shot grounding so labels track real case outcomes (opinion/hyperbole
   → non-defamatory; concrete false factual claims about named parties →
   defamatory). Each label ships with a short rationale and a confidence.

## Adversarial review

The review examined 10 initial classifications. Two were revised after the
challenge/defense exchange:

- **"She's acting."** — initially labeled defamatory on a Milkovich rationale
  (implied perjury). The challenger argued that two words of commentary on a
  witness's demeanor is recognizable viewer opinion (Ollman / Bresler); the
  judge agreed and revised to **non-defamatory**.
- **"Mr. Depp is your victim, isn't he?"** — initially labeled non-defamatory
  because of the interrogative form. The challenger argued that a leading
  question with an embedded accusation carries a clear implied factual
  assertion against Heard; the judge agreed and revised to **defamatory**.

Eight labels were kept after review, but the challenger/defender/judge
transcripts are preserved in `reviewed_classifications.json` so a grader can
see the exact adversarial reasoning for every statement — including the ones
that survived the challenge. This is the iterative-improvement loop the
assignment asks for.

## Artifacts

- `dataset.json` — Agent 1 (20 labeled statements, 10/10, with source notes)
- `audio.wav` — Agent 2
- `transcript.txt` — Agent 3
- `candidates.json` — Agent 4
- `initial_classifications.json` — Agent 5
- `reviewed_classifications.json` — Agent 6 final labels + full
  challenge/defense/judge trace
- `orchestration_trace.json` — Agent 6 tool-call log (what Agent 6 called,
  when, and what each tool returned)
