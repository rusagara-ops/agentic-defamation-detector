# examples/

Small reproducible inputs for the pipeline.

- `transcript.txt` — transcript of a short Depp-v.-Heard trial documentary,
  included so you can pass `--fallback-transcript examples/transcript.txt` and
  run the pipeline end-to-end without providing your own audio (Agent 3 will
  use this fallback whenever the source wav exceeds Whisper's 25 MB upload
  limit or the API call fails).

The source audio itself is not included in the repo because it is large and
derived from copyrighted footage; bring your own wav.
