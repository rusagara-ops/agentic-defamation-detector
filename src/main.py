from __future__ import annotations

import argparse
from pathlib import Path

from .agents import agent6_orchestrator
from .config import load_api_keys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Six-agent defamation detection pipeline. Agent 6 is the "
            "orchestrator; it invokes Agents 1-5 as tools and then runs an "
            "adversarial review over the resulting classifications."
        )
    )
    parser.add_argument(
        "--audio",
        type=Path,
        required=True,
        help="Path to the documentary audio (.wav).",
    )
    parser.add_argument(
        "--fallback-transcript",
        type=Path,
        default=None,
        help=(
            "Optional validated transcript used if Whisper cannot accept the "
            "audio (e.g., >25 MB)."
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Output directory for generated artifacts.",
    )
    return parser.parse_args()


def main() -> None:
    load_api_keys()
    args = parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    artifacts = agent6_orchestrator.run(
        data_dir=args.data_dir,
        source_media=args.audio,
        fallback_transcript=args.fallback_transcript,
    )
    print("Pipeline complete. Artifacts:")
    for key, path in artifacts.items():
        print(f"  {key}: {path}")


if __name__ == "__main__":
    main()
