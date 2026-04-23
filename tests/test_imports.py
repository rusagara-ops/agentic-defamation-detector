"""Smoke test: every module imports cleanly without an API key."""
from __future__ import annotations


def test_agents_import():
    from src.agents import (  # noqa: F401
        _retry,
        agent1_dataset,
        agent2_audio,
        agent3_transcribe,
        agent4_candidates,
        agent5_classify,
        agent6_orchestrator,
    )


def test_main_has_entrypoint():
    from src import main

    assert callable(main.main)
