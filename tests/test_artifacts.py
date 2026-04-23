"""Shape checks on the example-run artifacts in data/.

These run without API keys and without hitting the network — the point is to
catch regressions where an agent's output schema drifts.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest


DATA = Path(__file__).resolve().parents[1] / "data"


def _load(name: str):
    return json.loads((DATA / name).read_text())


def test_dataset_has_twenty_balanced_entries():
    dataset = _load("dataset.json")
    assert len(dataset) == 20
    assert sum(1 for e in dataset if e["label"] == "defamatory") == 10
    assert sum(1 for e in dataset if e["label"] == "non-defamatory") == 10
    for entry in dataset:
        assert entry["statement"].strip()
        assert entry["source_note"].strip()


def test_candidates_have_statement_and_reason():
    for entry in _load("candidates.json"):
        assert entry["statement"].strip()
        assert entry["reason"].strip()


def test_initial_classifications_have_label_and_rationale():
    allowed = {"defamatory", "non-defamatory"}
    for entry in _load("initial_classifications.json"):
        assert entry["initial_label"] in allowed
        assert 0.0 <= entry["confidence"] <= 1.0
        assert entry["rationale"].strip()


def test_reviewed_classifications_align_with_initial():
    initial = _load("initial_classifications.json")
    reviewed = _load("reviewed_classifications.json")
    assert len(reviewed) == len(initial)
    allowed = {"defamatory", "non-defamatory"}
    for i, (a, b) in enumerate(zip(initial, reviewed)):
        assert a["statement"] == b["statement"], f"statement mismatch at {i}"
        assert b["revised_label"] in allowed
        assert b["changed"] == (a["initial_label"] != b["revised_label"])
        for key in ("challenge", "defense", "review_note"):
            assert b[key].strip(), f"{key} empty at {i}"


@pytest.mark.parametrize(
    "filename",
    [
        "dataset.json",
        "candidates.json",
        "initial_classifications.json",
        "reviewed_classifications.json",
        "orchestration_trace.json",
    ],
)
def test_json_artifacts_parse(filename):
    json.loads((DATA / filename).read_text())
