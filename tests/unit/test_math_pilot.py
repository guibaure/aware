import json
from pathlib import Path

import pytest

from examples.math_results_pilot.pilot import evaluate, pipeline

ROOT = Path(__file__).resolve().parents[2] / "examples/math_results_pilot/data"


@pytest.mark.parametrize("weighted,expected", [(False, 0.32451349), (True, 0.41376648)])
def test_pilot(weighted, expected):
    report = evaluate(ROOT, weighted)
    assert report["macro_recall"][50] == pytest.approx(expected)
    assert len(report["rankings"]) == 50
    for line in (ROOT / "problems.jsonl").read_text(encoding="utf8").splitlines():
        problem = json.loads(line)
        ids = {item["id"] for item in report["rankings"][problem["id"]]}
        assert len(ids) == 50
        assert ids.isdisjoint(problem["candidate_exclusions"])


def test_ties_keep_versioned_ids():
    result = pipeline(True).run({"b": "Nat.add", "a": "Nat.add"}, "Nat.add")
    assert result.candidates.identities == ("a", "b")
