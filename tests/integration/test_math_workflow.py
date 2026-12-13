import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from aware.matching import BuilderPreparation, MatchingWorkflow
from examples.document_review import Document, ReviewRule, document_pipeline
from examples.math_results_pilot.pilot import load_pilot

REPOSITORY = Path(__file__).resolve().parents[2]
ROOT = REPOSITORY / "examples/math_results_pilot/data"


def test_documents():
    flow = MatchingWorkflow(document_pipeline())
    rules = {k: ReviewRule(k) for k in ("privacy", "security")}
    rows = flow.run_batch(
        rules,
        [
            Document("d1", "security privacy"),
            Document("d2", "security privacy"),
            Document("d3", "expense"),
        ],
        excluded_by_id={"d2": ["privacy"]},
    )
    assert [r.candidates.identities for r in rows] == [("privacy", "security"), ("security",), ()]


def test_rankings_reference(monkeypatch):
    sizes = []
    original = BuilderPreparation.prepare_catalogue

    def spy(self, source, requirements):
        sizes.append(len(source))
        return original(self, source, requirements)

    monkeypatch.setattr(BuilderPreparation, "prepare_catalogue", spy)
    reports = load_pilot(ROOT).reports(("overlap", "idf_cosine"))
    assert sizes == ([882] + [881] * 8) * 2
    for name, digest in {
        "overlap": "c1bd934914ba3d37f2a536fae524630dc2db76883b17bf025602ab6bfaa3a9a1",
        "idf_cosine": "4c43c2f7903375fdc1fb3a34b4759c7fb8e7cf39de08dfdf922bbdd6042de836",
    }.items():
        ids = {k: [c["id"] for c in v] for k, v in reports[name]["rankings"].items()}
        assert (
            hashlib.sha256(
                json.dumps(ids, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            == digest
        )
    assert ids["math-045"][:2] == ["result-6a30d4ac9ad538d4", "result-6a1a9194d3b6534a"]


def cli(root, *args):
    return subprocess.run(
        [sys.executable, "-m", "examples.math_results_pilot.pilot", "--data", str(root), *args],
        cwd=REPOSITORY,
        capture_output=True,
        text=True,
    )


def test_cli(tmp_path):
    for name in ("manifest.json", "problems.jsonl", "results.jsonl"):
        shutil.copy(ROOT / name, tmp_path)
    r = cli(tmp_path, "--problem", "math-001")
    assert r.returncode == 0 and len(r.stdout.splitlines()) == 5
    assert r.stdout.startswith("1\tresult-57fd2f1daaa3be3a\tCubic.eq_sum_three_roots\t0.978243")
    assert cli(tmp_path, "--problem", "unknown").returncode == 2
    assert cli(tmp_path, "--top-k", "2").returncode == 2
    out = tmp_path / "report.json"
    out.write_text("test")
    assert cli(tmp_path, "--output", str(out)).returncode == 1
    assert out.read_text() == "test"
    for name in ("README.md", "sources.json", "links.jsonl", "evidence.jsonl"):
        shutil.copy(ROOT / name, tmp_path)
    r = cli(tmp_path, "--output", str(out))
    assert r.returncode == 0 and "Missing notice" in r.stderr
    assert len(json.loads(out.read_text())["overlap"]["rankings"]) == 50


def test_search_snapshot(tmp_path):
    for name in ("manifest.json", "problems.jsonl", "results.jsonl"):
        shutil.copy(ROOT / name, tmp_path)
    pilot = load_pilot(tmp_path)
    hits = pilot.search("math-001")
    (tmp_path / "results.jsonl").write_text("broken")
    assert hits == pilot.search("math-001")
    with pytest.raises(ValueError, match="Checksum"):
        load_pilot(tmp_path)


@pytest.mark.parametrize(
    "filename,field",
    [("links", "evidence_id"), ("problems", "candidate_exclusions"), ("results", "id")],
)
def test_bad_data(tmp_path, filename, field):
    shutil.copytree(ROOT, tmp_path, dirs_exist_ok=True)
    file = tmp_path / (filename + ".jsonl")
    lines = file.read_text().splitlines()
    row = json.loads(lines[0])
    row[field] = (
        ["absent"]
        if filename == "problems"
        else json.loads(lines[1])[field]
        if filename == "results"
        else "wrong"
    )
    lines[0] = json.dumps(row)
    file.write_text("\n".join(lines))
    manifest = tmp_path / "manifest.json"
    meta = json.loads(manifest.read_text())
    meta["files"][file.name]["sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        load_pilot(tmp_path).references()


def test_hybrid_shortlist():
    from examples.hybrid_search import hybrid_search

    def rank(query, items):
        assert query == "bike"
        assert set(items) == {"a", "b"}
        return ["b", "a"]

    flow = hybrid_search(lambda q, v: float("bicycle" in v), rank, pool_size=1)
    result = flow.run({"a": "bike maintenance", "b": "bicycle", "c": "cake"}, "bike")
    assert result.candidates.identities == ("b", "a")
