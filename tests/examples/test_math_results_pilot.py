import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from aware.matching import BuilderPreparation
from examples.math_results_pilot.pilot import evaluate, load_pilot, pipeline

REPOSITORY = Path(__file__).resolve().parents[2]
ROOT = REPOSITORY / "examples/math_results_pilot/data"
RESULTS = REPOSITORY / "examples/math_results_pilot/results"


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


def replay(database, *args):
    module = "examples.math_results_pilot.run_benchmark"
    return subprocess.run(
        [sys.executable, "-m", module, "--offline", "--database", str(database), *args],
        env={**os.environ, "AWARE_STATE_DIR": str(database.parent)},
        cwd=REPOSITORY,
        capture_output=True,
        text=True,
    )


def test_replay_gives_the_recorded_rankings(tmp_path):
    database = tmp_path / "embeddings.sqlite3"
    shutil.copy(RESULTS / database.name, database)
    if database.read_bytes().startswith(b"version "):
        pytest.skip("the embedding cache is still a Git LFS pointer")
    out = tmp_path / "replay.json"
    r = replay(database, "--output", str(out))
    assert r.returncode == 0, r.stderr
    report = json.loads(out.read_text())
    experiment = json.loads((RESULTS / "performance.json").read_text())["embedding_experiment"]
    assert report["ranked_id_sha256"] == experiment["runs"]["warm"]["ranked_id_sha256"]
    assert report["embedding_api_calls"] == 0


def test_evaluate_only_without_embedding_cache(tmp_path, monkeypatch, capsys):
    from examples.math_results_pilot import run_benchmark

    def offline_rankings(parser, args, pilot):
        assert args.offline
        rankings = {key: sorted(ids)[:1] for key, ids in pilot.references().items()}
        return {"rankings": {"hybrid": rankings}, "report": {}}

    monkeypatch.setenv("AWARE_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(run_benchmark, "execute", offline_rankings)
    monkeypatch.setattr(sys, "argv", ["run_benchmark", "--offline"])
    run_benchmark.main()
    first = json.loads(capsys.readouterr().out)
    assert first["reused"] is False

    missing = tmp_path / "missing.sqlite3"
    result = replay(missing, "--evaluate-only")
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["reused"] is True
    assert report["embedding_api_calls"] == 0
    assert report["macro_recall_at_k"] == first["macro_recall_at_k"]
    assert not missing.exists()


def test_replay_needs_the_git_lfs_contents(tmp_path):
    pointer = tmp_path / "embeddings.sqlite3"
    pointer.write_text("version https://git-lfs.github.com/spec/v1\n")
    r = replay(pointer)
    assert r.returncode == 2 and "git lfs pull" in r.stderr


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
