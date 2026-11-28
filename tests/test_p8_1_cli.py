"""P8.1's command line: the guard that keeps ``compute`` behind the plan's tag, and the two read-only commands.

``working`` and ``plan`` compute no replicate; ``compute`` is never run here on real records.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

import offline.final_statistic as fs

DATA = Path(__file__).resolve().parents[1] / "docs" / "data"


def git(repo: Path, *args: str) -> str:
    result = subprocess.run(["git", "-c", "user.email=p81@example.invalid", "-c", "user.name=p81", *args], cwd=repo,
                            capture_output=True, text=True, check=True)
    return result.stdout.strip()


def make_repo(root: Path) -> Path:
    repo = root / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "trunk")
    (repo / "a.txt").write_text("a\n", encoding="utf-8")
    git(repo, "add", "a.txt")
    git(repo, "commit", "-q", "--no-verify", "-m", "one")
    return repo


def test_compute_refuses_without_the_plan_tag(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    assert fs.PLAN_TAG == "p8.1-plan-a1"
    with pytest.raises(ValueError, match=f"tag {fs.PLAN_TAG} does not exist"):
        fs.require_plan_tag(repo)
    git(repo, "tag", "-a", "p8.1-plan", "-m", "the first plan, before its amendment")
    with pytest.raises(ValueError, match=f"tag {fs.PLAN_TAG} does not exist"):
        fs.require_plan_tag(repo)


def test_compute_refuses_when_head_does_not_contain_the_tagged_plan(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    git(repo, "checkout", "-q", "-b", "side")
    (repo / "b.txt").write_text("b\n", encoding="utf-8")
    git(repo, "add", "b.txt")
    git(repo, "commit", "-q", "--no-verify", "-m", "two")
    git(repo, "tag", "-a", fs.PLAN_TAG, "-m", "plan")
    git(repo, "checkout", "-q", "trunk")
    with pytest.raises(ValueError, match="does not contain"):
        fs.require_plan_tag(repo)
    git(repo, "merge", "-q", "--no-edit", "side")
    assert fs.require_plan_tag(repo) == git(repo, "rev-parse", f"{fs.PLAN_TAG}^{{commit}}")


def test_compute_refuses_a_tree_with_uncommitted_changes_and_reports_what_changed_since_the_tag(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    fs.require_clean_tree(repo)
    tagged = git(repo, "rev-parse", "HEAD")
    (repo / "a.txt").write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="uncommitted changes"):
        fs.require_clean_tree(repo)
    git(repo, "commit", "-q", "--no-verify", "-am", "two")
    fs.require_clean_tree(repo)
    (repo / "b.txt").write_text("b\n", encoding="utf-8")
    fs.require_clean_tree(repo)
    assert fs.changed_since(repo, tagged, ["a.txt", "b.txt"]) == {"a.txt": True, "b.txt": False}


def test_compute_takes_no_seed_or_replicate_option() -> None:
    with pytest.raises(SystemExit, match="2"):
        fs.main(["compute", "--out", "x.json", "--seed", "1"])


def test_the_working_command_writes_every_working_value(tmp_path: Path) -> None:
    out = tmp_path / "working.json"
    assert fs.main(["working", "--data-dir", str(DATA), "--out", str(out)]) == 0
    payload = json.loads(out.read_bytes())
    assert payload["format_version"] == fs.FORMAT_VERSION
    assert sorted(payload) == ["format_version", "inputs", "label", "working"]
    assert [entry["qid"] for entry in payload["working"]] == [q.qid for q in fs.declared_quantities()]
    assert all(sorted(entry) == ["qid", "working"] for entry in payload["working"])


def test_the_plan_command_prints_one_table_row_per_quantity(capsys: pytest.CaptureFixture[str]) -> None:
    assert fs.main(["plan", "--data-dir", str(DATA)]) == 0
    printed = capsys.readouterr().out
    rows = [line for line in printed.splitlines() if line.startswith("| `p")]
    assert len(rows) == 129
    for q in fs.declared_quantities():
        assert sum(1 for row in rows if row.startswith(f"| `{q.qid}`")) == 1
