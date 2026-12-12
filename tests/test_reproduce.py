"""Tests of ``offline/reproduce.py``, the R1.1 command: five files regenerated from committed records, the rest listed.

The command writes no format of its own; each file keeps its writer's format. All four tests are ungated, because every
input is a committed file: the command runs into a temporary root, and the five files' bytes are compared with the
committed ones. **Alignment:** every file is matched by its repository path, and every listed class is looked up by
path in the inventory's own file rows.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from offline import reproduce

REPO = Path(__file__).resolve().parents[1]
NODE = ("tests/test_reproduce.py::"
        "test_the_command_regenerates_the_five_files_byte_for_byte_and_lists_every_other_file")


def _tracked_docs_data() -> list[str]:
    listed = subprocess.run(["git", "ls-files", "docs/data"], cwd=REPO, check=True, capture_output=True, text=True)
    return sorted(listed.stdout.split())


def _classes() -> dict[str, str]:
    inventory = json.loads((REPO / reproduce.INVENTORY).read_text(encoding="utf-8"))
    return {f["path"]: f["regeneration"]["class"] for f in inventory["files"]}


def test_the_command_regenerates_the_five_files_byte_for_byte_and_lists_every_other_file(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert reproduce.main(["--out-root", str(tmp_path)]) == 0
    written = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file())
    assert written == sorted(reproduce.REGENERATED)
    for path in reproduce.REGENERATED:
        assert (tmp_path / path).read_bytes() == (REPO / path).read_bytes(), path
    assert not (tmp_path / reproduce.NEVER_REWRITTEN).exists()
    out = capsys.readouterr().out
    for path in reproduce.REGENERATED:
        assert f"regenerated {path} " in out and hashlib.sha256((REPO / path).read_bytes()).hexdigest() in out
    assert "now run: git diff --exit-code" not in out  # the tree was not the target
    classes = _classes()
    others = [p for p in _tracked_docs_data() if p not in reproduce.REGENERATED]
    assert len(others) == 90 and reproduce.NEVER_REWRITTEN in others
    for path in others:
        assert out.count(f" {path}\n") == 1 and f"  {classes[path]:<9} {path}\n" in out, path


def test_a_tracked_file_without_a_class_is_refused_before_anything_is_written(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    inventory = json.loads((REPO / reproduce.INVENTORY).read_text(encoding="utf-8"))
    dropped = "docs/data/p4_gate.json"
    inventory["files"] = [f for f in inventory["files"] if f["path"] != dropped]
    stale = tmp_path / "stale_inventory.json"
    stale.write_text(json.dumps(inventory), encoding="utf-8")
    monkeypatch.setattr(reproduce, "INVENTORY", str(stale))  # an absolute path: ROOT / it is it
    out_root = tmp_path / "out"
    assert reproduce.main(["--out-root", str(out_root)]) == 2
    assert not out_root.exists()
    out = capsys.readouterr().out
    assert out.startswith("REFUSED: 1 tracked file(s)") and f"  {dropped}\n" in out


def test_the_inventory_names_this_command_for_every_file_it_regenerates() -> None:
    inventory = json.loads((REPO / reproduce.INVENTORY).read_text(encoding="utf-8"))
    rows = {f["path"]: f["regeneration"] for f in inventory["files"]}
    regenerated = [p for p in reproduce.REGENERATED if p.startswith("docs/data/")]
    assert len(regenerated) == 4
    for path in regenerated:
        entry = rows[path]
        assert entry["class"] == "Y-CI" and NODE in entry["nodes"], path
        assert any(c["module"] == "offline/reproduce.py" for c in entry["commands"]), path
        assert "python -m offline.reproduce" in entry["text"], path
    assert rows[reproduce.NEVER_REWRITTEN]["class"] == "N-local"
    assert "never rewrites it" in rows[reproduce.NEVER_REWRITTEN]["text"]
    # Y-CI means an ungated test rebuilds the file (plan section 13.2): exactly these four, and no file is Y-cmd now.
    assert sorted(p for p, e in rows.items() if e["class"] == "Y-CI") == sorted(regenerated)
    assert not [p for p, e in rows.items() if e["class"] == "Y-cmd"]


def test_the_subprocesses_get_the_thread_pin_where_it_is_unset(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, str]] = []

    def run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen.append(dict(kwargs["env"]))  # type: ignore[call-overload]
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(reproduce.subprocess, "run", run)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    reproduce._run_module(["offline.tier_sweep", "--help"], tmp_path)
    assert (seen[-1]["OMP_NUM_THREADS"], seen[-1]["MKL_NUM_THREADS"]) == ("1", "1")
    # Set by the caller, the value is kept (DEFERRED 41: setdefault, as tests/conftest.py does).
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    reproduce._run_module(["offline.tier_sweep", "--help"], tmp_path)
    assert seen[-1]["OMP_NUM_THREADS"] == "2" and seen[-1]["MKL_NUM_THREADS"] == "1"
