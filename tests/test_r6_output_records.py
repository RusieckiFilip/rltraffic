"""Tests of ``offline/r6_output_records.py`` and its committed record, ``docs/inventory/r6_output_records.json``.

Format ``r6-output-records/1.0``: the P9.1 commit-capture lines, the 30 fine-tuning checkpoints' provenance blocks and
the 2,500 context-sweep cells' code commits and flags, copied from ``output/`` under ruling D (R6 (a), 2026-12-08).

Six tests. Five are ungated. Three check the committed record against the committed files alone, with a positive
control for each check; one runs the cells' block on a synthetic directory, with its two refusals; and one runs the
command with its reading of ``output/`` replaced by the committed record. One is gated, and its skip reason starts with
its CI category, as ``.github/ci/ci_baseline.json`` counts them:

- ``campaign_output`` (1): the record rebuilt from ``output/`` equals the committed bytes, and each copied text equals
  its source by a second route: the capture lines read here with ``str.splitlines``, each checkpoint hashed here, and
  the cells' lines rebuilt from a listing of their directory. It needs the main tree's ``output/``
  (``RLTRAFFIC_OUTPUT_ROOT``).

**Alignment:** a capture line is matched by its file and its 1-based line number, a provenance block by its run's
name, and a context-sweep cell by its file name; never by a position in a list.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

import pytest

from offline import r6_output_records as r6

REPO = Path(__file__).resolve().parents[1]
RECORD_PATH = REPO / "docs" / "inventory" / "r6_output_records.json"
RECORD = json.loads(RECORD_PATH.read_text(encoding="utf-8"))
FACTS = r6.output_facts(REPO)


def _file(record: dict, name: str) -> dict:
    return next(f for f in record["capture_files"] if f["path"] == f"p9_1_runs/{name}")


def test_the_committed_record_resolves_every_citation_and_every_run() -> None:
    assert RECORD["format_version"] == "r6-output-records/1.0"
    assert r6.check_record(RECORD, REPO) == []
    assert [(f["path"], len(f["commit_lines"])) for f in RECORD["capture_files"]] == [
        ("p9_1_runs/campaign_capture.txt", 1), ("p9_1_runs/collect_capture.txt", 1), ("p9_1_runs/d4rl_capture.txt", 1),
        ("p9_1_runs/evaluate_capture.txt", 3), ("p9_1_runs/train_capture.txt", 8)]
    # 14 sessions and 3 evaluation token lines in each of the five p9_1_* artifacts, 1 d4rl token line
    # (p9_1_iql_targets.json) and 1 pinned first line (p9_2_stage2_iql_t_pins.json).
    assert len(RECORD["citations"]) == 5 * 14 + 5 * 3 + 1 + 1
    assert len(RECORD["checkpoints"]) == FACTS["few_shot"]["runs"] == 30
    assert RECORD["context_sweep_cells"]["cells"] == 2500
    assert RECORD["context_sweep_cells"]["by_provenance"] == [
        {"code_commit": "9c4603ca960e7338da9b8c5c2a3677a1b0185524", "code_dirty": False, "cells": 2500}]
    # A second route for the commits: every commit the artifacts name for a session sits in a recorded line.
    texts = [c["text"] for f in RECORD["capture_files"] for c in f["commit_lines"]]
    for artifact in FACTS["capture_artifacts"]:
        sessions = json.loads((REPO / artifact).read_text(encoding="utf-8"))["sessions"]
        assert len(sessions) == 14
        for s in sessions:
            assert any(f" at {s['code_commit']};" in t for t in texts), (artifact, s["stage"], s["stamp"])


def test_positive_controls_each_check_of_the_record_reports_its_own_change() -> None:
    changed = copy.deepcopy(RECORD)
    first = _file(changed, "train_capture.txt")["commit_lines"][0]
    first["text"] = first["text"].replace(" at c58afb8;", " at 0000000;")
    problems = r6.check_record(changed, REPO)
    # Line 1 of the train capture is cited by sessions and pinned by p9_2_stage2_iql_t_pins.json: both checks fire.
    assert any("#/sessions/" in p and "train_capture.txt line 1)" in p for p in problems)
    assert any(p.startswith("docs/data/p9_2_stage2_iql_t_pins.json#/campaign/capture ") for p in problems)
    token = copy.deepcopy(RECORD)
    line_1 = next(c for c in _file(token, "evaluate_capture.txt")["commit_lines"] if c["line"] == 1)
    line_1["text"] = re.sub(r" at [0-9a-f]{7,40};", " at 0000000;", line_1["text"], count=1)
    assert any("#/evaluation_code_commit/token_lines/0 " in p for p in r6.check_record(token, REPO))
    dropped = copy.deepcopy(RECORD)
    _file(dropped, "collect_capture.txt")["commit_lines"] = []
    assert any("not a recorded commit-capture line" in p for p in r6.check_record(dropped, REPO))
    uncited = copy.deepcopy(RECORD)
    uncited["citations"].pop()
    assert "the citations differ from the ones the artifacts make today" in r6.check_record(uncited, REPO)
    missing_run = copy.deepcopy(RECORD)
    missing_run["checkpoints"].pop()
    assert ("docs/data/p7_3c_finetune.json: the recorded checkpoints are not its runs"
            in r6.check_record(missing_run, REPO))
    dirty = copy.deepcopy(RECORD)
    dirty["checkpoints"][3]["provenance"]["runtime"]["git_dirty"] = True
    assert any(dirty["checkpoints"][3]["run"] in p and "git_dirty True" in p for p in r6.check_record(dirty, REPO))
    dirty_cells = copy.deepcopy(RECORD)
    dirty_cells["context_sweep_cells"]["by_provenance"][0]["code_dirty"] = True
    assert any("code_dirty True" in p for p in r6.check_record(dirty_cells, REPO))
    short = copy.deepcopy(RECORD)
    short["context_sweep_cells"]["cells"] = 2499
    assert any("counts 2499 cells" in p for p in r6.check_record(short, REPO))
    moved = copy.deepcopy(RECORD)
    moved["context_sweep_cells"]["directory"] = "p5_3c/other_cells"
    assert ("docs/data/p8_1_context_sweep_cells.json: the record names another artifact or directory"
            in r6.check_record(moved, REPO))
    elsewhere = copy.deepcopy(RECORD)
    elsewhere["output_root"] = "/elsewhere/output"
    assert ("the record is not r6-output-records/1.0 at /home/filip/rltraffic/output"
            in r6.check_record(elsewhere, REPO))


def test_the_record_is_serialised_deterministically() -> None:
    assert r6.serialise(RECORD) == RECORD_PATH.read_bytes()
    assert RECORD["output_root"] == FACTS["output_root"] == "/home/filip/rltraffic/output"


def test_the_cells_block_on_a_synthetic_directory_and_its_refusals(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "docs" / "inventory").mkdir(parents=True)
    (repo / "docs" / "data").mkdir(parents=True)
    (repo / r6.DECLARATION).write_text(json.dumps({"output_facts": FACTS}), encoding="utf-8")
    cells_dir = tmp_path / "output" / "p5_3c" / "cells"
    cells_dir.mkdir(parents=True)
    rows = []
    for draw in (1001, 1000):
        data = json.dumps({"code_commit": "9c4603ca", "code_dirty": False, "draw": draw}).encode("utf-8")
        (cells_dir / f"cell_k1_seed101_draw{draw}.json").write_bytes(data)
        rows.append({"arm": "k1", "seed": 101, "draw_id": draw, "chunk_sha256": hashlib.sha256(data).hexdigest()})

    def write(cells: list[dict[str, object]]) -> None:
        (repo / r6.CONTEXT_SWEEP_ARTIFACT).write_text(
            json.dumps({"source": {"cells_dir": "output/p5_3c/cells"}, "cells": cells}), encoding="utf-8")

    write(rows)
    block = r6.context_sweep_cells(tmp_path / "output", repo)
    assert (block["directory"], block["cells"]) == ("p5_3c/cells", 2)
    assert block["by_provenance"] == [{"code_commit": "9c4603ca", "code_dirty": False, "cells": 2}]
    # The digest by a second route: the two lines written out here, in name order.
    text = "cell_k1_seed101_draw1000.json\t9c4603ca\tfalse\ncell_k1_seed101_draw1001.json\t9c4603ca\tfalse\n"
    assert block["lines_sha256"] == hashlib.sha256(text.encode("utf-8")).hexdigest()
    write(rows + rows[:1])
    with pytest.raises(ValueError, match="two rows name the same cell"):
        r6.context_sweep_cells(tmp_path / "output", repo)
    write(rows)
    (cells_dir / "cell_k1_seed101_draw1001.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="draw1001.json: its sha256 is not the chunk_sha256 its row records"):
        r6.context_sweep_cells(tmp_path / "output", repo)


def test_the_command_writes_the_record_and_its_check_compares_the_bytes(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    roots: list[Path] = []

    def committed_record(output_root: Path) -> dict:
        roots.append(output_root)
        return copy.deepcopy(RECORD)

    monkeypatch.setattr(r6, "build", committed_record)
    out = tmp_path / "inventory" / "r6_output_records.json"
    given = ["--output-root", str(tmp_path / "output"), "--out", str(out)]
    assert r6.main([*given, "--check"]) == 1  # no record there yet
    assert r6.main(given) == 0
    assert out.read_bytes() == RECORD_PATH.read_bytes()
    assert sorted(p.name for p in out.parent.iterdir()) == ["r6_output_records.json"]
    assert r6.main([*given, "--check"]) == 0
    out.write_bytes(out.read_bytes().replace(b" at c58afb8;", b" at 0000000;", 1))
    assert r6.main([*given, "--check"]) == 1
    printed = capsys.readouterr().out.splitlines()
    assert printed[0] == printed[3] == f"{out}: DIFFERS" and printed[2] == f"{out}: identical"
    assert printed[1] == f"wrote {out} ({len(RECORD_PATH.read_bytes())} bytes, sha256 " \
                         f"{hashlib.sha256(RECORD_PATH.read_bytes()).hexdigest()})"
    # With no --output-root, the root is $RLTRAFFIC_OUTPUT_ROOT.
    monkeypatch.setenv(FACTS["output_root_variable"], str(tmp_path / "elsewhere"))
    assert r6.main(["--out", str(out)]) == 0
    assert roots == [tmp_path / "output"] * 4 + [tmp_path / "elsewhere"]


def _output_absent() -> str | None:
    root = r6.output_root_from_environment(REPO)
    needed = [root / "p9_1_runs" / "train_capture.txt", root / "p7_3c_training" / "checkpoints",
              root / "p5_3c" / "cells"]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        return (f"campaign_output: {missing[0]} is not present (the main tree's output/; set "
                f"{FACTS['output_root_variable']})")
    return None


@pytest.mark.skipif(_output_absent() is not None, reason=str(_output_absent()))
def test_the_record_rebuilt_from_output_equals_the_committed_bytes() -> None:
    root = r6.output_root_from_environment(REPO)
    assert r6.serialise(r6.build(root, REPO)) == RECORD_PATH.read_bytes()
    # A second route: each recorded line read here with str.splitlines, each checkpoint hashed here.
    for f in RECORD["capture_files"]:
        data = (root / f["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == f["sha256"]
        lines = data.decode("utf-8").splitlines()
        assert len(lines) == f["lines"]
        for c in f["commit_lines"]:
            assert lines[c["line"] - 1] == c["text"]
        assert sum(ln.startswith("token consumed; stage ") for ln in lines) == len(f["commit_lines"])
    for c in RECORD["checkpoints"]:
        assert hashlib.sha256((root / c["path"]).read_bytes()).hexdigest() == c["sha256"]
    # The cells by a second route: every cell file of the directory read here, kept if the artifact names its sha256.
    cells = RECORD["context_sweep_cells"]
    rows = json.loads((REPO / cells["artifact"]).read_text(encoding="utf-8"))["cells"]
    wanted = {row["chunk_sha256"] for row in rows}
    cell_lines = []
    for path in sorted((root / cells["directory"]).glob("cell_*.json")):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() in wanted:
            cell = json.loads(data)
            cell_lines.append(f"{path.name}\t{cell['code_commit']}\t{json.dumps(cell['code_dirty'])}\n")
    assert len(cell_lines) == cells["cells"] == len(wanted) == len(rows)
    assert hashlib.sha256("".join(sorted(cell_lines)).encode("utf-8")).hexdigest() == cells["lines_sha256"]
