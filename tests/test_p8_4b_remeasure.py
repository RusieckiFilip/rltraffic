"""``offline.p8_4b_remeasure``: the re-roll of P8.4b's campaign cells that P9.1 did not re-roll (EVIDENCE INVENTORY).

The paper master's rulings of 2026-12-08 and 2026-12-09 (``docs/returns/EVIDENCE_INVENTORY.md``, section "Step 2,
phase 1").  Every test here is synthetic: none rolls an episode, reads ``output/`` or skips in CI.  Each has a
positive control.  Formats: the per-cell record is P8.4b's own (``p8.4b-rederivation/1.0``, 24 keys); the list is
``p8.4b-remeasure-list/1.0``, one ``<cell file name> <sha256>`` line per cell, sorted.  Alignment: a new record and an
old cell are paired by file name and compared field by field under ``==``, except the top-level ``seconds`` and
``seconds_rollout``.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import offline.admission_probe as ap
import offline.att_rederivation as ar
import offline.p8_4b_remeasure as rm
from offline.att_rederivation import CellKey

HZ_A = [CellKey("hz1x1", "bc@mappo1000", 101, d) for d in (1000, 1001, 1002)]
HZ_B = [CellKey("hz1x1", "madt", 202, d) for d in (1000, 1001, 1002)]
GRID = [CellKey("grid4x4", "dt_nomix@grid4x4_mappo1000", 101, d) for d in (1000, 1001)]
CAMPAIGN = HZ_A + HZ_B + GRID


def _record(cell: CellKey, *, att_ours: float = 150.0, att_engine: float = 140.0,
            seconds: float = 2.0) -> dict[str, Any]:
    """An old cell's 24 keys, as P8.4b's runner writes them."""
    return {
        "format_version": "p8.4b-rederivation/1.0",
        "scenario": cell.scenario, "tier": "mappo1000", "method": cell.arm.split("@")[0], "arm": cell.arm,
        "seed": cell.seed, "draw_id": cell.draw_id, "created": 1323, "entered": 1323, "never_entered": 0,
        "entered_fraction": 1.0, "completed_at_horizon": 1309, "running_at_horizon": 14, "waiting_at_horizon": 0,
        "att_ours": att_ours, "att_engine": att_engine, "att_difference": att_ours - att_engine,
        "horizon_vehicle_count": 14.0, "episode_reward": -2295.0, "seconds": seconds, "seconds_rollout": seconds - 0.1,
        "committed_att_ours": att_ours, "reproduces_committed": True,
        "policy_source": {"kind": "checkpoint", "detail": "agent.SpatialDTAgent.from_checkpoint",
                          "checkpoint": f"/home/filip/rltraffic/output/x/{cell.arm}_seed{cell.seed}.pt"},
    }


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _campaign(directory: Path, cells: list[CellKey], *, engine_seed: int = 1000,
              records: dict[CellKey, dict[str, Any]] | None = None) -> None:
    """A campaign-shaped directory: ``campaign_manifest.json`` and one ``cell_*.json`` per cell."""
    directory.mkdir(parents=True, exist_ok=True)
    _write(directory / "campaign_manifest.json", ar.campaign_manifest(cells, engine_seed=engine_seed))
    for cell in cells:
        _write(directory / ar.cell_file_name(cell), (records or {}).get(cell, _record(cell)))


def _two_dirs(tmp_path: Path) -> tuple[Path, Path]:
    """The campaign, and P9.1's re-roll of group HZ_A: equal to the campaign except the two times."""
    campaign, rerolls = tmp_path / "output" / "p8_4b_rederivation", tmp_path / "output" / "rerolls"
    _campaign(campaign, CAMPAIGN)
    _campaign(rerolls, HZ_A, records={c: _record(c, seconds=9.0) for c in HZ_A})
    return campaign, rerolls


# ----------------------------------------------------------------------
# The list rule, check (a)
# ----------------------------------------------------------------------


def test_the_list_leaves_out_exactly_the_cells_with_an_equal_rerun(tmp_path: Path) -> None:
    """Positive control: re-rolls that differ only in seconds and seconds_rollout leave their cells out."""
    campaign, rerolls = _two_dirs(tmp_path)
    built = rm.build_list(campaign, rerolls)
    expected = sorted(ar.cell_file_name(c) for c in HZ_B + GRID)
    assert [name for name, _ in built["listed"]] == expected
    assert built["n_left_out"] == 3 and built["n_listed"] == 5 and built["exceptions"] == []
    # each listed sha256 recomputed from the raw bytes, by another route
    assert built["listed"] == [(n, hashlib.sha256((campaign / n).read_bytes()).hexdigest()) for n in expected]


def test_a_rerun_that_differs_brings_its_cell_back_onto_the_list(tmp_path: Path) -> None:
    campaign, rerolls = _two_dirs(tmp_path)
    changed = HZ_A[1]
    _write(rerolls / ar.cell_file_name(changed), _record(changed, att_engine=140.5, seconds=9.0))
    built = rm.build_list(campaign, rerolls)
    names = [name for name, _ in built["listed"]]
    assert ar.cell_file_name(changed) in names and built["n_left_out"] == 2
    assert built["exceptions"][0]["cell"] == ar.cell_file_name(changed)
    # _record derives att_difference from att_engine, so both fields differ
    assert "differs" in built["exceptions"][0]["reason"]
    assert built["exceptions"][0]["fields"] == ["/att_difference", "/att_engine"]


def test_a_missing_rerun_brings_its_cell_back_onto_the_list(tmp_path: Path) -> None:
    campaign, rerolls = _two_dirs(tmp_path)
    gone = HZ_A[2]
    (rerolls / ar.cell_file_name(gone)).unlink()
    built = rm.build_list(campaign, rerolls)
    assert ar.cell_file_name(gone) in [name for name, _ in built["listed"]] and built["n_left_out"] == 2
    assert [e["cell"] for e in built["exceptions"]] == [ar.cell_file_name(gone)]
    assert "missing" in built["exceptions"][0]["reason"]


def test_an_undeclared_rerun_file_leaves_no_cell_out(tmp_path: Path) -> None:
    campaign, rerolls = _two_dirs(tmp_path)
    stray = HZ_B[0]
    _write(rerolls / ar.cell_file_name(stray), _record(stray))
    built = rm.build_list(campaign, rerolls)
    assert ar.cell_file_name(stray) in [name for name, _ in built["listed"]]
    assert [e["cell"] for e in built["exceptions"]] == [ar.cell_file_name(stray)]


def test_a_campaign_directory_that_disagrees_with_its_manifest_is_refused(tmp_path: Path) -> None:
    campaign, rerolls = _two_dirs(tmp_path)
    _write(campaign / ar.cell_file_name(CellKey("hz1x1", "madt", 303, 1000)), _record(HZ_B[0]))
    with pytest.raises(ValueError, match="differ from the campaign manifest"):
        rm.build_list(campaign, rerolls)


def test_rerolls_with_another_engine_seed_are_refused(tmp_path: Path) -> None:
    campaign, rerolls = _two_dirs(tmp_path)
    _campaign(rerolls, HZ_A, engine_seed=999)
    with pytest.raises(ValueError, match="engine_seed"):
        rm.build_list(campaign, rerolls)


def test_the_list_text_and_its_parse(tmp_path: Path) -> None:
    rows = [("cell_hz1x1_b_seed1_draw2.json", "b" * 64), ("cell_hz1x1_a_seed1_draw2.json", "a" * 64)]
    text = rm.list_text(rows)
    assert text == f"cell_hz1x1_a_seed1_draw2.json {'a' * 64}\ncell_hz1x1_b_seed1_draw2.json {'b' * 64}\n"
    assert rm.parse_list(text) == sorted(rows)
    with pytest.raises(ValueError, match="not sorted and unique"):
        rm.parse_list(f"cell_hz1x1_b_seed1_draw2.json {'b' * 64}\ncell_hz1x1_a_seed1_draw2.json {'a' * 64}\n")
    with pytest.raises(ValueError, match="is not '<cell file name> <sha256>'"):
        rm.parse_list("cell_x.json abc\n")


# ----------------------------------------------------------------------
# The comparison core, compare and compare-audit
# ----------------------------------------------------------------------


def test_record_differences_finds_nested_and_one_sided_values_and_ignores_only_top_level_keys() -> None:
    old = {"a": 1, "seconds": 1.0, "p": {"k": "x", "seconds": 1}, "l": [1, 2]}
    new = {"a": 1, "seconds": 2.0, "p": {"k": "y", "seconds": 2}, "l": [1], "extra": True}
    found = rm.record_differences(old, new, ignore=("seconds",))
    assert [(path, o, n) for path, o, n in found if o is not rm.MISSING and n is not rm.MISSING] == [
        ("/p/k", "x", "y"), ("/p/seconds", 1, 2)]
    assert [path for path, o, n in found if o is rm.MISSING or n is rm.MISSING] == ["/extra", "/l/1"]
    assert rm.record_differences(old, old) == []


def _compare_setup(tmp_path: Path) -> tuple[Path, Path, list[tuple[str, str]]]:
    """Two listed cells, each re-rolled equal to its old cell except the two times."""
    campaign, work = tmp_path / "output" / "p8_4b_rederivation", tmp_path / "output" / "p8_4b_remeasure"
    _campaign(campaign, GRID)
    for cell in GRID:
        _write(work / ar.cell_file_name(cell), _record(cell, seconds=7.5))
    listed = [(ar.cell_file_name(c), hashlib.sha256((campaign / ar.cell_file_name(c)).read_bytes()).hexdigest())
              for c in GRID]
    return campaign, work, sorted(listed)


def test_compare_does_not_report_seconds_or_seconds_rollout(tmp_path: Path) -> None:
    campaign, work, listed = _compare_setup(tmp_path)
    result = rm.compare(campaign_dir=campaign, work_dir=work, listed=listed)
    assert (result["n_compared"], result["n_differing"], result["differences"]) == (2, 0, [])
    assert rm.compare_lines(result) == ["2 compared, 0 differing"]
    span = result["old_cells_written"]
    assert isinstance(span["first"], str) and span["first"] <= span["last"]


def test_compare_reports_a_changed_att_engine(tmp_path: Path) -> None:
    campaign, work, listed = _compare_setup(tmp_path)
    cell = GRID[0]
    _write(work / ar.cell_file_name(cell), _record(cell, att_engine=140.25, seconds=7.5))
    result = rm.compare(campaign_dir=campaign, work_dir=work, listed=listed)
    assert result["n_differing"] == 1
    fields = {(row["cell"], row["field"]) for row in result["differences"]}
    assert (ar.cell_file_name(cell), "/att_engine") in fields
    line = [ln for ln in rm.compare_lines(result) if "/att_engine" in ln][0]
    assert line == f"{ar.cell_file_name(cell)} /att_engine old=140.0 new=140.25"


def test_compare_reports_a_changed_nested_policy_source_value(tmp_path: Path) -> None:
    campaign, work, listed = _compare_setup(tmp_path)
    cell = GRID[1]
    record = _record(cell, seconds=7.5)
    record["policy_source"]["checkpoint"] = "/elsewhere/model.pt"
    _write(work / ar.cell_file_name(cell), record)
    result = rm.compare(campaign_dir=campaign, work_dir=work, listed=listed)
    assert [(row["field"], row["new"]["value"]) for row in result["differences"]] == [
        ("/policy_source/checkpoint", "/elsewhere/model.pt")]


def test_compare_reports_a_missing_and_a_failed_record(tmp_path: Path) -> None:
    campaign, work, listed = _compare_setup(tmp_path)
    missing, failed = GRID
    (work / ar.cell_file_name(missing)).unlink()
    (work / ar.cell_file_name(failed)).unlink()
    _write(work / rm.failure_file_name(ar.cell_file_name(failed)),
           {"format_version": rm.FAILURE_FORMAT_VERSION, "error_type": "RuntimeError", "error": "engine died"})
    result = rm.compare(campaign_dir=campaign, work_dir=work, listed=listed)
    assert result["n_differing"] == 2
    by_cell = {row["cell"]: row for row in result["differences"]}
    assert by_cell[ar.cell_file_name(missing)]["new"] == {"missing": True, "value": None}
    assert by_cell[ar.cell_file_name(failed)]["new"]["value"] == "failed: RuntimeError: engine died"


def test_compare_reports_a_changed_old_cell(tmp_path: Path) -> None:
    campaign, work, listed = _compare_setup(tmp_path)
    cell = GRID[0]
    path = campaign / ar.cell_file_name(cell)
    path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    result = rm.compare(campaign_dir=campaign, work_dir=work, listed=listed)
    rows = [row for row in result["differences"] if row["field"] == "<old cell sha256>"]
    assert result["n_differing"] == 1 and rows[0]["cell"] == ar.cell_file_name(cell)
    assert rows[0]["new"]["value"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_compare_writes_only_a_new_file_outside_the_campaign_and_the_work_dir(tmp_path: Path) -> None:
    campaign, work, listed = _compare_setup(tmp_path)
    with pytest.raises(PermissionError, match="never writes"):
        rm._write_new({"x": 1}, campaign / "result.json", [campaign, work])
    with pytest.raises(PermissionError, match="never writes"):
        rm._write_new({"x": 1}, work / "result.json", [campaign, work])
    out = tmp_path / "result.json"
    rm._write_new({"x": 1}, out, [campaign, work])
    assert json.loads(out.read_text()) == {"x": 1}
    with pytest.raises(FileExistsError, match="exists"):
        rm._write_new({"x": 2}, out, [campaign, work])


AUDIT = {
    "format_version": "p9.2-flow-audit/1.0", "git_commit": rm.AUDIT_COMMIT, "git_dirty": True, "passed": True,
    "files": {"bc-tyc": {"config": "/home/filip/rltraffic-p92/configs/sim/cityflow1x1.json", "passed": True,
                         "config_sha256": "c" * 64}},
}


def test_compare_audit_accepts_git_dirty_and_the_config_paths() -> None:
    rerun = json.loads(json.dumps(AUDIT))
    rerun["git_dirty"] = False
    rerun["files"]["bc-tyc"]["config"] = "/home/filip/rltraffic-p92-audit-rerun/configs/sim/cityflow1x1.json"
    result = rm.compare_audit(AUDIT, rerun)
    assert result["n_differences"] == 2 and result["n_not_allowed"] == 0
    assert result["verdict"] == "only the allowed fields differ"
    assert rm.compare_audit(AUDIT, AUDIT)["n_differences"] == 0


def test_compare_audit_reports_any_other_difference() -> None:
    for change in ("passed", "sha", "extra"):
        rerun = json.loads(json.dumps(AUDIT))
        if change == "passed":
            rerun["files"]["bc-tyc"]["passed"] = False
        elif change == "sha":
            rerun["files"]["bc-tyc"]["config_sha256"] = "d" * 64
        else:
            rerun["label"] = "new"
        result = rm.compare_audit(AUDIT, rerun)
        assert result["n_not_allowed"] == 1, change
        assert "D9 returns to the paper master" in result["verdict"]
        assert rm.compare_audit_lines(result)[0].endswith("NOT ALLOWED")


# ----------------------------------------------------------------------
# The run's refusals
# ----------------------------------------------------------------------


def _git(root: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=test", "-c", "user.email=test@example.invalid",
         "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *args],
        capture_output=True, text=True, check=True,
    )
    return done.stdout.strip()


def _repo(tmp_path: Path) -> tuple[Path, str]:
    """A clean temporary repository: code outside docs/ and a file under docs/, one commit."""
    root = tmp_path / "repo"
    (root / "offline").mkdir(parents=True)
    (root / "offline" / "__init__.py").write_text("", encoding="utf-8")
    (root / "docs").mkdir()
    (root / "docs" / "note.md").write_text("a note\n", encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "code")
    return root, _git(root, "rev-parse", "HEAD")


def _setup(tmp_path: Path) -> dict[str, Any]:
    """Everything the run reads, clean: a repository, a campaign, a declaration whose list is the campaign."""
    root, commit = _repo(tmp_path)
    output = tmp_path / "output"
    campaign = output / "p8_4b_rederivation"
    _campaign(campaign, GRID)
    rows = [(ar.cell_file_name(c), hashlib.sha256((campaign / ar.cell_file_name(c)).read_bytes()).hexdigest())
            for c in GRID]
    text = rm.list_text(rows)
    manifest_bytes = (campaign / "campaign_manifest.json").read_bytes()
    declaration = {
        "code_commit": commit,
        "list": {"digest": hashlib.sha256(text.encode("utf-8")).hexdigest(), "n_cells": len(rows)},
        "paths": {"output_root": str(output), "work_dir": str(output / "p8_4b_remeasure"),
                  "campaign_dir": str(campaign), "stop_file": str(tmp_path / "captures" / "STOP")},
        "run": {"engine_seed": 1000},
        "campaign": {"manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest()},
    }
    modules = {"offline": SimpleNamespace(__file__=str(root / "offline" / "__init__.py"), __path__=[])}
    return {
        "code_root": root, "declaration": declaration, "text": text,
        "campaign_manifest": json.loads(manifest_bytes),
        "campaign_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "environ": {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}, "modules": modules, "output_root": output,
    }


def _refusals(setup: dict[str, Any]) -> list[str]:
    return rm.preflight_refusals(**setup)


def test_no_refusal_fires_on_a_clean_temporary_repository(tmp_path: Path) -> None:
    assert _refusals(_setup(tmp_path)) == []


def test_a_dirty_tree_is_refused(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    (setup["code_root"] / "untracked.txt").write_text("x", encoding="utf-8")
    assert any("git status --porcelain" in r for r in _refusals(setup))
    (setup["code_root"] / "untracked.txt").unlink()
    (setup["code_root"] / "offline" / "__init__.py").write_text("x = 1\n", encoding="utf-8")
    assert any("git status --porcelain" in r for r in _refusals(setup))


def test_a_tree_that_differs_outside_docs_from_the_code_commit_is_refused(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    root = setup["code_root"]
    (root / "docs" / "inventory.json").write_text("{}\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "docs only")
    assert _refusals(setup) == []
    (root / "offline" / "new.py").write_text("y = 2\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "code")
    assert any("differs outside docs/" in r for r in _refusals(setup))
    setup["declaration"]["code_commit"] = "0" * 40
    assert any("cannot compare HEAD with the code commit" in r for r in _refusals(setup))
    setup["declaration"]["code_commit"] = "abc1234"
    assert any("is not a full commit hash" in r for r in _refusals(setup))


def test_unpinned_threads_are_refused(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    for environ in ({"MKL_NUM_THREADS": "1"}, {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "2"}):
        setup["environ"] = environ
        assert any("thread variables must be 1" in r for r in _refusals(setup))


def test_a_repository_module_loaded_from_outside_the_code_root_is_refused(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    setup["modules"] = {**setup["modules"], "agent.x": SimpleNamespace(__file__="/somewhere/else/agent/x.py")}
    assert any("outside" in r and "agent.x" in r for r in _refusals(setup))
    setup["modules"] = {**setup["modules"], "agent.x": SimpleNamespace(__file__="/somewhere/else/numpy/x.py"),
                        "numpy": SimpleNamespace(__file__="/somewhere/else/numpy/__init__.py")}
    assert any("agent.x" in r for r in _refusals(setup))
    setup["modules"].pop("agent.x")
    assert _refusals(setup) == []


def test_a_work_dir_outside_the_output_root_is_refused(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    setup["declaration"]["paths"]["work_dir"] = str(tmp_path / "elsewhere" / "p8_4b_remeasure")
    assert any("not an immediate child" in r for r in _refusals(setup))
    setup["declaration"]["paths"]["work_dir"] = str(setup["output_root"] / "a" / "p8_4b_remeasure")
    assert any("not an immediate child" in r for r in _refusals(setup))


def _own_files(setup: dict[str, Any]) -> Path:
    """A work directory holding exactly this run's own files."""
    work = Path(setup["declaration"]["paths"]["work_dir"])
    _write(work / rm.RUN_MANIFEST_NAME,
           rm.run_manifest(setup["declaration"], setup["declaration"]["campaign"]["manifest_sha256"]))
    first, second = (name for name, _ in rm.parse_list(setup["text"]))
    _write(work / first, {"x": 1})
    _write(work / rm.failure_file_name(second), {"x": 1})
    _write(work / "run_20261209T120000Z_shard0of5_1.json", {"x": 1})
    (work / ".p4-abc.json.tmp").write_text("{", encoding="utf-8")
    return work


def test_a_work_dir_with_only_this_runs_own_files_is_accepted(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    work = Path(setup["declaration"]["paths"]["work_dir"])
    work.mkdir(parents=True)
    assert _refusals(setup) == []
    _own_files(setup)
    assert _refusals(setup) == []


def test_a_work_dir_holding_anything_else_is_refused(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    work = _own_files(setup)
    (work / "notes.txt").write_text("x", encoding="utf-8")
    assert any("not this run's" in r and "notes.txt" in r for r in _refusals(setup))
    (work / "notes.txt").unlink()
    _write(work / ar.cell_file_name(HZ_A[0]), {"x": 1})
    assert any("not this run's" in r for r in _refusals(setup))
    (work / ar.cell_file_name(HZ_A[0])).unlink()
    (work / "sub").mkdir()
    assert any("not this run's" in r and "sub" in r for r in _refusals(setup))
    (work / "sub").rmdir()
    assert _refusals(setup) == []
    _write(work / rm.RUN_MANIFEST_NAME, {"format_version": "another run"})
    assert any("declares another run" in r for r in _refusals(setup))
    (work / rm.RUN_MANIFEST_NAME).unlink()
    assert any(f"no {rm.RUN_MANIFEST_NAME}" in r for r in _refusals(setup))


def test_a_campaign_engine_seed_that_differs_is_refused(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    setup["declaration"]["run"]["engine_seed"] = 999
    assert any("engine_seed 1000 is not the declared 999" in r for r in _refusals(setup))


def test_a_list_that_does_not_match_the_declared_digest_is_refused(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    setup["text"] = setup["text"].replace("0", "1", 1) if "0" in setup["text"] else setup["text"] + "x"
    assert any("not the declaration's digest" in r for r in _refusals(setup))


def test_a_listed_name_that_is_not_a_campaign_cell_is_refused(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    assert _refusals(setup) == []
    stranger = ar.cell_file_name(CellKey("grid4x4", "dt_nomix@grid4x4_mappo1000", 909, 1000))
    setup["text"] = rm.list_text(rm.parse_list(setup["text"]) + [(stranger, "f" * 64)])
    setup["declaration"]["list"]["digest"] = hashlib.sha256(setup["text"].encode("utf-8")).hexdigest()
    assert any("are not campaign cells" in r and stranger in r for r in _refusals(setup))


def test_a_session_never_starts_while_the_stop_file_exists(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    assert _refusals(setup) == []
    stop = Path(setup["declaration"]["paths"]["stop_file"])
    stop.parent.mkdir()
    stop.write_text("", encoding="utf-8")
    assert any("stop file" in r and "remove it by hand" in r for r in _refusals(setup))


def test_a_changed_campaign_manifest_is_refused(tmp_path: Path) -> None:
    setup = _setup(tmp_path)
    setup["campaign_manifest_sha256"] = "e" * 64
    assert any("campaign manifest" in r for r in _refusals(setup))


def test_a_refused_run_writes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                      capsys: pytest.CaptureFixture[str]) -> None:
    setup = _setup(tmp_path)
    root = setup["code_root"]
    inventory = root / "docs" / "inventory"
    _write(inventory / rm.DECLARATION_NAME, setup["declaration"])
    (inventory / rm.LIST_NAME).write_text(setup["text"], encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "declaration")
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    before = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*") if ".git" not in p.parts)
    code = rm.main(["run", "--shard", "0", "--of", "5", "--hours", "1"], code_root=root)
    after = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*") if ".git" not in p.parts)
    assert code == rm.EXIT_REFUSED and before == after
    assert not Path(setup["declaration"]["paths"]["work_dir"]).exists()
    assert "REFUSED: the thread variables must be 1" in capsys.readouterr().out


# ----------------------------------------------------------------------
# The per-cell step: the same calls as run_campaign's
# ----------------------------------------------------------------------


def _stubs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, calls: list[tuple[str, Any]],
           att: dict[int, float]) -> None:
    """Every function of the per-cell body replaced by a stub that records its arguments."""

    def settings(scenario: str, tier: str, roots: Any) -> dict[str, Any]:
        calls.append(("rederivation_env_settings", (scenario, tier, getattr(roots, "marker", None))))
        return {"max_steps": 360, "delta_time": 10, "tier": tier}

    def config_path(key: str, draw: int, *, out_root: Any) -> Path:
        calls.append(("draw_config_path", (key, draw, str(out_root))))
        return tmp_path / "draws" / key / f"draw{draw}" / "config.json"

    def created(flow: Path, *, horizon_seconds: int) -> int:
        calls.append(("created_from_flow", (str(flow), horizon_seconds)))
        return 1000 + horizon_seconds

    def factory(scenario: str, arm: str, seed: Any, roots: Any, *, device: Any, config_path: Path) -> Any:
        calls.append(("build_cell_factory", (scenario, arm, seed, getattr(roots, "marker", None), device,
                                             str(config_path))))
        return f"factory:{arm}:{seed}", {"kind": "stub", "detail": arm}

    def probe(**kwargs: Any) -> Any:
        calls.append(("probe_episode", tuple(sorted((k, str(v)) for k, v in kwargs.items()))))
        value = att[int(kwargs["draw_id"])]

        class Episode:
            att_ours = value

            def as_record(self) -> dict[str, Any]:
                return {"scenario": kwargs["scenario"], "arm": kwargs["arm"], "seed": kwargs["seed"],
                        "draw_id": kwargs["draw_id"], "att_ours": value, "att_engine": value - 7.0,
                        "seconds": 1.0, "seconds_rollout": 0.9}

        return Episode()

    monkeypatch.setattr(ar, "rederivation_env_settings", settings)
    monkeypatch.setattr(ar, "build_cell_factory", factory)
    monkeypatch.setattr("offline.materialise_draws.draw_config_path", config_path)
    monkeypatch.setattr("offline.admission_probe.created_from_flow", created)
    monkeypatch.setattr("offline.admission_probe.probe_episode", probe)


def _roots(tmp_path: Path, name: str) -> Any:
    work = tmp_path / name
    work.mkdir()
    return SimpleNamespace(work_dir=work, draws_root=tmp_path / "draws", corpus_root=tmp_path / "corpus",
                           output_root=tmp_path, repo_root=tmp_path, marker="ROOTS")


EQUIVALENCE_CELLS = [CellKey("hz1x1", "bc@mappo1000", 101, 1000), CellKey("hz1x1", "bc@mappo1000", 101, 1001),
                     CellKey("hz1x1", "madt", 202, 1000), CellKey("grid4x4", "dt_nomix@grid4x4_mappo1000", 101, 1000)]


def test_the_per_cell_step_passes_probe_episode_exactly_what_run_campaign_passes(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    att = {1000: 150.0, 1001: 151.0}
    committed = {(c.scenario, c.arm, c.seed, c.draw_id): att[c.draw_id] for c in EQUIVALENCE_CELLS}
    theirs: list[tuple[str, Any]] = []
    _stubs(monkeypatch, tmp_path, theirs, att)
    campaign_roots = _roots(tmp_path, "campaign")
    outcome = ar.run_campaign(EQUIVALENCE_CELLS, roots=campaign_roots, engine_seed=1000, device=None,
                              committed=committed, protected=())
    assert outcome["rolled"] == 4
    ours: list[tuple[str, Any]] = []
    _stubs(monkeypatch, tmp_path, ours, att)
    run_roots = _roots(tmp_path, "remeasure")
    result = rm.run_cells(EQUIVALENCE_CELLS, roots=run_roots, engine_seed=1000, device=None, committed=committed,
                          protected=())
    assert result["written"] == 4 and result["failed"] == 0 and result["not_reproducing"] == 0
    assert ours == theirs
    assert [name for name, _ in theirs].count("probe_episode") == 4
    assert [name for name, _ in theirs].count("build_cell_factory") == 3
    for cell in EQUIVALENCE_CELLS:
        name = ar.cell_file_name(cell)
        assert (run_roots.work_dir / name).read_bytes() == (campaign_roots.work_dir / name).read_bytes()


def test_a_cell_that_does_not_reproduce_or_fails_is_recorded_and_the_run_goes_on(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cells = [CellKey("hz1x1", "madt", 202, d) for d in range(1000, 1030)]
    att = {d: 150.0 for d in range(1000, 1030)}
    calls: list[tuple[str, Any]] = []
    _stubs(monkeypatch, tmp_path, calls, att)
    committed = {(c.scenario, c.arm, c.seed, c.draw_id): 99.0 for c in cells[:27]}
    roots = _roots(tmp_path, "remeasure")
    result = rm.run_cells(cells, roots=roots, engine_seed=1000, device=None, committed=committed, protected=())
    assert result["written"] == 30 and result["not_reproducing"] == 30 and not result["stopped"]
    first = json.loads((roots.work_dir / ar.cell_file_name(cells[0])).read_text())
    last = json.loads((roots.work_dir / ar.cell_file_name(cells[-1])).read_text())
    assert (first["committed_att_ours"], first["reproduces_committed"]) == (99.0, False)
    assert (last["committed_att_ours"], last["reproduces_committed"]) == (None, False)

    def broken(**kwargs: Any) -> Any:
        raise RuntimeError(f"engine died on draw {kwargs['draw_id']}")

    monkeypatch.setattr("offline.admission_probe.probe_episode", broken)
    failing = rm.run_cells([CellKey("hz1x1", "madt", 303, d) for d in range(1000, 1030)], roots=roots,
                           engine_seed=1000, device=None, committed=committed, protected=())
    assert failing["failed"] == 30 and failing["written"] == 0
    record = json.loads((roots.work_dir / rm.failure_file_name(
        ar.cell_file_name(CellKey("hz1x1", "madt", 303, 1029)))).read_text())
    assert record["error"] == "engine died on draw 1029" and record["format_version"] == rm.FAILURE_FORMAT_VERSION
    # positive control: run_campaign's systemic stop is what this run does not have
    with pytest.raises(RuntimeError, match="consecutive cells failed"):
        ar.run_campaign([CellKey("hz1x1", "madt", 404, d) for d in range(1000, 1030)], roots=_roots(tmp_path, "c"),
                        engine_seed=1000, device=None, committed=committed, protected=())


def test_a_written_cell_is_skipped_and_a_failed_one_retried_on_resume(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cells = [CellKey("hz1x1", "madt", 202, d) for d in (1000, 1001)]
    calls: list[tuple[str, Any]] = []
    _stubs(monkeypatch, tmp_path, calls, {1000: 150.0, 1001: 151.0})
    roots = _roots(tmp_path, "remeasure")
    _write(roots.work_dir / ar.cell_file_name(cells[0]), {"written": "before"})
    _write(roots.work_dir / rm.failure_file_name(ar.cell_file_name(cells[1])), {"failed": "before"})
    result = rm.run_cells(cells, roots=roots, engine_seed=1000, device=None, committed={}, protected=())
    assert (result["skipped_already_written"], result["written"]) == (1, 1)
    assert json.loads((roots.work_dir / ar.cell_file_name(cells[0])).read_text()) == {"written": "before"}
    assert [dict(args)["draw_id"] for name, args in calls if name == "probe_episode"] == ["1001"]


def test_should_stop_ends_the_run_between_cells(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cells = [CellKey("hz1x1", "madt", 202, d) for d in (1000, 1001, 1002)]
    calls: list[tuple[str, Any]] = []
    _stubs(monkeypatch, tmp_path, calls, {1000: 1.0, 1001: 1.0, 1002: 1.0})
    asked: list[int] = []
    result = rm.run_cells(cells, roots=_roots(tmp_path, "w"), engine_seed=1000, device=None, committed={},
                          protected=(), should_stop=lambda: asked.append(1) or len(asked) > 2)
    assert (result["written"], result["stopped"], result["not_reached"]) == (2, True, 1)


def test_status_counts_from_disk(tmp_path: Path) -> None:
    work = tmp_path / "w"
    names = [ar.cell_file_name(c) for c in GRID + HZ_B]
    _write(work / names[0], {"reproduces_committed": True})
    _write(work / names[1], {"reproduces_committed": False})
    _write(work / rm.failure_file_name(names[2]), {"x": 1})
    _write(work / "run_a.json", {"x": 1})
    state = rm.run_status(work, names)
    assert state == {"listed": 5, "written": 2, "reproducing": 1, "not_reproducing": 1, "failed_not_written": 1,
                     "missing": 3, "complete": False, "run_records": 1}


# ----------------------------------------------------------------------
# Check (b), the expected time and the declaration
# ----------------------------------------------------------------------


def _data_dir(tmp_path: Path, records: dict[str, list[dict[str, Any]]]) -> Path:
    """``p8_1_final_statistic.json`` with the thesis quantity, and the five ``p9_1_*`` record files."""
    data = tmp_path / "data"
    quantity = {  # the shape of the real quantity: the gap, treatment (+1) minus controller (-1)
        "qid": rm.THESIS_QID, "row": "31", "kind": "gap", "controller": f"p9_1:{rm.THESIS_CONTROLLER_KEY}|creation",
        "arms": [{"source": "p9_1", "key": rm.THESIS_TREATMENT_KEY, "clock": "creation", "field": "att_engine",
                  "coefficient": 1},
                 {"source": "p9_1", "key": rm.THESIS_CONTROLLER_KEY, "clock": "creation", "field": "att_engine",
                  "coefficient": -1}],
        "final": {"pct": {"point": -1.5911945201992697, "ci95": [-2.6220212893195387, -0.9613096014214867]}},
    }
    _write(data / "p8_1_final_statistic.json", {"quantities": [{"qid": "other"}, quantity]})
    _write(data / "p9_1_iql_targets.json", {"records": records})
    for name in ("p9_1_random_fresh", "p9_1_mixture", "p9_1_exposure_parity", "p9_1_budget"):
        _write(data / f"{name}.json", {"records": {}})
    return data


def _thesis_records(cells: list[CellKey]) -> dict[str, list[dict[str, Any]]]:
    by_key: dict[str, list[dict[str, Any]]] = {rm.THESIS_TREATMENT_KEY: [], rm.THESIS_CONTROLLER_KEY: []}
    for cell in cells:
        key = rm.THESIS_TREATMENT_KEY if cell.arm.startswith("dt_nomix") else rm.THESIS_CONTROLLER_KEY
        by_key[key].append({"arm": cell.arm, "seed": cell.seed, "draw_id": cell.draw_id, "att_ours": 150.0,
                            "att_engine": 140.0, "source": "output/p5_1/eval.json and P8.4b's rows"})
    return by_key


THESIS_CELLS = [CellKey("grid4x4", arm, seed, draw) for arm in ("dt_nomix@grid4x4_mappo1000",
                                                                 "behaviour@grid4x4_mappo1000")
                for seed in (101, 202) for draw in (1000, 1001)]


def test_the_thesis_check_maps_every_record_to_a_listed_cell(tmp_path: Path) -> None:
    campaign = tmp_path / "campaign"
    _campaign(campaign, THESIS_CELLS)
    data = _data_dir(tmp_path, _thesis_records(THESIS_CELLS))
    result = rm.check_thesis(data, campaign, [ar.cell_file_name(c) for c in THESIS_CELLS])
    assert (result["n_records"], result["n_with_a_cell"], result["n_equal"], result["n_on_the_list"]) == (8, 8, 8, 8)
    assert result["records_without_a_cell"] == [] and result["unequal"] == [] and result["not_on_the_list"] == []
    assert result["quantity"]["row"] == "31" and result["quantity"]["pct_point"] == -1.5911945201992697


def test_the_thesis_check_reports_a_record_without_a_cell_an_unequal_value_and_an_unlisted_cell(
        tmp_path: Path) -> None:
    campaign = tmp_path / "campaign"
    present = THESIS_CELLS[1:]
    _campaign(campaign, present, records={THESIS_CELLS[1]: _record(THESIS_CELLS[1], att_engine=139.5)})
    data = _data_dir(tmp_path, _thesis_records(THESIS_CELLS))
    listed = [ar.cell_file_name(c) for c in present[1:]]
    result = rm.check_thesis(data, campaign, listed)
    assert [r["draw_id"] for r in result["records_without_a_cell"]] == [THESIS_CELLS[0].draw_id]
    assert result["records_without_a_cell"][0]["source"] == "output/p5_1/eval.json and P8.4b's rows"
    assert [u["cell"] for u in result["unequal"]] == [ar.cell_file_name(THESIS_CELLS[1])]
    assert result["not_on_the_list"] == [ar.cell_file_name(THESIS_CELLS[1])]
    assert (result["n_records"], result["n_with_a_cell"], result["n_equal"], result["n_on_the_list"]) == (8, 7, 6, 6)


def test_the_thesis_check_refuses_another_quantity_reading(tmp_path: Path) -> None:
    data = _data_dir(tmp_path, _thesis_records(THESIS_CELLS))
    original = json.loads((data / "p8_1_final_statistic.json").read_text())
    assert rm.check_thesis(data, tmp_path, [])["quantity"]["row"] == "31"
    for change in ("row", "coefficient"):
        payload = json.loads(json.dumps(original))
        if change == "row":
            payload["quantities"][1]["row"] = "30"
        else:
            payload["quantities"][1]["arms"][1]["coefficient"] = 1
        _write(data / "p8_1_final_statistic.json", payload)
        with pytest.raises(ValueError, match="the declared reading is row 31"):
            rm.check_thesis(data, tmp_path, [])


def test_expected_time_by_the_rates_and_by_the_recorded_seconds() -> None:
    cells = [CellKey("hz1x1", "madt", 101, d) for d in range(1000, 1006)] + \
        [CellKey("grid4x4", "bc@random", 202, d) for d in range(1000, 1004)]
    seconds = {c: (2.0 if c.scenario == "hz1x1" else 5.0) for c in cells}
    result = rm.expected_time(cells, seconds, shards=2)
    rates = ar.MEASURED_SECONDS_PER_EPISODE
    assert result["one_process"]["hours_by_rates"] == pytest.approx((6 * rates["hz1x1"] + 4 * rates["grid4x4"]) / 3600)
    assert result["one_process"]["hours_by_recorded_seconds"] == pytest.approx((6 * 2.0 + 4 * 5.0) / 3600)
    assert result["one_process"]["factory_builds"] == 2
    # the shards by hand: sorted (scenario, arm, str(seed), draw), every second cell
    ordered = sorted(cells, key=lambda c: (c.scenario, c.arm, str(c.seed), c.draw_id))
    halves = [ordered[0::2], ordered[1::2]]
    assert result["shards"]["cells"] == [5, 5]
    assert result["shards"]["hours_by_recorded_seconds"] == pytest.approx(
        [sum(seconds[c] for c in half) / 3600 for half in halves])
    assert result["shards"]["factory_builds"] == [2, 2]
    assert result["campaign_wall_time"]["source"].startswith("docs/returns/P8.4b.md")


def test_the_declaration_is_built_rendered_and_consistent(tmp_path: Path) -> None:
    root, commit = _repo(tmp_path)
    output = tmp_path / "output"
    campaign = output / "p8_4b_rederivation"
    rerolls = output / "p9_1_runs" / "old_cells" / "hz1x1"
    _campaign(campaign, HZ_A + THESIS_CELLS)
    _campaign(rerolls, HZ_A, records={c: _record(c, seconds=9.0) for c in HZ_A})
    data = _data_dir(root, _thesis_records(THESIS_CELLS))
    (root / "docs" / "data").mkdir(parents=True, exist_ok=True)
    for path in data.iterdir():
        path.rename(root / "docs" / "data" / path.name)
    _write(root / "docs" / "data" / rm.AUDIT_NAME, AUDIT)
    committed = {(c.scenario, c.arm, c.seed, c.draw_id): 150.0 for c in THESIS_CELLS}
    declaration, text = rm.build_declaration(code_root=root, code_commit=commit, output_root=output,
                                             committed=committed)
    again, text_again = rm.build_declaration(code_root=root, code_commit=commit, output_root=output,
                                             committed=committed)
    assert (again, text_again) == (declaration, text)
    assert declaration["format_version"] == rm.DECLARATION_FORMAT_VERSION and declaration["code_commit"] == commit
    assert [name for name, _ in rm.parse_list(text)] == sorted(ar.cell_file_name(c) for c in THESIS_CELLS)
    assert declaration["list"]["digest"] == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert declaration["list"]["by_scenario"] == {"grid4x4": 8}
    assert (declaration["check_a"]["n_left_out"], declaration["check_a"]["exceptions"]) == (3, [])
    assert declaration["check_b"]["n_on_the_list"] == 8
    assert declaration["check_committed_index"]["unequal"] == []
    assert declaration["run"]["engine_seed"] == 1000 and declaration["comparison"]["declared_exceptions"] == []
    assert declaration["paths"]["work_dir"] == str(output / "p8_4b_remeasure")
    assert declaration["d9_audit"]["committed_sha256"] == hashlib.sha256(
        (root / "docs" / "data" / rm.AUDIT_NAME).read_bytes()).hexdigest()
    markdown = rm.render_markdown(declaration)
    assert rm.check_declaration(declaration, text, markdown) == []
    assert rm.check_declaration(declaration, text + f"cell_zz.json {'0' * 64}\n", markdown)
    assert rm.check_declaration(declaration, text, markdown + "\n")
    # the committed index differing from an old cell is reported, not hidden
    stale = dict(committed)
    stale[(THESIS_CELLS[0].scenario, THESIS_CELLS[0].arm, THESIS_CELLS[0].seed, THESIS_CELLS[0].draw_id)] = 151.0
    changed, _ = rm.build_declaration(code_root=root, code_commit=commit, output_root=output, committed=stale)
    assert [u["cell"] for u in changed["check_committed_index"]["unequal"]] == [ar.cell_file_name(THESIS_CELLS[0])]


def test_the_cli_status_and_compare_read_the_committed_declaration(tmp_path: Path,
                                                                    capsys: pytest.CaptureFixture[str]) -> None:
    setup = _setup(tmp_path)
    root = setup["code_root"]
    inventory = root / "docs" / "inventory"
    _write(inventory / rm.DECLARATION_NAME, setup["declaration"])
    (inventory / rm.LIST_NAME).write_text(setup["text"], encoding="utf-8")
    work = Path(setup["declaration"]["paths"]["work_dir"])
    first = rm.parse_list(setup["text"])[0][0]
    campaign = Path(setup["declaration"]["paths"]["campaign_dir"])
    record = json.loads((campaign / first).read_text())
    record["seconds"] = 99.0
    _write(work / first, record)
    assert rm.main(["status"], code_root=root) == rm.EXIT_DONE
    assert json.loads(capsys.readouterr().out)["written"] == 1
    out = tmp_path / "compare.json"
    assert rm.main(["compare", "--out", str(out)], code_root=root) == rm.EXIT_DIFFERENCES
    printed = capsys.readouterr().out.splitlines()
    assert printed[0] == "2 compared, 1 differing" and printed[1].endswith("old='present' new=<missing>")
    written = json.loads(out.read_text())
    assert written["format_version"] == rm.COMPARISON_FORMAT_VERSION and written["n_differing"] == 1


# ----------------------------------------------------------------------
# The two commands that write: declare and run
# ----------------------------------------------------------------------


DECLARATION_STUB = {
    "list": {"n_cells": 1, "digest": "d" * 64}, "check_a": {"exceptions": []},
    "check_b": {"n_on_the_list": 0, "n_records": 0}, "check_committed_index": {"unequal": []},
}


def test_declare_runs_only_at_the_code_commit_with_a_clean_tracked_tree(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    root, commit = _repo(tmp_path)
    built: list[dict[str, Any]] = []

    def build(**kwargs: Any) -> tuple[dict[str, Any], str]:
        built.append(kwargs)
        return DECLARATION_STUB, f"cell_x.json {'a' * 64}\n"

    monkeypatch.setattr(rm, "build_declaration", build)
    monkeypatch.setattr(rm, "render_markdown", lambda declaration: "# stub\n")
    inventory = root / "docs" / "inventory"
    assert rm.main(["declare", "--code-commit", "0" * 40], code_root=root) == rm.EXIT_REFUSED
    (root / "offline" / "__init__.py").write_text("x = 1\n", encoding="utf-8")
    assert rm.main(["declare", "--code-commit", commit], code_root=root) == rm.EXIT_REFUSED
    assert built == [] and not inventory.exists()
    assert capsys.readouterr().out.count("REFUSED: declare runs at the code commit") == 2
    # positive control: at the code commit with no tracked change it writes its three files (untracked files are
    # recorded in the declaration by build_declaration, not refused)
    (root / "offline" / "__init__.py").write_text("", encoding="utf-8")
    (root / "untracked.txt").write_text("x", encoding="utf-8")
    assert rm.main(["declare", "--code-commit", commit], code_root=root) == rm.EXIT_DONE
    assert built == [{"code_root": root, "code_commit": commit}]
    assert sorted(p.name for p in inventory.iterdir()) == sorted([rm.DECLARATION_NAME, rm.LIST_NAME,
                                                                   rm.MARKDOWN_NAME])
    assert json.loads((inventory / rm.DECLARATION_NAME).read_text()) == DECLARATION_STUB


def _run_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict[str, Any], list[str]]:
    """A committed declaration in a temporary repository, and every function of the cell path stubbed."""
    setup = _setup(tmp_path)
    root, declaration = setup["code_root"], setup["declaration"]
    declaration["paths"].update({"corpus_root": str(tmp_path / "corpus"), "draws_root": str(tmp_path / "draws")})
    declaration["run"]["device"] = None
    inventory = root / "docs" / "inventory"
    _write(inventory / rm.DECLARATION_NAME, declaration)
    (inventory / rm.LIST_NAME).write_text(setup["text"], encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "declaration")
    monkeypatch.setattr(rm, "OUTPUT_ROOT", setup["output_root"])
    monkeypatch.setattr(rm, "repository_modules", lambda: {})
    monkeypatch.setattr("offline.offline_baselines.pin_torch_threads", lambda threads: None)
    committed = {(c.scenario, c.arm, c.seed, c.draw_id): 150.0 for c in GRID}
    monkeypatch.setattr(ar, "committed_att_index", lambda **kwargs: committed)
    calls: list[tuple[str, Any]] = []
    _stubs(monkeypatch, tmp_path, calls, {1000: 150.0, 1001: 150.0})
    return root, declaration, [ar.cell_file_name(c) for c in GRID]


def test_the_run_command_writes_its_records_resumes_and_ends_on_the_stop_file(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    root, declaration, cells = _run_setup(tmp_path, monkeypatch)
    work = Path(declaration["paths"]["work_dir"])
    argv = ["run", "--shard", "0", "--of", "1", "--hours", "1"]
    assert rm.main(argv, code_root=root) == rm.EXIT_DONE
    assert "PLAN: shard 0 of 1: 2 cells, 0 already written, 2 to roll" in capsys.readouterr().out
    names = sorted(p.name for p in work.iterdir())
    assert [n for n in names if n.startswith("cell_")] == sorted(cells) and rm.RUN_MANIFEST_NAME in names
    runs = [n for n in names if n.startswith(rm.RUN_RECORD_PREFIX)]
    record = json.loads((work / runs[0]).read_text())
    assert len(runs) == 1 and record["format_version"] == rm.RUN_RECORD_FORMAT_VERSION
    assert record["head"] == _git(root, "rev-parse", "HEAD") != declaration["code_commit"]
    assert record["declared_code_commit"] == declaration["code_commit"] and record["git_status_porcelain"] == ""
    assert record["utc_end"] is not None and record["outcome"]["written"] == 2
    assert record["environment"]["OMP_NUM_THREADS"] == record["environment"]["MKL_NUM_THREADS"] == "1"
    for name in cells:
        cell = json.loads((work / name).read_text())
        assert (cell["committed_att_ours"], cell["reproduces_committed"]) == (150.0, True)
    # a second start rolls nothing and writes a second run record
    assert rm.main(argv, code_root=root) == rm.EXIT_DONE
    assert "2 already written, 0 to roll" in capsys.readouterr().out
    assert len([p for p in work.iterdir() if p.name.startswith(rm.RUN_RECORD_PREFIX)]) == 2
    # the stop file, created while the session's first cell is in flight, ends it after that cell: exit 3
    for name in cells:
        (work / name).unlink()
    stop = Path(declaration["paths"]["stop_file"])
    stop.parent.mkdir()
    stub = ap.probe_episode

    def probe_then_stop(**kwargs: Any) -> Any:
        stop.write_text("", encoding="utf-8")
        return stub(**kwargs)

    monkeypatch.setattr(ap, "probe_episode", probe_then_stop)
    assert rm.main(argv, code_root=root) == rm.EXIT_STOPPED
    assert sum((work / name).is_file() for name in cells) == 1 and "stopped=True" in capsys.readouterr().out
    # a session never starts while the stop file is there: refused, and nothing written
    before = sorted(p.name for p in work.iterdir())
    assert rm.main(argv, code_root=root) == rm.EXIT_REFUSED
    assert sorted(p.name for p in work.iterdir()) == before and "stop file" in capsys.readouterr().out
    # the hours bound ends a session too: the stop file removed by hand, --hours 0 rolls nothing
    stop.unlink()
    assert rm.main(["run", "--shard", "0", "--of", "1", "--hours", "0"], code_root=root) == rm.EXIT_STOPPED
    assert sum((work / name).is_file() for name in cells) == 1
    # positive control: the same start with time left rolls the cell that is missing
    monkeypatch.setattr(ap, "probe_episode", stub)
    assert rm.main(argv, code_root=root) == rm.EXIT_DONE and all((work / name).is_file() for name in cells)


def _committed_declaration(setup: dict[str, Any]) -> Path:
    """The setup's declaration and list, written where the commands read them."""
    root = setup["code_root"]
    inventory = root / "docs" / "inventory"
    _write(inventory / rm.DECLARATION_NAME, setup["declaration"])
    (inventory / rm.LIST_NAME).write_text(setup["text"], encoding="utf-8")
    return root


def test_status_and_compare_refuse_a_list_that_is_not_the_declared_one(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    setup = _setup(tmp_path)
    root = _committed_declaration(setup)
    list_path = root / "docs" / "inventory" / rm.LIST_NAME
    list_path.write_text(rm.list_text(rm.parse_list(setup["text"])[:1]), encoding="utf-8")
    out = tmp_path / "compare.json"
    assert rm.main(["status"], code_root=root) == rm.EXIT_REFUSED
    assert rm.main(["compare", "--out", str(out)], code_root=root) == rm.EXIT_REFUSED
    assert not out.exists()
    assert capsys.readouterr().out.count("REFUSED: the list's sha256 is not the declaration's digest") == 2
    # positive control: the declared list
    list_path.write_text(setup["text"], encoding="utf-8")
    assert rm.main(["status"], code_root=root) == rm.EXIT_DONE


def test_compare_refuses_a_work_dir_that_declares_another_run(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    setup = _setup(tmp_path)
    root = _committed_declaration(setup)
    work = Path(setup["declaration"]["paths"]["work_dir"])
    _write(work / rm.RUN_MANIFEST_NAME, {"format_version": "another run"})
    out = tmp_path / "compare.json"
    assert rm.main(["compare", "--out", str(out)], code_root=root) == rm.EXIT_REFUSED and not out.exists()
    assert "declares another run" in capsys.readouterr().out
    # positive control: this run's manifest; no record is written yet, so every listed cell differs
    _write(work / rm.RUN_MANIFEST_NAME,
           rm.run_manifest(setup["declaration"], setup["declaration"]["campaign"]["manifest_sha256"]))
    assert rm.main(["compare", "--out", str(out)], code_root=root) == rm.EXIT_DIFFERENCES
    assert json.loads(out.read_text())["n_differing"] == 2


def test_the_cli_compare_audit_writes_its_result_and_exits_on_its_verdict(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    setup = _setup(tmp_path)
    root = _committed_declaration(setup)
    committed = root / "docs" / "data" / rm.AUDIT_NAME
    _write(committed, AUDIT)
    rerun = json.loads(json.dumps(AUDIT))
    rerun["git_dirty"] = False
    rerun["files"]["bc-tyc"]["config"] = "/tmp/p9_2_audit_rerun_scratch/cityflow1x1/configs/cityflow1x1.json"
    new = tmp_path / "rerun" / rm.AUDIT_NAME
    _write(new, rerun)
    out = tmp_path / "compare_audit.json"
    assert rm.main(["compare-audit", "--new", str(new), "--out", str(out)], code_root=root) == rm.EXIT_DONE
    written = json.loads(out.read_text())
    assert (written["format_version"], written["n_differences"], written["n_not_allowed"]) == (
        rm.AUDIT_COMPARISON_FORMAT_VERSION, 2, 0)
    assert written["committed_sha256"] == hashlib.sha256(committed.read_bytes()).hexdigest()
    assert written["new_sha256"] == hashlib.sha256(new.read_bytes()).hexdigest()
    assert capsys.readouterr().out.splitlines()[-1].startswith("2 differences, 0 not allowed")
    rerun["passed"] = False
    other = tmp_path / "rerun2" / rm.AUDIT_NAME
    _write(other, rerun)
    out2 = tmp_path / "compare_audit_2.json"
    assert rm.main(["compare-audit", "--new", str(other), "--out", str(out2)], code_root=root) == rm.EXIT_DIFFERENCES
    assert "/passed old=True new=False NOT ALLOWED" in capsys.readouterr().out
