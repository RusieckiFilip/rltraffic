"""The recorded re-roll of P8.4b's campaign and D9's audit re-run (EVIDENCE INVENTORY step 2, phase 2).

``docs/inventory/p8_4b_remeasure_result.json`` (format ``p8.4b-remeasure-result/1.0``) records the author's session of
2026-12-09: the re-roll of the 20,300 cells of ``docs/inventory/p8_4b_remeasure_list.txt`` at ``8cf7af6`` (code commit
``5db95e1``), its comparison with the old cells, and the demand-shift audit re-run at ``bdf07ac5`` with its comparison
against ``docs/data/p9_2_demand_shift_audit.json``.  **Alignment convention:** every file the record copies from is
keyed by its path relative to the record's ``output_root``, and every run record also by its shard; nothing is keyed by
position.  The record copies values; it computes none.

One test is ungated: the record against the committed declaration, the committed audit and the packet's commands.
Four are gated, category ``campaign_output``: they need the main tree's ``output/``, which CI does not have, found at
``RLTRAFFIC_OUTPUT_ROOT`` or else at the record's ``output_root``.  They recompute the list by its rule, the comparison
and the audit comparison from ``output/``, by routes that call none of ``offline.p8_4b_remeasure``'s list, comparison
or audit functions, and they check every copied fact against the file it was copied from.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

import offline.att_rederivation as ar

REPO = Path(__file__).resolve().parent.parent
RECORD_PATH = REPO / "docs" / "inventory" / "p8_4b_remeasure_result.json"
DECLARATION_PATH = REPO / "docs" / "inventory" / "p8_4b_remeasure_declaration.json"
LIST_PATH = REPO / "docs" / "inventory" / "p8_4b_remeasure_list.txt"
COMMITTED_AUDIT_PATH = REPO / "docs" / "data" / "p9_2_demand_shift_audit.json"
PACKET_PATH = REPO / "docs" / "returns" / "EVIDENCE_INVENTORY.md"
RECORD = json.loads(RECORD_PATH.read_text(encoding="utf-8"))
DECLARATION = json.loads(DECLARATION_PATH.read_text(encoding="utf-8"))

RUN_HEAD = "8cf7af66b7acd97a60b43dbfe497d4462edccd46"
AUDIT_HEAD = "bdf07ac5527670c74e127e89ce063a8e0138e934"
#: The fields the comparison does not compare, by the brief of 2026-12-09, item 3 (e).
NOT_COMPARED = ("seconds", "seconds_rollout")
#: The fields of a run record the result file copies as they are (the thread variables are copied from its
#: ``environment``).
RUN_RECORD_FIELDS = ("shard", "of", "utc_start", "utc_end", "command_line", "git_status_porcelain",
                     "torch_get_num_threads", "head", "declared_code_commit", "code_root", "interpreter", "hours",
                     "environment", "outcome", "versions")
#: The two differences ruling D9 (2026-12-08, point 3) allows, as patterns over ``/``-joined paths.
ALLOWED_AUDIT_PATHS = (re.compile(r"/git_dirty"), re.compile(r"/files/[^/]+/config"))


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _inconsistencies(record: dict[str, Any], declaration: dict[str, Any], committed_audit_sha256: str,
                     packet: str) -> list[str]:
    """Every way *record* disagrees with the committed declaration, the committed audit, the packet or itself."""
    found: list[str] = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            found.append(message)

    check(record["format_version"] == "p8.4b-remeasure-result/1.0", "format_version")
    decl = record["declaration"]
    check(decl["sha256"] == _sha256(DECLARATION_PATH.read_bytes()), "the declaration's sha256")
    check(decl["list_digest"] == declaration["list"]["digest"] == _sha256(LIST_PATH.read_bytes()), "the list digest")
    check(decl["n_cells"] == declaration["list"]["n_cells"] == 20300, "the list's cell count")
    check(decl["code_commit"] == declaration["code_commit"], "the code commit")
    run = record["run"]
    check(run["head"] == RUN_HEAD and run["code_commit"] == declaration["code_commit"],
          "the run's HEAD and code commit")
    check(run["git_status_porcelain"] == "", "the run tree's captured git status")
    captured = {Path(path).name: entry["text"] for path, entry in run["captures"].items()}
    check(captured == {"git_rev_parse_head.txt": RUN_HEAD + "\n", "git_status_porcelain.txt": ""}, "the run captures")
    check(run["manifest"]["content"]["list_digest"] == declaration["list"]["digest"]
          and run["manifest"]["content"]["code_commit"] == declaration["code_commit"]
          and run["manifest"]["content"]["engine_seed"] == declaration["run"]["engine_seed"], "the run manifest")
    records = run["run_records"]
    check(sorted(entry["shard"] for entry in records.values()) == [0, 1, 2, 3, 4], "one run record per shard")
    for path, entry in records.items():
        check(entry["of"] == 5 and entry["head"] == RUN_HEAD, f"{path}: shard partition and HEAD")
        check(entry["declared_code_commit"] == declaration["code_commit"], f"{path}: the declared code commit")
        check(entry["git_status_porcelain"] == "", f"{path}: git status")
        check((entry["OMP_NUM_THREADS"], entry["MKL_NUM_THREADS"], entry["torch_get_num_threads"]) == ("1", "1", 1),
              f"{path}: the thread pins")
        check(entry["command_line"][1:] == ["run", "--shard", str(entry["shard"]), "--of", "5", "--hours", "4",
                                            "--torch-threads", "1"], f"{path}: the command line")
        check(entry["utc_start"] < entry["utc_end"], f"{path}: start before end")
        outcome = entry["outcome"]
        check(outcome["cells"] == outcome["written"] == 4060 and outcome["failed"] == outcome["not_reproducing"] == 0
              and outcome["stopped"] is False, f"{path}: the outcome")
    check(sum(entry["outcome"]["written"] for entry in records.values()) == decl["n_cells"], "cells written in all")
    status = run["status"]["content"]
    check(status == {"complete": True, "failed_not_written": 0, "listed": 20300, "missing": 0, "not_reproducing": 0,
                     "reproducing": 20300, "run_records": 5, "written": 20300}, "the status")
    comparison = record["comparison"]
    result = comparison["result"]
    check(result["n_compared"] == decl["n_cells"] and result["n_differing"] == 0 and result["differences"] == [],
          "the comparison's counts")
    check(result["list_digest"] == decl["list_digest"] and result["code_commit"] == decl["code_commit"],
          "the comparison's list and commit")
    check(tuple(result["not_compared"]) == NOT_COMPARED, "the fields not compared")
    check(comparison["result_line"] == "20300 compared, 0 differing", "the comparison's result line")
    check(comparison["session_rerun"]["sha256"] == comparison["author"]["sha256"]
          and comparison["session_rerun"]["byte_identical_to_the_author_s"] is True, "the session's re-run of compare")
    span = record["old_cells_written"]
    check(span == result["old_cells_written"] and span["first"] <= span["last"], "the old cells' write-time span")
    d9 = record["d9"]
    check(d9["head"] == AUDIT_HEAD and d9["git_status_porcelain"] == "", "the audit tree's HEAD and git status")
    audit_result = d9["compare_audit"]["result"]
    check(audit_result["committed_sha256"] == committed_audit_sha256, "the committed audit's sha256")
    check(audit_result["new_sha256"] == d9["audit"]["sha256"], "the re-run audit's sha256")
    check(audit_result["n_not_allowed"] == 0 and audit_result["n_differences"] == len(audit_result["differences"]) == 5
          and all(row["allowed"] for row in audit_result["differences"]), "the audit comparison's counts")
    check(audit_result["verdict"] == d9["verdict"] == "only the allowed fields differ", "the audit verdict")
    check(d9["compare_audit"]["session_rerun"]["sha256"] == d9["compare_audit"]["author"]["sha256"]
          and d9["compare_audit"]["session_rerun"]["byte_identical_to_the_author_s"] is True,
          "the session's re-run of compare-audit")
    for block in record["commands"]["blocks"]:
        check(block["text"] in packet, f"command block {block['step']} is not in the packet's commands")
    return found


def test_the_record_is_consistent_with_the_declaration_the_committed_audit_and_the_packet() -> None:
    audit_sha256 = _sha256(COMMITTED_AUDIT_PATH.read_bytes())
    packet = PACKET_PATH.read_text(encoding="utf-8")
    assert _inconsistencies(RECORD, DECLARATION, audit_sha256, packet) == []
    # positive controls: a pin that is not 1, a shard that is missing, a differing cell and a command not in the packet
    for mutate in (
        lambda r: next(iter(r["run"]["run_records"].values())).update(OMP_NUM_THREADS="2"),
        lambda r: r["run"]["run_records"].pop(next(iter(r["run"]["run_records"]))),
        lambda r: r["comparison"]["result"].update(n_differing=1),
        lambda r: r["commands"]["blocks"][0].update(text=r["commands"]["blocks"][0]["text"] + " --extra"),
    ):
        mutated = copy.deepcopy(RECORD)
        mutate(mutated)
        assert _inconsistencies(mutated, DECLARATION, audit_sha256, packet)


# ----------------------------------------------------------------------
# Gated, category campaign_output: recomputed and re-read from output/
# ----------------------------------------------------------------------


def _output_root() -> Path:
    return Path(os.environ.get("RLTRAFFIC_OUTPUT_ROOT", RECORD["output_root"]))


def _need(*parts: str) -> Path:
    path = _output_root().joinpath(*parts)
    if not path.exists():
        pytest.skip(f"campaign_output: {path} is not present (the main tree's output/; set RLTRAFFIC_OUTPUT_ROOT)")
    return path


def _measurement(cell: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in cell.items() if key not in NOT_COMPARED}


def _leaf_differences(old: Any, new: Any, path: str = "") -> set[str]:
    if isinstance(old, dict) and isinstance(new, dict):
        found: set[str] = set()
        for key in set(old) | set(new):
            if key in old and key in new:
                found |= _leaf_differences(old[key], new[key], f"{path}/{key}")
            else:
                found.add(f"{path}/{key}")
        return found
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        found = set()
        for index, (a, b) in enumerate(zip(old, new)):
            found |= _leaf_differences(a, b, f"{path}/{index}")
        return found
    return set() if old == new else {path or "/"}


def test_gated_the_list_recomputed_from_output_by_its_rule() -> None:
    campaign = _need("p8_4b_rederivation")
    rerolls = _need("p9_1_runs", "old_cells", "hz1x1")
    on_disk = sorted(path.name for path in campaign.glob("cell_*.json"))
    manifest = json.loads((campaign / "campaign_manifest.json").read_bytes())
    assert len(on_disk) == manifest["n_cells"] == len(manifest["cells"]) == 38500
    p9_1_manifest = json.loads((rerolls / "campaign_manifest.json").read_bytes())
    declared = set()
    for key in p9_1_manifest["cells"]:
        scenario, arm, seed, draw = str(key).split("|")
        declared.add(ar.cell_file_name(ar.CellKey(scenario=scenario, arm=arm,
                                                  seed=None if seed == "None" else int(seed), draw_id=int(draw))))
    assert declared == {path.name for path in rerolls.glob("cell_*.json")} and len(declared) == 18200
    campaign_names = set(on_disk)
    left_out = {name for name in declared if name in campaign_names and _measurement(
        json.loads((rerolls / name).read_bytes())) == _measurement(json.loads((campaign / name).read_bytes()))}
    assert len(left_out) == 18200
    lines = [f"{name} {_sha256((campaign / name).read_bytes())}" for name in on_disk if name not in left_out]
    text = "".join(line + "\n" for line in lines)
    assert text.encode("utf-8") == LIST_PATH.read_bytes()
    assert _sha256(text.encode("utf-8")) == RECORD["declaration"]["list_digest"] == DECLARATION["list"]["digest"]
    hz1x1 = sum(line.startswith("cell_hz1x1_") for line in lines)
    grid4x4 = sum(line.startswith("cell_grid4x4_") for line in lines)
    assert (hz1x1, grid4x4) == (4600, 15700)


def test_gated_the_comparison_recomputed_from_output() -> None:
    campaign = _need("p8_4b_rederivation")
    work = _need("p8_4b_remeasure")
    listed = [line.split(" ") for line in LIST_PATH.read_text(encoding="utf-8").splitlines()]
    differing, mtimes = [], []
    for name, declared_sha256 in listed:
        old_bytes = (campaign / name).read_bytes()
        new_path = work / name
        if _sha256(old_bytes) != declared_sha256 or not new_path.is_file():
            differing.append(name)
            continue
        if _measurement(json.loads(old_bytes)) != _measurement(json.loads(new_path.read_bytes())):
            differing.append(name)
        mtimes.append((campaign / name).stat().st_mtime)
    assert (len(listed), differing) == (RECORD["comparison"]["result"]["n_compared"], [])
    assert not list(work.glob("failed_*.json"))
    assert sorted(path.name for path in work.glob("cell_*.json")) == sorted(name for name, _ in listed)

    def iso(timestamp: float) -> str:
        return datetime.fromtimestamp(timestamp, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    assert {"first": iso(min(mtimes)), "last": iso(max(mtimes))} == RECORD["old_cells_written"]


def test_gated_the_audit_comparison_recomputed_from_output() -> None:
    new_path = _need(RECORD["d9"]["audit"]["path"])
    committed = json.loads(COMMITTED_AUDIT_PATH.read_bytes())
    new = json.loads(new_path.read_bytes())
    found = _leaf_differences(committed, new)
    recorded = {row["field"] for row in RECORD["d9"]["compare_audit"]["result"]["differences"]}
    assert found == recorded and len(found) == 5
    assert all(any(pattern.fullmatch(path) for pattern in ALLOWED_AUDIT_PATHS) for path in found)
    assert (committed["git_dirty"], new["git_dirty"]) == (True, False)
    assert _sha256(new_path.read_bytes()) == RECORD["d9"]["audit"]["sha256"]
    # positive control: a third kind of difference is not allowed
    assert not any(pattern.fullmatch("/files/bc-tyc/flow_sha256") for pattern in ALLOWED_AUDIT_PATHS)


def test_gated_every_copied_fact_holds_in_output() -> None:
    _need("p8_4b_remeasure")
    root = _output_root()

    def read(relative: str, sha256: str) -> bytes:
        data = (root / relative).read_bytes()
        assert _sha256(data) == sha256, relative
        return data

    run = RECORD["run"]
    for relative, entry in {**run["captures"], **RECORD["d9"]["captures"]}.items():
        assert read(relative, entry["sha256"]).decode("utf-8") == entry["text"]
    assert json.loads(read(run["manifest"]["path"], run["manifest"]["sha256"])) == run["manifest"]["content"]
    for relative, entry in run["run_records"].items():
        source = json.loads(read(relative, entry["sha256"]))
        assert {key: source[key] for key in RUN_RECORD_FIELDS} == {key: entry[key] for key in RUN_RECORD_FIELDS}
        assert (source["environment"]["OMP_NUM_THREADS"], source["environment"]["MKL_NUM_THREADS"]) == (
            entry["OMP_NUM_THREADS"], entry["MKL_NUM_THREADS"])
    on_disk = sorted(path.relative_to(root).as_posix() for path in (root / "p8_4b_remeasure").glob("run_*.json"))
    assert on_disk == sorted(run["run_records"])
    for relative, entry in run["shard_outputs"].items():
        lines = read(relative, entry["sha256"]).decode("utf-8").splitlines()
        assert (lines[0], lines[-2:]) == (entry["first_line"], entry["last_lines"])
    assert json.loads(read(run["status"]["path"], run["status"]["sha256"])) == run["status"]["content"]
    comparison = RECORD["comparison"]
    assert json.loads(read(comparison["author"]["path"], comparison["author"]["sha256"])) == comparison["result"]
    printed = comparison["author"]["printed"]
    assert read(printed["path"], printed["sha256"]).decode("utf-8") == printed["text"]
    d9 = RECORD["d9"]
    for entry in (d9["audit"]["printed"], d9["compare_audit"]["author"]["printed"]):
        assert read(entry["path"], entry["sha256"]).decode("utf-8") == entry["text"]
    author = d9["compare_audit"]["author"]
    assert json.loads(read(author["path"], author["sha256"])) == d9["compare_audit"]["result"]
