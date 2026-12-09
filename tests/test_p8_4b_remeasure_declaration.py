"""The committed declaration of P8.4b's re-roll (EVIDENCE INVENTORY step 2, phase 1, commit 4 of 5) is consistent.

Reads only ``docs/inventory/`` and one file of ``docs/data``, as committed: the declaration
(``p8.4b-remeasure-declaration/1.0``), its list (``p8.4b-remeasure-list/1.0``: one ``<cell file name> <sha256 of the
old cell>`` line per listed cell, sorted) and its Markdown.  The list's digest, its line count and its counts by
scenario and by group are recomputed here from the list's own bytes, by routes that do not call the module's counting
functions; the Markdown is checked against the declaration's rendering.  Ungated: it needs no ``output/`` and no
simulator, and it skips nowhere.  The numbers it pins are those of the paper master's ruling of 2026-12-09 (20,300
cells: 4,600 hz1x1 and 15,700 grid4x4; 18,200 left out) and of register row 31's thesis number (1,000 records).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import offline.p8_4b_remeasure as rm

REPO = Path(__file__).resolve().parent.parent
INVENTORY = REPO / rm.INVENTORY_DIR
DECLARATION = json.loads((INVENTORY / rm.DECLARATION_NAME).read_text(encoding="utf-8"))
LIST_BYTES = (INVENTORY / rm.LIST_NAME).read_bytes()
MARKDOWN = (INVENTORY / rm.MARKDOWN_NAME).read_text(encoding="utf-8")
#: A list line: the campaign's file name (``att_rederivation.cell_file_name``), a space, a sha256.
LINE = re.compile(r"cell_(hz1x1|grid4x4)_(.+)_seed(\d+|none)_draw(\d+)\.json ([0-9a-f]{64})")


def test_the_module_finds_the_committed_declaration_consistent() -> None:
    assert rm.check_declaration(DECLARATION, LIST_BYTES.decode("utf-8"), MARKDOWN) == []
    # positive control: the same check reports a list one line short, and a Markdown that is not the rendering
    shorter = b"".join(LIST_BYTES.splitlines(keepends=True)[1:]).decode("utf-8")
    assert rm.check_declaration(DECLARATION, shorter, MARKDOWN)
    assert rm.check_declaration(DECLARATION, LIST_BYTES.decode("utf-8"), MARKDOWN + "\n")


def test_the_digest_and_the_counts_recomputed_from_the_list_bytes() -> None:
    assert DECLARATION["list"]["digest"] == hashlib.sha256(LIST_BYTES).hexdigest()
    assert LIST_BYTES.endswith(b"\n") and b"\r" not in LIST_BYTES
    lines = LIST_BYTES.decode("utf-8").split("\n")[:-1]
    assert lines == sorted(lines) and len(set(lines)) == len(lines) == DECLARATION["list"]["n_cells"] == 20300
    parsed = [LINE.fullmatch(line) for line in lines]
    assert all(match is not None for match in parsed)
    assert LINE.fullmatch(lines[0][:-1]) is None  # positive control: the pattern refuses a 63-digit sha256
    assert dict(Counter(match.group(1) for match in parsed)) == DECLARATION["list"]["by_scenario"] == {
        "hz1x1": 4600, "grid4x4": 15700}
    by_group = Counter((match.group(1), match.group(2)) for match in parsed)
    declared = {(g["scenario"], g["arm"].replace("@", "_at_").replace("/", "_")): g["n"]
                for g in DECLARATION["list"]["by_group"]}
    assert dict(by_group) == declared and sum(declared.values()) == 20300


def test_check_a_check_b_and_the_committed_index_hold_as_declared() -> None:
    a, b, index = DECLARATION["check_a"], DECLARATION["check_b"], DECLARATION["check_committed_index"]
    assert (a["n_campaign_cells"], a["n_p9_1_declared"], a["n_left_out"], a["n_listed"]) == (38500, 18200, 18200, 20300)
    assert a["exceptions"] == [] and a["n_left_out"] + a["n_listed"] == DECLARATION["campaign"]["n_cells"]
    assert (b["n_records"], b["n_with_a_cell"], b["n_distinct_cells"], b["n_equal"], b["n_on_the_list"]) == (
        1000, 1000, 1000, 1000, 1000)
    assert b["records_without_a_cell"] == [] and b["unequal"] == [] and b["not_on_the_list"] == []
    assert b["quantity"]["qid"] == rm.THESIS_QID and b["quantity"]["row"] == rm.THESIS_ROW
    assert (index["n_checked"], index["n_equal"], index["unequal"]) == (20300, 20300, [])


def test_the_run_the_comparison_and_the_audit_are_declared_as_the_module_runs_them() -> None:
    assert DECLARATION["format_version"] == rm.DECLARATION_FORMAT_VERSION
    assert DECLARATION["list"]["format_version"] == rm.LIST_FORMAT_VERSION
    commit = DECLARATION["code_commit"]
    assert re.fullmatch(r"[0-9a-f]{40}", commit) and DECLARATION["built_by"]["head"] == commit
    assert DECLARATION["built_by"]["tracked_changes"] == ""
    assert DECLARATION["run"]["engine_seed"] == DECLARATION["campaign"]["engine_seed"] == 1000
    paths = DECLARATION["paths"]
    assert Path(paths["work_dir"]).parent == Path(paths["output_root"]) == rm.OUTPUT_ROOT
    assert Path(paths["captures_dir"]).parent == rm.OUTPUT_ROOT and paths["work_dir"] != paths["captures_dir"]
    assert DECLARATION["comparison"]["not_compared"] == ["seconds", "seconds_rollout"]
    assert DECLARATION["comparison"]["declared_exceptions"] == []
    audit = DECLARATION["d9_audit"]
    assert audit["commit"] == rm.AUDIT_COMMIT and audit["allowed_differences"] == ["/git_dirty", "/files/*/config"]
    assert audit["committed_sha256"] == hashlib.sha256((REPO / rm.COMMITTED_AUDIT).read_bytes()).hexdigest()
