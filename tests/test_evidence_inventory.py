"""Ungated tests of the evidence inventory (the paper master's tasks 1.1, 1.3, 1.4 and 1.5).

Checks 1-11 of the plan's section 7 (``docs/plans/evidence_inventory.md`` at the tag ``evidence-inventory-plan``,
with its dated revisions in section 15). Every check runs on the committed files and, as check 11 asks, on one
mutated copy per check, which it must report. The critical facts are also recomputed here by a second route that does
not call the module: the files' sha256 with ``hashlib``, the tracked set with ``git ls-files``, the H rows' status
pointers with this file's own walk, and the counts the rulings of 2026-12-08 and 2026-12-09 state, which are written
below as constants rather than read from the declaration.

Inputs: the declaration, the history file, the inventory JSON and Markdown under ``docs/inventory/``, ``docs/data``
through the index, and ``PREREGISTRATION.md``. Nothing here needs history, ``paper/`` or ``output/``, so nothing skips
in CI. Alignment: every row is keyed by its stable id (an H id, a register row id, a path under ``docs/data``).
"""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from offline import evidence_inventory as ei

REPO = Path(__file__).resolve().parents[1]
DECLARATION = json.loads((REPO / ei.DECLARATION_PATH).read_text(encoding="utf-8"))
HISTORY = json.loads((REPO / ei.HISTORY_PATH).read_text(encoding="utf-8"))
INVENTORY = json.loads((REPO / ei.JSON_PATH).read_text(encoding="utf-8"))
REGISTRATION = (REPO / ei.REGISTRATION_PATH).read_text(encoding="utf-8")

# The rulings, as the briefs state them (2026-12-08: A, C, G; 2026-12-09: D9 applied to the re-roll's result).
RULED_CLASSES = {"P(d)": 1, "P(g)": 2, "P(a)": 35, "P(a+b)": 1, "S": 39, "N": 16}
RULED_STATUSES = {"confirmed": 13, "refuted": 5, "inconclusive": 6, "withdrawn": 1, "not computed": 5}
RULED_REASON_KINDS = {"recorded at the time": 34, "recorded after the fact (2026-12-08)": 10, "nothing was owed": 1,
                      "open, not a cut": 1}
AFTER_THE_FACT = {"4", "6", "8", "9", "10", "11", "12", "21", "32", "45"}
DEVIATIONS = {"2", "4", "32"}
TREE_NOTE_RULING = "R3.3"
NINE_ROWS = ("9", "10", "14", "15", "18", "19", "22", "23", "30")


def _repo(**kwargs) -> ei.Repo:
    return ei.Repo(REPO, **kwargs)


def _row(rows: list[dict], key: str, value: str) -> dict:
    return next(r for r in rows if r[key] == value)


# ------------------------------------------------------------------------------------------------------ check 1
def test_check_1_build_regenerates_the_committed_json_and_markdown_byte_for_byte() -> None:
    inventory = ei.build_inventory(_repo(), DECLARATION, HISTORY)
    assert ei.dumps(inventory).encode("utf-8") == (REPO / ei.JSON_PATH).read_bytes()
    assert ei.render_markdown(inventory).encode("utf-8") == (REPO / ei.MARKDOWN_PATH).read_bytes()
    # The JSON records no commit of its own and no time: a second build from a deep copy gives the same bytes.
    again = ei.build_inventory(_repo(), copy.deepcopy(DECLARATION), copy.deepcopy(HISTORY))
    assert ei.dumps(again) == ei.dumps(inventory)


def test_check_1_positive_control_a_flipped_status_changes_the_build() -> None:
    mutated = copy.deepcopy(DECLARATION)
    _row(mutated["hypotheses"], "id", "H4")["status"] = "confirmed"
    assert ei.dumps(ei.build_inventory(_repo(), mutated, HISTORY)) != (REPO / ei.JSON_PATH).read_text(encoding="utf-8")
    assert ei.check_counts(mutated), "a flipped status must also break the ruled counts"


def test_the_inventory_pins_its_inputs_by_sha256() -> None:
    pinned = INVENTORY["inputs"]
    for key, path in (("declaration", ei.DECLARATION_PATH), ("history", ei.HISTORY_PATH),
                      ("registration", ei.REGISTRATION_PATH)):
        assert pinned[key]["path"] == path
        assert pinned[key]["sha256"] == hashlib.sha256((REPO / path).read_bytes()).hexdigest()
    assert pinned["register"] == {"version": "2.21",
                                  "sha256": "2aa3ef49cff1d7ee777e8ec8d1e9ca11fefa9be8a11c53b53c1f02ed7126c68c"}
    assert INVENTORY["format_version"] == "evidence-inventory/1.0"


# ------------------------------------------------------------------------------------------------------ check 2
def _walk(doc, pointer: str):
    for raw in pointer.split("/")[1:]:
        part = raw.replace("~1", "/").replace("~0", "~")
        doc = doc[int(part)] if isinstance(doc, list) else doc[part]
    return doc


def test_check_2_every_status_source_resolves_by_a_second_route() -> None:
    assert ei.check_status_sources(_repo(), DECLARATION) == []
    n = 0
    for row in DECLARATION["hypotheses"]:
        for source in row["status_source"]:
            value = _walk(json.loads((REPO / "docs/data" / source["artifact"]).read_text(encoding="utf-8")),
                          source["pointer"])
            assert value == source["expected"] and type(value) is type(source["expected"]), (row["id"], source)
            n += 1
    assert n == 52


def test_check_2_positive_controls_a_changed_value_and_a_not_row_without_a_source() -> None:
    mutated = copy.deepcopy(DECLARATION)
    _row(mutated["hypotheses"], "id", "H4")["status_source"][0]["expected"] = "ii"
    problems = ei.check_status_sources(_repo(), mutated)
    assert any("H4" in p for p in problems), problems
    mutated = copy.deepcopy(DECLARATION)
    mutated["not_rows"][0]["anchors"] = []
    assert ei.check_status_sources(_repo(), mutated)
    mutated = copy.deepcopy(DECLARATION)
    mutated["not_rows"][0]["anchors"] = ["A99(z)"]
    assert ei.check_status_sources(_repo(), mutated)


# ------------------------------------------------------------------------------------------------------ check 3
def test_check_3_every_status_is_one_of_five_and_every_reason_names_its_source() -> None:
    assert ei.check_statuses(_repo(), DECLARATION) == []
    assert set(ei.STATUSES) == {"confirmed", "refuted", "inconclusive", "withdrawn", "not computed"}
    for row in DECLARATION["hypotheses"]:
        assert row["status"] in ei.STATUSES
        if row["status"] in ("inconclusive", "not computed", "withdrawn"):
            assert row["reason"]["text"] and row["reason"]["anchors"], row["id"]


@pytest.mark.parametrize("change", ["question", "empty_inconclusive_reason", "unanchored_reason"])
def test_check_3_positive_controls(change: str) -> None:
    mutated = copy.deepcopy(DECLARATION)
    if change == "question":
        _row(mutated["hypotheses"], "id", "H4")["status"] = "QUESTION"
    elif change == "empty_inconclusive_reason":
        _row(mutated["hypotheses"], "id", "G-P7.0")["reason"]["text"] = ""
    else:
        _row(mutated["hypotheses"], "id", "P-A27e-2")["reason"]["anchors"] = []
    assert ei.check_statuses(_repo(), mutated)


# ------------------------------------------------------------------------------------------------------ check 4
def test_check_4_every_file_digest_matches_by_a_second_route() -> None:
    assert ei.check_digests(_repo(), INVENTORY) == []
    for row in INVENTORY["files"]:
        data = (REPO / row["path"]).read_bytes()
        assert row["sha256"] == hashlib.sha256(data).hexdigest(), row["path"]
        assert row["bytes"] == len(data)


def test_check_4_positive_control_an_altered_sha256() -> None:
    mutated = copy.deepcopy(INVENTORY)
    mutated["files"][7]["sha256"] = "0" * 64
    problems = ei.check_digests(_repo(), mutated)
    assert problems and mutated["files"][7]["path"] in problems[0]


# ------------------------------------------------------------------------------------------------------ check 5
def test_check_5_a_rescan_finds_exactly_the_listed_commits() -> None:
    assert ei.check_commit_scan(_repo(), DECLARATION, HISTORY) == []
    declared = sum(len(f["commits"]) for f in DECLARATION["files"].values())
    allowed = sum(len(f["not_commits"]) for f in DECLARATION["files"].values())
    assert (declared, allowed) == (135, 10)
    for value in {v for f in DECLARATION["files"].values() for v in f["commits"]}:
        assert value in HISTORY["commits"], value


def test_check_5_positive_controls_a_dropped_commit_and_an_extra_40_hex_run() -> None:
    mutated = copy.deepcopy(DECLARATION)
    mutated["files"]["docs/data/p8_1_final_statistic.json"]["commits"].pop()
    assert ei.check_commit_scan(_repo(), mutated, HISTORY)
    path = "docs/data/p4_gate.json"
    data = (REPO / path).read_bytes().replace(b'"gate_verdict"', b'"x": "' + b"ab" * 20 + b'", "gate_verdict"', 1)
    problems = ei.check_commit_scan(_repo(overrides={path: data}), DECLARATION, HISTORY)
    assert any("ab" * 20 in p for p in problems), problems


def test_the_scan_rule_finds_40_hex_runs_anywhere_and_short_ids_only_as_whole_json_strings() -> None:
    found = ei.scan_commits("x.json", json.dumps({"a": {"git_commit": "c58afb8", "note": "at " + "1f" * 20 + " ok"},
                                                  "b": ["0123456789abcdef0123456789abcdef01234567"],
                                                  "c": "deadbeefcafe0123", "d": "c58afb8 and more"}).encode())
    assert set(found) == {"c58afb8", "1f" * 20, "0123456789abcdef0123456789abcdef01234567"}
    assert found["c58afb8"] == ["/a/git_commit"]
    assert ei.scan_commits("x.md", b"commit " + b"ab" * 20 + b" and c58afb8") == {"ab" * 20: []}


def test_every_true_dirty_flag_has_its_declared_meaning_and_no_more() -> None:
    assert ei.check_flags(_repo(), DECLARATION) == []
    declared = {(p, t["pointer"]) for p, f in DECLARATION["files"].items() for t in f["clean_tree"]["true_flags"]}
    assert len({p for p, _ in declared}) == 5 and len(declared) == 6


def test_every_true_dirty_flag_positive_controls_an_unexplained_flag_and_a_stale_meaning() -> None:
    mutated = copy.deepcopy(DECLARATION)
    mutated["files"]["docs/data/p9_2_demand_shift_audit.json"]["clean_tree"]["true_flags"] = []
    assert ei.check_flags(_repo(), mutated)
    mutated = copy.deepcopy(DECLARATION)
    mutated["files"]["docs/data/p4_gate.json"]["clean_tree"]["true_flags"].append(
        {"pointer": "/git_dirty", "meaning": "invented", "source": "nowhere"})
    assert ei.check_flags(_repo(), mutated)


# ------------------------------------------------------------------------------------------------------ check 6
def test_check_6_the_file_rows_are_exactly_the_tracked_files_under_docs_data() -> None:
    tracked = sorted(p for p in subprocess.run(["git", "-C", str(REPO), "ls-files", "-z", "docs/data"],
                                               check=True, capture_output=True).stdout.decode().split("\0") if p)
    assert len(tracked) == 94
    assert [row["path"] for row in INVENTORY["files"]] == tracked
    assert sorted(DECLARATION["files"]) == tracked
    assert ei.check_file_set(_repo(), DECLARATION, INVENTORY) == []
    assert not any(p.startswith("docs/inventory/") for p in tracked)


def test_check_6_positive_control_an_unlisted_file() -> None:
    tracked = ei.Repo(REPO).tracked("docs/data") + ["docs/data/p99_new.json"]
    problems = ei.check_file_set(_repo(tracked=tracked), DECLARATION, INVENTORY)
    assert any("p99_new" in p for p in problems), problems


# ------------------------------------------------------------------------------------------------------ check 7
def test_check_7_every_file_is_in_the_input_closure_or_cited_by_none() -> None:
    assert ei.check_closure(_repo(), DECLARATION) == []
    rows = {r["path"]: r for r in INVENTORY["files"]}
    cited = {p for r in DECLARATION["register"]["rows"] for p in r["files"]}
    cited |= {"docs/data/" + f for h in DECLARATION["hypotheses"] for f in h["files"] + h["beside"]}
    assert len(cited) == 30
    reach, todo = set(), sorted(cited)
    while todo:
        p = todo.pop()
        if p not in reach:
            reach.add(p)
            todo += DECLARATION["files"][p]["inputs"]
    assert len(reach) == 63
    assert sorted(set(rows) - reach) == sorted(DECLARATION["cited_by_none"])
    assert len(DECLARATION["cited_by_none"]) == 31


def test_check_7_positive_controls() -> None:
    mutated = copy.deepcopy(DECLARATION)
    mutated["cited_by_none"].pop("docs/data/p0_baselines/results.json")
    assert ei.check_closure(_repo(), mutated)
    mutated = copy.deepcopy(DECLARATION)
    mutated["register"]["rows"][0]["files"].append("docs/data/p99_missing.json")
    assert ei.check_closure(_repo(), mutated)


# ------------------------------------------------------------------------------------------------------ check 8
def test_check_8_r1_2_every_registered_hypothesis_has_a_results_file_or_a_reasoned_status() -> None:
    assert ei.registered_hypotheses(REGISTRATION) == ["H1", "H2", "H3", "H4"]
    assert ei.check_completeness(_repo(), DECLARATION) == []
    by = {h: [r for r in DECLARATION["hypotheses"] if r["hypothesis"] == h] for h in ("H1", "H2", "H3", "H4")}
    assert {h: len(rows) for h, rows in by.items()} == {"H1": 2, "H2": 1, "H3": 6, "H4": 1}
    assert _row(DECLARATION["hypotheses"], "id", "H2")["status"] == "withdrawn"
    assert "A25(a)" in _row(DECLARATION["hypotheses"], "id", "H2")["reason"]["anchors"]


@pytest.mark.parametrize("change", ["confirmed_without_files", "not_computed_without_reason", "an_h5",
                                    "withdrawn_without_reason", "untracked_file"])
def test_check_8_positive_controls(change: str) -> None:
    mutated = copy.deepcopy(DECLARATION)
    repo = _repo()
    if change == "confirmed_without_files":
        _row(mutated["hypotheses"], "id", "H3.1-hz1x1")["files"] = []
    elif change == "not_computed_without_reason":
        _row(mutated["hypotheses"], "id", "H1.1")["reason"] = {"text": "", "anchors": []}
    elif change == "an_h5":
        text = REGISTRATION.replace("## 2. Confirmatory", "**H5 — a fifth hypothesis.**\n\n## 2. Confirmatory", 1)
        repo = _repo(overrides={ei.REGISTRATION_PATH: text.encode("utf-8")})
    elif change == "withdrawn_without_reason":
        _row(mutated["hypotheses"], "id", "H2")["reason"] = {"text": "", "anchors": []}
    else:
        _row(mutated["hypotheses"], "id", "H4")["files"].append("p99_untracked.json")
    assert ei.check_completeness(repo, mutated)


# ------------------------------------------------------------------------------------------------------ check 9
def test_check_9_every_regeneration_names_a_real_test_node_or_command() -> None:
    assert ei.check_regeneration(_repo(), DECLARATION) == []
    classes = Counter(f["regeneration"]["class"] for f in DECLARATION["files"].values())
    # Section 13.2's table at the tag had Y-CI 1 and Y-cmd 3. Part E's ungated test runs the R1.1 command, which
    # rebuilds the three Y-cmd files, so they are Y-CI now (revision 15.4).
    assert classes == Counter({"N-output": 45, "N-corpus": 16, "N-train": 15, "N-ckpt": 5, "N-local": 3,
                               "N-sim": 3, "N-hand": 2, "N-prov": 1, "Y-CI": 4})


def test_check_9_positive_controls_a_missing_node_and_an_undefined_subcommand() -> None:
    mutated = copy.deepcopy(DECLARATION)
    mutated["files"]["docs/data/p8_1_final_statistic.json"]["regeneration"]["nodes"] = [
        "tests/test_p8_1_recompute.py::test_that_does_not_exist"]
    assert ei.check_regeneration(_repo(), mutated)
    mutated = copy.deepcopy(DECLARATION)
    mutated["files"]["docs/data/p5_2_declaration.json"]["regeneration"]["commands"][0]["words"].append(
        "no-such-subcommand")
    assert ei.check_regeneration(_repo(), mutated)


# ------------------------------------------------------------------------------------------------------ check 10
def test_check_10_baselines_and_cuts_hold_against_the_repository() -> None:
    assert ei.check_baselines_and_cuts(_repo(), DECLARATION) == []
    assert len(DECLARATION["baselines"]) == 9 and len(DECLARATION["cuts"]) == 46
    kinds = Counter(c["reason_kind"] for c in DECLARATION["cuts"])
    assert kinds == Counter(RULED_REASON_KINDS)
    assert {c["id"] for c in DECLARATION["cuts"] if c["reason_kind"].startswith("recorded after")} == AFTER_THE_FACT
    assert {c["id"] for c in DECLARATION["cuts"] if c["deviation_from_the_registration"]} == DEVIATIONS
    assert _row(DECLARATION["cuts"], "id", "14")["reason_kind"] == "open, not a cut"
    assert _row(DECLARATION["cuts"], "id", "5")["reason_kind"] == "nothing was owed"
    sources = Counter(b["source_class"] for b in DECLARATION["baselines"])
    assert sources == Counter({"untuned by a recorded decision": 8, "a recorded tuning budget": 1})


@pytest.mark.parametrize("change", ["untracked_configuration", "missing_amendment_part", "changed_quotation",
                                    "unknown_source_class", "cut_without_reason", "missing_section"])
def test_check_10_positive_controls(change: str) -> None:
    mutated = copy.deepcopy(DECLARATION)
    if change == "untracked_configuration":
        mutated["baselines"][0]["configuration_files"].append("offline/no_such_config.py")
    elif change == "missing_amendment_part":
        _row(mutated["cuts"], "id", "16")["anchors"].append({"kind": "amendment", "amendment": "A27", "parts": ["z"]})
    elif change == "changed_quotation":
        quote = next(q for c in mutated["cuts"] for q in c["quotes"] if q["document"])
        quote["text"] = quote["text"][:-1] + ("X" if quote["text"][-1] != "X" else "Y")
    elif change == "unknown_source_class":
        mutated["baselines"][0]["source_class"] = "folklore"
    elif change == "cut_without_reason":
        _row(mutated["cuts"], "id", "7")["recorded_reason"] = ""
    else:
        mutated["baselines"][0]["documents"].append({"document": "docs/plans/p4.md", "section": "99.9"})
    assert ei.check_baselines_and_cuts(_repo(), mutated)


# ------------------------------------------------------------------------------------------------------ the rulings
def test_the_ruled_counts_hold_by_a_second_route() -> None:
    assert ei.check_counts(DECLARATION) == []
    assert Counter(r["class"]["class"] for r in INVENTORY["files"]) == Counter(RULED_CLASSES)
    assert Counter(r["status"] for r in INVENTORY["hypotheses"]) == Counter(RULED_STATUSES)
    assert len(INVENTORY["hypotheses"]) == 30 and len(INVENTORY["results"]) == 31
    assert len(INVENTORY["not_rows"]) == 8


def test_ruling_d9_and_the_r3_flags_are_recorded_as_ruled() -> None:
    files = DECLARATION["files"]
    assert files["docs/data/p9_2_demand_shift.json"]["class"]["class"] == "P(g)"
    audit = files["docs/data/p9_2_demand_shift_audit.json"]
    assert audit["class"]["class"] == "S" and "(c)" in audit["class"]["ruling"]
    assert files["docs/data/p8_4a_admission_escalated.json"]["class"]["class"] == "S"
    for path in ("docs/data/p8_4b_rederivation.json", "docs/data/p4_k20_att_engine_rows.json"):
        assert files[path]["class"]["class"] == "S" and files[path]["clean_tree"]["true_flags"]


def test_the_r3_field_is_on_every_file_and_every_register_row() -> None:
    for path, f in DECLARATION["files"].items():
        assert f["rests_on_p84b_cells"]["answer"] in ("yes", "no") and f["rests_on_p84b_cells"]["route"], path
    rows = {r["id"]: r for r in DECLARATION["register"]["rows"]}
    assert sorted(rows, key=int) == [str(i) for i in range(1, 32)]
    for rid, row in rows.items():
        assert row["rests_on_p84b_cells"]["answer"] in ("yes", "no") and row["rests_on_p84b_cells"]["route"], rid
        has_note = any(n["ruling"].startswith(TREE_NOTE_RULING) for n in row["notes"])
        assert has_note == (row["rests_on_p84b_cells"]["answer"] == "yes"), rid
    for rid in NINE_ROWS:
        assert rows[rid]["rests_on_p84b_cells"]["answer"] in ("yes", "no")
    assert rows["28"]["rests_on_p84b_cells"]["answer"] == "yes"
    assert all(rows[r]["rests_on_p84b_cells"]["answer"] == "no" for r in ("8", "11", "24", "29"))
    for rid in ("2", "3", "13"):
        assert any(n["ruling"].startswith("D, R3 (c)") for n in rows[rid]["notes"]), rid


def test_every_r3_route_names_its_reroll_in_the_declaration_the_json_and_the_markdown() -> None:
    """Decision 3 of 2026-12-09: a "yes" names the re-roll of 2026-12-09 (its commit and the equality under ``==``);
    a "no" whose route reads a P9.1 re-roll records that re-roll's equality with the campaign cell."""
    entries = [(f"file {p}", f["rests_on_p84b_cells"]) for p, f in DECLARATION["files"].items()]
    entries += [(f"row {r['id']}", r["rests_on_p84b_cells"]) for r in DECLARATION["register"]["rows"]]
    named = 0
    for who, entry in entries:
        assert "this run" not in entry["route"], who
        if entry["answer"] == "yes":
            for word in ("8cf7af6", "5db95e1", '"20300 compared, 0 differing"', "c58afb8", "under ==",
                         "docs/inventory/p8_4b_remeasure_result.json"):
                assert word in entry["reroll"], (who, word)
            named += 1
        elif "P9.1" in entry["route"] and "re-roll" in entry["route"]:
            for word in ("c58afb8", "under ==", "0 differing"):
                assert word in entry["reroll"], (who, word)
            named += 1
        else:
            assert entry["reroll"] is None, who
    assert named > 28  # 11 files and 17 rows answer yes, and the P9.1 routes come on top
    markdown = (REPO / ei.MARKDOWN_PATH).read_text(encoding="utf-8")
    rows = {r["id"]: r for r in INVENTORY["results"]}
    for rid, r in rows.items():
        assert r["rests_on_p84b_cells"] == next(x for x in DECLARATION["register"]["rows"]
                                                if x["id"] == rid)["rests_on_p84b_cells"], rid
        if r["rests_on_p84b_cells"]["reroll"]:
            assert f"  - Re-roll: {r['rests_on_p84b_cells']['reroll']}" in markdown, rid
    for f in INVENTORY["files"]:
        if f["rests_on_p84b_cells"]["reroll"]:
            assert f"`{f['path']}`: {f['rests_on_p84b_cells']['answer']}; " in markdown, f["path"]


def test_a_row_that_cites_other_rows_inherits_their_provenance() -> None:
    rows = {r["id"]: r for r in INVENTORY["results"]}
    assert {i: r["via_rows"] for i, r in rows.items() if r["via_rows"]} == {
        "28": ["1", "2", "3", "4", "8", "12", "16", "27"], "29": ["24"], "30": ["9"]}
    assert rows["28"]["files"] == [] and rows["28"]["provenance"]["in_the_repository"] is False
    assert rows["28"]["provenance"]["rows_not_in_the_repository"] == ["1", "2", "3", "4", "12", "16"]
    assert [s["source"] for s in rows["28"]["other_sources"]] == ["Review of 2026-10-03"]
    assert rows["28"]["other_sources"][0]["in_repository"] is False and rows["28"]["other_sources"][0]["ruling"] is None
    # By a second route: a row is in the repository iff its files are P, its sources are in, and so are its rows.
    proof = {"P(d)", "P(g)", "P(a)", "P(a+b)"}

    def inside(rid: str) -> bool:
        r = rows[rid]
        return (all(r["classes"][p] in proof for p in r["files"])
                and all(s["in_repository"] is not False for s in r["other_sources"])
                and all(inside(v) for v in r["via_rows"] if v != rid))

    assert {i for i in rows if inside(i)} == {i for i, r in rows.items() if r["provenance"]["in_the_repository"]}


def test_an_other_source_in_the_repository_names_its_tracked_files() -> None:
    assert ei.check_other_sources(_repo(), DECLARATION) == []
    sources = DECLARATION["register"]["other_sources"]
    # By a second route (git ls-files): part D put register_check and the paper module's computations inside (R5).
    tracked = set(subprocess.run(["git", "-C", str(REPO), "ls-files", "-z"], check=True,
                                 capture_output=True).stdout.decode().split("\0"))
    inside = {name: s["paths"] for name, s in sources.items() if s["in_repository"] is True}
    assert inside == {
        "docs/returns/P5.1-gate2.md": ["docs/returns/P5.1-gate2.md"], "docs/returns/P9.4.md": ["docs/returns/P9.4.md"],
        "paper-module computation": ["offline/register_check.py", "docs/inventory/register_check.json"],
        "register_check.json": ["docs/inventory/register_check.json"], "register_check.py": ["offline/register_check.py"]}
    assert all(p in tracked for paths in inside.values() for p in paths)
    assert all("paths" not in s for s in sources.values() if s["in_repository"] is not True)
    assert INVENTORY["gaps"]["R5"] == DECLARATION["gaps"]["R5"]
    assert "part D" in DECLARATION["gaps"]["R5"]["state"] and "(c)" in DECLARATION["gaps"]["R5"]["state"]
    # What it moves: rows 11 (problem 24), 25 and 31 (the thesis number) join rows 8 and 27 in the repository.
    rows = {r["id"]: r for r in INVENTORY["results"]}
    assert sorted((i for i, r in rows.items() if r["provenance"]["in_the_repository"]), key=int) == [
        "8", "11", "25", "27", "31"]


@pytest.mark.parametrize("change", ["an untracked file", "no file", "a file named by a source outside"])
def test_an_other_source_in_the_repository_positive_controls(change: str) -> None:
    mutated = copy.deepcopy(DECLARATION)
    sources = mutated["register"]["other_sources"]
    if change == "an untracked file":
        sources["register_check.py"]["paths"] = ["offline/no_such_module.py"]
    elif change == "no file":
        del sources["register_check.json"]["paths"]
    else:
        sources["Table R1"]["paths"] = ["docs/inventory/register_check.json"]
    assert ei.check_other_sources(_repo(), mutated), change


def test_the_check_command_runs_the_other_sources_check() -> None:
    assert ei.ungated_problems(_repo(), DECLARATION, HISTORY, INVENTORY) == []
    mutated = copy.deepcopy(DECLARATION)
    mutated["register"]["other_sources"]["register_check.py"]["paths"] = ["offline/no_such_module.py"]
    problems = ei.ungated_problems(_repo(), mutated, HISTORY, INVENTORY)
    assert "other source 'register_check.py': offline/no_such_module.py is not tracked" in problems


def test_the_measurement_is_described_once_with_both_rerolls() -> None:
    m = DECLARATION["p84b_measurement"]
    assert m["recorded_commit"] is None and m["cells_with_a_reroll"] == 38500
    assert [(r["cells"], r["differing"]) for r in m["rerolls"]] == [(18200, 0), (20300, 0)]
    assert m["rerolls"][1]["head"].startswith("8cf7af6") and m["rerolls"][1]["code_commit"].startswith("5db95e1")
    record = json.loads((REPO / m["rerolls"][1]["record"]).read_text(encoding="utf-8"))
    assert record["comparison"]["result_line"] == "20300 compared, 0 differing"


def test_the_masters_additions_of_2026_12_08_are_in_the_declaration() -> None:
    notes = {n["addition"]: n for n in DECLARATION["baselines_notes"]}
    assert {"2(a), 2026-12-08", "2(b), 2026-12-08", "2(c), 2026-12-08"} <= set(notes)
    assert "DEFERRED 15" in notes["2(b), 2026-12-08"]["text"]
    assert "COLLECT_SETTINGS" in notes["2(c), 2026-12-08"]["text"]
    cut2 = _row(DECLARATION["cuts_not_fired"], "id", "2026-08-14-cut-2")
    assert "did not fire" in cut2["text"] and "No record exists either way" in cut2["text"]
    h32 = _row(DECLARATION["hypotheses"], "id", "H3.2-grid")
    assert "A20(e)" in h32["reason"]["anchors"] and "not scored" in h32["reason"]["text"]
    assert any(s["expected"] == "reported as the inequality it is (A20(e)); not scored" for s in h32["status_source"])
    dt = _row(DECLARATION["baselines"], "method", "DT")
    assert "F102" not in dt["recorded_decision"] and "docs/plans/p4.md" in dt["f102"]
    junit = DECLARATION["ci_records"][0]["junit"]
    assert [(j["leg"], j["sha256"][:12]) for j in junit] == [("ubuntu-22.04", "9c9938220701"),
                                                             ("ubuntu-24.04", "18e63cb64e76")]
    assert DECLARATION["ci_records"][1]["run"] == "#600" and "support" in DECLARATION["ci_records"][1]["role"]
    ruling_c = DECLARATION["rulings"]["ruling_c"]  # addition 1
    for words in ("for the same run", '"one thread" counts as pinning',
                  "B1, B2 and B3 are rejected", "a file takes its strongest class"):
        assert words in ruling_c, words
    assert INVENTORY["rulings"]["ruling_c"] == ruling_c


def test_a_gap_names_its_record_and_the_record_is_tracked() -> None:
    assert ei.check_gap_records(_repo(), DECLARATION) == []
    # Part F (R6 (a)): the small text from output/ is in the repository, and gap R6 names the file that holds it.
    assert {k: g["record"] for k, g in DECLARATION["gaps"].items() if "record" in g} == {
        "R6": "docs/inventory/r6_output_records.json"}
    assert INVENTORY["gaps"]["R6"] == DECLARATION["gaps"]["R6"]
    assert "part F" in DECLARATION["gaps"]["R6"]["state"] and "row 17 stays (c)" in DECLARATION["gaps"]["R6"]["state"]
    tracked = set(subprocess.run(["git", "-C", str(REPO), "ls-files", "-z"], check=True,
                                 capture_output=True).stdout.decode().split("\0"))
    assert DECLARATION["gaps"]["R6"]["record"] in tracked
    record = json.loads((REPO / DECLARATION["gaps"]["R6"]["record"]).read_text(encoding="utf-8"))
    assert record["format_version"] == "r6-output-records/1.0"


def test_a_gap_record_positive_control_and_the_check_command_runs_it() -> None:
    mutated = copy.deepcopy(DECLARATION)
    mutated["gaps"]["R6"]["record"] = "docs/inventory/no_such_record.json"
    problem = "gap 'R6': its record docs/inventory/no_such_record.json is not tracked"
    assert ei.check_gap_records(_repo(), mutated) == [problem]
    assert problem in ei.ungated_problems(_repo(), mutated, HISTORY, INVENTORY)
