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

# The rulings, as the briefs state them (2026-12-08: A, C, G; 2026-12-09: D9 applied to the re-roll's result;
# 2026-12-13: point 3 derives part F's classes again, so P(g) 2 -> 7, P(a) 35 -> 36 and S 39 -> 33).
RULED_CLASSES = {"P(d)": 1, "P(g)": 7, "P(a)": 36, "P(a+b)": 1, "S": 33, "N": 16}
RULED_STATUSES = {"confirmed": 51, "refuted": 12, "inconclusive": 6, "withdrawn": 6, "not computed": 14}
RULED_REASON_KINDS = {"recorded at the time": 34, "recorded after the fact (2026-12-08)": 10,
                      "recorded after the fact (2026-12-14)": 1, "nothing was owed": 1, "open, not a cut": 1}
AFTER_THE_FACT = {"4", "6", "8", "9", "10", "11", "12", "21", "32", "45", "47"}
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
    """Round R1.2 (2026-12-14) adds two kinds of status source beside the docs/data pointer: a quotation from a tracked
    file and a pointer into a tracked JSON file under docs/inventory/. Each kind is resolved here by its own route."""
    assert ei.check_status_sources(_repo(), DECLARATION) == []
    n: Counter = Counter()
    for row in DECLARATION["hypotheses"]:
        for source in row["status_source"]:
            if "artifact" in source or "record" in source:
                path = REPO / "docs/data" / source["artifact"] if "artifact" in source else REPO / source["record"]
                if "record" in source:
                    assert source["record"].startswith("docs/inventory/"), (row["id"], source)
                value = _walk(json.loads(path.read_text(encoding="utf-8")), source["pointer"])
                assert value == source["expected"] and type(value) is type(source["expected"]), (row["id"], source)
                n["artifact" if "artifact" in source else "record"] += 1
            else:
                assert set(source) == {"document", "text"}, (row["id"], source)
                flat = " ".join((REPO / source["document"]).read_text(encoding="utf-8").split())
                assert " ".join(source["text"].split()) in flat, (row["id"], source)
                n["quotation"] += 1
    assert n == Counter({"artifact": 211, "quotation": 26, "record": 2})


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
    assert len(cited) == 42
    reach, todo = set(), sorted(cited)
    while todo:
        p = todo.pop()
        if p not in reach:
            reach.add(p)
            todo += DECLARATION["files"][p]["inputs"]
    assert len(reach) == 70
    assert sorted(set(rows) - reach) == sorted(DECLARATION["cited_by_none"])
    assert len(DECLARATION["cited_by_none"]) == 24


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
    assert {h: len(rows) for h, rows in by.items()} == {"H1": 2, "H2": 1, "H3": 11, "H4": 1}
    # Q-code (the paper master's answer 14, 2026-12-14): check 8 covers every H row, not only H1-H4's. By a second
    # route, which of the four ways each row passes by: a tracked docs/data file, a quoted tracked record, a
    # docs/inventory record, or not computed or withdrawn with a reason.
    tracked = set(subprocess.run(["git", "-C", str(REPO), "ls-files", "-z"], check=True,
                                 capture_output=True).stdout.decode().split("\0"))
    ways: Counter = Counter()
    for row in DECLARATION["hypotheses"]:
        if row["files"] and all(f"docs/data/{f}" in tracked for f in row["files"]):
            ways["a tracked docs/data file"] += 1
        elif any("document" in s or "record" in s for s in row["status_source"]):
            ways["a quoted or docs/inventory record"] += 1
        else:
            assert row["status"] in ("not computed", "withdrawn") and row["reason"]["text"].strip(), row["id"]
            assert row["reason"]["anchors"], row["id"]
            ways["a reasoned not computed or withdrawn"] += 1
    assert ways == Counter({"a tracked docs/data file": 68, "a quoted or docs/inventory record": 6,
                            "a reasoned not computed or withdrawn": 15})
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
    assert len(DECLARATION["baselines"]) == 9 and len(DECLARATION["cuts"]) == 47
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
    assert len(INVENTORY["hypotheses"]) == 89 and len(INVENTORY["results"]) == 31
    assert len(INVENTORY["not_rows"]) == 28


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
    # Q-C1 (the paper master's point 4, 2026-12-13): the paper track's "reviewer 2" review, an AI review outside the
    # repository; it does not come in, as FACTS.md does not (R5 (c)), and row 28, which claims nothing, is not blocked.
    source = rows["28"]["other_sources"][0]
    assert source["in_repository"] is False and source["gap"] is None
    assert (source["ruling"] or "").startswith("Q-C1, 2026-12-13 (the paper master's point 4)"), source["ruling"]
    assert "outside the repository" in source["note"] and "an AI review, not an independent one" in source["note"]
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
    # What it moves: rows 11 (problem 24), 25 and 31 (the thesis number) join rows 8 and 27 in the repository; point 3
    # (2026-12-13) then adds rows 5 and 22, whose only gap was R6.
    rows = {r["id"]: r for r in INVENTORY["results"]}
    assert sorted((i for i, r in rows.items() if r["provenance"]["in_the_repository"]), key=int) == [
        "5", "8", "11", "22", "25", "27", "31"]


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


# ------------------------------------------------------------------------- R7, file by file (point 8, 2026-12-13)
# The paper master's point 8: each P candidate's packet says whether its run started from a worktree other than the
# process's working directory. A checked record cites the lines that show it; the 29 S and N candidates read
# "not checked: class S or N". The record below is built here from the repository, not read from the declaration.
P84A = "docs/data/p8_4a_admission.json"
P84A_COMMIT = "cf569af499668180eda010b92c13c336036b4a36"
PROBE = "offline/admission_probe.py"
PROBE_LINE = '        "working_directory": str(Path.cwd()),'


def _line_of(path: str, text: str) -> int:
    hits = [n for n, ln in enumerate((REPO / path).read_text(encoding="utf-8").split("\n"), 1) if text in ln]
    assert len(hits) == 1, (path, text, hits)
    return hits[0]


def _head(path: str, text: str) -> dict:
    return {"kind": "head", "path": path, "line": _line_of(path, text), "text": text}


def _probe_cite() -> dict:
    return {"kind": "commit", "path": PROBE, "commit": P84A_COMMIT, "line": 1563, "text": '"working_directory": str('}


def _r7_history(lines: dict | None = None) -> dict:
    history = copy.deepcopy(HISTORY)
    history["r7_lines"] = dict(history.get("r7_lines", {}))
    history["r7_lines"][f"{PROBE}@{P84A_COMMIT}:1563"] = PROBE_LINE
    history["r7_lines"].update(lines or {})
    return history


def _p84a_record() -> dict:
    return {
        "answer": "it started from another worktree: the code root's commit is beside it, and its own record gives P(a)",
        "at_the_time_record": [_head(P84A, '"code_dirty": false'), _head(P84A, '"git_dirty": false')],
        "basis": "recorded at the time by the run itself",
        "checked": True, "class": "P(a)", "code_root": "/home/filip/rltraffic-p84a", "code_root_commit": P84A_COMMIT,
        "code_root_commit_source": [_head("docs/returns/P8.4a.md",
                                          "code_provenance.git_commit cf569af49966  git_dirty False")],
        "run": "the regeneration after BL-2",
        "started_from_another_worktree": True,
        "where": [_head(P84A, '"working_directory": "/home/filip/rltraffic"'),
                  _head(P84A, '"code_root": "/home/filip/rltraffic-p84a"'), _probe_cite()],
        "working_directory": "/home/filip/rltraffic",
    }


def _declaration_with(records: dict) -> dict:
    mutated = copy.deepcopy(DECLARATION)
    mutated["r7"]["files"] = records
    return mutated


def _candidates(declaration: dict = DECLARATION) -> dict[str, str]:
    return {p: f["class"]["class"] for p, f in declaration["files"].items() if f["r7_candidate"]}


def test_r7_the_check_passes_on_the_committed_declaration_and_history() -> None:
    assert ei.check_r7(_repo(), DECLARATION, HISTORY) == []
    assert ei.R7_NOT_CHECKED == {"checked": False, "record": "not checked: class S or N"}
    # By a second route: 39 candidates, flagged by writer; R7 can lower only a P class.
    classes = Counter(_candidates().values())
    assert sum(classes.values()) == 39 and classes["S"] + classes["N"] in (29, 30)


def test_r7_a_record_built_from_the_repository_passes() -> None:
    assert ei.r7_record_problems(_repo(), DECLARATION, _r7_history(), P84A, _p84a_record()) == []


# Each change, and the words of the problem it must raise: a control fails if the change trips another branch only.
R7_CONTROLS = {
    "another class": ("class", "P(a+b)", "R7 gives P(a+b), but the file's class is P(a)"),
    "a class that is not P": ("class", "S", "a record made at the time gives P(a) or P(a+b), not S"),
    "one root called two": ("started_from_another_worktree", False, "started_from_another_worktree says whether"),
    "no commit from the packet": ("code_root_commit_source", [], "records the code root's commit from the packet"),
    "no record made at the time": ("at_the_time_record", [], "without a record made at the time the file goes to S"),
    "no line for where": ("where", [], "no line shows where the run started"),
    "a commit the file does not record": ("code_root_commit", "0" * 40, "is not one the file records"),
    "a key missing": ("basis", None, "missing ['basis']"),
    "an unexpected key": ("note", "x", "unexpected ['note']"),
    "an empty answer": ("answer", " ", "answer is empty"),
    "checked neither true nor false": ("checked", "yes", "checked is true or false"),
}


@pytest.mark.parametrize("change", sorted(R7_CONTROLS))
def test_r7_record_positive_controls(change: str) -> None:
    key, value, words = R7_CONTROLS[change]
    record = _p84a_record()
    if value is None:
        del record[key]
    else:
        record[key] = value
    problems = ei.r7_record_problems(_repo(), DECLARATION, _r7_history(), P84A, record)
    assert any(words in p for p in problems), (change, problems)
    assert all(p.startswith(f"{P84A}: ") for p in problems), problems


R7_CITATION_CONTROLS = {
    "a line off by one": ("where", 0, "line", 1, "does not contain '\"working_directory\": \"/home/filip/rltraffic\"'"),
    "an untracked path": ("code_root_commit_source", 0, "path", "docs/returns/NO_SUCH_PACKET.md",
                          "docs/returns/NO_SUCH_PACKET.md is not tracked"),
    "a line number that is not a number": ("where", 0, "line", "44564", "names a path, a line number and its text"),
    "an empty text": ("where", 0, "text", "", "names a path, a line number and its text"),
    "a citation of unknown kind": ("where", 0, "kind", "web", "a citation of unknown kind"),
    "a commit line the history lacks": ("where", 2, "line", 1564, "the history does not record that line"),
    "a commit cited by an abbreviation": ("where", 2, "commit", P84A_COMMIT[:12], "names the commit in full"),
    "a head line past the end": ("where", 0, "line", 10 ** 7, "does not contain"),
}


@pytest.mark.parametrize("change", sorted(R7_CITATION_CONTROLS))
def test_r7_citation_positive_controls(change: str) -> None:
    key, index, field, value, words = R7_CITATION_CONTROLS[change]
    record = _p84a_record()
    if field == "line" and isinstance(value, int) and value < 10:
        record[key][index]["line"] += value
    else:
        record[key][index][field] = value
    problems = ei.r7_record_problems(_repo(), DECLARATION, _r7_history(), P84A, record)
    assert any(words in p for p in problems), (change, problems)


@pytest.mark.parametrize("change", ["a line without its text", "a line git could not show"])
def test_r7_a_commit_line_is_read_from_the_history(change: str) -> None:
    value = '        "code_root": str(root),' if change == "a line without its text" else None
    problems = ei.r7_record_problems(_repo(), DECLARATION, _r7_history({f"{PROBE}@{P84A_COMMIT}:1563": value}), P84A,
                                     _p84a_record())
    assert problems == [f"{P84A}: {PROBE}@{P84A_COMMIT}:1563 does not contain '\"working_directory\": str('"]


def test_r7_an_output_citation_names_its_file_and_sha256() -> None:
    record = _p84a_record()
    good = {"kind": "output", "path": "output/runs/x.txt", "sha256": "a" * 64, "line": 1, "text": "x"}
    record["at_the_time_record"].append(good)
    assert ei.r7_record_problems(_repo(), DECLARATION, _r7_history(), P84A, record) == []
    for field, value in (("sha256", ""), ("path", "docs/runs/x.txt")):
        bad = copy.deepcopy(record)
        bad["at_the_time_record"][-1][field] = value
        assert ei.r7_record_problems(_repo(), DECLARATION, _r7_history(), P84A, bad) == [
            f"{P84A}: {value if field == 'path' else 'output/runs/x.txt'}:1: a line under output/ names its file there "
            "and the file's sha256"], field


def test_r7_a_record_from_the_same_tree_needs_no_commit_from_the_packet() -> None:
    record = _p84a_record() | {"started_from_another_worktree": False, "working_directory": "/home/filip/rltraffic-p84a",
                               "code_root_commit_source": [], "at_the_time_record": []}
    assert ei.r7_record_problems(_repo(), DECLARATION, _r7_history(), P84A, record) == []
    record["working_directory"] = "/home/filip/rltraffic"
    assert ei.r7_record_problems(_repo(), DECLARATION, _r7_history(), P84A, record)


def test_r7_an_unchecked_record_is_only_for_class_s_or_n() -> None:
    by_class = {}
    for path, c in sorted(_candidates().items()):
        by_class.setdefault(c, path)
    for c in ("S", "N"):
        assert ei.r7_record_problems(_repo(), DECLARATION, HISTORY, by_class[c], dict(ei.R7_NOT_CHECKED)) == [], c
        other = {"checked": False, "record": "not checked"}
        assert ei.r7_record_problems(_repo(), DECLARATION, HISTORY, by_class[c], other), c
    assert ei.r7_record_problems(_repo(), DECLARATION, HISTORY, P84A, dict(ei.R7_NOT_CHECKED)) == [
        f"{P84A}: class P(a) can be lowered by R7, so its record must be checked"]


def test_r7_every_candidate_and_no_other_file_carries_a_record() -> None:
    problems = ei.check_r7(_repo(), _declaration_with({}), HISTORY)
    assert sorted(p for p in problems if p.endswith(": an R7 candidate without a record")) == sorted(
        f"{p}: an R7 candidate without a record" for p in _candidates())
    outsider = next(p for p, f in sorted(DECLARATION["files"].items()) if not f["r7_candidate"])
    records = {p: dict(ei.R7_NOT_CHECKED) for p in _candidates()} | {outsider: dict(ei.R7_NOT_CHECKED)}
    assert f"{outsider}: a record, but not an R7 candidate" in ei.check_r7(_repo(), _declaration_with(records), HISTORY)


def test_r7_the_history_records_exactly_the_lines_the_records_cite() -> None:
    extra = _r7_history({"offline/x.py@" + "1" * 40 + ":1": "x"})
    problems = ei.check_r7(_repo(), DECLARATION, extra)
    assert "offline/x.py@" + "1" * 40 + ":1: the history records a line that no R7 record cites" in problems


def test_r7_commit_lines_reads_each_cited_line_at_its_commit() -> None:
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], check=True, capture_output=True,
                          text=True).stdout.strip()
    shown = subprocess.run(["git", "-C", str(REPO), "show", f"HEAD:{ei.JSON_PATH}"], check=True, capture_output=True,
                           text=True).stdout.split("\n")
    record = _p84a_record()
    record["where"] = [{"kind": "commit", "path": ei.JSON_PATH, "commit": head, "line": 2, "text": shown[1][:8]},
                       {"kind": "commit", "path": "offline/no_such_module.py", "commit": head, "line": 1, "text": "x"}]
    lines = ei.r7_commit_lines(_repo(), _declaration_with({P84A: record}))
    assert lines == {f"{ei.JSON_PATH}@{head}:2": shown[1], f"offline/no_such_module.py@{head}:1": None}


def test_r7_output_lines_are_checked_against_the_output_root(tmp_path: Path) -> None:
    data = b'#!/usr/bin/env bash\ncd "$WORK_TREE"\n'
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "launcher.sh").write_bytes(data)
    cite = {"kind": "output", "path": "output/runs/launcher.sh", "sha256": hashlib.sha256(data).hexdigest(),
            "line": 2, "text": 'cd "$WORK_TREE"'}
    record = _p84a_record()
    record["at_the_time_record"] = [cite]
    assert ei.r7_output_problems(_declaration_with({P84A: record}), tmp_path) == []
    for change, value, problem in (
            ("sha256", "0" * 64, f"output/runs/launcher.sh: sha256 {cite['sha256']}, declared {'0' * 64}"),
            ("line", 1, "output/runs/launcher.sh:1 does not contain 'cd \"$WORK_TREE\"'"),
            ("path", "output/runs/absent.sh", "output/runs/absent.sh is absent"),
            ("path", "runs/launcher.sh", "runs/launcher.sh is absent")):
        bad = copy.deepcopy(record)
        bad["at_the_time_record"][0][change] = value
        assert ei.r7_output_problems(_declaration_with({P84A: bad}), tmp_path) == [f"{P84A}: {problem}"], change
    # The gated check of output/ runs it (plan section 7: output/ facts are campaign_output's).
    bad["at_the_time_record"][0]["path"] = "output/runs/absent.sh"
    problems = ei.check_output_facts(_repo(), _declaration_with({P84A: bad}), tmp_path, lambda p: {})
    assert ei.r7_output_problems(_declaration_with({P84A: bad}), tmp_path)[0] in problems


def test_r7_the_inventory_carries_each_record_and_the_markdown_lists_the_checked_ones() -> None:
    records = DECLARATION["r7"].get("files", {})
    for row in INVENTORY["files"]:
        assert row["r7"] == records.get(row["path"]), row["path"]
    assert "files" not in INVENTORY["r7"]
    checked = {p: r for p, r in records.items() if r["checked"]}
    assert INVENTORY["counts"]["r7"] == {
        "candidates": len(_candidates()), "checked": len(checked), "not_checked": len(records) - len(checked),
        "from_another_worktree": sum(r["started_from_another_worktree"] for r in checked.values())}
    markdown = (REPO / ei.MARKDOWN_PATH).read_text(encoding="utf-8")
    assert "## R7, file by file" in markdown
    for path, r in checked.items():
        assert f"`{path}`" in markdown and ei._cell(r["answer"]) in markdown, path


def test_r7_the_check_command_runs_the_r7_check() -> None:
    problems = ei.ungated_problems(_repo(), _declaration_with({}), HISTORY, INVENTORY)
    assert f"{P84A}: an R7 candidate without a record" in problems


# The ten answers of point 8 (2026-12-13), pinned: the class R7 gives each file it can lower, and whether its run
# started from a worktree other than the process's working directory.
R7_TEN = {
    "p5_2_spatial_footprint": ("P(a)", False), "p5_2b_iql_correction": ("P(a)", True),
    "p5_3b_decomposition": ("P(a)", False), "p5_3b_nortg": ("P(a)", False), "p5_3c_context_sweep": ("P(a)", True),
    "p5_3c_train": ("P(a+b)", False), "p7_3b_anchor_training": ("P(a)", False), "p7_3c_finetune": ("P(a)", True),
    "p8_4a_admission": ("P(a)", True), "p8_4b_g0_reference": ("P(a)", False),
}


def test_r7_the_ten_answers_change_no_class() -> None:
    records = DECLARATION["r7"]["files"]
    checked = {Path(p).stem: (r["class"], r["started_from_another_worktree"]) for p, r in records.items()
               if r["checked"]}
    assert checked == R7_TEN
    assert sum(r == ei.R7_NOT_CHECKED for r in records.values()) == 29
    # By a second route, the tag's own text: R7 gives each file that was P at the tag the class it had there, and gives
    # p7_3c_finetune.json ("S R6" at the tag, held there only by gap R6) the P(a) that point 3 grants on this check.
    for path, r in records.items():
        if r["checked"]:
            at_tag = DECLARATION["files"][path]["class"]["text_at_tag"]
            assert r["class"] == (at_tag if at_tag.startswith("P") else "P(a)"), path
            assert at_tag.startswith("P") or at_tag == "S R6", path
    # The four from another worktree carry the code root's commit from the packet and a record made at the time; the
    # three answers that rest on less than a printed command say so first in their basis.
    for path, r in records.items():
        if r["checked"] and r["started_from_another_worktree"]:
            assert r["code_root_commit_source"] and r["at_the_time_record"], path
    flagged = {Path(p).stem: r["basis"].split(" ")[0] for p, r in records.items()
               if r["checked"] and r["basis"].split(" ")[0] in ("INFERRED", "SETTLED")}
    assert flagged == {"p5_2_spatial_footprint": "INFERRED", "p5_3b_nortg": "INFERRED",
                       "p7_3b_anchor_training": "SETTLED"}


# Point 3 (2026-12-13), option (ii) of revision 15.5: gap R6 landed in part F, so part F's classes are derived again.
POINT_3 = {"p9_1_budget": ("P(g)", []), "p9_1_exposure_parity": ("P(g)", []), "p9_1_iql_targets": ("P(g)", []),
           "p9_1_mixture": ("P(g)", []), "p9_1_random_fresh": ("P(g)", []), "p7_3c_finetune": ("P(a)", []),
           "p9_2_stage2_iql_t_pins": ("S", ["R4", "R8"])}


def test_point_3_derives_part_f_classes_again() -> None:
    files = DECLARATION["files"]
    moved = {Path(p).stem: (f["class"]["class"], f["class"]["gaps"]) for p, f in files.items() if Path(p).stem in POINT_3}
    assert moved == POINT_3
    # By a second route, the tag's text and the gap records: each of the seven carried R6 at the tag, the ruling that
    # moved it is point 3's, and no file and no other source carries R6 any more.
    for stem in POINT_3:
        c = files[f"docs/data/{stem}.json"]["class"]
        assert "R6" in c["text_at_tag"].split(";")[0].split() and c["ruling"].startswith("point 3, 2026-12-13"), stem
    assert {Path(p).stem for p in DECLARATION["gaps"]["R6"]["files"]} == set(POINT_3)
    assert not any("R6" in f["class"]["gaps"] for f in files.values())
    assert not any(s.get("gap") == "R6" for s in DECLARATION["register"]["other_sources"].values())
    # Each P(g) is the gated rebuild its ruling_c names, with no element missing; the P(a) is the R7 check's.
    for stem, (cls, _) in POINT_3.items():
        f = files[f"docs/data/{stem}.json"]
        if cls == "P(g)":
            assert f["ruling_c"]["rebuild_class"] == "P(g)" and f["ruling_c"]["missing_element"].startswith("none"), stem
    assert DECLARATION["r7"]["files"]["docs/data/p7_3c_finetune.json"]["class"] == "P(a)"


# ------------------------------------------------------------------- round R1.2 (2026-12-14): the code changes
# The round's brief and its go-ahead of 2026-12-14 allow five changes, each tested here with negative controls: two new
# kinds of status source (a quotation from a tracked file, checked as the cut list's quotations are; a pointer into a
# tracked JSON file under docs/inventory/); a cuts field on H rows and Not rows, checked against the cut list; the
# Markdown showing the record a status comes from and each row's cuts; the reason kind "recorded after the fact
# (2026-12-14)" with the author's reason; and check 8 over every H row (Q-code). The rows come in their own commit.
R12_QUOTE = {"document": "docs/returns/P7.2a.md",
             "text": "P4.3 probe reproduction: 100/100 draws reproduce every recorded number"}
R12_RECORD = {"record": "docs/inventory/p8_4b_remeasure_declaration.json", "pointer": "/check_a/n_left_out",
              "expected": 18200}
NEW_KIND = "recorded after the fact (2026-12-14)"
# The author's reason for cut 47, verbatim from the go-ahead of round R1.2 (2026-12-14).
AUTHOR_REASON_2026_12_14 = (
    "Priority and time. Only bc-tyc was parity-bound, and DEFERRED 75(c) parked the other three hz1x1 pairs until "
    "grid4x4's parity file was scheduled. When it was (A20, 2026-09-19), the transfer work went to grid4x4: a second "
    "network with 16 intersections answers the one-intersection objection (A20's own reason), which three more demand "
    "recordings on the same 1×1 road network would not. 75(c) was not taken up before A25 fixed the scope "
    "(2026-09-28). A27(h) later used the three pairs' CityFlow files only for the exploratory demand shift, never for H3.")


def _with_source(source: dict) -> dict:
    mutated = copy.deepcopy(DECLARATION)
    _row(mutated["hypotheses"], "id", "G-A26c")["status_source"].append(copy.deepcopy(source))
    return mutated


def test_r12_a_quotation_status_source_passes_when_its_document_holds_it() -> None:
    assert ei.check_status_sources(_repo(), _with_source(R12_QUOTE)) == []
    wrapped = R12_QUOTE | {"text": R12_QUOTE["text"].replace(" draws ", "\n  draws ")}  # Markdown wraps; still found
    assert ei.check_status_sources(_repo(), _with_source(wrapped)) == []


@pytest.mark.parametrize("change", ["a changed word", "an untracked document"])
def test_r12_a_quotation_status_source_negative_controls(change: str) -> None:
    source = dict(R12_QUOTE)
    if change == "a changed word":
        source["text"] = source["text"].replace("100/100", "99/100")
        expected = "does not contain the quotation"
    else:
        source["document"] = "docs/returns/NO_SUCH_PACKET.md"
        expected = "docs/returns/NO_SUCH_PACKET.md is not tracked"
    problems = ei.check_status_sources(_repo(), _with_source(source))
    assert len(problems) == 1 and problems[0].startswith("G-A26c: ") and expected in problems[0], problems


def test_r12_a_record_status_source_passes_into_a_tracked_json_under_docs_inventory() -> None:
    assert ei.check_status_sources(_repo(), _with_source(R12_RECORD)) == []


@pytest.mark.parametrize("change", ["outside docs/inventory", "untracked", "a value that differs",
                                    "a type that differs", "a pointer that does not resolve"])
def test_r12_a_record_status_source_negative_controls(change: str) -> None:
    source = dict(R12_RECORD)
    if change == "outside docs/inventory":
        source |= {"record": "docs/data/p4_gate.json", "pointer": "/format_version"}
        expected = "is not under docs/inventory/"
    elif change == "untracked":
        source["record"] = "docs/inventory/no_such_record.json"
        expected = "docs/inventory/no_such_record.json is not tracked"
    elif change == "a value that differs":
        source["expected"] = 18201
        expected = "holds 18200, declared 18201"
    elif change == "a type that differs":
        source["expected"] = "18200"
        expected = "holds 18200, declared '18200'"
    else:
        source["pointer"] = "/check_a/no_such_key"
        expected = "#/check_a/no_such_key does not resolve"
    problems = ei.check_status_sources(_repo(), _with_source(source))
    assert len(problems) == 1 and problems[0].startswith("G-A26c: ") and expected in problems[0], problems


def test_r12_a_status_source_of_no_known_kind_is_a_problem() -> None:
    problems = ei.check_status_sources(_repo(), _with_source({"pointer": "/passed", "expected": True}))
    assert problems == ["G-A26c: a status source of unknown kind, with the keys ['expected', 'pointer']"], problems
    both = R12_QUOTE | {"artifact": "p4_gate.json"}
    assert ei.check_status_sources(_repo(), _with_source(both)), "a source that is two kinds at once is no kind"


def test_r12_a_docs_data_source_keeps_its_messages() -> None:
    mutated = copy.deepcopy(DECLARATION)
    source = _row(mutated["hypotheses"], "id", "H4")["status_source"][0]
    value = _walk(json.loads((REPO / "docs/data" / source["artifact"]).read_text(encoding="utf-8")), source["pointer"])
    source["expected"] = "ii"
    assert ei.check_status_sources(_repo(), mutated) == [
        f"H4: docs/data/{source['artifact']}#{source['pointer']} holds {value!r}, declared 'ii'"]
    source["artifact"] = "p99_no_such.json"
    assert ei.check_status_sources(_repo(), mutated) == ["H4: docs/data/p99_no_such.json is not tracked"]


def test_r12_cuts_on_h_rows_and_not_rows_name_cuts_the_cut_list_holds() -> None:
    assert ei.check_cut_references(_repo(), DECLARATION) == []
    mutated = copy.deepcopy(DECLARATION)
    _row(mutated["hypotheses"], "id", "G-A26c")["cuts"] = ["28", "36"]
    mutated["not_rows"][0]["cuts"] = ["25"]
    assert ei.check_cut_references(_repo(), mutated) == []


@pytest.mark.parametrize("change", ["an H row naming no such cut", "a Not row naming no such cut", "not a list"])
def test_r12_cuts_negative_controls_and_the_check_command_runs_the_check(change: str) -> None:
    mutated = copy.deepcopy(DECLARATION)
    if change == "an H row naming no such cut":
        _row(mutated["hypotheses"], "id", "G-A26c")["cuts"] = ["28", "99"]
        expected = "G-A26c: names cut '99', which the cut list does not hold"
    elif change == "a Not row naming no such cut":
        mutated["not_rows"][0]["cuts"] = ["0"]
        expected = f"Not row {mutated['not_rows'][0]['id']}: names cut '0', which the cut list does not hold"
    else:
        _row(mutated["hypotheses"], "id", "G-A26c")["cuts"] = "28"
        expected = "G-A26c: its cuts are not a list of cut ids"
    assert ei.check_cut_references(_repo(), mutated) == [expected]
    assert expected in ei.ungated_problems(_repo(), mutated, HISTORY, INVENTORY)


def test_r12_every_row_of_the_inventory_carries_its_cuts() -> None:
    for row in INVENTORY["hypotheses"] + INVENTORY["not_rows"]:
        declared = next(r for r in DECLARATION["hypotheses"] + DECLARATION["not_rows"] if r["id"] == row["id"])
        assert row["cuts"] == declared.get("cuts", []), row["id"]


def test_r12_the_markdown_shows_the_record_a_status_comes_from_and_each_rows_cuts() -> None:
    mutated = copy.deepcopy(DECLARATION)
    row = copy.deepcopy(_row(mutated["hypotheses"], "id", "G-A26c"))
    row |= {"id": "G-R12-test", "files": [], "beside": [], "status_source": [dict(R12_QUOTE), dict(R12_RECORD)],
            "cuts": ["28"]}
    mutated["hypotheses"].append(row)
    mutated["not_rows"][0]["cuts"] = ["36"]
    markdown = ei.render_markdown(ei.build_inventory(_repo(), mutated, HISTORY))
    line = next(ln for ln in markdown.splitlines() if ln.startswith("| G-R12-test |"))
    assert "docs/returns/P7.2a.md (quotation)" in line, line
    assert "docs/inventory/p8_4b_remeasure_declaration.json (record)" in line, line
    assert line.rstrip().endswith("| 28 |"), line
    assert (f'- **G-R12-test.** `docs/returns/P7.2a.md`: "{R12_QUOTE["text"]}"') in markdown
    assert ("- **G-R12-test.** `docs/inventory/p8_4b_remeasure_declaration.json#/check_a/n_left_out` = 18200"
            in markdown)
    not_line = next(ln for ln in markdown.splitlines() if ln.startswith(f"| {mutated['not_rows'][0]['id']} |"))
    assert not_line.rstrip().endswith("| 36 |"), not_line
    # A row whose status rests on docs/data alone shows no record outside it, and a row without cuts shows "-".
    plain = next(ln for ln in markdown.splitlines() if ln.startswith("| G-A26c |"))
    assert plain.rstrip().endswith("| - | - |"), plain


def test_r12_the_reason_kind_of_2026_12_14_and_the_authors_reason() -> None:
    assert ei.REASON_KINDS == ("recorded at the time", "recorded after the fact (2026-12-08)", NEW_KIND,
                               "nothing was owed", "open, not a cut")
    assert ei.AUTHOR_REASONS == {"recorded after the fact (2026-12-08)": ei.AUTHOR_REASON,
                                 NEW_KIND: AUTHOR_REASON_2026_12_14}
    mutated = copy.deepcopy(DECLARATION)
    cut = copy.deepcopy(_row(mutated["cuts"], "id", "28")) | {"id": "99", "reason_kind": NEW_KIND,
                                                               "author_reason": AUTHOR_REASON_2026_12_14}
    mutated["cuts"].append(cut)
    assert ei.check_baselines_and_cuts(_repo(), mutated) == []
    # The ruled counts must state the new kind once a cut has it. Since commit c of round R1.2 cut 47 has it and the
    # rulings state it (1), so the copy with cut 99 has 2: without the ruled key the check reports None, with a wrong
    # count it reports the count, and with the rows' count it reports nothing.
    assert NEW_KIND in DECLARATION["rulings"]["cuts"] and DECLARATION["rulings"]["cuts"][NEW_KIND] == 1
    del mutated["rulings"]["cuts"][NEW_KIND]
    assert f"cuts: {NEW_KIND} is 2 in the rows and None in the rulings" in ei.check_counts(mutated)
    mutated["rulings"]["cuts"][NEW_KIND] = 1
    assert f"cuts: {NEW_KIND} is 2 in the rows and 1 in the rulings" in ei.check_counts(mutated)
    mutated["rulings"]["cuts"][NEW_KIND] = 2
    assert not any(NEW_KIND in p for p in ei.check_counts(mutated))
    assert ei.check_counts(DECLARATION) == []


@pytest.mark.parametrize("change", ["the reason of 2026-12-08", "no reason"])
def test_r12_the_reason_kind_of_2026_12_14_negative_controls(change: str) -> None:
    mutated = copy.deepcopy(DECLARATION)
    cut = copy.deepcopy(_row(mutated["cuts"], "id", "28")) | {"id": "99", "reason_kind": NEW_KIND}
    cut["author_reason"] = ei.AUTHOR_REASON if change == "the reason of 2026-12-08" else None
    mutated["cuts"].append(cut)
    assert ei.check_baselines_and_cuts(_repo(), mutated) == [
        "cut 99: recorded after the fact, without the author's reason of 2026-12-14"]


def _gate_row(mutated: dict) -> dict:
    row = _row(mutated["hypotheses"], "id", "G-A26c")
    row |= {"files": [], "beside": [], "status_source": [], "reason": None}
    return row


def test_r12_check_8_negative_control_a_row_with_no_file_no_quotation_and_no_reason_fails() -> None:
    mutated = copy.deepcopy(DECLARATION)
    _gate_row(mutated)
    assert ei.check_completeness(_repo(), mutated) == [
        "G-A26c: neither a tracked results file, a quoted tracked record, a docs/inventory record nor a reasoned "
        "not computed or withdrawn"]


@pytest.mark.parametrize("way", ["a quotation", "a docs/inventory record", "not computed with a reason"])
def test_r12_check_8_accepts_each_of_the_other_ways(way: str) -> None:
    mutated = copy.deepcopy(DECLARATION)
    row = _gate_row(mutated)
    if way == "a quotation":
        row["status_source"] = [dict(R12_QUOTE)]
    elif way == "a docs/inventory record":
        row["status_source"] = [dict(R12_RECORD)]
    else:
        row |= {"status": "not computed", "reason": {"anchors": ["A26(c)"], "text": "a reason"}}
    assert ei.check_completeness(_repo(), mutated) == []


@pytest.mark.parametrize("change", ["a quotation its document does not hold", "a record outside docs/inventory",
                                    "a confirmed row with only a reason", "a reason with an anchor that is not there"])
def test_r12_check_8_negative_controls(change: str) -> None:
    mutated = copy.deepcopy(DECLARATION)
    row = _gate_row(mutated)
    if change == "a quotation its document does not hold":
        row["status_source"] = [R12_QUOTE | {"text": "no packet says this"}]
    elif change == "a record outside docs/inventory":
        row["status_source"] = [{"record": "docs/data/p4_gate.json", "pointer": "/format_version",
                                 "expected": json.loads((REPO / "docs/data/p4_gate.json").read_text())["format_version"]}]
    elif change == "a confirmed row with only a reason":
        row["reason"] = {"anchors": ["A26(c)"], "text": "a reason"}
    else:
        row |= {"status": "withdrawn", "reason": {"anchors": ["A99(z)"], "text": "a reason"}}
    assert [p for p in ei.check_completeness(_repo(), mutated) if p.startswith("G-A26c")], change
