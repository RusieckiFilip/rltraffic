"""M4 round 3: the conclusion sentences of the seven main captions, the last caption fixes, Fig. networks' note in two
lines and Tab. status's single-intersection rows, each checked by a route independent of the generator (the CI layer).

Format: reads ``manuscript/generated/`` (format ``m4-objects/1.0``; ``measure/heights.json`` in ``m4-measure/1.0``),
``manuscript/inputs/conclusions.json`` (``m4-conclusions/1.0``), the committed records under ``docs/data`` and the
scenario files. Never imports matplotlib, never runs TeX, never reads ``paper/``, ``output/``, the corpus or git
history.

Alignment convention: a difference is left minus right, counted from the scheduled departure (the creation clock,
``att_engine``); a gain over the behaviour policy is negative (faster). The seven sentences are held here as the author
accepted them on 2026-12-18, character for character (the brief's text: U+00D7 in "4x4", an ASCII apostrophe). Round 4
(A): Tab. results' sentence is the one the author accepted in its place the same day ("hardly"; "the fastest simpler
method"); ``tests/test_m4_round4.py`` checks the change record.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from tests.test_m4_generated import _all_elements, _fmt, _record, _resolve, _signalised
from tests.test_m4_round2 import (ABBREVIATIONS, MAIN, METHOD_KEYS, NETWORKS, PLACEHOLDER, _caption, _plain,
                                  _technical)

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "manuscript" / "generated"
DATA = ROOT / "docs" / "data"
INPUTS = ROOT / "manuscript" / "inputs"

SENTENCES = {
    "fig_overview": ("Each offline method learns from one dataset and is compared with the behaviour policy that "
                     "collected it, on the same unseen perturbed traffic flows."),
    "fig_networks": ("In the simulator, the 16 real intersections of Hangzhou 4×4 form a simplified, regular "
                     "layout, like Grid 4×4, and every signal picks one of 8 phases."),
    "tab_results": ("The DT was hardly faster than its non-random behaviour policies, and it clearly beat the fastest "
                    "simpler method on only 2 of the 13 datasets."),
    "fig_context": ("On the single intersection, we detected no benefit from a longer context, contrary to the "
                    "registered hypothesis H4."),
    "tab_spatial_attention": ("On Grid 4×4, spatial attention destabilised the DT's training on the MAPPO "
                              "dataset and changed little on the other two datasets."),
    "tab_status": ("Of the four registered hypotheses, only H3, on transfer, was confirmed in part; H4 was refuted, H1 "
                   "was not computed and H2 was withdrawn."),
    "tab_transfer": ("After zero-shot transfer to SUMO, the DT beat the fixed-time plan on both networks, and on the "
                     "single intersection also both versions of the MaxPressure controller."),
}
# A.3: each counted number's element (the two of Fig. networks are round 2's; the four others are new).
SLOTS = {
    "fig_networks": {"signalised": "fig_networks.hz4x4.signalised", "picks": "fig_networks.panel.single.picks"},
    "tab_results": {"dt_alone": "conclusions.tab_results.dt_alone_bold", "rows": "conclusions.tab_results.rows"},
    "tab_spatial_attention": {"others": "conclusions.tab_spatial_attention.other_rows"},
    "tab_status": {"hypotheses": "conclusions.tab_status.registered_hypotheses"},
}
ROADNETS = {"hz1x1": "scenarios/hangzhou_1x1_bc-tyc_18041610_1h/roadnet.json",
            "grid4x4": "scenarios/grid4x4/grid4x4_roadnet_red.json",
            "hz4x4": "scenarios/hangzhou_4x4_gudang_18041610_1h/roadnet_4X4.json"}
NOTE = "Hangzhou 4×4: a right turn, from its own lane, is permitted in every phase."
POLICY_DIFFERENCES_R2 = (
    "Method minus Policy (Tab. N), in per cent of Policy's average travel time: mean and interquartile mean (IQM), "
    "each with its 95 % final interval. 4×4 networks‡: per-intersection %BC, IQL without target dropout, "
    "equal exposure. ‡: added after the results. 5 seeds × 100 unseen perturbed traffic flows.")
MINUS = "−"


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


P81 = {q["qid"]: q for q in _load(DATA / "p8_1_final_statistic.json")["quantities"]}


def _dt_alone_rows() -> list[tuple[str, str]]:
    """Second route: each row's leader and runner-up from p8_1's part 1 (the policy's level plus the final point, on
    the creation clock), and the row's separation from leader_separation.json (which the round-1 and round-2 tests
    recompute from the records); the DT is bold alone where it leads and the two are separated."""
    sep = {(r["network"], r["dataset"]): r["separation"] for r in _load(GEN / "data" / "leader_separation.json")["rows"]}
    out = []
    for net, datasets in NETWORKS.items():
        for ds in datasets:
            att = {}
            for method, key in METHOD_KEYS[net].items():
                q = P81[f"p1.{net}.{ds}.{key}.creation"]
                att[method] = float(q["working"]["controller_level"]) + float(q["final"]["point"])
            order = sorted(att, key=att.get)
            if order[0] == "DT" and sep[(net, ds)] == "separated":
                out.append((net, ds))
    return out


# ---- A: the sentences ---------------------------------------------------------------------------------------------

def test_main_captions_open_with_their_accepted_sentence_word_for_word():
    captions = _load(GEN / "data" / "captions.json")["captions"]
    assert set(SENTENCES) == set(MAIN)
    for name, sentence in SENTENCES.items():
        entry = captions[name]
        assert entry["main"] is True and entry["opening"] == "sentence", name
        assert entry["sentence"] == sentence, name
        assert entry["reader_text"].startswith(sentence + " "), name
        assert entry["reader_text"] == f"{sentence} {entry['text']}", name
        assert entry["sentence_words"] == len(sentence.split(" ")), name
        assert "‡" not in sentence
        tex = _caption((GEN / MAIN[name]).read_text(encoding="utf-8"))
        assert _plain(tex).startswith(sentence + " "), name
        assert "[Conclusion sentence" not in tex, name


def test_sentence_slots_are_filled_from_their_elements_by_the_a3_rules():
    doc = _load(INPUTS / "conclusions.json")
    elements = _all_elements()
    for name, entry in doc["objects"].items():
        slots = {slot: spec["element"] for slot, spec in entry["slots"].items()}
        assert slots == SLOTS.get(name, {}), name
        shown = {slot: elements[eid]["shown"] for slot, eid in slots.items()}
        assert entry["with_slots"].format(**shown) == entry["accepted"] == SENTENCES[name], name
    # Each count a second time, from the records and the committed tables.
    hz4x4 = _signalised(_record(ROADNETS["hz4x4"]))
    picks = {len([p for p in i["trafficLight"]["lightphases"] if p["time"] > 5])
             for i in _signalised(_record(ROADNETS["hz1x1"]))}
    tab_rows = _load(GEN / "data" / "tab_results.json")["rows"]
    part1 = {tuple(qid.split(".")[1:3]) for qid, q in P81.items() if q["part"] == 1}
    spatial_rows = _load(GEN / "data" / "tab_spatial_attention.json")["rows"]
    hypotheses = [r["hypothesis_cell"].split(":", 1)[0] for r in _load(INPUTS / "status_table.json")["rows"]
                  if re.match(r"H\d+:", r["hypothesis_cell"])]
    assert hypotheses == ["H1", "H2", "H3", "H4"]
    expected = {
        "fig_networks.hz4x4.signalised": (len(hz4x4), "16"),
        "fig_networks.panel.single.picks": (picks.pop(), "8"),
        "conclusions.tab_results.dt_alone_bold": (len(_dt_alone_rows()), "2"),
        "conclusions.tab_results.rows": (len(tab_rows), "13"),
        "conclusions.tab_spatial_attention.other_rows": (len(spatial_rows) - 1, "two"),
        "conclusions.tab_status.registered_hypotheses": (len(hypotheses), "four"),
    }
    assert not picks
    assert len(part1) == len(tab_rows) == 13
    for eid, (value, shown) in expected.items():
        element = elements[eid]
        assert element["value"] == value and element["shown"] == shown, eid
        assert _fmt(value, element["fmt"]) == shown, eid
        assert _resolve(element) == value, eid


def test_every_a4_check_holds_by_a_second_route_and_as_recorded():
    # Fig. networks: the two 4x4 files lie on a regular 4 x 4 lattice; all three have 8 phases the signal can pick.
    for net, steps in (("hz4x4", (800, 600)), ("grid4x4", (300, 300))):
        sig = _signalised(_record(ROADNETS[net]))
        assert len(sig) == 16, net
        for axis, step in zip("xy", steps):
            values = sorted({i["point"][axis] for i in sig})
            assert len(values) == 4, (net, axis)
            assert {round(b - a, 6) for a, b in zip(values, values[1:])} == {step}, (net, axis)
    for net, rel in ROADNETS.items():
        counts = {sum(p["time"] > 5 for p in i["trafficLight"]["lightphases"]) for i in _signalised(_record(rel))}
        assert counts == {8}, net
    # Tab. results: the DT alone is bold in exactly two rows; its largest gain over a non-random policy is row 31's.
    assert _dt_alone_rows() == [("grid4x4", "random_fresh"), ("hz4x4", "fixedtime")]
    gains = {(net, ds): P81[f"p1.{net}.{ds}.{METHOD_KEYS[net]['DT']}.creation"]["final"]["pct"]["point"]
             for net, datasets in NETWORKS.items() for ds in datasets if ds != "random_fresh"}
    assert len(gains) == 10
    best = min(gains, key=gains.get)
    anchor = {a["id"]: a for a in _load(INPUTS / "register_anchors.json")["anchors"]}["macro:DTGridMappoPct"]
    assert (anchor["row"], anchor["number"]) == (31, MINUS + "1.6")
    assert best == ("grid4x4", "mappo1000") and _fmt(gains[best], "s1") == anchor["number"]
    # Fig. context and Tab. status: the statuses as status_table.json transcribes them.
    words = {(w["hypothesis"], w["part"]): w["quote"] for w in _load(INPUTS / "status_table.json")["status_words"]}
    assert words[("H4", "")].startswith("Refuted")
    assert "registered and not computed" in words[("H1", "first clause")]
    assert words[("H2", "")] == "Withdrawn (A25(a)), not tested"
    h3 = [q for (h, _), q in words.items() if h == "H3"]
    assert any("confirmed" in q for q in h3) and any("confirmed" not in q for q in h3)
    assert not [q for (h, _), q in words.items() if h in ("H1", "H2", "H4") and "confirmed" in q]
    printed = {(r["hypothesis"], s["part"]): s["word"] for r in _load(GEN / "data" / "tab_status.json")["rows"]
               for s in r["status"]}
    assert printed[("H4", "")] == "Refuted" and printed[("H2", "")] == "Withdrawn (A25(a)), not tested"
    assert printed[("H1", "first clause")] == "registered and not computed"
    # Tab. spatial attention: the trivial reading was chosen; DT and DT with spatial attention level off MAPPO.
    sentences = _load(DATA / "p5_2_spatial_footprint.json")["paper_sentences"]
    assert sentences["TRIVIAL"]["chosen"] is True and sentences["NON-TRIVIAL"]["chosen"] is False
    for ds in ("fixedtime", "maxpressure"):
        q1, q3 = P81[f"p1.grid4x4.{ds}.dt_nomix.creation"], P81[f"p3.dt_spatial.grid4x4.{ds}.creation"]
        dt = float(q1["working"]["controller_level"]) + float(q1["final"]["point"])
        spatial = float(q3["working"]["controller_level"]) + float(q3["final"]["point"])
        assert abs(spatial - dt) < 1.0, ds
    # Tab. transfer: every interval of the transferred DT below zero against fixed-time (both networks, both pairs)
    # and against MaxPressure on the single intersection (both pairs).
    elements = _all_elements()
    tab = _load(GEN / "data" / "tab_transfer.json")
    rows = {(r["subject"], r["comparison"]): r["cells"] for r in tab["rows"]}
    wanted = [("hz1x1_transferred", "fixedtime"), ("grid4x4_transferred", "fixedtime"),
              ("hz1x1_transferred", "maxpressure")]
    for key in wanted:
        assert set(rows[key]) == {"registered", "mp1to1_ftkcf"}, key
        for pair, cell in rows[key].items():
            assert _resolve(elements[cell["high"]]) < 0 and _resolve(elements[cell["low"]]) < 0, (key, pair)
    # The data layer recorded the same checks, each holding.
    record = _load(GEN / "data" / "conclusions.json")
    checks = record["checks"]
    per_object = {}
    for c in checks:
        per_object[c["object"]] = per_object.get(c["object"], 0) + 1
    # A.4 lists 2 + 2 + 1 + 2 + 5 + 2 = 14 checks (corrected after the red run, which asserted 15: see the packet).
    assert per_object == {"fig_networks": 2, "tab_results": 2, "fig_context": 1, "tab_spatial_attention": 2,
                          "tab_status": 5, "tab_transfer": 2}
    assert all(c["holds"] is True and c["read"] for c in checks)


def test_conclusions_json_carries_the_date_the_sentences_and_each_slot_rule():
    doc = _load(INPUTS / "conclusions.json")
    assert doc["format_version"] == "m4-conclusions/1.0"
    assert doc["accepted"] == "2026-12-18"
    assert set(doc["objects"]) == set(SENTENCES)
    for name, entry in doc["objects"].items():
        assert entry["accepted"] == SENTENCES[name], name
        assert set(re.findall(r"\{(\w+)\}", entry["with_slots"])) == set(entry["slots"]), name
        for slot, spec in entry["slots"].items():
            assert spec["rule"].strip() and spec["element"], (name, slot)
    assert "source" not in doc
    record = _load(GEN / "data" / "conclusions.json")
    assert record["accepted"] == "2026-12-18"
    assert {k: v["printed"] for k, v in record["sentences"].items()} == SENTENCES


def test_appendix_captions_keep_the_two_line_placeholder():
    captions = _load(GEN / "data" / "captions.json")["captions"]
    appendix = {name: entry for name, entry in captions.items() if not entry["main"]}
    assert len(appendix) == 7
    for name, entry in appendix.items():
        caption = _caption((GEN / entry["file"]).read_text(encoding="utf-8"))
        assert caption.startswith(PLACEHOLDER) and entry["opening"] == "placeholder", name
        assert "sentence" not in entry, name


# ---- B: the caption fixes -----------------------------------------------------------------------------------------

def test_new_caption_strings_read_word_for_word():
    text = {name: _technical(rel) for name, rel in MAIN.items()}
    assert "†: faster than Policy, 95 % final interval excluding zero (Tab. N)." in text["tab_results"]
    assert "Where two methods are bold, five seeds cannot separate them, so neither won clearly." in text["tab_results"]
    assert "per-intersection %BC, IQL without target dropout, equal exposure." in text["tab_results"]
    assert text["tab_transfer"].startswith(
        "Transfer to SUMO: DT minus each reference controller (s) and the normalised score ρ (0: fixed-time plan, "
        "1: MaxPressure), per pair of reference controllers. ")
    assert "2,983 vehicles in one recorded hour (single intersection: 2,021)." in text["fig_networks"]
    assert ("Bottom: the single intersection and one Hangzhou 4×4 intersection at one scale, the 8 phases, and in "
            "blue every movement the picked phase permits.") in text["fig_networks"]
    assert "%BC: BC on the best tenth of episodes by return;" in text["fig_overview"]
    assert "spread over seeds (SD): 30.66 s with, 0.12 s without spatial attention." in text["tab_spatial_attention"]
    assert "—: not run on this network." in text["tab_status"]
    # The numbers of the new strings are elements, never typed (common rule 1).
    elements = _all_elements()
    rho = {eid: elements[eid] for eid in ("design.rho_fixedtime", "design.rho_maxpressure")}
    assert [e["shown"] for e in rho.values()] == ["0", "1"]
    assert all(e["rule"] == "quote" and e["file"] == "PREREGISTRATION.md"
               and e["quote"] == "fixed-time = 0, MaxPressure = 1" for e in rho.values())
    assert elements["design.episode_hour_words"]["shown"] == "one recorded hour"
    assert elements["design.interval_level"]["shown"] == "95"
    # Tab. mixed dataset shows no dagger, so its caption has no dagger legend; the differences table's caption stays.
    mixed = (GEN / "tables" / "appendix_tab_mixed_dataset.tex").read_text(encoding="utf-8")
    assert "dagger" not in mixed.replace("\\ddagger", "")
    assert "†" not in _technical("tables/appendix_tab_mixed_dataset.tex")
    assert _technical("tables/appendix_tab_policy_differences.tex") == POLICY_DIFFERENCES_R2


def test_technical_parts_have_at_most_56_words_in_tab_results_and_50_elsewhere():
    doc = _load(GEN / "data" / "captions.json")
    assert doc["limit_main"] == 50 and doc["limit_tab_results"] == 56
    for name, entry in doc["captions"].items():
        words = len(entry["text"].split(" "))
        assert entry["words"] == words, name
        assert words <= (56 if name == "tab_results" else 50), (name, words)
    words = {name: doc["captions"][name]["words"] for name in ("tab_results", "tab_transfer", "fig_networks",
                                                               "tab_spatial_attention", "tab_status")}
    assert words == {"tab_results": 56, "tab_transfer": 49, "fig_networks": 49, "tab_spatial_attention": 49,
                     "tab_status": 37}


def test_fig_overview_technical_part_does_not_repeat_the_comparison():
    text = _technical(MAIN["fig_overview"])
    assert "is compared with" not in text and "Behaviour policies of" not in text
    assert text == ABBREVIATIONS


# ---- C: the note of Fig. networks ---------------------------------------------------------------------------------

def test_fig_networks_note_is_two_strings_that_join_to_round_2s_note():
    fig = _load(GEN / "data" / "fig_networks.json")
    first, second = fig["text"]["note_right_1"], fig["text"]["note_right_2"]
    assert (first, second) == ("Hangzhou 4×4: a right turn, from its own lane,", "is permitted in every phase.")
    assert f"{first} {second}" == NOTE
    assert first in fig["strings"] and second in fig["strings"] and NOTE not in fig["strings"]


# ---- D: Tab. status -----------------------------------------------------------------------------------------------

def test_tab_status_h4_and_the_budget_test_stand_in_the_single_intersection_column():
    tex = (GEN / "tables" / "tab_status.tex").read_text(encoding="utf-8")
    body = tex.split("\\midrule", 1)[1].split("\\bottomrule", 1)[0]
    rows = [line.rstrip().removesuffix("\\tabularnewline").split(" & ") for line in body.strip().split("\n")
            if line.strip()]
    by_label = {}
    for cells in rows:
        by_label.setdefault(cells[0].strip(), []).append([c.strip() for c in cells])
    (h4,), (budget,) = by_label["H4"], by_label["Budget test"]
    assert h4[2:] == ["\\raggedright refuted", "\\raggedright ---"]
    assert budget[2].startswith("\\raggedright registered test;") and budget[3] == "\\raggedright ---"
    for label in ("H1", "H2", "DataLight's"):
        assert len(by_label[label][0]) == 3 and by_label[label][0][2].startswith("\\multicolumn{2}"), label
    h1_second = rows[1]
    assert h1_second[0].strip() == "" and h1_second[2].strip().startswith("\\multicolumn{2}")
    scope = {(r["hypothesis"], r["text"][:12]): r["scope"] for r in _load(GEN / "data" / "tab_status.json")["rows"]}
    assert {h: s for (h, _), s in scope.items() if h in ("H4", "budget")} == {"H4": "single intersection",
                                                                               "budget": "single intersection"}
    assert {s for (h, _), s in scope.items() if h in ("H1", "H2", "DataLight")} == {"both networks"}
    assert {s for (h, _), s in scope.items() if h == "H3"} == {"per network"}


# ---- the check and the measurement --------------------------------------------------------------------------------

def test_the_sentence_numbers_take_their_class_in_the_number_check():
    check = _load(GEN / "numbers_check.json")
    entries = {e["id"]: e for e in check["entries"]}
    rows = entries["conclusions.tab_results.rows"]
    assert (rows["class"], rows["register_row"], rows["register_number"]) == ("agrees", 5, "13")
    assert "On all 13 tiers collected by one controller" in rows["quote"]
    for eid in ("conclusions.tab_results.dt_alone_bold", "conclusions.tab_spatial_attention.other_rows",
                "conclusions.tab_status.registered_hypotheses", "design.rho_fixedtime", "design.rho_maxpressure",
                "fig_networks.hz4x4.signalised", "fig_networks.panel.single.picks"):
        entry = entries[eid]
        assert entry["class"] == "not stated by the register", eid
        assert entry["record"] and entry["pointer_or_rule"], eid
    assert "design.behaviour_kinds_word" not in entries
    assert sorted(r["kind"] for r in check["reversals"]) == ["k20_minus_k1", "k20_minus_k2"]
    assert check["summary"]["disagrees"] == 0 and check["summary"]["unclassified"] == 0


def test_measurement_reports_the_sentence_lines_and_the_note_gap():
    heights = _load(GEN / "measure" / "heights.json")
    for name in MAIN:
        entry = heights["objects"][name]
        assert entry["sentence_lines"] in (1, 2), name
        assert entry["technical_lines"] >= 1, name
        shared = entry["sentence_lines"] + entry["technical_lines"] - entry["caption_lines"]
        assert shared in (0, 1), name
    assert heights["objects"]["fig_networks"]["natural_height_in"] > 0
    note = heights["fig_networks_note"]
    assert note["gap_to_hz4x4_in"] > 0 and note["gap_to_icons_in"] > 0
    assert note["dpi"] == 300 and note["gap_to_hz4x4_px"] == round(note["gap_to_hz4x4_in"] * 300, 1)
