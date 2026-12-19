"""M4 round 4: the fixes after gate R4 -- Tab. results' new sentence and its change record, the pointer from H3's second
clause on Grid 4x4 to Tab. transfer, Fig. context's weights and axis label, and the street label "Xueyuan Rd" inside the
map's frame; each checked by a route independent of the generator (the CI layer).

Format: reads ``manuscript/generated/`` (format ``m4-objects/1.0``; ``measure/heights.json`` in ``m4-measure/1.0``, whose
figure-layer records -- the bands of Fig. context and the street labels' gaps -- are measured at build time, because
these tests never import matplotlib), ``manuscript/inputs/conclusions.json`` (``m4-conclusions/1.0``),
``manuscript/inputs/status_table.json`` and ``hz4x4_crossings.json`` (``m4-transcription/1.0``) and the committed records
under ``docs/data``. Never runs TeX, never reads ``paper/``, ``output/``, the corpus or git history.

Alignment convention: a difference is left minus right, counted from the scheduled departure (the creation clock,
``att_engine``); Fig. context's trend is the record's contrast over K = 1, 2, 5, 10, 20 (positive: slower with a longer
context), its weights the coefficients of the record's five K arms in the order of K. The sentences are held here as
the author accepted them on 2026-12-18, character for character.

The revised brief of 2026-12-19: the reason for "hardly" reads "clearly slower" (A.3), and the measurement document
and the previews are compiled twice, so a reference between objects of one document shows its number; the last test
reads what the measurement records of that, and finds each reference again in the committed LaTeX (``main.tex`` is
read as text: no TeX runs here).
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

from tests.test_m4_generated import _all_elements, _fmt, _resolve
from tests.test_m4_round2 import MAIN, _caption, _plain

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "manuscript" / "generated"
DATA = ROOT / "docs" / "data"
INPUTS = ROOT / "manuscript" / "inputs"
MEASURE_TEX = ROOT / "manuscript" / "measure" / "main.tex"

OLD = ("The DT was barely faster than its non-random behaviour policies, and it clearly beat the simpler methods on "
       "only 2 of the 13 datasets.")
NEW = ("The DT was hardly faster than its non-random behaviour policies, and it clearly beat the fastest simpler "
       "method on only 2 of the 13 datasets.")
# A.3 and A.4 as round 3 committed them in inputs/conclusions.json: A.4 of the brief keeps them as they are.
SLOT_RULES = {
    "dt_alone": ("conclusions.tab_results.dt_alone_bold", "the rows of Tab. results whose bold set is the DT alone"),
    "rows": ("conclusions.tab_results.rows", "the rows of Tab. results: the datasets one behaviour policy collected "
                                             "(p8_1, part 1), each one row"),
}
CHECKS = [
    "The DT alone is bold in exactly two rows.",
    "Among the ten datasets from non-random behaviour policies, the DT's largest gain over its policy (the point of "
    "final.pct of its part-1 quantity in p8_1, counted from the scheduled departure) equals the anchor "
    "macro:DTGridMappoPct (row 31) at the register's rounding.",
]
WORDS = [
    {"was": "barely", "now": "hardly", "when": "after round 3's stop",
     "because": "the DT was clearly slower than its policy on one non-random dataset and equal on three"},
    {"was": "the simpler methods", "now": "the fastest simpler method", "when": "after gate R4's remark 1",
     "because": "the bold rule separates the leader from the runner-up only"},
]
H3_GRID_CELL = "\\raggedright not computed; reported in Tab.~\\ref{tab:transfer}"
REGISTER_PHRASES = ("not computed on the grid", "reported as the inequality it is")
TREND = "p4.row8.trend.creation"
P81_FILE = "docs/data/p8_1_final_statistic.json"
KS = [1, 2, 5, 10, 20]
WEIGHTS = [-2, -1, 0, 1, 2]
MINUS = "−"


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


QUANTITIES = _load(DATA / "p8_1_final_statistic.json")["quantities"]


def _trend_arms() -> dict[int, tuple[int, int, int]]:
    """Second route: K -> (the trend quantity's index in p8_1, the arm's index, the arm's coefficient), from the raw
    record, the arm's K read from its key."""
    (i,) = [n for n, q in enumerate(QUANTITIES) if q["qid"] == TREND]
    out = {}
    for j, arm in enumerate(QUANTITIES[i]["arms"]):
        m = re.fullmatch(r"mappo1000_k(\d+)_b64", arm["key"])
        assert m, arm["key"]
        out[int(m.group(1))] = (i, j, arm["coefficient"])
    return out


def _status_rows() -> list[list[str]]:
    tex = (GEN / "tables" / "tab_status.tex").read_text(encoding="utf-8")
    body = tex.split("\\midrule", 1)[1].split("\\bottomrule", 1)[0]
    return [[c.strip() for c in line.rstrip().removesuffix("\\tabularnewline").split(" & ")]
            for line in body.strip().split("\n") if line.strip()]


# ---- A: Tab. results' sentence ------------------------------------------------------------------------------------

def test_tab_results_reader_text_starts_with_the_new_sentence_word_for_word():
    entry = _load(GEN / "data" / "captions.json")["captions"]["tab_results"]
    assert entry["sentence"] == NEW and entry["opening"] == "sentence"
    assert entry["reader_text"].startswith(NEW + " ")
    assert entry["reader_text"] == f"{NEW} {entry['text']}"
    assert entry["sentence_words"] == len(NEW.split(" ")) == 25
    assert entry["words"] == 56
    caption = _caption((GEN / "tables" / "tab_results.tex").read_text(encoding="utf-8"))
    assert _plain(caption).startswith(NEW + " ")
    for gone in ("barely", "the simpler methods"):
        assert gone not in entry["reader_text"] and gone not in caption
    record = _load(GEN / "data" / "conclusions.json")["sentences"]["tab_results"]
    assert record["accepted"] == record["printed"] == NEW
    assert {slot: s["shown"] for slot, s in record["slots"].items()} == {"dt_alone": "2", "rows": "13"}
    # A.5: still at most two lines on the measured page.
    assert _load(GEN / "measure" / "heights.json")["objects"]["tab_results"]["sentence_lines"] <= 2


def test_conclusions_json_records_the_change_its_date_and_both_reasons():
    entry = _load(INPUTS / "conclusions.json")["objects"]["tab_results"]
    assert entry["accepted"] == NEW
    assert entry["with_slots"] == NEW.replace("only 2 of the 13", "only {dt_alone} of the {rows}")
    assert {slot: (spec["element"], spec["rule"]) for slot, spec in entry["slots"].items()} == SLOT_RULES
    assert entry["checks"] == CHECKS
    (change,) = entry["changes"]
    assert change["date"] == "2026-12-18" and change["accepted_by"] == "the author"
    assert (change["was"], change["now"]) == (OLD, NEW)
    assert change["words"] == WORDS
    sentence = OLD
    for word in change["words"]:
        assert sentence.count(word["was"]) == 1, word
        sentence = sentence.replace(word["was"], word["now"])
    assert sentence == NEW
    # The other six objects carry no change record.
    others = {name: e for name, e in _load(INPUTS / "conclusions.json")["objects"].items() if name != "tab_results"}
    assert len(others) == 6 and not [name for name, e in others.items() if "changes" in e]
    # The two checks of this sentence ran and held, as in round 3.
    recorded = [c for c in _load(GEN / "data" / "conclusions.json")["checks"] if c["object"] == "tab_results"]
    assert len(recorded) == 2 and all(c["holds"] is True for c in recorded)


# ---- B: Tab. status, H3's second clause on Grid 4x4 ---------------------------------------------------------------

def test_tab_status_h3_second_clause_on_grid_points_to_tab_transfer():
    rows = _status_rows()
    labels = [r[0] for r in rows]
    h3 = labels.index("H3")
    clause2 = rows[h3 + 1]
    assert clause2[0] == "" and clause2[1] == "\\raggedright \\ldots{} is worse than the MaxPressure controller"
    assert clause2[2:] == ["\\raggedright refuted", H3_GRID_CELL]
    assert _plain(clause2[3]) == "not computed; reported in Tab. N"
    # Only that cell points anywhere: no other cell of the table carries a reference.
    assert sum("\\ref{" in c for r in rows for c in r) == 1
    assert "\\label{tab:transfer}" in (GEN / "tables" / "tab_transfer.tex").read_text(encoding="utf-8")
    statuses = {(r["hypothesis"], s["part"]): s for r in _load(GEN / "data" / "tab_status.json")["rows"]
                for s in r["status"]}
    grid = statuses[("H3", "clause 2, Grid 4x4")]
    assert grid["word"] == "not computed"
    assert grid["pointer"] == {"words": "reported in", "label": "tab:transfer"}
    assert [k for k, s in statuses.items() if "pointer" in s] == [("H3", "clause 2, Grid 4x4")]


def test_the_register_cell_still_says_not_computed_on_the_grid_and_reported_as_the_inequality_it_is():
    tr = _load(INPUTS / "status_table.json")
    (h3,) = [r for r in tr["rows"] if r["hypothesis_cell"].startswith("H3:")]
    assert all(phrase in h3["status_cell"] for phrase in REGISTER_PHRASES)
    words = {(w["hypothesis"], w["part"]): w["quote"] for w in tr["status_words"]}
    assert words[("H3", "clause 2, Grid 4x4")].startswith("not computed on the grid")
    checks = _load(GEN / "data" / "tab_status.json")["checks"]
    (check,) = [c for c in checks if "reported as the inequality it is" in c["check"]]
    assert check["holds"] is True
    assert check["read"]["status_cell"] == h3["status_cell"]
    assert check["read"]["found"] == {phrase: True for phrase in REGISTER_PHRASES}


# ---- C: Fig. context, the weights and the axis --------------------------------------------------------------------

def test_fig_context_weights_are_elements_read_from_the_trend_arms_in_k_order():
    fig = _load(GEN / "data" / "fig_context.json")
    elements = _all_elements()
    arms = _trend_arms()
    assert [e["K"] for e in fig["k_means"]] == KS and sorted(arms) == KS
    trend = fig["rows"][0]
    assert trend["key"] == "trend" and [w["K"] for w in trend["weights"]] == KS
    shown = []
    for w in trend["weights"]:
        i, j, coefficient = arms[w["K"]]
        assert w["id"] == f"fig_context.weight.k{w['K']}"
        element = elements[w["id"]]
        assert element["rule"] == "terms" and element["fmt"] == "i" and element["rows"] == [8]
        assert element["terms"] == [{"file": P81_FILE, "pointer": f"/quantities/{i}/arms/{j}/coefficient", "coef": 1}]
        assert _resolve(element) == coefficient == element["value"]
        assert element["shown"] == _fmt(coefficient, "i")
        shown.append(element["shown"])
    assert shown == [MINUS + "2", MINUS + "1", "0", "1", "2"]
    assert fig["text"]["row_trend_weights"] == "weights " + ", ".join(shown) == "weights −2, −1, 0, 1, 2"
    assert fig["text"]["row_trend_weights"] in fig["strings"]
    assert {w["id"] for w in trend["weights"]} <= {v["id"] for v in fig["values"]}
    # Round 1's unprinted weights, read from p5_3c's registered contrast, are gone: one set of weights, p8_1's.
    assert not [eid for eid in elements if re.fullmatch(r"fig_context\.weight\.\d", eid)]


def test_the_weights_times_the_k_averages_give_the_trend_point_by_a_second_route():
    arms = _trend_arms()
    coefficients = [arms[k][2] for k in KS]
    assert coefficients == WEIGHTS
    ranks = [r - (len(KS) + 1) / 2 for r in range(1, len(KS) + 1)]
    assert coefficients == ranks
    sweep = _load(DATA / "p5_3c_context_sweep.json")["per_draw_means"]
    means = []
    for k in KS:
        raw = sweep[f"mappo1000_k{k}_b64"]["att_engine"]
        means.append(float(np.mean(np.asarray(list(raw.values()) if isinstance(raw, dict) else raw,
                                              dtype=np.float64))))
    point = next(q for q in QUANTITIES if q["qid"] == TREND)["final"]["point"]
    total = sum(c * m for c, m in zip(coefficients, means))
    assert abs(total - point) <= 1e-9
    checks = _load(GEN / "data" / "fig_context.json")["checks"]
    assert len(checks) == 2 and all(c["holds"] is True for c in checks)
    ranks_check, sum_check = checks
    assert ranks_check["read"]["K"] == KS and ranks_check["read"]["coefficients"] == WEIGHTS
    assert ranks_check["read"]["centred_ranks"] == ranks
    assert sum_check["read"]["K"] == KS and sum_check["read"]["coefficients"] == WEIGHTS
    assert sum_check["read"]["k_averages"] == means
    assert sum_check["read"]["point"] == point
    assert math.isclose(sum_check["read"]["sum"], total, rel_tol=0.0, abs_tol=1e-12)
    assert sum_check["read"]["abs_difference"] <= sum_check["read"]["tolerance"] == 1e-9


def test_fig_context_axis_label_names_its_quantity_and_the_trend_label_stays():
    fig = _load(GEN / "data" / "fig_context.json")
    text = fig["text"]
    assert text["axis"] == "difference in average travel time (s)"
    assert "seconds" not in fig["strings"]
    assert text["row_trend"] == fig["rows"][0]["label"] == "Trend over K = 1, 2, 5, 10, 20"
    assert (text["left"], text["right"]) == ("← longer context faster", "longer context slower →")
    assert text["row_k20"] == fig["rows"][1]["label"] == "K = 20 minus K = 1"


def test_fig_context_bands_stay_equal_and_the_figure_height_is_recorded():
    heights = _load(GEN / "measure" / "heights.json")
    bands = heights["fig_context_bands"]
    assert bands["dpi"] == 300
    assert bands["trend_band_in"] == bands["k20_band_in"] == bands["band_in"]
    assert bands["band_in"] > bands["round3_band_in"] == 0.24
    # The two-line label keeps the padding round 3 gave the one-line label.
    assert bands["two_line_label_in"] < bands["band_in"]
    assert math.isclose(bands["band_in"] - bands["two_line_label_in"],
                        bands["round3_band_in"] - bands["one_line_label_in"], abs_tol=2e-4)
    assert bands["figure_height_in"] > bands["round3_height_in"] == 1.95
    assert heights["objects"]["fig_context"]["natural_height_in"] == round(bands["figure_height_in"], 3)


# ---- D: Fig. networks, "Xueyuan Rd" -------------------------------------------------------------------------------

def test_xueyuan_rd_alone_moves_inside_the_frame_in_fig_networks_json():
    fig = _load(GEN / "data" / "fig_networks.json")
    crossings = _load(INPUTS / "hz4x4_crossings.json")
    labels = fig["street_labels"]
    expected = ([(f"row_street_{i}", n) for i, n in enumerate(crossings["row_streets"])]
                + [(f"column_street_{j}", n) for j, n in enumerate(crossings["column_streets"])])
    assert [(e["key"], e["text"]) for e in labels] == expected
    assert all(fig["text"][e["key"]] == e["text"] for e in labels)
    placement = {e["text"]: (e["x"], e["y"], e["ha"], e["va"]) for e in labels}
    for name in crossings["row_streets"]:
        assert placement[name] == ("map left edge", "its street", "left", "bottom"), name
    for name in crossings["column_streets"][:-1]:
        assert placement[name] == ("its street", "map top edge", "left", "top"), name
    assert crossings["column_streets"][-1] == "Xueyuan Rd"
    assert placement["Xueyuan Rd"] == ("map right edge", "map top edge", "right", "top")
    moved = [e for e in labels if "moved" in e]
    assert [e["text"] for e in moved] == ["Xueyuan Rd"] and "gate R4, remark 6" in moved[0]["moved"]


def test_every_street_label_box_lies_inside_the_map_frame_as_measured():
    heights = _load(GEN / "measure" / "heights.json")
    record = heights["fig_networks_street_labels"]
    crossings = _load(INPUTS / "hz4x4_crossings.json")
    assert record["dpi"] == 300
    labels = record["labels"]
    assert sorted(labels) == sorted(crossings["row_streets"] + crossings["column_streets"])
    for name, entry in labels.items():
        assert entry["smallest_gap_in"] > 0, name
        assert entry["smallest_gap_px"] == round(entry["smallest_gap_in"] * 300, 1), name
        assert entry["smallest_gap_in"] == min(entry["gaps_in"].values()), name
        assert entry["side"] == min(entry["gaps_in"], key=entry["gaps_in"].get), name
    for name in crossings["row_streets"]:
        assert labels[name]["side"] == "left", name
    others = [labels[name]["smallest_gap_in"] for name in crossings["column_streets"][:-1]]
    assert all(labels[name]["side"] == "top" for name in crossings["column_streets"][:-1])
    xueyuan = labels["Xueyuan Rd"]
    assert record["required_in"] == max(others)
    assert xueyuan["gaps_in"]["right"] > 0 and xueyuan["smallest_gap_in"] >= max(others) - 1e-4
    assert heights["objects"]["fig_networks"]["natural_height_in"] == 5.199


# ---- the check ----------------------------------------------------------------------------------------------------

def test_the_weights_take_the_third_class_with_their_record_and_pointer():
    check = _load(GEN / "numbers_check.json")
    entries = {e["id"]: e for e in check["entries"]}
    arms = _trend_arms()
    for k, weight in zip(KS, WEIGHTS):
        i, j, _ = arms[k]
        entry = entries[f"fig_context.weight.k{k}"]
        assert entry["class"] == "not stated by the register", k
        assert entry["why"] == "from a record the Evidence column names: row 8: p8_1_final_statistic.json", k
        assert entry["record"] == [P81_FILE], k
        assert entry["pointer_or_rule"] == [f"{P81_FILE}#/quantities/{i}/arms/{j}/coefficient"], k
        assert entry["shown"] == _fmt(weight, "i") and entry["value"] == weight, k
    assert not [eid for eid in entries if re.fullmatch(r"fig_context\.weight\.\d", eid)]
    assert sorted(r["kind"] for r in check["reversals"]) == ["k20_minus_k1", "k20_minus_k2"]
    assert check["summary"]["disagrees"] == 0 and check["summary"]["unclassified"] == 0
    assert check["summary"]["agrees"] + check["summary"]["not stated by the register"] == len(check["entries"])


# ---- the revised brief of 2026-12-19: two pdflatex passes --------------------------------------------------------

def test_the_measurement_compiles_twice_and_resolves_references_inside_its_document():
    heights = _load(GEN / "measure" / "heights.json")
    assert heights["latex_passes"] == 2
    # Second route: the number each object takes on the measured pages, from the order in which main.tex sets the
    # marked copies (figures and tables counted apart), and the labels each object's committed LaTeX defines.
    order = re.findall(r"^\\input\{marked/(tables|figures)/(\w+)\}", MEASURE_TEX.read_text(encoding="utf-8"), re.M)
    assert sorted(name for _, name in order) == sorted(MAIN)
    number = {}
    for kind in ("tables", "figures"):
        for i, name in enumerate([n for k, n in order if k == kind], start=1):
            number[name] = str(i)
    tex = {name: (GEN / rel).read_text(encoding="utf-8") for name, rel in MAIN.items()}
    defined = {label: name for name, t in tex.items() for label in re.findall(r"\\label\{([^}]*)\}", t)}
    expected = [{"object": name, "label": label, "shows": number[defined[label]] if label in defined else "??"}
                for _, name in order for label in re.findall(r"\\ref\{([^}]*)\}", tex[name])]
    assert heights["references"] == expected
    shows = {(r["object"], r["label"]): r["shows"] for r in heights["references"]}
    # The brief's example: Tab. status's pointer shows Tab. transfer's number; a table outside the document stays "??".
    assert shows[("tab_status", "tab:transfer")] == number["tab_transfer"] == "4"
    assert shows[("tab_results", "tab:policy-differences")] == "??"
