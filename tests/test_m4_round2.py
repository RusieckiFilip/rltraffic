"""M4 round 2: the seven rows' leader separation, the appendix table of differences from the policy, the plain mean of
an arm's rows, short captions, the bottom panel of Fig. networks, Tab. status's two status columns and the double
dagger of Tab. results, each checked by a route independent of the generator (the CI layer).

Format: reads ``manuscript/generated/`` (format ``m4-objects/1.0``; the exploratory file
``m4-leader-separation-exploratory/1.0``), the committed records under ``docs/data`` and the scenario files. Imports the
driver ``manuscript/objects/m4_separation.py`` (which imports ``offline.final_statistic``) for the reproduction test
only, and loads ``envs/phase_control.py`` as one file for its constant. Never imports matplotlib, never runs TeX, never
reads ``paper/``, ``output/``, the corpus or git history.

Alignment convention: a difference is left minus right on the creation clock (``att_engine``, counted from the
scheduled departure). The bootstrap indices follow the rule the p8_1 plan documents: the shared draw columns from
``SeedSequence(seed, spawn_key=(0,))``, each seed group's slots from ``SeedSequence(seed, spawn_key=(1, k))`` with ``k``
the first eight bytes of sha256(group), big-endian; a replicate's mean is over its 5 x 100 values, its IQM the mean of
the middle 250 of them sorted; an interval is the ceil(0.025 B)-th and ceil(0.975 B)-th sorted replicate value.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

from tests.test_m4_generated import _all_elements, _fmt, _panel_facts, _pointer, _reader_visible_strings, _record

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "manuscript" / "generated"
DATA = ROOT / "docs" / "data"
DRIVER = ROOT / "manuscript" / "objects" / "m4_separation.py"

LABEL = "exploratory, added after the results, changing no registered verdict"
SEEDS = (101, 202, 303, 404, 505)
FIRST_DRAW, N_DRAWS = 1000, 100
PRIMARY, CHECK, B = 20261128, 20261129, 10_000
REPRODUCED = ("p5.row1.hz1x1.fixedtime.creation", "p4.row12.dt_minus_bc_m.creation",
              "p5.row23.hz4x4.mappo1000.creation")
# Plan 6.2: per row, the left and the right method of the difference and their record keys (all in p9_1 records).
SEVEN = {
    ("hz1x1", "random_fresh"): ("IQL", "p9_1:hz1x1:iql@random_fresh", "%BC", "p9_1:hz1x1:bc_top10@random_fresh"),
    ("hz1x1", "maxpressure"): ("IQL", "p4_6:iql@maxpressure", "%BC", "p4_6:bc_top10@maxpressure"),
    ("hz1x1", "mappo500"): ("%BC", "p4_6:bc_top10@mappo500", "IQL", "p4_6:iql@mappo500"),
    ("hz1x1", "mappo1000"): ("%BC", "p4_4:bc_top10", "IQL", "p4_4:iql"),
    ("grid4x4", "random_fresh"): ("DT", "p9_1:grid4x4:dt_nomix@random_fresh", "%BC",
                                  "p9_1:grid4x4:bc_top10_perix_m@random_fresh"),
    ("grid4x4", "fixedtime"): ("DT", "p5_2:dt_nomix@fixedtime", "IQL", "p9_1:grid4x4:iql_m@fixedtime"),
    ("grid4x4", "maxpressure"): ("DT", "p5_2:dt_nomix@maxpressure", "BC", "p9_1:grid4x4:bc_m@maxpressure"),
}
NETWORKS = {
    "hz1x1": ("random_fresh", "fixedtime", "maxpressure", "mappo500", "mappo1000"),
    "grid4x4": ("random_fresh", "fixedtime", "maxpressure", "mappo1000"),
    "hz4x4": ("random_fresh", "fixedtime", "maxpressure", "mappo1000"),
}
METHOD_KEYS = {
    "hz1x1": {"DT": "dt", "BC": "bc", "%BC": "bc_top10", "IQL": "iql"},
    "grid4x4": {"DT": "dt_nomix", "BC": "bc_m", "%BC": "bc_top10_perix_m", "IQL": "iql_m"},
    "hz4x4": {"DT": "dt_nomix", "BC": "bc_m", "%BC": "bc_top10_perix_m", "IQL": "iql_m"},
}
MAIN = {"tab_results": "tables/tab_results.tex", "tab_status": "tables/tab_status.tex",
        "tab_spatial_attention": "tables/tab_spatial_attention.tex", "tab_transfer": "tables/tab_transfer.tex",
        "fig_overview": "figures/fig_overview.tex", "fig_networks": "figures/fig_networks.tex",
        "fig_context": "figures/fig_context.tex"}
PLACEHOLDER = (r"\textit{[Conclusion sentence: written by the paper master with the author.]}"
               r"\dotfill\mbox{}\newline\mbox{}\dotfill\mbox{}\newline")
# Round 3 (B.4): %BC's expansion gains "by return".
ABBREVIATIONS = ("DT: Decision Transformer; BC: behaviour cloning; %BC: BC on the best tenth of episodes by return; "
                 "IQL: implicit Q-learning; MAPPO: multi-agent proximal policy optimisation.")
# Round 3 (B.1): the author's one exception; every other caption keeps 50 words.
LIMITS = {"tab_results": 56}
EXPANSIONS = ("Decision Transformer", "behaviour cloning", "Q-learning", "proximal policy")
MINUS = "\u2212"


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


P81 = {q["qid"]: q for q in _load(DATA / "p8_1_final_statistic.json")["quantities"]}


def _shown() -> dict[str, str]:
    return {eid: e["shown"] for eid, e in _all_elements().items()}


# ---- LaTeX to the text a reader sees ------------------------------------------------------------------------------

def _caption(tex: str) -> str:
    """The argument of the one \\caption{...} of a float, by brace matching."""
    start = tex.index("\\caption{") + len("\\caption{")
    depth, i = 1, start
    while depth:
        depth += {"{": 1, "}": -1}.get(tex[i], 0) if tex[i - 1] != "\\" else 0
        i += 1
    return tex[start:i - 1]


SYMBOLS = {"\\times": "\u00d7", "\\ddagger": "\u2021", "\\dagger": "\u2020", "\\rho": "\u03c1", "\\ast": "\u2217",
           "\\downarrow": "\u2193", "\\rightarrow": "\u2192", "\\ldots": "\u2026"}


def _plain(tex: str) -> str:
    """LaTeX removed: spacing commands become spaces, symbols their characters, a reference "N", every other command
    and every brace, dollar and superscript mark disappears."""
    s = re.sub(r"\\(ref|label)\{[^}]*\}", lambda m: "N" if m.group(1) == "ref" else "", tex)
    # Round 3 (D): the em dash "---" is read before the en dash "--".
    s = (s.replace("\\,", " ").replace("~", " ").replace("\\ ", " ").replace("\\%", "%").replace("---", "\u2014")
         .replace("--", "\u2013"))
    for command, char in sorted(SYMBOLS.items(), key=lambda kv: -len(kv[0])):
        s = s.replace(command, char)
    s = re.sub(r"\\[A-Za-z]+\*?", "", s)
    s = s.replace("{", "").replace("}", "").replace("$", "").replace("^", "")
    return re.sub(r"\s+", " ", s).strip()


def _technical(rel: str) -> str:
    """The technical part as a reader sees it: after the sentence of a main caption (round 3, A.1; the sentence as
    ``captions.json`` gives it, which the round-3 tests pin word for word), after the placeholder of an appendix
    caption (A.7)."""
    caption = _caption((GEN / rel).read_text(encoding="utf-8"))
    main = [name for name, path in MAIN.items() if path == rel]
    if main:
        sentence = _load(GEN / "data" / "captions.json")["captions"][main[0]]["sentence"]
        plain = _plain(caption)
        assert plain.startswith(sentence + " "), rel
        return plain[len(sentence) + 1:]
    assert caption.startswith(PLACEHOLDER), rel
    return _plain(caption[len(PLACEHOLDER):])


def _all_caption_files() -> list[str]:
    out = []
    for path in sorted(list((GEN / "tables").glob("*.tex")) + list((GEN / "figures").glob("*.tex"))):
        if "\\caption{" in path.read_text(encoding="utf-8"):
            out.append(path.relative_to(GEN).as_posix())
    return out


# ---- A: the seven rows --------------------------------------------------------------------------------------------

def _driver():
    spec = importlib.util.spec_from_file_location("_m4_separation_under_test", DRIVER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


def test_driver_reproduces_the_three_record_quantities_to_the_last_digit():
    sep = _driver()
    assert tuple(sep.REPRODUCED) == REPRODUCED
    store = sep.record_store(DATA)
    primary, check = sep.replicate_indices()
    declared = sep.declared()
    for qid in REPRODUCED:
        final, intervals = sep.evaluate_both(declared[qid], store, primary, check)
        assert final == P81[qid]["final"], qid
        assert intervals == P81[qid]["check_seed_intervals"], qid


_P9_1 = {path.name: _load(path) for path in sorted(DATA.glob("p9_1_*.json"))}


def _arm_grid(arm: dict) -> np.ndarray:
    """(5 seeds, 100 draws) of the arm's field, from the raw records of every p9_1 file holding its key."""
    holders = [name for name, doc in _P9_1.items() if arm["key"] in doc.get("records", {})]
    assert holders == sorted(arm["files"]), (arm["key"], holders, arm["files"])
    rows = _P9_1[holders[0]]["records"][arm["key"]]
    assert all(_P9_1[other]["records"][arm["key"]] == rows for other in holders[1:])
    grid = np.full((len(SEEDS), N_DRAWS), np.nan)
    for row in rows:
        j, k = SEEDS.index(row["seed"]), row["draw_id"] - FIRST_DRAW
        assert math.isnan(grid[j, k]), (arm["key"], row["seed"], row["draw_id"])
        grid[j, k] = float(row[arm["field"]])
    assert not np.isnan(grid).any() and len(rows) == len(SEEDS) * N_DRAWS
    return grid


def _draw_columns(seed: int) -> np.ndarray:
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0,))).integers(0, N_DRAWS, size=(B, N_DRAWS))


def _seed_slots(seed: int, group: str) -> np.ndarray:
    key = int.from_bytes(hashlib.sha256(group.encode("utf-8")).digest()[:8], "big")
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1, key))).integers(0, len(SEEDS),
                                                                                           size=(B, len(SEEDS)))


def _interval(values: np.ndarray) -> list[float]:
    ordered = np.sort(values)
    return [float(ordered[math.ceil(B * 25 / 1000) - 1]), float(ordered[math.ceil(B * 975 / 1000) - 1])]


def _iqm(values: np.ndarray) -> np.ndarray:
    ordered = np.sort(values.reshape(values.shape[0], -1), axis=1)
    n = ordered.shape[1]
    return ordered[:, n // 4: n - n // 4].mean(axis=1)


def _excludes_zero(ci) -> bool:
    return ci[0] > 0 or ci[1] < 0


def test_seven_rows_recomputed_by_a_second_route_from_the_raw_rows():
    doc = _load(GEN / "data" / "leader_separation_exploratory.json")
    rows = {(r["network"], r["dataset"]): r for r in doc["rows"]}
    assert set(rows) == set(SEVEN)
    columns = {PRIMARY: _draw_columns(PRIMARY), CHECK: _draw_columns(CHECK)}
    for key, (left, left_key, right, right_key) in SEVEN.items():
        row = rows[key]
        assert (row["left"], row["right"]) == (left, right), key
        arms = row["arms"]
        assert [(a["coefficient"], a["source"], a["key"], a["field"], a["clock"]) for a in arms] == [
            (1, "p9_1", left_key, "att_engine", "creation"), (-1, "p9_1", right_key, "att_engine", "creation")]
        grids = [_arm_grid(a) for a in arms]
        assert [a["group"] for a in arms] == [f"p9_1:{left_key}", f"p9_1:{right_key}"]
        point = float(grids[0].mean() - grids[1].mean())
        iqm_point = float(_iqm(grids[0][None])[0] - _iqm(grids[1][None])[0])
        assert math.isclose(row["final"]["point"], point, abs_tol=1e-9), key
        assert math.isclose(row["final"]["iqm"]["point"], iqm_point, abs_tol=1e-9), key
        readings = {}
        for seed in (PRIMARY, CHECK):
            means, iqms = [], []
            for arm, grid in zip(arms, grids):
                slots = _seed_slots(seed, arm["group"])
                replicates = grid[slots[:, :, None], columns[seed][:, None, :]]
                means.append(replicates.mean(axis=(1, 2)))
                iqms.append(_iqm(replicates))
            ci, ci_iqm = _interval(means[0] - means[1]), _interval(iqms[0] - iqms[1])
            if seed == PRIMARY:
                stored, stored_iqm = row["final"]["ci95"], row["final"]["iqm"]["ci95"]
            else:
                stored, stored_iqm = row["check_seed_intervals"]["ci95"], row["check_seed_intervals"]["iqm.ci95"]
            assert all(math.isclose(a, b, abs_tol=1e-9) for a, b in zip(ci, stored)), (key, seed, ci, stored)
            assert all(math.isclose(a, b, abs_tol=1e-9) for a, b in zip(ci_iqm, stored_iqm)), (key, seed)
            readings[seed] = "separated" if _excludes_zero(ci) and _excludes_zero(ci_iqm) else "not separated"
        assert row["separation"] == readings[PRIMARY], key
        assert row["separation_check_seed"] == readings[CHECK], key
        assert row["check_seed_reads_the_same"] is (readings[PRIMARY] == readings[CHECK])


def test_exploratory_file_label_method_inputs_and_reproductions():
    doc = _load(GEN / "data" / "leader_separation_exploratory.json")
    assert doc["format_version"] == "m4-leader-separation-exploratory/1.0"
    assert doc["label"] == LABEL
    method = doc["method"]
    assert (method["primary_seed"], method["check_seed"], method["n_replicates"]) == (PRIMARY, CHECK, B)
    assert method["draws"] == [FIRST_DRAW, FIRST_DRAW + N_DRAWS - 1] and method["seeds"] == list(SEEDS)
    assert (method["plan"], method["plan_tag"], method["module"]) == (
        "docs/plans/p8.1.md", "p8.1-plan-a1", "offline/final_statistic.py")
    assert method["module_sha256"] == hashlib.sha256((ROOT / method["module"]).read_bytes()).hexdigest()
    for name, digest in doc["inputs"].items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest, name
    named = {f for r in doc["rows"] for a in r["arms"] for f in a["files"]}
    assert named and named <= set(doc["inputs"])
    assert [r["qid"] for r in doc["reproduced"]] == list(REPRODUCED)
    assert all(r["final_equal"] is True and r["check_seed_intervals_equal"] is True for r in doc["reproduced"])
    for row in doc["rows"]:
        assert row["part"] == 5 and row["kind"] == "difference" and row["clock"] == "creation"
        assert row["label"] == LABEL


def test_tab_results_rows_carry_no_question_mark_and_no_draft_mark():
    tab = _load(GEN / "data" / "tab_results.json")
    assert all("draft_mark" not in row for row in tab["rows"])
    tex = (GEN / "tables" / "tab_results.tex").read_text(encoding="utf-8")
    assert "?" not in tex
    separation = _load(GEN / "data" / "leader_separation.json")
    assert "pending" not in json.dumps(separation)


# ---- B: the appendix table of the differences from the policy ------------------------------------------------------

def test_policy_differences_are_part_1_percentages_at_the_register_rounding():
    doc = _load(GEN / "data" / "appendix_tab_policy_differences.json")
    shown = _shown()
    cells = {(c["network"], c["dataset"], c["method"], c["clock"]): c for c in doc["cells"]}
    expected = {(net, ds, m, clock) for net, datasets in NETWORKS.items() for ds in datasets for m in METHOD_KEYS[net]
                for clock in (("creation", "entry") if net == "hz4x4" else ("creation",))}
    assert set(cells) == expected and len(cells) == 68
    tex = (GEN / "tables" / "appendix_tab_policy_differences.tex").read_text(encoding="utf-8")
    printed = 0
    for (net, ds, m, clock), cell in cells.items():
        final = P81[f"p1.{net}.{ds}.{METHOD_KEYS[net][m]}.{clock}"]["final"]
        for stat, block in (("mean", final["pct"]), ("iqm", final["iqm_pct"])):
            want = [_fmt(block["point"], "s1"), _fmt(block["ci95"][0], "s1"), _fmt(block["ci95"][1], "s1")]
            assert [shown[cell[stat][k]] for k in ("point", "low", "high")] == want, (net, ds, m, clock, stat)
            printed += 3
    assert printed == 408
    assert "\\label{tab:policy-differences}" in tex
    results = (GEN / "tables" / "tab_results.tex").read_text(encoding="utf-8")
    assert "\\ref{tab:policy-differences}" in _caption(results)


# ---- C: the plain mean of an arm's rows ---------------------------------------------------------------------------

def _arm_rows(arm: dict) -> list[dict]:
    raw = _pointer(_record(arm["file"]), arm["pointer"])
    select = arm.get("select") or {}
    if isinstance(raw, dict):
        return [raw[d][select["anchor"]] for d in sorted(raw)]
    return [r for r in raw if all(r.get(k) == v for k, v in select.items())]


def test_self_check_holds_for_every_touched_arm_from_the_raw_rows():
    check = _load(GEN / "data" / "appendix_self_check.json")
    assert check["tolerance_s"] == 1e-9
    arms = check["arms"]
    means = {}
    for aid, arm in arms.items():
        rows = _arm_rows(arm)
        assert len(rows) == arm["n"], aid
        means[aid] = float(np.mean(np.asarray([float(r[arm["field"]]) for r in rows], dtype=np.float64)))
        assert math.isclose(means[aid], arm["mean"], abs_tol=1e-9), aid
    assert check["checks"]
    for item in check["checks"]:
        computed = sum(t["coef"] * means[t["arm"]] for t in item["terms"])
        target = sum(p["coef"] * float(_pointer(_record(item["against"]["file"]), p["pointer"]))
                     for p in item["against"]["pointers"])
        assert abs(computed - target) <= 1e-9, item
        assert item["holds"] is True
    assert {t["arm"] for item in check["checks"] for t in item["terms"]} == set(arms)
    reduced = [e for e in _all_elements().values() if e["rule"] == "arm_mean"]
    assert len(reduced) >= 39 * 2 + 2
    for element in reduced:
        hits = [aid for aid, arm in arms.items() if (arm["file"], arm["pointer"], arm.get("select")) == (
            element["file"], element["pointer"], element.get("select"))]
        assert len(hits) == 1, element["id"]


def test_the_appendix_gaps_left_are_the_two_without_any_record():
    gaps = _load(GEN / "data" / "appendix_gaps.json")["gaps"]
    assert {g["object"] for g in gaps} == {"appendix_tab_iql_targets", "appendix_list_kept_intersections"}
    assert len(gaps) == 2


# ---- D: short captions --------------------------------------------------------------------------------------------

def test_every_caption_opens_with_its_sentence_or_the_two_line_placeholder():
    """Round 3 (A.1, A.7): a main caption opens with its sentence and holds no placeholder; an appendix caption still
    opens with the two-line placeholder."""
    files = _all_caption_files()
    assert set(MAIN.values()) <= set(files) and len(files) >= 14
    sentences = {c["file"]: c.get("sentence") for c in _load(GEN / "data" / "captions.json")["captions"].values()}
    for rel in files:
        caption = _caption((GEN / rel).read_text(encoding="utf-8"))
        if rel in MAIN.values():
            assert "[Conclusion sentence" not in caption, rel
            assert sentences[rel] and _plain(caption).startswith(sentences[rel] + " "), rel
        else:
            assert caption.startswith(PLACEHOLDER), rel
            assert caption.count("[Conclusion sentence") == 1, rel


def test_main_captions_keep_their_word_limit_after_the_sentence():
    """Round 3 (A.6, B.1): the technical part, counted after the sentence, has at most 56 words in Tab. results and
    at most 50 in every other main caption."""
    counts = _load(GEN / "data" / "captions.json")["captions"]
    for name, rel in MAIN.items():
        words = _technical(rel).split(" ")
        assert len(words) <= LIMITS.get(name, 50), (name, len(words))
        assert counts[name]["words"] == len(words), name
        assert "DRAFT" not in _technical(rel), name


def test_abbreviations_are_spelt_out_once_in_fig_overview_only():
    assert ABBREVIATIONS in _technical(MAIN["fig_overview"])
    for rel in _all_caption_files():
        if rel == MAIN["fig_overview"]:
            continue
        text = _technical(rel)
        assert not [p for p in EXPANSIONS if p in text], rel


def test_no_caption_describes_the_interval_method_or_carries_a_note_for_us():
    banned = ("also over the", "bootstrap", "replicates", "black and white", "not in the table", "registered:",
              "chosen", "draft.", "draft (appendix)")
    for rel in _all_caption_files():
        text = _technical(rel).lower()
        assert not [b for b in banned if b in text], rel
        if "draft" in text:
            assert "gap" in text, rel


def test_no_record_key_or_file_name_in_any_reader_visible_string():
    keys = {"hangzhou_4x4", ".json", "p8_1", "att_env", "e_sumo", "n_never_entered", "never_entered"}
    for q in P81.values():
        keys.add(q["qid"])
        for arm in q["arms"]:
            keys.add(arm["key"])
            keys.update(f.removesuffix(".json") for f in arm["files"])
    keys |= {k for net in METHOD_KEYS.values() for k in net.values() if "_" in k}
    keys |= {"random_fresh", "fixedtime", "maxpressure", "mappo500", "mappo1000", "hz1x1", "grid4x4", "hz4x4"}
    strings = _reader_visible_strings()
    hits = [(name, key) for name, text in strings for key in keys if key in text.replace("\\_", "_")]
    assert hits == []


def test_tab_transfer_footnote_line_comes_from_the_records():
    arms = _record("docs/data/p7_3c_grid4x4.json")["arms"]
    ft, scratch = arms["ft_k100"], arms["scratch_k100"]
    line = (f"Fine-tuned on {_fmt(ft['k'], 'i')} SUMO episodes (Grid 4\u00d74): \u03c1 {_fmt(ft['e_sumo']['mean'], 'f3')} "
            f"[{_fmt(ft['e_sumo']['ci95_low'], 'f3')}, {_fmt(ft['e_sumo']['ci95_high'], 'f3')}]; trained from scratch "
            f"with the same recipe: \u03c1 {_fmt(scratch['e_sumo']['mean'], 'f3')} "
            f"[{_fmt(scratch['e_sumo']['ci95_low'], 'f3')}, {_fmt(scratch['e_sumo']['ci95_high'], 'f3')}].")
    tex = (GEN / "tables" / "tab_transfer.tex").read_text(encoding="utf-8")
    after = tex.split("\\end{tabular}", 1)[1].split("\\end{table}", 1)[0]
    assert _plain(after) == line
    assert line not in _technical(MAIN["tab_transfer"])


def test_fig_context_caption_gives_k20_minus_k2_with_the_sign_reversed_and_the_ends_swapped():
    g2 = _record("docs/data/p5_3c_context_sweep.json")["confirmatory"]["family"]["G"]["2"]
    want = (f"K=20 minus K=2: {_fmt(-g2['mean'], 's2')} [{_fmt(-g2['ci95_high'], 's2')}, "
            f"{_fmt(-g2['ci95_low'], 's2')}] s (registered rule: five trained models fixed)")
    text = _technical(MAIN["fig_context"])
    assert want.replace(MINUS, "-") in text.replace("\u2212", "-").replace("$-$", "-")


def test_tab_spatial_attention_caption_keeps_the_contrast_and_the_seed_spread():
    final = P81["p4.row16.dt_spatial_minus_dt.creation"]["final"]
    text = _technical(MAIN["tab_spatial_attention"]).replace("\u2212", "-")
    contrast = f"{_fmt(final['point'], 's2')} [{_fmt(final['ci95'][0], 's2')}, {_fmt(final['ci95'][1], 's2')}] s"
    assert f"{contrast} (95 % final interval)" in text
    cells = _record("docs/data/p5_2_statements.json")["cells"]

    def spread(cell: str) -> str:
        raw = cells[cell]["att_engine"]["per_seed_means"]
        values = list(raw.values()) if isinstance(raw, dict) else raw
        return _fmt(float(np.std(np.asarray(values, dtype=np.float64), ddof=1)), "f2")

    # Round 3 (B.5): "with" and "without" name the two arms.
    assert (f"spread over seeds (SD): {spread('p5_1:dt_spatial@grid4x4_mappo1000')} s with, "
            f"{spread('p5_1:dt_nomix@grid4x4_mappo1000')} s without spatial attention") in text


# ---- E: the bottom panel of Fig. networks -------------------------------------------------------------------------

def _phase_control_constant() -> float:
    """envs/phase_control.py loaded as one file (it imports numpy only), never the envs package (CityFlow)."""
    spec = importlib.util.spec_from_file_location("_m4_phase_control_under_test", ROOT / "envs" / "phase_control.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module.TRANSITION_PHASE_MAX_DURATION


def test_pick_rule_constant_equals_the_simulators_transition_maximum():
    panel = _load(GEN / "data" / "fig_networks.json")["panel"]
    assert panel["transition_max_s"] == _phase_control_constant()
    for element in _all_elements().values():
        if element["rule"] == "roadnet_panel":
            assert element["transition_max_s"] == _phase_control_constant(), element["id"]


def test_fig_networks_panel_counts_against_the_roadnet_files():
    fig = _load(GEN / "data" / "fig_networks.json")
    panel, elements = fig["panel"], _all_elements()
    t = panel["transition_max_s"]
    single = _panel_facts(_record("scenarios/hangzhou_1x1_bc-tyc_18041610_1h/roadnet.json"), t)
    hz = _panel_facts(_record("scenarios/hangzhou_4x4_gudang_18041610_1h/roadnet_4X4.json"), t)
    assert (single["lanes_in"], single["movements"], single["right_turns"], single["picks"]) == (2, 8, 0, 8)
    assert (hz["lanes_in"], hz["movements"], hz["right_turns"], hz["picks"]) == (3, 12, 4, 8)
    assert single["moves"] == hz["moves"] and hz["right_in_every_phase"] is True
    for name, facts in (("single", single), ("hz4x4", hz)):
        for field in ("lanes_in", "movements", "right_turns", "picks"):
            assert elements[panel[name][field]]["value"] == facts[field], (name, field)
    assert elements[panel["others_word"]]["value"] == single["picks"] - 1
    assert panel["right_in_every_phase"]["hz4x4"] is True
    env = _record("docs/data/p4_6_declaration.json")["env_settings"]
    interval = elements[panel["decision_interval"]]
    assert interval["value"] == env["delta_time"]
    assert interval["terms"] == [{"file": "docs/data/p4_6_declaration.json", "pointer": "/env_settings/delta_time",
                                  "coef": 1}]


def test_fig_networks_panel_texts_word_for_word_from_their_elements():
    fig = _load(GEN / "data" / "fig_networks.json")
    text, panel, shown = fig["text"], fig["panel"], _shown()
    assert text["title_single"] == "The signal picks one of 8 phases"
    assert text["title_single"] == f"The signal picks one of {shown[panel['single']['picks']]} phases"
    line = ("Every {i} s the signal picks one phase (blue); the data show\n"
            "what followed that choice, not what the other {w} would do.")
    assert text["single_line"] == line.format(i="10", w="seven")
    assert text["single_line"] == line.format(i=shown[panel["decision_interval"]], w=shown[panel["others_word"]])
    # Round 3 (C): the note in two strings, the words unchanged.
    assert (text["note_right_1"], text["note_right_2"]) == ("Hangzhou 4\u00d74: a right turn, from its own lane,",
                                                            "is permitted in every phase.")
    assert "note_right" not in text
    assert (text["label_single"], text["label_single_sub"]) == ("The single intersection",
                                                                "2 lanes in per side, 8 movements")
    assert (text["label_hz4x4"], text["label_hz4x4_sub"]) == ("Each Hangzhou 4\u00d74 intersection",
                                                              "3 lanes in per side, 12 movements")
    for name, key in (("single", "label_single_sub"), ("hz4x4", "label_hz4x4_sub")):
        assert text[key] == (f"{shown[panel[name]['lanes_in']]} lanes in per side, "
                             f"{shown[panel[name]['movements']]} movements")
    strings = "\n".join(fig["strings"])
    assert "one phase is selected at each decision" not in strings and "1 intersection, recorded traffic" not in strings
    assert all(v in fig["strings"] for v in text.values())


# ---- F: Tab. status -----------------------------------------------------------------------------------------------

def test_tab_status_two_status_columns_spans_raggedright_and_h1():
    tex = (GEN / "tables" / "tab_status.tex").read_text(encoding="utf-8")
    assert "\\hyphenpenalty=10000" in tex and "\\exhyphenpenalty=10000" in tex
    body = tex.split("\\midrule", 1)[1].split("\\bottomrule", 1)[0]
    header = tex.split("\\toprule", 1)[1].split("\\midrule", 1)[0]
    assert "single intersection" in header.lower() and "Grid 4$\\times$4" in header
    rows = [line for line in body.strip().split("\n") if line.strip()]
    assert len(rows) == 9
    labels = [line.split("&", 1)[0].strip() for line in rows]
    assert labels == ["H1", "", "H2", "H3", "", "", "H4", "DataLight's", "Budget test"]
    for index, line in enumerate(rows):
        assert line.rstrip().endswith("\\tabularnewline"), line
        cells = [c.strip() for c in line.rstrip().removesuffix("\\tabularnewline").split(" & ")]
        assert cells[1].startswith("\\raggedright"), line
        if index in (3, 4, 5):  # H3's three clauses: one status per network
            assert "\\multicolumn" not in line and len(cells) == 4, line
            assert all(c.startswith("\\raggedright") for c in cells[2:]), line
        elif index in (6, 8):  # round 3 (D): H4 and the budget test ran on the single intersection only
            assert "\\multicolumn" not in line and len(cells) == 4, line
            assert cells[2].startswith("\\raggedright ") and cells[3] == "\\raggedright ---", line
        else:
            assert len(cells) == 3 and cells[2].startswith("\\multicolumn{2}"), line
            assert "\\raggedright" in cells[2], line
    assert "registered and not computed" in rows[0]
    words = {(w["hypothesis"], w["part"]): w["quote"] for w in
             _load(ROOT / "manuscript" / "inputs" / "status_table.json")["status_words"]}
    assert "registered and not computed" in words[("H1", "first clause")]


# ---- G: the double dagger of Tab. results -------------------------------------------------------------------------

def test_tab_results_double_dagger_marks_the_bold_rule_and_the_4x4_methods_not_the_cells():
    tex = (GEN / "tables" / "tab_results.tex").read_text(encoding="utf-8")
    text = _technical(MAIN["tab_results"])
    sentences = [s.strip() for s in re.split(r"(?<=\.)\s", text) if s.strip()]
    legend = [s for s in sentences if s.startswith("\u2021:")]
    assert legend == ["\u2021: added after the results."]
    four = [s for s in sentences if "per-intersection %BC" in s]
    assert len(four) == 1 and four[0].startswith("4\u00d74 networks\u2021:")
    assert all(p in four[0] for p in ("per-intersection %BC", "IQL without target dropout", "equal exposure"))
    bold = [s for s in sentences if s.startswith("Bold")]
    assert len(bold) == 1 and bold[0].startswith("Bold\u2021")
    assert "Where two methods are bold, five seeds cannot separate them, so neither won clearly." in sentences
    assert sum(s.count("\u2021") for s in sentences) == 3
    body = tex.split("\\midrule", 1)[1].split("\\bottomrule", 1)[0]
    marked = [line for line in body.split("\n") if "ddagger" in line]
    assert len(marked) == 4
    assert sum("Hangzhou" in line for line in marked) == 1
    assert sum(line.strip().startswith("\\quad random") for line in marked) == 3
