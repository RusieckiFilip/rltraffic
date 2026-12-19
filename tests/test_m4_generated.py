"""M4 figures and tables: the committed text outputs against the committed records (the CI layer).

Format: reads ``manuscript/generated/`` (format ``m4-objects/1.0``) and the committed records only. It never imports
matplotlib, never runs TeX and never reads ``paper/``, ``output/``, the corpus or git history, so it runs in CI as is.

Alignment convention: every value an object shows is resolved here from the record by the JSON pointer (or the
counting rule) that ``sources.json`` names, by a route independent of the data layer, which looks quantities up by
their ids. A shown string must follow from the resolved value by the value's format code, implemented again below.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "manuscript" / "generated"
MAKE = ROOT / "manuscript" / "objects" / "make_objects.py"
INPUTS = ROOT / "manuscript" / "inputs"

DATA_ONLY_GLOBS = ("numbers.tex", "sources.json", "tables/*.tex", "figures/*.tex", "data/*.json")
OTHER_TEXT = {"numbers_check.json", "measure/heights.json"}
MAP_SHA256 = "c2b67d3e8e8443ebc151da5048f8aceab6a4fbbd2a069c04a3f90be5dad348d6"
TMLR_STY_SHA256 = "816214ff5919aa457b6b443bee52b15d9561421417b7f8a50cc84651519f0002"
ATTRIBUTION = ("Map data \u00a9 OpenStreetMap contributors, available under the Open Database License "
               "(https://www.openstreetmap.org/copyright).")
FORBIDDEN = ("learner", "learners", "demonstrator", "demonstrators", "logs", "tier", "tiers", "att_engine",
             "att_ours", "clock", "clocks", "level", "levels", "creation")
MINUS = "\u2212"


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _data_only_files(base: Path) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    for pattern in DATA_ONLY_GLOBS:
        for path in sorted(base.glob(pattern)):
            out[path.relative_to(base).as_posix()] = path.read_bytes()
    return out


def _pointer(doc, ptr: str):
    if ptr in ("", "/"):
        return doc
    for raw in ptr.lstrip("/").split("/"):
        tok = raw.replace("~1", "/").replace("~0", "~")
        doc = doc[int(tok)] if isinstance(doc, list) else doc[tok]
    return doc


_RECORDS: dict[str, object] = {}


def _record(rel: str):
    if rel not in _RECORDS:
        path = ROOT / rel
        _RECORDS[rel] = json.loads(path.read_text(encoding="utf-8")) if rel.endswith(".json") else path.read_text(
            encoding="utf-8")
    return _RECORDS[rel]


def _fmt(value: float, code: str) -> str:
    """The format codes of the data layer, implemented a second time."""
    kind, rest = code[0], code[1:]
    if kind == "i":
        n = int(round(value))
        text = f"{abs(n):,}"
        return (MINUS + text) if n < 0 else text
    if kind == "w":
        words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
        return words[int(round(value))] + rest
    if kind == "o":  # a fraction as the word for its part: 0.1 -> "tenth"
        parts = {2: "half", 3: "third", 4: "quarter", 5: "fifth", 10: "tenth"}
        n = round(1.0 / value)
        assert math.isclose(n * value, 1.0, abs_tol=1e-12), value
        return parts[n] + rest
    d = int(rest)
    text = f"{value:.{d}f}"
    if float(text) == 0.0:
        return f"{0.0:.{d}f}"
    if kind == "f":
        return text.replace("-", MINUS)
    if kind == "s":
        return ("+" + text) if value > 0 else text.replace("-", MINUS)
    raise ValueError(f"unknown format code {code!r}")


def _signalised(roadnet: dict) -> list[dict]:
    return [i for i in roadnet["intersections"] if i["roadLinks"] and not i.get("virtual", False)]


def _approach(roadnet: dict, road_id: str, centre: tuple[float, float]) -> str:
    """The compass side a road arrives from: the side of its first point seen from the intersection."""
    road = next(r for r in roadnet["roads"] if r["id"] == road_id)
    dx, dy = road["points"][0]["x"] - centre[0], road["points"][0]["y"] - centre[1]
    if abs(dx) >= abs(dy):
        return "E" if dx > 0 else "W"
    return "N" if dy > 0 else "S"


def _panel_facts(roadnet: dict, transition_max_s: float) -> dict:
    """Fig. networks' bottom panel counted from one roadnet file, a second time: the lanes of every road that ends at
    each signalised intersection, its road links, its right-turn links, the phases longer than the transition
    maximum, their straight and left movements, and whether every right-turn link is open in every such phase. Every
    signalised intersection must give the same answer."""
    answers = set()
    for inter in _signalised(roadnet):
        centre = (inter["point"]["x"], inter["point"]["y"])
        lanes = {len(r["lanes"]) for r in roadnet["roads"] if r["endIntersection"] == inter["id"]}
        links = inter["roadLinks"]
        rights = [k for k, link in enumerate(links) if link["type"] == "turn_right"]
        picks = [p for p in inter["trafficLight"]["lightphases"] if p["time"] > transition_max_s]
        moves = tuple(tuple(sorted((_approach(roadnet, links[k]["startRoad"], centre), links[k]["type"])
                                   for k in p["availableRoadLinks"] if links[k]["type"] != "turn_right"))
                      for p in picks)
        every = all(set(rights) <= set(p["availableRoadLinks"]) for p in picks)
        answers.add((tuple(sorted(lanes)), len(links), len(rights), len(picks), moves, every))
    assert len(answers) == 1
    lanes, n_links, n_rights, n_picks, moves, every = answers.pop()
    assert len(lanes) == 1
    return {"lanes_in": lanes[0], "movements": n_links, "right_turns": n_rights, "picks": n_picks,
            "others": n_picks - 1, "moves": moves, "right_in_every_phase": every}


def _resolve(element: dict) -> float:
    """The value of one element, from the committed files, by the rule the element names."""
    kind = element["rule"]
    if kind == "terms":
        return float(sum(t["coef"] * float(_pointer(_record(t["file"]), t["pointer"])) for t in element["terms"]))
    if kind == "mean":
        values = [float(v) for v in _pointer(_record(element["file"]), element["pointer"]).values()] if isinstance(
            _pointer(_record(element["file"]), element["pointer"]), dict) else [
            float(v) for v in _pointer(_record(element["file"]), element["pointer"])]
        return float(np.mean(np.asarray(values, dtype=np.float64)))
    if kind == "sd1":
        raw = _pointer(_record(element["file"]), element["pointer"])
        values = [float(v) for v in (raw.values() if isinstance(raw, dict) else raw)]
        return float(np.std(np.asarray(values, dtype=np.float64), ddof=1))
    if kind == "equal_all":
        values = {float(_pointer(_record(t["file"]), t["pointer"])) for t in element["terms"]}
        assert len(values) == 1, (element["id"], values)
        return values.pop()
    if kind == "draw_count":
        lo, hi = _pointer(_record(element["file"]), element["pointer"])
        return float(hi - lo + 1)
    if kind == "product_hours":
        prod = math.prod(float(_pointer(_record(t["file"]), t["pointer"])) for t in element["terms"])
        return prod / 3600.0
    if kind == "quote":
        text = _record(element["file"])
        assert text.count(element["quote"]) == 1, element["id"]
        nums = re.findall(r"\d[\d,]*", element["quote"])
        return float(nums[element["index"]].replace(",", ""))
    if kind == "count_datasets":
        quantities = _record(element["file"])["quantities"]
        keys = {tuple(q["qid"].split(".")[1:3]) for q in quantities if q["part"] == 1}
        keys |= {tuple(q["qid"].split(".")[2:4]) for q in quantities if q["qid"].startswith("p3.overlap.")}
        return float(len(keys))
    if kind == "count_datasets_one_policy":
        quantities = _record(element["file"])["quantities"]
        return float(len({tuple(q["qid"].split(".")[1:3]) for q in quantities if q["part"] == 1}))
    if kind == "count_kinds":
        quantities = _record(element["file"])["quantities"]
        kinds = {element["kinds"][q["qid"].split(".")[2]] for q in quantities if q["part"] == 1}
        return float(len(kinds))
    roadnet_kinds = {"count_signalised", "count_roads", "count_lanes", "count_incoming_lanes", "count_phases",
                     "count_phases_of_time", "phase_time_first", "spacing_x", "spacing_y"}
    if kind in roadnet_kinds:
        rn = _record(element["file"])
        sig = _signalised(rn)
        if kind == "count_signalised":
            return float(len(sig))
        if kind == "count_roads":
            return float(len(rn["roads"]))
        if kind == "count_lanes":
            return float(sum(len(r["lanes"]) for r in rn["roads"]))
        if kind == "count_incoming_lanes":
            ids = {i["id"] for i in sig}
            return float(sum(len(r["lanes"]) for r in rn["roads"] if r["endIntersection"] in ids))
        phases = [[p["time"] for p in i["trafficLight"]["lightphases"]] for i in sig]
        assert all(p == phases[0] for p in phases), element["id"]
        if kind == "count_phases":
            return float(len(phases[0]))
        if kind == "count_phases_of_time":
            return float(sum(1 for t in phases[0] if t == element["time"]))
        if kind == "phase_time_first":
            return float(phases[0][0])
        coords = sorted({i["point"]["x" if kind == "spacing_x" else "y"] for i in sig})
        steps = {round(b - a, 6) for a, b in zip(coords, coords[1:])}
        assert len(steps) == 1, element["id"]
        return float(steps.pop())
    if kind == "count_flow_entries":
        flow = _record(element["file"])
        assert all(v["startTime"] == v["endTime"] for v in flow), element["id"]
        return float(len(flow))
    if kind == "arm_mean":  # the third allowed reduction: the plain mean of one field over an arm's rows
        raw = _pointer(_record(element["file"]), element["pointer"])
        select = element.get("select") or {}
        if isinstance(raw, dict):  # a by-draw map of anchors: draw -> {anchor: {...}}
            rows = [raw[d][select["anchor"]] for d in sorted(raw)]
        else:
            rows = [r for r in raw if all(r.get(k) == v for k, v in select.items())]
        assert len(rows) == element["n"], element["id"]
        return float(np.mean(np.asarray([float(r[element["field"]]) for r in rows], dtype=np.float64)))
    if kind == "roadnet_panel":
        facts = _panel_facts(_record(element["file"]), element["transition_max_s"])
        return float(facts[element["field"]])
    # Round 3 (A.3): the counted numbers of the conclusion sentences.
    if kind == "count_dt_alone_bold":  # the rows of Tab. results whose bold set is the DT alone
        rows = _load(GEN / "data" / "tab_results.json")["rows"]
        alone = [[r["network"], r["dataset"]] for r in rows if r["bold"] == ["DT"]]
        assert alone == element["counted"], element["id"]
        return float(len(alone))
    if kind == "count_quantities":  # the distinct first groups of the matching p8_1 quantities, less "minus"
        quantities = _record(element["file"])["quantities"]
        groups = {m.group(1) for q in quantities if (m := re.fullmatch(element["match"], q["qid"]))}
        return float(len(groups) - element["minus"])
    if kind == "count_registered_hypotheses":  # the transcribed hypotheses whose cell opens "H<digit>:"
        rows = _record(element["file"])["rows"]
        return float(len({m.group(0) for r in rows if (m := re.match(r"H\d+(?=:)", r["hypothesis_cell"]))}))
    raise AssertionError(f"unknown rule {kind!r} for {element['id']}")


def _all_elements() -> dict[str, dict]:
    sources = _load(GEN / "sources.json")
    out: dict[str, dict] = {}
    for obj, block in sources["objects"].items():
        for eid, element in block["elements"].items():
            assert eid not in out, eid
            out[eid] = dict(element, id=eid, object=obj)
    return out


def _shown_values() -> dict[str, dict]:
    """Every shown value of every data file, by id."""
    out: dict[str, dict] = {}
    for path in sorted((GEN / "data").glob("*.json")):
        doc = _load(path)
        for value in doc.get("values", []):
            assert value["id"] not in out, value["id"]
            out[value["id"]] = dict(value, data_file=path.name)
    return out


def test_data_only_reproduces_every_text_file_byte_for_byte(tmp_path):
    out = tmp_path / "generated"
    proc = subprocess.run([sys.executable, str(MAKE), "--data-only", "--out", str(out)], cwd=str(tmp_path),
                          capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-4000:]
    fresh = _data_only_files(out)
    committed = _data_only_files(GEN)
    assert sorted(fresh) == sorted(committed)
    assert len(committed) >= 20
    differing = [name for name in committed if committed[name] != fresh[name]]
    assert differing == []
    text_suffixes = {".tex", ".json", ".txt", ".md", ".csv", ".log"}
    every_text = {p.relative_to(GEN).as_posix() for p in GEN.rglob("*") if p.is_file() and p.suffix in text_suffixes}
    assert every_text == set(committed) | OTHER_TEXT


def test_every_shown_value_resolves_to_a_committed_record_and_follows_its_format():
    elements = _all_elements()
    shown = _shown_values()
    assert set(shown) <= set(elements)
    checked = 0
    for eid, element in elements.items():
        for ref in element.get("terms", []) + ([{"file": element["file"]}] if "file" in element else []):
            assert (ROOT / ref["file"]).is_file(), (eid, ref["file"])
            assert not ref["file"].startswith(("output/", "paper/")), eid
        value = _resolve(element)
        assert math.isclose(value, element["value"], rel_tol=0.0, abs_tol=1e-9), (eid, value, element["value"])
        assert _fmt(value, element["fmt"]) == element["shown"], (eid, value, element["fmt"], element["shown"])
        if eid in shown:
            assert shown[eid]["shown"] == element["shown"], eid
        checked += 1
    assert checked == len(elements) and checked >= 150


def test_sources_record_the_sha256_of_every_file_they_name():
    sources = _load(GEN / "sources.json")
    named = set()
    for element in _all_elements().values():
        named |= {t["file"] for t in element.get("terms", [])}
        if "file" in element:
            named.add(element["file"])
    assert named == set(sources["files"])
    for rel, digest in sources["files"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest, rel


def _tex_value(shown: str) -> str:
    return shown.replace(MINUS, "$-$")


def test_numbers_tex_holds_one_macro_per_element_of_numbers_with_its_shown_string():
    text = (GEN / "numbers.tex").read_text(encoding="utf-8")
    macros = dict(re.findall(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}$", text, flags=re.M))
    elements = {e["id"][len("macro:"):]: e for e in _all_elements().values() if e["object"] == "numbers"}
    assert set(macros) == set(elements)
    assert len(macros) >= 80
    for name, element in elements.items():
        assert macros[name] == element["shown"].replace(MINUS, "\\ensuremath{-}").replace(
            "+", "\\ensuremath{+}"), name


def test_numbers_check_names_the_register_and_covers_everything_without_disagreement():
    check = _load(GEN / "numbers_check.json")
    assert check["register"]["file"] == "LOGIC_M2_v2.26.md"
    assert check["register"]["version_line"].startswith("**Version 2.26")
    assert re.fullmatch(r"[0-9a-f]{64}", check["register"]["sha256"])
    entries = check["entries"]
    ids = [e["id"] for e in entries]
    assert len(ids) == len(set(ids))
    expected = {eid for eid, e in _all_elements().items() if e.get("printed", True)}
    assert set(ids) == expected
    classes = {e["class"] for e in entries}
    assert classes <= {"agrees", "not stated by the register"}
    assert check["summary"]["disagrees"] == 0
    assert check["summary"]["agrees"] + check["summary"]["not stated by the register"] == len(entries)
    for entry in entries:
        if entry["class"] == "agrees":
            assert entry["register_row"] and entry["register_number"], entry["id"]
        else:
            assert entry["record"] and entry["pointer_or_rule"], entry["id"]
    # Exactly two kinds of reversal (round 2, THE CHECK): K = 20 minus K = 1 (anchored, class 1) and K = 20 minus
    # K = 2 (class 3, marked reversed); both are recorded in the report's "reversals".
    reversed_ = [e for e in entries if e.get("sign") == "reversed"]
    kinds = {"k20_minus_k1" if "k20_minus_k1" in e["id"] else "k20_minus_k2" if "k20_minus_k2" in e["id"] else e["id"]
             for e in reversed_}
    assert kinds == {"k20_minus_k1", "k20_minus_k2"}
    assert {e["class"] for e in reversed_ if "k20_minus_k1" in e["id"]} == {"agrees"}
    assert {e["class"] for e in reversed_ if "k20_minus_k2" in e["id"]} == {"not stated by the register"}
    assert {r["kind"] for r in check["reversals"]} == kinds
    assert sorted(i for r in check["reversals"] for i in r["ids"]) == sorted(e["id"] for e in reversed_)
    scale = {s["text"] for s in check["scale_labels"]}
    figures_scale = set()
    for path in sorted((GEN / "data").glob("fig_*.json")):
        figures_scale |= set(_load(path).get("scale_labels", []))
    assert scale == figures_scale


def _reader_visible_strings() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for path in sorted(list((GEN / "tables").glob("*.tex")) + list((GEN / "figures").glob("*.tex"))):
        for line in path.read_text(encoding="utf-8").splitlines():
            visible = re.sub(r"(?<!\\)%.*$", "", line)
            visible = re.sub(r"\\[A-Za-z]+\*?", " ", visible)
            out.append((path.name, visible))
    for path in sorted((GEN / "data").glob("fig_*.json")):
        for text in _load(path)["strings"]:
            out.append((path.name, text))
    text = (GEN / "numbers.tex").read_text(encoding="utf-8")
    for _, value in re.findall(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}$", text, flags=re.M):
        out.append(("numbers.tex", value))
    return out


def test_no_forbidden_word_in_any_reader_visible_string():
    pattern = re.compile(r"\b(" + "|".join(FORBIDDEN) + r")\b", flags=re.I)
    strings = _reader_visible_strings()
    assert len(strings) > 100
    hits = [(name, s) for name, s in strings if pattern.search(s)]
    assert hits == []


def test_map_copy_and_its_notice():
    data = (INPUTS / "osm" / "hz4x4_osm_compact.txt").read_bytes()
    assert hashlib.sha256(data).hexdigest() == MAP_SHA256
    assert len(data) == 30994 and not data.endswith(b"\n")
    notice = (INPUTS / "osm" / "NOTICE.md").read_text(encoding="utf-8")
    assert ATTRIBUTION in notice
    assert MAP_SHA256 in notice
    networks = _load(GEN / "data" / "fig_networks.json")
    assert ATTRIBUTION in networks["strings"]


def test_transcriptions_name_their_source_hash_and_version_line():
    files = sorted(INPUTS.glob("*.json"))
    # Round 3 (A.2): conclusions.json holds the author's accepted sentences; it transcribes no file, so it is no
    # transcription and carries no source block. Round 5 (B.1): fonts.json, the two pinned font files and the faces
    # each figure embeds, read by the figure layer only, transcribes no file either.
    assert {p.name for p in files} == {"status_table.json", "names.json", "hz4x4_crossings.json",
                                       "register_anchors.json", "conclusions.json", "fonts.json"}
    for path in files:
        if path.name in ("conclusions.json", "fonts.json"):
            assert "source" not in _load(path)
            continue
        source = _load(path)["source"]
        assert re.fullmatch(r"[0-9a-f]{64}", source["sha256"]), path.name
        assert source["file"] and source["version_or_title_line"], path.name


def test_the_dt_has_one_colour_wherever_drawn():
    style = _load(GEN / "data" / "style.json")
    drawn = [e for e in style["elements"] if e["method"] == "DT"]
    assert drawn
    assert {e["colour"] for e in drawn} == {style["dt_colour"]}
    others = [e for e in style["elements"] if e["method"] not in ("DT", None)]
    assert all(e["colour"] != style["dt_colour"] for e in others)


def test_measurement_names_the_template_and_adds_up():
    heights = _load(GEN / "measure" / "heights.json")
    assert heights["tmlr_sty_sha256"] == TMLR_STY_SHA256
    assert re.fullmatch(r"[0-9a-f]{40}", heights["tmlr_commit"])
    objects = heights["objects"]
    assert set(objects) == {"fig_overview", "fig_networks", "tab_status", "tab_results", "fig_context",
                            "tab_spatial_attention", "tab_transfer"}
    total = sum(o["height_in"] for o in objects.values())
    assert math.isclose(heights["total_in"], round(total, 3), abs_tol=1e-3)
    assert math.isclose(heights["total_pages"], round(heights["total_in"] / heights["text_height_in"], 3),
                        abs_tol=1e-3)
    assert heights["text_height_in"] == 9.0 and heights["text_width_in"] == 6.5
