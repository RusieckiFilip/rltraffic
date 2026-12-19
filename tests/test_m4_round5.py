"""M4 round 5: the faces each committed figure embeds, the cells of Tab. results under their headers, and the number
check against the element store -- each checked by a route independent of the generator (the CI layer).

Format: reads ``manuscript/inputs/fonts.json`` (``m4-fonts/1.0``: the two font files pinned by file on 2026-12-19, and
the exact set of faces each figure's PDF embeds), the committed figure PDFs as bytes (the ``/BaseFont`` names of their
font dictionaries; matplotlib is never imported), ``manuscript/generated/tables/tab_results.tex`` with
``generated/data/tab_results.json``, and ``generated/numbers_check.json`` with ``generated/sources.json`` (format
``m4-objects/1.0``). Never runs TeX, never reads ``paper/``, ``output/``, the corpus or git history.

Alignment convention: a face is named by its PostScript name, without the six-letter subset tag a PDF puts before it.
A cell of Tab. results belongs to the method its column's header names, never to a position: the Policy column holds
the behaviour policy's value, every other column the method of that name; on Hangzhou 4x4 a cell holds two values,
counted from the scheduled departure and from entry into the network, in that order. An entry of the number check
belongs to the element of the same id in ``sources.json``.

The tests answer the first /review of 2026-12-19 (at ``5b0cc55``): its blocking finding (Fig. networks' typeface came
from matplotlib's font cache), and the two mutants that survived the CI tests, M1 (Tab. results' columns swapped under
an unchanged header) and M2 (an element's pointer redirected while ``numbers_check.json`` stayed as committed).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "manuscript" / "generated"
FONTS = ROOT / "manuscript" / "inputs" / "fonts.json"

MINUS = "\u2212"
# The decision of 2026-12-19 (variant A): Fig. networks keeps the pair it was drawn with, pinned by file; the other two
# figures keep Liberation Sans. The faces each committed PDF embedded at 5b0cc55 (pdffonts).
FACES = {
    "fig_overview": {"LiberationSans", "LiberationSans-Bold"},
    "fig_networks": {"LMRoman6-Regular", "LMRoman5-Bold"},
    "fig_context": {"LiberationSans", "LiberationSans-Bold"},
}
PINNED = {
    "regular": ("lmroman6-regular.otf", "LMRoman6-Regular",
                "501396c437f76c260b8724265b8495f318a640ee5a4674852ecbb20daf256696"),
    "bold": ("lmroman5-bold.otf", "LMRoman5-Bold",
             "6326fb955d07bedcc8f73684e6b6bfa76706d38f3a85bd89c0659504ace366a1"),
}
BASEFONT = re.compile(rb"/BaseFont\s*/([^\s/\[\]<>(){}%]+)")
SUBSET_TAG = re.compile(r"^[A-Z]{6}\+")


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _embedded_faces(pdf: Path) -> set[str]:
    """Every face a PDF embeds: the ``/BaseFont`` names in its bytes, the subset tag removed. A composite font names
    its face twice (the font and its descendant), so the names form a set."""
    names = {m.group(1).decode("ascii") for m in BASEFONT.finditer(pdf.read_bytes())}
    return {SUBSET_TAG.sub("", n) for n in names}


# ---- the fonts --------------------------------------------------------------------------------------------------
def test_each_figure_pdf_embeds_exactly_its_faces_from_fonts_json():
    doc = _load(FONTS)
    assert doc["format_version"] == "m4-fonts/1.0"
    pinned = {p["role"]: p for p in doc["pinned"]}
    assert len(doc["pinned"]) == 2 and set(pinned) == set(PINNED)
    for role, (file_name, postscript, sha256) in PINNED.items():
        entry = pinned[role]
        assert Path(entry["path"]).is_absolute() and Path(entry["path"]).name == file_name, entry
        assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]) and entry["sha256"] == sha256, entry
        assert entry["postscript_name"] == postscript, entry
    assert {name: set(f["faces"]) for name, f in doc["figures"].items()} == FACES
    assert set(doc["figures"]["fig_networks"]["faces"]) == {p["postscript_name"] for p in doc["pinned"]}
    for name, faces in FACES.items():
        embedded = _embedded_faces(GEN / "figures" / f"{name}.pdf")
        assert embedded == faces, (name, sorted(embedded))


# ---- M1: every cell of Tab. results under its header -------------------------------------------------------------
CELL_ONE = re.compile(r"\\one\{(?P<v>(?:\\textbf\{[^{}]*\})|[^{}]*)\}\{(?P<d>[^{}]*)\}")
CELL_PAIR = re.compile(r"\\pair\{(?P<v>(?:\\textbf\{[^{}]*\})|[^{}]*)\}\{(?P<d>[^{}]*)\}"
                       r"\{(?P<v2>(?:\\textbf\{[^{}]*\})|[^{}]*)\}\{(?P<d2>[^{}]*)\}")
DAGGER = "$^\\dagger$"


def _printed(tex_value: str) -> tuple[str, bool]:
    """A printed value as a reader sees it, and whether it is bold."""
    bold = tex_value.startswith("\\textbf{")
    inner = tex_value[len("\\textbf{"):-1] if bold else tex_value
    return inner.replace("$-$", MINUS), bold


def _cell(tex_cell: str) -> list[tuple[str, bool, bool]]:
    """(value, bold, dagger) for each value of one cell: one, or two on Hangzhou 4x4."""
    for pattern, keys in ((CELL_PAIR, (("v", "d"), ("v2", "d2"))), (CELL_ONE, (("v", "d"),))):
        m = pattern.fullmatch(tex_cell.strip())
        if m:
            out = []
            for v, d in keys:
                if m.group(d) not in ("", DAGGER):
                    raise AssertionError(f"unexpected mark {m.group(d)!r} in {tex_cell!r}")
                out.append((*_printed(m.group(v)), m.group(d) == DAGGER))
            return out
    raise AssertionError(f"not a cell of Tab. results: {tex_cell!r}")


def test_every_cell_of_tab_results_stands_under_its_header():
    lines = (GEN / "tables" / "tab_results.tex").read_text(encoding="utf-8").splitlines()
    data = _load(GEN / "data" / "tab_results.json")
    shown = {v["id"]: v["shown"] for v in data["values"]}
    header_at = [i for i, line in enumerate(lines) if line.startswith("Policy that collected the data &")]
    assert len(header_at) == 1
    header = [h.strip().replace("\\%", "%") for h in lines[header_at[0]].removesuffix("\\\\").split("&")]
    end = lines.index("\\bottomrule")
    body = lines[header_at[0] + 1:end]
    rows_tex = [line for line in body if line.startswith("\\quad ")]
    groups = [line for line in body if line.startswith("\\multicolumn{6}")]
    rows = data["rows"]
    # rows: the same labels in the same order, a group heading wherever the network changes
    assert len(rows_tex) == len(rows) == 13
    assert len(groups) == len({r["network"] for r in rows}) == 3
    methods = {"Policy"} | set(rows[0]["cells"])
    assert len(header) == 6 and set(header[1:]) == methods and len(set(header[1:])) == 5
    for line, row in zip(rows_tex, rows, strict=True):
        cells = [c.strip() for c in line.removeprefix("\\quad ").removesuffix("\\\\").split("&")]
        assert cells[0] == row["label"], (cells[0], row["label"])
        assert len(cells) == len(header)
        clocks = ("creation", "entry") if row["network"] == "hz4x4" else ("creation",)
        for name, tex_cell in zip(header[1:], cells[1:], strict=True):
            # by the header's name, never by position
            source = row["policy"] if name == "Policy" else row["cells"][name]
            bold = row["policy"]["bold"] if name == "Policy" else name in row["bold"]
            expected = [(shown[source[clock]], bold, source["dagger"][clock]) for clock in clocks]
            assert _cell(tex_cell) == expected, (row["network"], row["dataset"], name, tex_cell, expected)


# ---- M2: the number check against the element store --------------------------------------------------------------
def test_numbers_check_agrees_with_sources_entry_by_entry():
    check = _load(GEN / "numbers_check.json")
    printed = {eid: (obj, el) for obj, block in _load(GEN / "sources.json")["objects"].items()
               for eid, el in block["elements"].items() if el.get("printed", True) is not False}
    ids = [e["id"] for e in check["entries"]]
    assert len(ids) == len(set(ids)) and set(ids) == set(printed)
    for e in check["entries"]:
        obj, el = printed[e["id"]]
        assert (e["object"], e["shown"], e["value"], e["rows"]) == (obj, el["shown"], el["value"],
                                                                      el.get("rows", [])), e["id"]
        if "reversed" in el:
            assert (e["reversal"], e["record_holds"]) == (el["reversed"]["kind"], el["reversed"]["record_holds"])
        else:
            assert "reversal" not in e, e["id"]
        if "register_row" in e:
            # anchored in the register: the check compared the number there and names no record
            assert "record" not in e and "pointer_or_rule" not in e, e["id"]
            continue
        terms = el.get("terms", [])
        files = sorted({t["file"] for t in terms} | ({el["file"]} if "file" in el else set()))
        pointers = [f"{t['file']}#{t['pointer']}" for t in terms]
        if "pointer" in el:
            pointers.append(f"{el['file']}#{el['pointer']}")
        assert e["record"] == files, e["id"]
        assert e["rule"].split(" ")[0] == el["rule"], e["id"]
        assert e["pointer_or_rule"] == (pointers or [e["rule"]]), e["id"]
