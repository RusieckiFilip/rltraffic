"""M4: every number the objects print, checked against the register of claims (``LOGIC_M2_v2.26.md``).

Format version: ``m4-objects/1.0``. Usage::

    RLTRAFFIC_PAPER_DIR=/path/to/paper python manuscript/objects/check_numbers.py [--generated DIR]

Reads the register from ``RLTRAFFIC_PAPER_DIR`` (read only), ``sources.json`` and ``data/fig_*.json`` under the
generated directory, and the transcriptions under ``manuscript/inputs/`` together with their sources. Writes
``numbers_check.json`` into the generated directory, with the register's sha256 and version line.

Every element (every printed number: each macro of ``numbers.tex`` and each number of a table, a figure or a caption)
falls into one class:

1. **agrees** -- the register states the number (``inputs/register_anchors.json`` says where, by row and verbatim
   quote) and the element's value rounds to it at the register's own number of decimals. The sign is the record's,
   except for the two reversals the briefs allow: K = 20 minus K = 1 (anchored, sign ``reversed``) and, since round 2,
   K = 20 minus K = 2 (class 3 below). Each reversed element is marked so in ``sources.json`` (``reversed``: its kind
   and what the record holds); an anchor with sign ``reversed`` must sit on a marked element and a marked element's
   anchor must say ``reversed``, or the element is unclassified. Every reversal is listed in the report's
   ``reversals``. A number the register states as a magnitude with the direction in words (``led by``,
   ``faster by``) is compared as a magnitude (sign ``magnitude``, recorded and listed for the paper master).
2. **disagrees** -- the anchor's number differs at the register's rounding. The check exits non-zero; nothing is
   chosen, the report stops.
3. **not stated by the register** -- no anchor, and the element comes from a record that the register's Evidence
   column names for one of the element's rows, or it is a design number or a scenario fact (the objects ``design``,
   ``fig_overview``, ``fig_networks`` and the macros without a register row), whose source is a committed file named
   in ``sources.json``, or (round 3) a count for a conclusion sentence (the object ``conclusions``) by the rule
   ``inputs/conclusions.json`` names. Listed for the paper master, with record and pointer or rule. A reversed element
   of this class keeps sign ``reversed``.

An element that fits none of these is **unclassified** and the check exits non-zero. Axis tick labels are not numbers
of a record; they are listed apart (``scale_labels``). Each transcription in ``inputs/`` is verified against its
source (sha256, version or title line, and every quoted text); a mismatch exits non-zero. ``inputs/conclusions.json``
(round 3) holds the author's accepted sentences and transcribes no source, so it is not a transcription; nor is
``inputs/fonts.json`` (round 5), the pinned font files the figure layer reads.

Alignment convention: an element's value is the one ``sources.json`` records (the data layer's, resolved again by the
tests); this check compares, it computes nothing. Elements marked ``printed: false`` (kept in the data for the
text or for a check, printed by no object) are not checked; an anchor on one is not stray.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT / "manuscript" / "inputs"
DEFAULT_GEN = ROOT / "manuscript" / "generated"
FORMAT_VERSION = "m4-objects/1.0"
REGISTER = "LOGIC_M2_v2.26.md"
VERSION_PREFIX = "**Version 2.26"
MINUS = "−"
NUMBER = re.compile(r"[−+-]?\d[\d,]*(?:\.\d+)?")
DESIGN_OBJECTS = {"design", "fig_overview", "fig_networks"}
# Round 3: the counts of the conclusion sentences, and the inputs that are no transcription (round 5: fonts.json).
CONCLUSIONS_OBJECT = "conclusions"
NOT_A_TRANSCRIPTION = ("conclusions.json", "fonts.json")
REVERSALS = ("k20_minus_k1", "k20_minus_k2")
CLASSES = ("agrees", "disagrees", "not stated by the register", "unclassified")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def register_rows(text: str) -> dict[int, dict[str, Any]]:
    """The register's main table: rows with eight cells whose first cell is the row number."""
    rows: dict[int, dict[str, Any]] = {}
    for n, line in enumerate(text.split("\n"), start=1):
        if not re.match(r"\|\s*\d+\s*\|", line):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 8:
            continue
        rid = int(cells[0])
        if rid in rows:
            raise ValueError(f"register row {rid} appears twice in the main table")
        rows[rid] = {"line": n, "cells": cells, "text": line, "evidence": cells[3]}
    return rows


def parse_number(token: str) -> tuple[float, int, bool]:
    """A printed number: its value, its decimals, and whether it carries an explicit sign."""
    t = token.replace(MINUS, "-").replace(",", "")
    signed = t[0] in "+-"
    decimals = len(t.split(".")[1]) if "." in t else 0
    return float(t), decimals, signed


def agrees(value: float, token: str, sign: str) -> bool:
    r, d, signed = parse_number(token)
    if sign == "reversed":
        value = -value
    if sign == "magnitude":
        if signed:
            return False
        value, r = abs(value), abs(r)
    return abs(value - r) <= 0.5 * 10 ** (-d) + 1e-9


def same_string(shown: str, fmt_code: str, token: str, sign: str) -> bool:
    """Where the element prints as many decimals as the register, the printed strings must match too (an exact
    tie such as -1.45 can round either way; the register's string decides)."""
    if fmt_code[0] not in "fs":
        return True
    _, d, signed = parse_number(token)
    if int(fmt_code[1:]) != d:
        return True
    mine = shown.replace(MINUS, "-")
    reg = token.replace(MINUS, "-")
    if sign == "reversed":
        mine = mine[1:] if mine.startswith("-") else "-" + mine.lstrip("+")
    if sign == "magnitude":
        mine = mine.lstrip("+-")
    return mine.lstrip("+") == reg.lstrip("+")


def element_files(element: dict) -> list[str]:
    files = [t["file"] for t in element.get("terms", [])]
    if "file" in element:
        files.append(element["file"])
    return sorted(set(files))


def element_pointers(element: dict) -> list[str]:
    out = [f"{t['file']}#{t['pointer']}" for t in element.get("terms", [])]
    if "pointer" in element:
        out.append(f"{element['file']}#{element['pointer']}")
    return out


def named_in_evidence(rel: str, evidence: str) -> bool:
    stem = Path(rel).stem
    return stem in evidence


def classify(eid: str, obj: str, element: dict, anchor: dict | None, rows: dict[int, dict]) -> dict:
    entry: dict[str, Any] = {"id": eid, "object": obj, "shown": element["shown"], "value": element["value"],
                             "rows": element.get("rows", [])}
    reversal = element.get("reversed")
    if reversal is not None:
        if reversal.get("kind") not in REVERSALS:
            entry.update({"class": "unclassified", "why": f"reversal {reversal.get('kind')!r} is not allowed"})
            return entry
        entry.update({"reversal": reversal["kind"], "record_holds": reversal["record_holds"]})
    if anchor is not None:
        row = rows.get(int(anchor["row"]))
        quote, number, sign = anchor["quote"], anchor["number"], anchor.get("sign", "same")
        if row is None or quote not in row["text"] or number not in quote:
            entry.update({"class": "unclassified", "why": "the anchor's quote or number is not in its register row"})
            return entry
        if (sign == "reversed") != (reversal is not None):
            entry.update({"class": "unclassified",
                          "why": "an anchor with sign reversed and an element marked reversed must go together"})
            return entry
        ok = agrees(float(element["value"]), number, sign) and same_string(element["shown"], element["fmt"], number,
                                                                            sign)
        entry.update({"class": "agrees" if ok else "disagrees", "register_row": int(anchor["row"]),
                      "register_number": number, "quote": quote, "sign": sign})
        return entry
    if reversal is not None:
        entry["sign"] = "reversed"
    files = element_files(element)
    pointers = element_pointers(element)
    rule = element["rule"] if element["rule"] != "terms" else "terms (sum of coefficient times value)"
    entry.update({"record": files, "pointer_or_rule": pointers or [rule], "rule": rule})
    reg_rows = [r for r in element.get("rows", []) if isinstance(r, int)]
    if obj in DESIGN_OBJECTS or (obj == "numbers" and not reg_rows):
        kind = {"fig_networks": "a fact of Fig. networks counted from a scenario file"}.get(
            obj, "a design number")
        entry.update({"class": "not stated by the register", "why": kind})
        return entry
    if obj == CONCLUSIONS_OBJECT:
        entry.update({"class": "not stated by the register",
                      "why": "a count for a conclusion sentence by the rule conclusions.json names"})
        return entry
    named = [(r, f) for r in reg_rows if r in rows for f in files if named_in_evidence(f, rows[r]["evidence"])]
    if named and all(any(f == g for _, g in named) for f in files):
        entry.update({"class": "not stated by the register",
                      "why": "from a record the Evidence column names: " + "; ".join(
                          f"row {r}: {Path(f).name}" for r, f in named)})
        return entry
    entry.update({"class": "unclassified", "why": "no anchor, and no Evidence cell of its rows names its record"})
    return entry


def verify_transcriptions(paper: Path, register_text: str, rows: dict[int, dict]) -> list[dict]:
    """Each transcription against its source: sha256, version or title line, and every quoted text."""
    out = []
    for path in sorted(INPUTS.glob("*.json")):
        if path.name in NOT_A_TRANSCRIPTION:
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        src = doc["source"]
        source_path = paper / src["file"]
        problems = []
        data = source_path.read_bytes()
        if sha256_bytes(data) != src["sha256"]:
            problems.append("sha256 differs from the source")
        text = data.decode("utf-8")
        lines = text.split("\n")
        if "title_line_sha256" in src:
            if sha256_bytes(lines[0].encode("utf-8")) != src["title_line_sha256"]:
                problems.append("the title line's sha256 differs")
        elif src["version_or_title_line"] not in lines:
            problems.append("the version line is not a line of the source")
        quotes: list[str] = []
        if path.name == "status_table.json":
            for r in doc["rows"]:
                quotes += [r["hypothesis_cell"], r["status_cell"], r["rows_cell"]]
            for w in doc["status_words"]:
                quotes.append(w["quote"])
            b = doc["budget_test"]
            row22 = rows[int(b["row"])]["text"]
            for k in ("claim_cell", "label_cell", "number_cell", "label_quote", "status_quote"):
                if b[k] not in row22:
                    problems.append(f"budget_test.{k} is not in register row {b['row']}")
        elif path.name == "names.json":
            quotes += list(doc["names"].values())
        elif path.name == "hz4x4_crossings.json":
            for k, snippet in doc["snippets"].items():
                if text.count(snippet) != 1:
                    problems.append(f"snippet {k} does not occur exactly once")
        elif path.name == "register_anchors.json":
            for a in doc["anchors"]:
                row = rows.get(int(a["row"]))
                if row is None or a["quote"] not in row["text"] or a["number"] not in a["quote"]:
                    problems.append(f"anchor {a['id']}: quote or number not in register row {a['row']}")
        for q in quotes:
            if q not in text:
                problems.append(f"quote not in the source: {q[:60]}")
        out.append({"file": path.name, "source": src["file"], "sha256": src["sha256"], "problems": problems})
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check every printed number of module 4 against the register.")
    parser.add_argument("--generated", type=Path, default=DEFAULT_GEN)
    args = parser.parse_args(argv)
    paper_dir = os.environ.get("RLTRAFFIC_PAPER_DIR")
    if not paper_dir:
        print("RLTRAFFIC_PAPER_DIR is not set: the register cannot be read", file=sys.stderr)
        return 2
    paper = Path(paper_dir)
    reg_bytes = (paper / REGISTER).read_bytes()
    reg_text = reg_bytes.decode("utf-8")
    version_line = reg_text.split("\n")[4]
    if not version_line.startswith(VERSION_PREFIX):
        print(f"{REGISTER}: line 5 is not the version line of 2.26", file=sys.stderr)
        return 2
    rows = register_rows(reg_text)
    gen = args.generated.resolve()
    sources = json.loads((gen / "sources.json").read_text(encoding="utf-8"))
    anchors_doc = json.loads((INPUTS / "register_anchors.json").read_text(encoding="utf-8"))
    anchors = {a["id"]: a for a in anchors_doc["anchors"]}
    if len(anchors) != len(anchors_doc["anchors"]):
        print("register_anchors.json: an element is anchored twice", file=sys.stderr)
        return 2
    entries = []
    seen = set()
    for obj, block in sources["objects"].items():
        for eid, element in block["elements"].items():
            seen.add(eid)
            if not element.get("printed", True):
                continue
            entries.append(classify(eid, obj, element, anchors.get(eid), rows))
    stray = sorted(set(anchors) - seen)
    scale = []
    for path in sorted((gen / "data").glob("fig_*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        scale += [{"figure": path.stem, "text": t} for t in doc.get("scale_labels", [])]
    transcriptions = verify_transcriptions(paper, reg_text, rows)
    summary = {c: sum(e["class"] == c for e in entries) for c in CLASSES}
    summary["anchors_without_element"] = len(stray)
    summary["transcription_problems"] = sum(len(t["problems"]) for t in transcriptions)
    report = {
        "format_version": FORMAT_VERSION,
        "what": "every printed number of module 4's objects in one of three classes against the register",
        "register": {"file": REGISTER, "sha256": sha256_bytes(reg_bytes), "version_line": version_line},
        "summary": summary,
        "magnitude_comparisons": [e["id"] for e in entries if e.get("sign") == "magnitude"],
        "reversals": [{"kind": kind, "ids": [e["id"] for e in entries if e.get("reversal") == kind]}
                      for kind in REVERSALS if any(e.get("reversal") == kind for e in entries)],
        "entries": entries,
        "scale_labels": scale,
        "anchors_without_element": stray,
        "transcriptions": transcriptions,
    }
    (gen / "numbers_check.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n",
                                            encoding="utf-8", newline="\n")
    print(json.dumps(summary))
    bad = summary["disagrees"] + summary["unclassified"] + summary["anchors_without_element"] + summary[
        "transcription_problems"]
    if bad:
        for e in entries:
            if e["class"] in ("disagrees", "unclassified"):
                print(f"{e['class']}: {e['id']} shown {e['shown']} ({e.get('why', e.get('register_number'))})",
                      file=sys.stderr)
        for t in transcriptions:
            for p in t["problems"]:
                print(f"transcription {t['file']}: {p}", file=sys.stderr)
        for a in stray:
            print(f"anchor without element: {a}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
