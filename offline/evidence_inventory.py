"""The evidence inventory: the paper master's tasks 1.1, 1.3, 1.4 and 1.5 in one table (EVIDENCE INVENTORY, step 2, C).

Format ``evidence-inventory/1.0``. The plan is ``docs/plans/evidence_inventory.md`` at the tag
``evidence-inventory-plan`` with its dated revisions (section 15); its section 7 is the design this module follows.

**What it writes.** Two commands, stdlib only:

- ``history`` (full clone only) writes ``docs/inventory/evidence_inventory_history.json``: each ``docs/data`` file's add
  and last commits (``git log --diff-filter=A`` and ``git log -1``, both **without** ``--follow``), the resolution of
  every commit the files record (``ancestor`` of HEAD when ``history`` runs, ``elsewhere``, or ``absent``; abbreviated
  ids resolved with ``git rev-parse --verify <id>^{commit}``), the declared guard lines checked at their commits, and the
  baselines' configuration files' commits.
- ``build`` writes ``docs/inventory/evidence_inventory.json`` and renders ``docs/inventory/evidence_inventory.md`` from it
  alone, reading the hand-reviewed declaration (``docs/inventory/evidence_inventory_declaration.json``), the history
  file, ``PREREGISTRATION.md`` and the tracked files under ``docs/data``. It needs no history, no ``paper/`` and no
  ``output/``, so it runs in CI's shallow checkout.
- ``check`` runs every ungated check (plan section 7, checks 1-10) and prints each problem.

**Alignment convention.** Every row is keyed by a stable id: an H row by its id (``H3.2-grid``), a register row by the
register's own row id (1-31), a file by its path under ``docs/data``, a cut by its row number in the plan's section 12.
No row is keyed by a line or by its position. Commit pointers are JSON pointers with ``*`` for every list index, so one
pointer stands for every element of a list; status-source pointers are exact RFC 6901 pointers. A status source is a
pointer into a tracked file under ``docs/data``, a quotation from a tracked file, or a pointer into a tracked JSON file
under ``docs/inventory`` (round R1.2, 2026-12-14); an H row or a Not row may name cuts by their ids.

**Determinism.** ``json.dumps(sort_keys=True, indent=1, ensure_ascii=False)`` plus a final newline, UTF-8, LF. Rows are
sorted by id; no float is computed (values are copied); no ``dict`` order is relied on; ``build`` reads no environment
variable, and the JSON records no commit of its own and no time, so the same inputs give the same bytes on any commit.

**Reading.** The tracked set comes from the index (``git ls-files -z``); bytes come from the working tree, which in CI is
the checkout of the commit under test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any, Callable, ClassVar, Iterable

FORMAT_VERSION = "evidence-inventory/1.0"
DECLARATION_FORMAT = "evidence-inventory-declaration/1.0"
HISTORY_FORMAT = "evidence-inventory-history/1.0"
DECLARATION_PATH = "docs/inventory/evidence_inventory_declaration.json"
HISTORY_PATH = "docs/inventory/evidence_inventory_history.json"
JSON_PATH = "docs/inventory/evidence_inventory.json"
MARKDOWN_PATH = "docs/inventory/evidence_inventory.md"
REGISTRATION_PATH = "PREREGISTRATION.md"
PLAN_PATH = "docs/plans/evidence_inventory.md"
PROJECT_PLAN_PATH = "docs/PROJECT_PLAN.md"
DEFERRED_PATH = "docs/notes/DEFERRED.md"
DATA_DIR = "docs/data"
REPO_ROOT = Path(__file__).resolve().parents[1]

#: The five statuses of the paper plan's task 1.1 (ruling A1, 2026-12-08).
STATUSES = ("confirmed", "refuted", "inconclusive", "withdrawn", "not computed")
#: A status that needs a reason naming its source (A1 for inconclusive; H for not computed and withdrawn).
REASONED = ("inconclusive", "not computed", "withdrawn")
#: The classes of task 1.4 (plan section 2.2, ruling C of 2026-12-08), strongest first.
CLASSES = ("P(d)", "P(g)", "P(a)", "P(a+b)", "S", "N")
PROOF = ("P(d)", "P(g)", "P(a)", "P(a+b)")
#: Task 1.3's three sources, as the paper plan words it after ruling F (2026-12-08).
SOURCE_CLASSES = ("the literature", "a recorded tuning budget", "untuned by a recorded decision")
#: Task 1.5's reason kinds (ruling G, 2026-12-08; the kind of 2026-12-14 is cut 47's after-the-fact date, round R1.2).
REASON_KINDS = ("recorded at the time", "recorded after the fact (2026-12-08)", "recorded after the fact (2026-12-14)",
                "nothing was owed", "open, not a cut")
#: The author's reason of 2026-12-08 for the cuts recorded after the fact (ruling G).
AUTHOR_REASON = "Not run within the scope and time of the first paper; reason recorded after the fact, 2026-12-08."
#: The author's reason of 2026-12-14 for cut 47 (H3 on kn-hz, qc-yn and sb-sx), verbatim from round R1.2's go-ahead.
AUTHOR_REASON_2026_12_14 = (
    "Priority and time. Only bc-tyc was parity-bound, and DEFERRED 75(c) parked the other three hz1x1 pairs until "
    "grid4x4's parity file was scheduled. When it was (A20, 2026-09-19), the transfer work went to grid4x4: a second "
    "network with 16 intersections answers the one-intersection objection (A20's own reason), which three more demand "
    "recordings on the same 1×1 road network would not. 75(c) was not taken up before A25 fixed the scope "
    "(2026-09-28). A27(h) later used the three pairs' CityFlow files only for the exploratory demand shift, never "
    "for H3.")
#: Each after-the-fact reason kind with the author's reason a cut of that kind must carry.
AUTHOR_REASONS = {REASON_KINDS[1]: AUTHOR_REASON, REASON_KINDS[2]: AUTHOR_REASON_2026_12_14}
#: Round R1.2 (2026-12-14): the directory a status source of kind ``record`` points into.
INVENTORY_DIR = "docs/inventory"
#: Table F's regeneration classes (plan section 13.1).
REGENERATION_CLASSES = ("Y-CI", "Y-cmd", "N-output", "N-corpus", "N-train", "N-ckpt", "N-local", "N-sim", "N-hand",
                        "N-prov")
WORD = "a word the plan quotes, not a quotation"
FLAG_KEYS = ("git_dirty", "dirty", "code_dirty")
REGISTER_COLUMNS = ("id", "claim", "number", "evidence", "hypothesis", "when_fixed", "label", "scope")
#: R7, file by file (the paper master's point 8, 2026-12-13): the record of an S or N candidate, which R7 cannot lower.
R7_NOT_CHECKED = {"checked": False, "record": "not checked: class S or N"}
#: The keys of a checked R7 record, and the three places a cited line can live: a tracked file at HEAD, a file at a
#: recorded commit (read by ``history``), or a file under output/ (read by the gated check of output/).
R7_KEYS = ("answer", "at_the_time_record", "basis", "checked", "class", "code_root", "code_root_commit",
           "code_root_commit_source", "run", "started_from_another_worktree", "where", "working_directory")
R7_CITATION_KINDS = ("head", "commit", "output")

_RUN40 = re.compile(r"(?<![0-9a-fA-F])[0-9a-f]{40}(?![0-9a-fA-F])")
_COMMIT_VALUE = re.compile(r"[0-9a-f]{7,12}|[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_HEADING = re.compile(r"^#{1,6}\s+(.*?)\s*$")
_AMENDMENT_ROW = re.compile(r"^\| 20\d\d-\d\d-\d\d")
_AMENDMENT_ID = re.compile(r"\*\*(A\d+(?:\.\d+)?)\b")
_ANCHOR_AMENDMENT = re.compile(r"^(A\d+(?:\.\d+)?)((?:\([a-z0-9]+\))*)$")
_REGISTER_OTHER = re.compile(r"register_check\.(?:py|json)|docs/(?:returns|plans|notes|reviews)/[\w./-]+|"
                             r"output/[\w./-]+|07795v1\.pdf|Tables? R\d(?: and R\d)?|in this module|[Rr]eview of [\d-]+")
_ROW_REFERENCE = re.compile(r"\brows? (\d+(?:[\u2013-]\d+)?(?:(?:, | and )\d+(?:[\u2013-]\d+)?)*)")


# ================================================================================================== reading the repo
class Repo:
    """The repository as the inventory reads it: the tracked set from the index, bytes from the working tree.

    ``overrides`` replaces a path's bytes and ``tracked`` the whole tracked list, so a test can change one input without
    touching the disk (plan section 7, check 11's positive controls). Digests and per-file facts are cached by the
    file's bytes, never by its name alone."""

    _digests: ClassVar[dict[tuple[str, int, int], str]] = {}
    _facts: ClassVar[dict[tuple[str, str], dict[str, Any]]] = {}

    def __init__(self, root: Path, *, overrides: dict[str, bytes] | None = None,
                 tracked: list[str] | None = None) -> None:
        self.root = Path(root)
        self._overrides = dict(overrides or {})
        self._tracked = None if tracked is None else sorted(tracked)
        self._tracked_set: set[str] | None = None
        self._flat: dict[str, str] = {}

    def git(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", "-C", str(self.root), *args], check=check, capture_output=True, text=True)

    def _all(self) -> list[str]:
        if self._tracked is None:
            out = subprocess.run(["git", "-C", str(self.root), "ls-files", "-z"], check=True,
                                 capture_output=True).stdout.decode("utf-8")
            self._tracked = sorted(p for p in out.split("\0") if p)
        return self._tracked

    def tracked(self, prefix: str = "") -> list[str]:
        if not prefix:
            return list(self._all())
        stem = prefix.rstrip("/") + "/"
        return [p for p in self._all() if p.startswith(stem)]

    def is_tracked(self, path: str) -> bool:
        if self._tracked_set is None:
            self._tracked_set = set(self._all())
        return path in self._tracked_set

    def read_bytes(self, path: str) -> bytes:
        if path in self._overrides:
            return self._overrides[path]
        return (self.root / path).read_bytes()

    def read_text(self, path: str) -> str:
        return self.read_bytes(path).decode("utf-8")

    def flat_text(self, path: str) -> str:
        """The text with every run of white space folded to one space: Markdown wraps a quotation across lines."""
        if path not in self._flat:
            self._flat[path] = _flat(self.read_text(path))
        return self._flat[path]

    def size(self, path: str) -> int:
        if path in self._overrides:
            return len(self._overrides[path])
        return (self.root / path).stat().st_size

    def sha256(self, path: str) -> str:
        if path in self._overrides:
            return hashlib.sha256(self._overrides[path]).hexdigest()
        full = self.root / path
        st = full.stat()
        key = (str(full), st.st_size, st.st_mtime_ns)
        if key not in Repo._digests:
            Repo._digests[key] = hashlib.sha256(full.read_bytes()).hexdigest()
        return Repo._digests[key]

    def facts(self, path: str) -> dict[str, Any]:
        """``file_facts`` of the path's bytes, cached by its extension and its digest."""
        key = (path.rsplit(".", 1)[-1], self.sha256(path))
        if key not in Repo._facts:
            Repo._facts[key] = file_facts(path, self.read_bytes(path))
        return Repo._facts[key]


def dumps(obj: Any) -> str:
    """The inventory's one serialisation: sorted keys, indent 1, UTF-8 characters kept, one final newline."""
    return json.dumps(obj, sort_keys=True, indent=1, ensure_ascii=False) + "\n"


def _escape(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def _flat(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def pointer_get(doc: Any, pointer: str) -> Any:
    """Resolve an exact RFC 6901 pointer; a list index is a number. Raises ``KeyError`` when it does not resolve."""
    node = doc
    for raw in pointer.split("/")[1:] if pointer else []:
        part = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(node, list):
            if not part.isdigit() or int(part) >= len(node):
                raise KeyError(pointer)
            node = node[int(part)]
        elif isinstance(node, dict) and part in node:
            node = node[part]
        else:
            raise KeyError(pointer)
    return node


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    return type(a) is type(b) and a == b


def file_facts(name: str, data: bytes) -> dict[str, Any]:
    """What the inventory reads from one file, in one walk.

    - ``commits``: every 40-hex run anywhere in the text, and every JSON string value made entirely of 7-12 or 40
      lowercase hex characters, each with the sorted pointers where it is a whole value (``[]`` for a run inside a
      longer string or in a text file);
    - ``flags``: every boolean under a key ``git_dirty``, ``dirty`` or ``code_dirty``, as ``[pointer, value]``;
    - ``digests``: every whole 64-hex string value with its pointers;
    - ``format_version`` and ``role``: the top-level fields, when they are strings."""
    text = data.decode("utf-8")
    commits: dict[str, set[str]] = {v: set() for v in _RUN40.findall(text)}
    flags: set[tuple[str, bool]] = set()
    digests: dict[str, set[str]] = {}
    fmt = role = None
    if name.endswith(".json"):
        doc = json.loads(text)
        if isinstance(doc, dict):
            value = doc.get("format_version", doc.get("format"))
            fmt = value if isinstance(value, str) else None
            role = doc.get("role") if isinstance(doc.get("role"), str) else None
        stack: list[tuple[Any, str]] = [(doc, "")]
        while stack:
            node, ptr = stack.pop()
            if isinstance(node, dict):
                items: Iterable[tuple[str, str | None, Any]] = ((ptr + "/" + _escape(k), k, v) for k, v in node.items())
            elif isinstance(node, list):
                items = ((ptr + "/*", None, v) for v in node)
            else:
                continue
            for p, k, v in items:
                if isinstance(v, (dict, list)):
                    stack.append((v, p))
                elif isinstance(v, str):
                    if _COMMIT_VALUE.fullmatch(v):
                        commits.setdefault(v, set()).add(p)
                    elif _SHA256.fullmatch(v):
                        digests.setdefault(v, set()).add(p)
                elif isinstance(v, bool) and k in FLAG_KEYS:
                    flags.add((p, v))
    return {"commits": {v: sorted(ps) for v, ps in commits.items()},
            "flags": [list(f) for f in sorted(flags)],
            "digests": {v: sorted(ps) for v, ps in digests.items()},
            "format_version": fmt, "role": role}


def scan_commits(name: str, data: bytes) -> dict[str, list[str]]:
    """The commit scan of plan section 7, check 5: every value that may be a commit, with its pointers."""
    return file_facts(name, data)["commits"]


# ================================================================================================== documents
def _rows_of_table_line(line: str) -> list[str]:
    body = line.strip()
    if not (body.startswith("|") and body.endswith("|")):
        raise ValueError(f"not a table row: {line[:80]!r}")
    body = body[1:-1]
    cells, cur, i = [], [], 0
    while i < len(body):
        if body[i] == "\\" and i + 1 < len(body) and body[i + 1] == "|":
            cur.append("|")
            i += 2
            continue
        if body[i] == "|":
            cells.append("".join(cur).strip())
            cur = []
        else:
            cur.append(body[i])
        i += 1
    cells.append("".join(cur).strip())
    return cells


def registered_hypotheses(text: str) -> list[str]:
    """The ids of the registered hypotheses (``**H1:`` ...) in the registration's section 1. Ids only, never a status."""
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("## 1."))
    end = next(i for i, ln in enumerate(lines) if i > start and ln.startswith("## "))
    ids = {m.group(1) for ln in lines[start:end] for m in re.finditer(r"\*\*(H\d+)\b", ln)}
    return sorted(ids, key=lambda h: int(h[1:]))


def amendments(text: str) -> dict[str, str]:
    """Each amendment of the registration's section 12 by its id (A1 ... A27, A22.1, A26.1), with its rows' text."""
    out: dict[str, str] = {}
    inside = False
    for line in text.splitlines():
        if line.startswith("## "):
            inside = line.startswith("## 12.")
            continue
        if inside and _AMENDMENT_ROW.match(line):
            m = _AMENDMENT_ID.search(line)
            if m:
                out[m.group(1)] = out.get(m.group(1), "") + line + "\n"
    return out


def section_exists(text: str, section: str) -> bool:
    """A Markdown heading whose text starts with ``section`` (after any leading symbol, ``Section`` or ``Part``)."""
    pat = re.compile(r"^[^\w]*(?:section\s+|part\s+)?" + re.escape(section.lower()) + r"(?=[\s.:)\u2014\u2013,*]|$)")
    for line in text.splitlines():
        m = _HEADING.match(line)
        if m and pat.match(m.group(1).lower()):
            return True
    return False


def _numbered_item_exists(text: str, section: str) -> bool:
    """``11.7`` as item 7 of the numbered list in section 11 (``## 11.``): how the registration numbers its threats."""
    head, _, item = section.partition(".")
    if not item:
        return False
    lines = text.splitlines()
    starts = [i for i, ln in enumerate(lines) if ln.startswith(f"## {head}.")]
    if not starts:
        return False
    end = next((i for i, ln in enumerate(lines) if i > starts[0] and ln.startswith("## ")), len(lines))
    return any(ln.startswith(f"{item}. ") for ln in lines[starts[0]:end])


def parse_anchor(anchor: str | dict[str, Any]) -> dict[str, Any]:
    """A source anchor as a dict. A string is an amendment and part (``A24(g)(i)``), ``plan: <heading>``,
    ``PREREGISTRATION section N`` or ``DEFERRED N``."""
    if isinstance(anchor, dict):
        return anchor
    m = _ANCHOR_AMENDMENT.match(anchor)
    if m:
        return {"kind": "amendment", "amendment": m.group(1), "parts": re.findall(r"\(([a-z0-9]+)\)", m.group(2))}
    if anchor.startswith("plan: "):
        return {"kind": "document_line", "document": PLAN_PATH, "line": anchor[len("plan: "):]}
    m = re.fullmatch(r"PREREGISTRATION section (\d+(?:\.\d+)?)", anchor)
    if m:
        return {"kind": "registration_section", "section": m.group(1)}
    m = re.fullmatch(r"DEFERRED (\d+)", anchor)
    if m:
        return {"kind": "deferred_row", "row": m.group(1)}
    return {"kind": "unknown", "text": anchor}


def anchor_problem(repo: Repo, anchor: str | dict[str, Any]) -> str | None:
    """``None`` when the anchor exists in the repository; otherwise what is missing."""
    a = parse_anchor(anchor)
    kind = a.get("kind")
    if kind == "amendment":
        rows = amendments(repo.read_text(REGISTRATION_PATH))
        if a["amendment"] not in rows:
            return f"{a['amendment']} is not an amendment in {REGISTRATION_PATH} section 12"
        row, parts = rows[a["amendment"]], a.get("parts", [])
        if parts:
            m = re.search(r"\*\*\(" + re.escape(parts[0]) + r"\)", row)
            if not m:
                return f"{a['amendment']}({parts[0]}) is not a part of {a['amendment']}"
            pos = m.end()
            for sub in parts[1:]:
                k = row.find(f"({sub})", pos)
                if k < 0:
                    return f"{a['amendment']}({')('.join(parts)}): ({sub}) is not under ({parts[0]})"
                pos = k + len(sub) + 2
        return None
    if kind == "registration_section":
        text = repo.read_text(REGISTRATION_PATH)
        ok = section_exists(text, a["section"]) or _numbered_item_exists(text, a["section"])
        return None if ok else f"{REGISTRATION_PATH} has no section {a['section']}"
    if kind == "project_plan_section":
        text = repo.read_text(PROJECT_PLAN_PATH)
        if not section_exists(text, a["section"]):
            return f"{PROJECT_PLAN_PATH} has no section {a['section']}"
        if a.get("item") and a["item"] not in text:
            return f"{PROJECT_PLAN_PATH} does not name {a['item']}"
        return None
    if kind == "deferred_row":
        ok = re.search(r"^\| " + re.escape(str(a["row"])) + r" \|", repo.read_text(DEFERRED_PATH), re.M)
        return None if ok else f"{DEFERRED_PATH} has no row {a['row']}"
    if kind == "brief":
        hits = [p for p in repo.tracked("docs/briefs") if re.match(rf"docs/briefs/BRIEF_{a['brief']}_", p)]
        return None if hits else f"no tracked brief BRIEF_{a['brief']}"
    if kind in ("document", "document_text", "code_text", "document_heading", "document_line"):
        doc = a["document"]
        if not repo.is_tracked(doc):
            return f"{doc} is not tracked"
        if kind == "document":
            return None
        text = repo.read_text(doc)
        if kind in ("document_text", "code_text"):
            return None if a["text"] in text else f"{doc} does not contain {a['text']!r}"
        if kind == "document_line":
            ok = any(ln.startswith(a["line"]) for ln in text.splitlines())
            return None if ok else f"{doc} has no line starting {a['line']!r}"
        ok = any(_HEADING.match(ln) and a["heading"] in ln for ln in text.splitlines())
        return None if ok else f"{doc} has no heading containing {a['heading']!r}"
    return f"an anchor of unknown kind: {anchor!r}"


def quote_problem(repo: Repo, quote: dict[str, Any]) -> str | None:
    if quote.get("kind") == WORD:
        return None if " " not in quote["text"] else f"{quote['text']!r} is marked a word and holds a space"
    doc = quote.get("document")
    if not doc:
        return f"the quotation {quote['text']!r} names no document"
    if not repo.is_tracked(doc):
        return f"{doc} is not tracked"
    if _flat(quote["text"]) not in repo.flat_text(doc):
        return f"{doc} does not contain the quotation {quote['text']!r}"
    return None


# ================================================================================================== the register
def parse_register(text: str) -> list[dict[str, Any]]:
    """The claims register's rows (blocks A, B and C of ``LOGIC_M2.md``), each a dict of its eight columns."""
    rows: list[dict[str, Any]] = []
    block = None
    for line in text.splitlines():
        m = re.match(r"^#### (Block [ABC])", line)
        if m:
            block = m.group(1)
            continue
        if line.startswith("#### ") or line.startswith("### "):
            block = None
            continue
        if block and line.startswith("| ") and not line.startswith("| #") and not line.startswith("|---"):
            cells = _rows_of_table_line(line)
            if len(cells) != len(REGISTER_COLUMNS):
                raise ValueError(f"a register row with {len(cells)} cells: {line[:80]!r}")
            rows.append(dict(zip(REGISTER_COLUMNS, cells)) | {"block": block})
    return rows


def parse_register_status_table(text: str) -> list[dict[str, str]]:
    out = []
    for line in text.splitlines():
        if re.match(r"^\| H\d+:", line):
            cell, status, rows = _rows_of_table_line(line)
            out.append({"hypothesis": cell.split(":")[0], "cell": cell, "status": status, "rows": rows})
    return out


def register_row_references(evidence: str) -> list[str]:
    """The other register rows an Evidence cell names (``rows 1\u20134, 8``), ranges expanded."""
    out: set[int] = set()
    for m in _ROW_REFERENCE.finditer(evidence):
        for part in re.split(r", | and ", m.group(1)):
            lo, _, hi = part.replace("\u2013", "-").partition("-")
            out |= set(range(int(lo), int(hi or lo) + 1))
    return [str(i) for i in sorted(out)]


def register_citations(evidence: str, data_files: list[str]) -> tuple[list[str], list[str]]:
    """The ``docs/data`` files an Evidence cell names (by stem, or by ``dir/stem`` for a file in a subdirectory) and its
    other sources, normalised as the plan's table R writes them."""
    files = []
    for path in data_files:
        rel = path[len(DATA_DIR) + 1:]
        key = rel.rsplit(".", 1)[0]
        if "/" not in rel:
            key = key.rsplit("/", 1)[-1]
        if re.search(r"(?<![A-Za-z0-9_/])" + re.escape(key) + r"(?![A-Za-z0-9_])", evidence):
            files.append(path)
    others: list[str] = []
    for m in _REGISTER_OTHER.finditer(evidence):
        t = m.group(0)
        t = ("DTLight PDF (2312.07795v1)" if t.endswith(".pdf")
             else "paper-module computation" if t == "in this module" else t)
        if t not in others:
            others.append(t)
    return sorted(files), others


# ================================================================================================== history
def _log(repo: Repo, *args: str) -> list[dict[str, str]]:
    out = repo.git("log", "--format=%H%x09%cI%x09%s", *args).stdout
    return [dict(zip(("commit", "date", "subject"), ln.split("\t", 2))) for ln in out.splitlines() if ln]


def _added_and_last(repo: Repo, path: str) -> dict[str, Any]:
    added = _log(repo, "--diff-filter=A", "--", path)
    last = _log(repo, "-1", "--", path)
    return {"added_in": added[-1] if added else None, "last_changed_in": last[0] if last else None}


def build_history(repo: Repo, declaration: dict[str, Any]) -> dict[str, Any]:
    """The facts that need the full history (plan section 7, "the history file")."""
    head = repo.git("rev-parse", "HEAD").stdout.strip()
    files = {path: _added_and_last(repo, path) for path in sorted(declaration["files"])}
    commits: dict[str, Any] = {}
    for value in sorted({v for f in declaration["files"].values() for v in f["commits"]}):
        resolved = repo.git("rev-parse", "--verify", "--quiet", f"{value}^{{commit}}", check=False)
        if resolved.returncode != 0:
            commits[value] = {"full": None, "resolution": "absent", "date": None}
            continue
        full = resolved.stdout.strip()
        ancestor = repo.git("merge-base", "--is-ancestor", full, head, check=False).returncode == 0
        commits[value] = {"full": full, "resolution": "ancestor" if ancestor else "elsewhere",
                          "date": repo.git("show", "-s", "--format=%cI", full).stdout.strip()}
    guards: dict[str, Any] = {}
    for path, f in sorted(declaration["files"].items()):
        guard = f["clean_tree"].get("guard")
        if guard:
            shown = repo.git("show", f"{guard['commit']}:{guard['module']}", check=False)
            guards[path] = {"commit": guard["commit"], "module": guard["module"],
                            "present": shown.returncode == 0 and _guard_line_problem(shown.stdout, guard) is None}
    configuration = {cf: _added_and_last(repo, cf)
                     for b in declaration["baselines"] for cf in b["configuration_files"]}
    return {
        "format_version": HISTORY_FORMAT,
        "what": ("The facts of the evidence inventory that need the full history, written by "
                 "`python -m offline.evidence_inventory history` in a full clone. CI's checkout is shallow, so `build` "
                 "reads this file and a gated test (shallow_checkout) regenerates it byte for byte."),
        "alignment": ("files and configuration files by path; commits by the value a file records; guards by the path "
                      "of the file whose clean tree they support; R7 lines by <path>@<commit>:<line>. Never by "
                      "position."),
        "resolution_rule": ("ancestor: an ancestor of HEAD when history ran; elsewhere: an object in the repository "
                            "that is not; absent: git rev-parse --verify <value>^{commit} fails. Add and last commits: "
                            "git log --diff-filter=A and git log -1, both without --follow. R7 lines: line <line> of "
                            "git show <commit>:<path>, or null when git cannot show it."),
        "files": files, "commits": commits, "guards": guards, "configuration_files": dict(sorted(configuration.items())),
        "r7_lines": r7_commit_lines(repo, declaration),
    }


def _r7_citations(record: Any) -> list[dict[str, Any]]:
    """A checked record's cited lines: where the run started, the code root's commit, the record made at the time."""
    if not isinstance(record, dict) or record.get("checked") is not True:
        return []
    return [c for key in ("where", "code_root_commit_source", "at_the_time_record")
            for c in (record.get(key) or []) if isinstance(c, dict)]


def r7_line_key(citation: dict[str, Any]) -> str:
    """The history's key for a line cited at a commit: ``<path>@<commit>:<line>``."""
    return f"{citation.get('path')}@{citation.get('commit')}:{citation.get('line')}"


def r7_commit_lines(repo: Repo, declaration: dict[str, Any]) -> dict[str, str | None]:
    """For ``history``: each line an R7 record cites at a recorded commit, read there (``None`` when unreadable)."""
    lines: dict[str, str | None] = {}
    for record in (declaration["r7"].get("files") or {}).values():
        for c in _r7_citations(record):
            if c.get("kind") != "commit":
                continue
            shown = repo.git("show", f"{c.get('commit')}:{c.get('path')}", check=False)
            text = shown.stdout.split("\n") if shown.returncode == 0 else []
            n = c.get("line")
            lines[r7_line_key(c)] = text[n - 1] if isinstance(n, int) and 0 < n <= len(text) else None
    return dict(sorted(lines.items()))


def _guard_line_problem(source: str, guard: dict[str, Any]) -> str | None:
    if source.count(guard["line"]) != 1:
        return f"the line occurs {source.count(guard['line'])} times"
    lines = source.split("\n")
    i = next(k for k, ln in enumerate(lines) if guard["line"] in ln)
    if i < 2 or lines[i - 2].strip() != guard["condition"]:
        return f"the condition {guard['condition']!r} is not two lines above it"
    defs = [ln for ln in lines[:i] if ln.startswith("def ")]
    if not defs or not defs[-1].startswith(f"def {guard['function']}("):
        return f"it is not inside def {guard['function']}"
    return None


# ================================================================================================== build
def _commit_role(declaration: dict[str, Any], pointer: str | None) -> str:
    if pointer is None:
        return "in text"
    for rule in declaration["commit_roles"]:
        if re.search(rule["pattern"], pointer):
            return rule["role"]
    return "run time"


def _back_references(declaration: dict[str, Any]) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    reg: dict[str, list[str]] = {}
    hyp: dict[str, list[str]] = {}
    for row in declaration["register"]["rows"]:
        for p in row["files"]:
            reg.setdefault(p, []).append(row["id"])
    for row in declaration["hypotheses"]:
        for f in row["files"] + row["beside"]:
            hyp.setdefault(f"{DATA_DIR}/{f}", []).append(row["id"])
    return ({k: sorted(set(v), key=int) for k, v in reg.items()}, {k: sorted(set(v)) for k, v in hyp.items()})


def _file_row(repo: Repo, declaration: dict[str, Any], history: dict[str, Any], path: str,
              reg: dict[str, list[str]], hyp: dict[str, list[str]]) -> dict[str, Any]:
    f = declaration["files"][path]
    facts = repo.facts(path)
    code_commits = []
    resolved_run = set()
    for value in f["commits"]:
        hist = history["commits"].get(value, {"full": None, "resolution": None, "date": None})
        pointers = facts["commits"].get(value, [])
        roles = [{"pointer": p, "role": _commit_role(declaration, p)} for p in pointers] or [
            {"pointer": None, "role": "in text"}]
        code_commits.append({"value": value, "full": hist["full"], "resolution": hist["resolution"],
                             "pointers": roles})
        if any(r["role"] in ("run time", "write time") for r in roles):
            resolved_run.add(hist["full"] or value)
    guard = f["clean_tree"].get("guard")
    clean_tree = {"evidence_at_tag": f["clean_tree"]["evidence_at_tag"],
                  "flags": [{"pointer": p, "value": v} for p, v in facts["flags"]],
                  "true_flags": f["clean_tree"]["true_flags"],
                  "guard": None if not guard else guard | {"present": history["guards"].get(path, {}).get("present")}}
    role = ({"value": facts["role"], "source": "the file's role field"} if facts["role"] is not None
            else {"value": f["role"], "source": "declared"})
    inputs = [{"path": i, "sha256": repo.sha256(i),
               "digest_recorded_at": facts["digests"].get(repo.sha256(i), [])} for i in f["inputs"]]
    return {
        "path": path, "kind": path.rsplit(".", 1)[-1], "bytes": repo.size(path), "sha256": repo.sha256(path),
        "format_version": facts["format_version"], "writer": f["writer"], "role": role,
        "code_commits": code_commits, "not_commits": f["not_commits"],
        "commit_disagreement": len(resolved_run) > 1,
        "clean_tree": clean_tree, "recompute_tests": f["recompute_tests"], "ruling_c": f["ruling_c"],
        "added_in": history["files"][path]["added_in"], "last_changed_in": history["files"][path]["last_changed_in"],
        "packets_reviews": f["packets_reviews"], "register_rows": reg.get(path, []), "h_rows": hyp.get(path, []),
        "inputs": inputs, "seeds_draws": f["seeds_draws"], "class": f["class"], "regeneration": f["regeneration"],
        "rests_on_p84b_cells": f["rests_on_p84b_cells"], "r7_candidate": f["r7_candidate"],
        "r7": (declaration["r7"].get("files") or {}).get(path),
    }


def _provenance(declaration: dict[str, Any], row: dict[str, Any], seen: tuple[str, ...] = ()) -> dict[str, Any]:
    """In the repository iff every file is P, every other source is in the repository, and so is every row it cites."""
    files = declaration["files"]
    not_proof = [p for p in row["files"] if files[p]["class"]["class"] not in PROOF]
    sources = declaration["register"]["other_sources"]
    outside = [s for s in row["other_sources"] if sources[s]["in_repository"] is False]
    gaps = {g for p in not_proof for g in files[p]["class"]["gaps"]} | {sources[s]["gap"] for s in outside
                                                                        if sources[s]["gap"]}
    by_id = {r["id"]: r for r in declaration["register"]["rows"]}
    rows_not = []
    for rid in row["via_rows"]:
        if rid in seen or rid == row["id"]:
            continue
        sub = _provenance(declaration, by_id[rid], seen + (row["id"],))
        if not sub["in_the_repository"]:
            rows_not.append(rid)
            gaps |= set(sub["gaps"])
    return {"in_the_repository": not not_proof and not outside and not rows_not, "gaps": sorted(gaps),
            "files_not_proof": not_proof, "sources_not_in_the_repository": outside,
            "rows_not_in_the_repository": rows_not}


def build_inventory(repo: Repo, declaration: dict[str, Any], history: dict[str, Any]) -> dict[str, Any]:
    """``docs/inventory/evidence_inventory.json``: tables H, R and F, the Not rows, the baselines and the cut list."""
    reg, hyp = _back_references(declaration)
    files = [_file_row(repo, declaration, history, p, reg, hyp) for p in sorted(declaration["files"])]
    commits_of = {r["path"]: [c["value"] for c in r["code_commits"]] for r in files}
    status_of = {r["hypothesis"]: r for r in declaration["register"]["status_table"]}
    h_reg: dict[str, list[str]] = {}
    for row in declaration["register"]["rows"]:
        for h in row["h_rows"]:
            h_reg.setdefault(h, []).append(row["id"])
    hypotheses = []
    for row in sorted(declaration["hypotheses"], key=lambda r: r["id"]):
        paths = [f"{DATA_DIR}/{f}" for f in row["files"]]
        hypotheses.append(row | {
            "commits": sorted({c for p in paths for c in commits_of.get(p, [])}),
            "register_rows": sorted(set(h_reg.get(row["id"], [])), key=int),
            "register_status": (f"{declaration['register']['version']}, {row['hypothesis']}"
                                if row["hypothesis"] in status_of else "not covered"),
            "cuts": list(row.get("cuts", [])),
        })
    results = []
    sources = declaration["register"]["other_sources"]
    for row in sorted(declaration["register"]["rows"], key=lambda r: int(r["id"])):
        results.append({
            "id": row["id"], "label": row["label"], "hypothesis_cell": row["hypothesis_cell"],
            "h_rows": row["h_rows"], "h_rows_note": row["h_rows_note"], "files": row["files"],
            "via_rows": row["via_rows"],
            "other_sources": [{"source": s} | sources[s] for s in row["other_sources"]],
            "commits": sorted({c for p in row["files"] for c in commits_of.get(p, [])}),
            "seeds_draws": [{"file": p, "text": declaration["files"][p]["seeds_draws"]} for p in row["files"]],
            "classes": {p: declaration["files"][p]["class"]["class"] for p in row["files"]},
            "provenance": _provenance(declaration, row),
            "rests_on_p84b_cells": row["rests_on_p84b_cells"], "notes": row["notes"],
        })
    baselines = [b | {"configuration_commits": {cf: history["configuration_files"].get(cf)
                                                for cf in b["configuration_files"]}}
                 for b in declaration["baselines"]]
    counts = {
        "classes": {c: sum(r["class"]["class"] == c for r in files) for c in CLASSES},
        "statuses": {s: sum(h["status"] == s for h in hypotheses) for s in STATUSES},
        "cut_reasons": {k: sum(c["reason_kind"] == k for c in declaration["cuts"]) for k in REASON_KINDS},
        "results_in_the_repository": sum(r["provenance"]["in_the_repository"] for r in results),
        "rests_on_p84b_cells": {"files": sum(r["rests_on_p84b_cells"]["answer"] == "yes" for r in files),
                                "register_rows": sum(r["rests_on_p84b_cells"]["answer"] == "yes" for r in results)},
        "r7": {"candidates": sum(r["r7_candidate"] for r in files),
               "checked": sum(bool(r["r7"]) and r["r7"].get("checked") is True for r in files),
               "not_checked": sum(bool(r["r7"]) and r["r7"].get("checked") is False for r in files),
               "from_another_worktree": sum(bool(r["r7"]) and r["r7"].get("started_from_another_worktree") is True
                                            for r in files)},
        "files": len(files), "hypotheses": len(hypotheses), "not_rows": len(declaration["not_rows"]),
        "results": len(results), "baselines": len(baselines), "cuts": len(declaration["cuts"]),
    }
    return {
        "format_version": FORMAT_VERSION,
        "what": ("The evidence inventory of the paper master's tasks 1.1, 1.3, 1.4 and 1.5: table H (hypotheses, "
                 "predictions, expectations and gates, with their statuses), table R (the claims register's rows), "
                 "table F (every tracked file under docs/data, with its commits, clean-tree evidence and class), the "
                 "baselines of task 1.3 and the cut list of task 1.5. Written by `python -m offline.evidence_inventory "
                 "build`; rendered to evidence_inventory.md from this file alone."),
        "alignment": ("Rows are keyed by stable ids: H rows by id, results by the register's row id, files by path, cuts "
                      "by the plan's row number. No row is keyed by a line or by its position. Commit pointers use * for "
                      "every list index."),
        "determinism": ("json.dumps(sort_keys=True, indent=1, ensure_ascii=False) plus a final newline; rows sorted by "
                        "id; no float computed; no environment variable read; no commit of its own and no time."),
        "inputs": {
            "declaration": {"path": DECLARATION_PATH, "sha256": repo.sha256(DECLARATION_PATH)},
            "history": {"path": HISTORY_PATH, "sha256": repo.sha256(HISTORY_PATH)},
            "registration": {"path": REGISTRATION_PATH, "sha256": repo.sha256(REGISTRATION_PATH)},
            "register": {"version": declaration["register"]["version"], "sha256": declaration["register"]["sha256"]},
            "plan": declaration["plan"],
        },
        "rulings": declaration["rulings"], "counts": counts,
        "hypotheses": hypotheses,
        "not_rows": sorted((n | {"cuts": list(n.get("cuts", []))} for n in declaration["not_rows"]),
                           key=lambda r: r["id"]),
        "results": results, "files": files, "baselines": baselines, "baselines_notes": declaration["baselines_notes"],
        "cuts": sorted(declaration["cuts"], key=lambda c: int(c["id"])), "cuts_not_fired": declaration["cuts_not_fired"],
        "register_status_table": declaration["register"]["status_table"],
        "register_disagreements": declaration["register_disagreements"], "gaps": declaration["gaps"],
        "p84b_measurement": declaration["p84b_measurement"], "ci_records": declaration["ci_records"],
        "r7": {k: v for k, v in declaration["r7"].items() if k != "files"}, "cited_by_none": declaration["cited_by_none"],
    }


# ================================================================================================== Markdown
def _cell(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ").strip() or "-"


def _table(header: list[str], rows: list[list[Any]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return out


def _short(path: str) -> str:
    return path[len(DATA_DIR) + 1:] if path.startswith(DATA_DIR + "/") else path


def _r7_cite(c: dict[str, Any]) -> str:
    """A cited line as ``path:line``, ``path@commit:line`` or ``output/...:line (sha256 ...)``, then its text."""
    if c.get("kind") == "commit":
        place = f"{c.get('path')}@{str(c.get('commit'))[:12]}:{c.get('line')}"
    elif c.get("kind") == "output":
        place = f"{c.get('path')}:{c.get('line')} (sha256 {str(c.get('sha256'))[:12]})"
    else:
        place = f"{c.get('path')}:{c.get('line')}"
    return f"{place} `` {c.get('text')} ``"


def _status_records(row: dict[str, Any]) -> str:
    """The records outside docs/data a row's status comes from (round R1.2): each quoted document and docs/inventory
    record once, in the order the row gives them."""
    out = []
    for s in row["status_source"]:
        kind = status_source_kind(s)
        if kind == "quotation":
            out.append(f"{s['document']} (quotation)")
        elif kind == "record":
            out.append(f"{s['record']} (record)")
    return ", ".join(dict.fromkeys(out))


def _anchor_label(anchor: str | dict[str, Any]) -> str:
    """An anchor as a reader cites it: a string as it is; a quotation anchor as its document and words."""
    if isinstance(anchor, str):
        return anchor
    if anchor.get("kind") in ("document_text", "code_text"):
        return f'{anchor["document"]}: "{anchor["text"]}"'
    return json.dumps(anchor, sort_keys=True, ensure_ascii=False)


def render_markdown(inventory: dict[str, Any]) -> str:
    """The inventory as Markdown, from the JSON alone."""
    inp, counts = inventory["inputs"], inventory["counts"]
    out = [
        "# The evidence inventory",
        "",
        f"Format `{inventory['format_version']}`. Rendered by `python -m offline.evidence_inventory build` from "
        f"`{JSON_PATH}` alone; do not edit by hand. The plan is `{inp['plan']['path']}` at the tag "
        f"`{inp['plan']['tag']}` ({inp['plan']['tag_commit'][:12]}) with its dated revisions.",
        "",
        _cell(inventory["alignment"]),
        "",
        "## Pinned inputs",
        "",
    ]
    out += _table(["input", "path or version", "sha256"], [
        ["declaration", inp["declaration"]["path"], inp["declaration"]["sha256"]],
        ["history", inp["history"]["path"], inp["history"]["sha256"]],
        ["registration", inp["registration"]["path"], inp["registration"]["sha256"]],
        ["claims register (`LOGIC_M2.md`, read through `RLTRAFFIC_PAPER_DIR`)", inp["register"]["version"],
         inp["register"]["sha256"]],
    ])
    out += ["", "## Counts", ""]
    out += _table(["what", "count"], [
        ["files under docs/data, by class (task 1.4)", ", ".join(f"{k} {v}" for k, v in counts["classes"].items())],
        ["H rows, by status (task 1.1)", ", ".join(f"{k} {v}" for k, v in counts["statuses"].items())],
        ["Not rows", counts["not_rows"]],
        ["register rows (results)", f"{counts['results']}; in the repository: {counts['results_in_the_repository']}"],
        ["rests on creation-clock values of the P8.4b cells",
         f"files {counts['rests_on_p84b_cells']['files']}, register rows {counts['rests_on_p84b_cells']['register_rows']}"],
        ["R7, file by file (the paper master's point 8, 2026-12-13)",
         f"candidates {counts['r7']['candidates']}; checked {counts['r7']['checked']}; not checked (class S or N) "
         f"{counts['r7']['not_checked']}; from another worktree {counts['r7']['from_another_worktree']}"],
        ["baselines (task 1.3)", counts["baselines"]],
        ["cut list (task 1.5), by reason", ", ".join(f"{k} {v}" for k, v in counts["cut_reasons"].items())],
    ])
    out += ["", f"## Table H: hypotheses, predictions, expectations, gates and stop rules "
                f"({len(inventory['hypotheses'])})", ""]
    out += _table(["id", "hypothesis", "registered in", "standing", "status", "reason", "note", "files",
                   "register rows", "status record", "cuts"],
                  [[h["id"], h["hypothesis"] or "-", h["registered_in"], h["standing"], f"**{h['status']}**",
                    (h["reason"] or {}).get("text", ""), (h["note"] or {}).get("text", ""),
                    ", ".join(h["files"]) + (f" (beside: {', '.join(h['beside'])})" if h["beside"] else ""),
                    ", ".join(h["register_rows"]), _status_records(h), ", ".join(h["cuts"])]
                   for h in inventory["hypotheses"]])
    recorded = [h for h in inventory["hypotheses"]
                if any(status_source_kind(s) in ("quotation", "record") for s in h["status_source"])]
    out += ["", f"### Status records outside docs/data, by row ({len(recorded)})", ""]
    for h in recorded:
        for s in h["status_source"]:
            if status_source_kind(s) == "quotation":
                out.append(f'- **{h["id"]}.** `{s["document"]}`: "{_cell(s["text"])}"')
            elif status_source_kind(s) == "record":
                out.append(f'- **{h["id"]}.** `{s["record"]}#{s["pointer"]}` = {_cell(s["expected"])}')
    out += ["", f"### Not rows ({len(inventory['not_rows'])})", ""]
    out += _table(["id", "what", "source", "cuts"],
                  [[n["id"], n["what"], ", ".join(map(_anchor_label, n["anchors"])), ", ".join(n["cuts"])]
                   for n in inventory["not_rows"]])
    out += ["", f"## Table R: the claims register's rows ({len(inventory['results'])})", ""]
    out += _table(["row", "label", "H rows", "files", "other sources", "in the repository", "gaps",
                   "rests on P8.4b cells"],
                  [[r["id"], r["label"], ", ".join(r["h_rows"]) or "-",
                    ", ".join(f"{_short(p)} ({r['classes'][p]})" for p in r["files"]) or "none",
                    ", ".join(s["source"] for s in r["other_sources"]) or "none",
                    "yes" if r["provenance"]["in_the_repository"] else "no", " ".join(r["provenance"]["gaps"]) or "-",
                    r["rests_on_p84b_cells"]["answer"]] for r in inventory["results"]])
    out += ["", "### Routes and notes, by row", ""]
    for r in inventory["results"]:
        out.append(f"- **Row {r['id']}.** Rests on the P8.4b cells: {r['rests_on_p84b_cells']['answer']}; "
                   f"{_cell(r['rests_on_p84b_cells']['route'])}")
        if r["rests_on_p84b_cells"]["reroll"]:
            out.append(f"  - Re-roll: {_cell(r['rests_on_p84b_cells']['reroll'])}")
        for n in r["notes"]:
            out.append(f"  - {_cell(n['text'])} ({_cell(n['ruling'])})")
    out += ["", f"## Table F: the tracked files under docs/data ({len(inventory['files'])})", ""]
    out += _table(["file", "class", "writer", "commits (resolution)", "clean tree", "recompute tests", "regeneration",
                   "rests on P8.4b cells", "register rows", "H rows"],
                  [[_short(f["path"]), f["class"]["class"] + ("" if not f["class"]["gaps"] else
                                                              " " + " ".join(f["class"]["gaps"])),
                    f["writer"]["module"] or f["writer"]["how"],
                    ", ".join(f"{c['value'][:12]} ({c['resolution']})" for c in f["code_commits"]) or "none recorded",
                    "; ".join(f"{x['pointer']} {str(x['value']).lower()}" for x in f["clean_tree"]["flags"])
                    or ("guard " + f["clean_tree"]["guard"]["module"] + "@" + f["clean_tree"]["guard"]["commit"][:8]
                        if f["clean_tree"]["guard"] else "none"),
                    len(f["recompute_tests"]), f["regeneration"]["class"], f["rests_on_p84b_cells"]["answer"],
                    ", ".join(f["register_rows"]) or "-", ", ".join(f["h_rows"]) or "-"] for f in inventory["files"]])
    out += ["", "### The R3 field's routes, by file (every file whose route reads re-rolled cells)", ""]
    for f in inventory["files"]:
        r3 = f["rests_on_p84b_cells"]
        if r3["reroll"]:
            out.append(f"- `{f['path']}`: {r3['answer']}; {_cell(r3['route'])}")
            out.append(f"  - Re-roll: {_cell(r3['reroll'])}")
    m = inventory["p84b_measurement"]
    out += ["", "## The P8.4b campaign's cells, described once (ruling R3.1)", "", _cell(m["text"]), ""]
    out += _table(["re-roll", "commit", "cells", "compared", "differing"],
                  [[r["by"], (r.get("commit") or r.get("head", ""))[:12], r["cells"], r["compared"], r["differing"]]
                   for r in m["rerolls"]])
    checked = [f for f in inventory["files"] if f["r7"] and f["r7"].get("checked") is True]
    unchecked = [f for f in inventory["files"] if f["r7"] and f["r7"].get("checked") is False]
    out += ["", "## R7, file by file (the paper master's point 8, 2026-12-13)", "", _cell(inventory["r7"]["state"]), ""]
    out += _table(["file", "class R7 gives", "run", "from another worktree", "working directory", "code root",
                   "code root's commit", "answer"],
                  [[_short(f["path"]), f["r7"]["class"], f["r7"]["run"],
                    "yes" if f["r7"]["started_from_another_worktree"] else "no", f["r7"]["working_directory"],
                    f["r7"]["code_root"], f["r7"]["code_root_commit"][:12], f["r7"]["answer"]] for f in checked])
    out.append("")
    for f in checked:
        out.append(f"- `{f['path']}`: {_cell(f['r7']['basis'])}")
        for label, key in (("where the run started", "where"), ("the code root's commit", "code_root_commit_source"),
                           ("the record made at the time", "at_the_time_record")):
            out += [f"  - {label}: {_r7_cite(c)}" for c in f["r7"][key]]
    if unchecked:
        out += ["", f"Not checked, class S or N ({len(unchecked)}): "
                + ", ".join(f"`{_short(f['path'])}`" for f in unchecked) + "."]
    out += ["", "## Gaps R1-R8 (section 6, as ruled)", ""]
    out += _table(["gap", "what", "ruling", "state"],
                  [[k, v["what"], v["ruling"], v.get("state", "")] for k, v in sorted(inventory["gaps"].items())])
    out += ["", f"## Task 1.3: the baselines ({len(inventory['baselines'])})", ""]
    out += _table(["method", "configuration files", "source", "recorded decision", "documents"],
                  [[b["method"], ", ".join(b["configuration_files"]), b["source_class"], b["recorded_decision"],
                    "; ".join(f"{d['document']} {d['section']}" for d in b["documents"])]
                   for b in inventory["baselines"]])
    out += [""] + [f"- {_cell(n['text'])} (the master's addition {n['addition']})" for n in inventory["baselines_notes"]]
    out += ["", f"## Task 1.5: the cut list ({len(inventory['cuts'])})", ""]
    out += _table(["#", "scope", "item", "source", "reason", "kind", "state", "deviation from the registration"],
                  [[c["id"], c["scope"], c["item"], c["source"], c["recorded_reason"], c["reason_kind"], c["state"],
                    "yes" if c["deviation_from_the_registration"] else "-"] for c in inventory["cuts"]])
    out += ["", "### Cuts that did not fire", ""]
    out += [f"- **{c['id']}.** {_cell(c['text'])}" for c in inventory["cuts_not_fired"]]
    out += ["", "## The register's status table and the seven disagreements (ruling B)", ""]
    out += _table(["hypothesis", "the register's status", "rows"],
                  [[s["hypothesis"], s["status"], s["rows"]] for s in inventory["register_status_table"]])
    out += [""]
    out += _table(["#", "hypothesis", "the register", "the inventory", "ruling"],
                  [[d["id"], d["hypothesis"], d["register"], d["inventory"], d["ruling"]]
                   for d in inventory["register_disagreements"]])
    out += ["", "## CI records", ""]
    out += [f"- {r['run']} ({r['run_id']}, at {r['commit'][:12]}): {_cell(r['role'])}" for r in inventory["ci_records"]]
    return "\n".join(out) + "\n"


# ================================================================================================== checks
def check_counts(declaration: dict[str, Any]) -> list[str]:
    """The rows against the counts the rulings state (``rulings`` in the declaration)."""
    r = declaration["rulings"]
    found = {
        "classes": dict(Counter(f["class"]["class"] for f in declaration["files"].values())),
        "statuses": dict(Counter(h["status"] for h in declaration["hypotheses"])),
    }
    problems = [f"{k}: the rows give {found[k]}, the rulings {r[k]}" for k in found
                if {x: n for x, n in found[k].items() if n} != {x: n for x, n in r[k].items() if n}]
    cuts = declaration["cuts"]
    got = {"items": len(cuts), "registered": sum(c["scope"] == "registered" for c in cuts),
           "planned": sum(c["scope"] == "planned" for c in cuts),
           "deviations from the registration": sum(c["deviation_from_the_registration"] for c in cuts)}
    got |= {k: sum(c["reason_kind"] == k for c in cuts) for k in REASON_KINDS}
    # A reason kind that no cut has and the rulings do not state is not compared (the kind of 2026-12-14 before cut 47).
    problems += [f"cuts: {k} is {v} in the rows and {r['cuts'].get(k)} in the rulings" for k, v in got.items()
                 if r["cuts"].get(k) != v and (v or k in r["cuts"])]
    return problems


def status_source_kind(source: dict[str, Any]) -> str:
    """A status source's kind, by its keys (round R1.2, 2026-12-14): ``artifact`` (a pointer into a tracked file under
    docs/data, as before), ``quotation`` (a quotation from a tracked file, checked as the cut list's quotations are) or
    ``record`` (a pointer into a tracked JSON file under docs/inventory/); ``unknown`` for any other set of keys."""
    keys = set(source)
    if keys == {"artifact", "pointer", "expected"}:
        return "artifact"
    if keys == {"document", "text"}:
        return "quotation"
    if keys == {"record", "pointer", "expected"}:
        return "record"
    return "unknown"


def status_source_problem(repo: Repo, cache: dict[str, Any], source: dict[str, Any]) -> str | None:
    """``None`` when the status source holds; otherwise what does not. The docs/data messages are the ones check 2 has
    always given."""
    kind = status_source_kind(source)
    if kind == "quotation":
        return quote_problem(repo, source)
    if kind == "unknown":
        return f"a status source of unknown kind, with the keys {sorted(source)}"
    if kind == "artifact":
        path = f"{DATA_DIR}/{source['artifact']}"
    else:
        path = source["record"]
        if not path.startswith(INVENTORY_DIR + "/"):
            return f"the record {path} is not under {INVENTORY_DIR}/"
        if not path.endswith(".json"):
            return f"the record {path} is not a JSON file"
    if not repo.is_tracked(path):
        return f"{path} is not tracked"
    if path not in cache:
        cache[path] = json.loads(repo.read_text(path))
    try:
        value = pointer_get(cache[path], source["pointer"])
    except KeyError:
        return f"{path}#{source['pointer']} does not resolve"
    if not _same(value, source["expected"]):
        return f"{path}#{source['pointer']} holds {value!r}, declared {source['expected']!r}"
    return None


def check_status_sources(repo: Repo, declaration: dict[str, Any]) -> list[str]:
    """Check 2: every H row's status source resolves to its declared value or quotation; every Not row names its
    source."""
    problems: list[str] = []
    cache: dict[str, Any] = {}
    for row in declaration["hypotheses"]:
        if row["status"] not in ("not computed", "withdrawn") and not row["status_source"]:
            problems.append(f"{row['id']}: a {row['status']} row with no status source")
        for s in row["status_source"]:
            p = status_source_problem(repo, cache, s)
            if p:
                problems.append(f"{row['id']}: {p}")
    for n in declaration["not_rows"]:
        if not n["anchors"]:
            problems.append(f"Not row {n['id']}: names no source")
        problems += [f"Not row {n['id']}: {p}" for p in map(lambda a: anchor_problem(repo, a), n["anchors"]) if p]
    return problems


def check_statuses(repo: Repo, declaration: dict[str, Any]) -> list[str]:
    """Check 3: one of the five statuses; a reason with its source for inconclusive, not computed and withdrawn."""
    problems: list[str] = []
    ids = [h["id"] for h in declaration["hypotheses"]]
    problems += [f"{i}: the id is not unique" for i, n in Counter(ids).items() if n > 1]
    for row in declaration["hypotheses"]:
        if row["status"] not in STATUSES:
            problems.append(f"{row['id']}: status {row['status']!r} is none of {STATUSES}")
        reason = row.get("reason") or {}
        if row["status"] in REASONED:
            if not str(reason.get("text", "")).strip():
                problems.append(f"{row['id']}: a {row['status']} row with no reason")
            if not reason.get("anchors"):
                problems.append(f"{row['id']}: its reason names no source")
        for a in list(reason.get("anchors", [])) + list((row.get("note") or {}).get("anchors", [])):
            p = anchor_problem(repo, a)
            if p:
                problems.append(f"{row['id']}: {p}")
    return problems


def check_digests(repo: Repo, inventory: dict[str, Any]) -> list[str]:
    """Check 4: every file row's sha256 and size match the file."""
    problems = []
    for row in inventory["files"]:
        if repo.sha256(row["path"]) != row["sha256"] or repo.size(row["path"]) != row["bytes"]:
            problems.append(f"{row['path']}: sha256 {repo.sha256(row['path'])}, the inventory records {row['sha256']}")
    return problems


def check_commit_scan(repo: Repo, declaration: dict[str, Any], history: dict[str, Any]) -> list[str]:
    """Check 5: a re-scan finds exactly the listed commits, and every 40-hex run is listed or allow-listed."""
    problems: list[str] = []
    for path in repo.tracked(DATA_DIR):
        f = declaration["files"].get(path)
        if f is None:
            problems.append(f"{path}: not in the declaration")
            continue
        found = set(repo.facts(path)["commits"])
        declared = set(f["commits"])
        allowed = {n["value"] for n in f["not_commits"]}
        problems += [f"{path}: {v} is in the file and not listed" for v in sorted(found - declared - allowed)]
        problems += [f"{path}: {v} is listed and not in the file" for v in sorted((declared | allowed) - found)]
        problems += [f"{path}: {n['value']} is allow-listed without a reason" for n in f["not_commits"]
                     if not n.get("reason")]
        problems += [f"{path}: {v} has no resolution in the history file" for v in sorted(declared)
                     if v not in history.get("commits", {})]
    return problems


def check_flags(repo: Repo, declaration: dict[str, Any]) -> list[str]:
    """Every true dirty flag a file holds has its declared meaning at the same pointer, and every declared one holds."""
    problems = []
    for path, f in sorted(declaration["files"].items()):
        found = {p for p, v in repo.facts(path)["flags"] if v is True}
        declared = {t["pointer"] for t in f["clean_tree"]["true_flags"]}
        problems += [f"{path}: {p} is true and has no declared meaning" for p in sorted(found - declared)]
        problems += [f"{path}: {p} has a declared meaning and is not true" for p in sorted(declared - found)]
        problems += [f"{path}: the meaning of {t['pointer']} names no source" for t in f["clean_tree"]["true_flags"]
                     if not t.get("source") or not t.get("meaning")]
    return problems


def check_other_sources(repo: Repo, declaration: dict[str, Any]) -> list[str]:
    """A register row's other source is in the repository only with the tracked files that hold it (``paths``); a
    source outside names none. Part D (R5) moved three sources inside, and this keeps the claim checkable."""
    problems = []
    for name, source in sorted(declaration["register"]["other_sources"].items()):
        paths = source.get("paths")
        if source["in_repository"] is True:
            if not paths:
                problems.append(f"other source {name!r}: in the repository, and names no file")
            problems += [f"other source {name!r}: {p} is not tracked" for p in paths or [] if not repo.is_tracked(p)]
        elif paths is not None:
            problems.append(f"other source {name!r}: not in the repository, and names the files {paths}")
    return problems


def check_gap_records(repo: Repo, declaration: dict[str, Any]) -> list[str]:
    """A gap whose ruled action put a record into the repository names it (``record``), and that file is tracked.
    Part F (R6 (a)) is the first; like ``check_other_sources``, this keeps a gap's stated state checkable."""
    return [f"gap {name!r}: its record {gap['record']} is not tracked"
            for name, gap in sorted(declaration["gaps"].items()) if "record" in gap and not repo.is_tracked(gap["record"])]


def _r7_citation_problem(repo: Repo, history: dict[str, Any], c: Any) -> str | None:
    """``None`` when the cited line holds its text: at HEAD, in the history's copy of the line at its commit, or (for
    output/) when the citation is well formed, since the gated check reads output/ itself."""
    if not isinstance(c, dict) or c.get("kind") not in R7_CITATION_KINDS:
        return f"a citation of unknown kind: {c!r}"
    where, line, text = c.get("path"), c.get("line"), c.get("text")
    if not isinstance(where, str) or not isinstance(line, int) or line < 1 or not isinstance(text, str) or not text:
        return f"a citation names a path, a line number and its text: {c!r}"
    if c["kind"] == "head":
        if not repo.is_tracked(where):
            return f"{where} is not tracked"
        lines = repo.read_text(where).split("\n")
        return None if line <= len(lines) and text in lines[line - 1] else f"{where}:{line} does not contain {text!r}"
    if c["kind"] == "commit":
        if not isinstance(c.get("commit"), str) or not _RUN40.fullmatch(c["commit"]):
            return f"{where}:{line}: a line cited at a commit names the commit in full"
        recorded = history.get("r7_lines", {})
        if r7_line_key(c) not in recorded:
            return f"{r7_line_key(c)}: the history does not record that line"
        if recorded[r7_line_key(c)] is None or text not in recorded[r7_line_key(c)]:
            return f"{r7_line_key(c)} does not contain {text!r}"
        return None
    if not where.startswith("output/") or not isinstance(c.get("sha256"), str) or not _SHA256.fullmatch(c["sha256"]):
        return f"{where}:{line}: a line under output/ names its file there and the file's sha256"
    return None


def r7_record_problems(repo: Repo, declaration: dict[str, Any], history: dict[str, Any], path: str,
                       record: dict[str, Any]) -> list[str]:
    """One file's R7 record against the repository (point 8 of 2026-12-13).

    An S or N candidate reads ``R7_NOT_CHECKED``: R7 cannot lower it. A P candidate is checked: the lines that show
    where its run started; if from another worktree, the code root's commit from the packet (R7 (a)) and the record made
    at the time, which gives P(a) or P(a+b) (without one the file goes to S). R7 changes no class otherwise: the class
    it gives is the file's, unless the file is held at S by another open gap (ruling C)."""
    f = declaration["files"][path]
    cls = f["class"]["class"]
    if not isinstance(record, dict):
        return [f"{path}: an R7 record is an object"]
    if record.get("checked") is False:
        problems = [] if record == R7_NOT_CHECKED else [f"{path}: an unchecked record reads {R7_NOT_CHECKED!r}"]
        if cls not in ("S", "N"):
            problems.append(f"{path}: class {cls} can be lowered by R7, so its record must be checked")
        return problems
    if record.get("checked") is not True:
        return [f"{path}: checked is true or false"]
    missing, extra = [k for k in R7_KEYS if k not in record], sorted(set(record) - set(R7_KEYS))
    if missing or extra:
        return [f"{path}: an R7 record's keys: missing {missing}, unexpected {extra}"]
    problems = [f"{path}: {key} is empty" for key in ("answer", "basis", "run", "code_root", "working_directory")
                if not isinstance(record[key], str) or not record[key].strip()]
    other, given = record["started_from_another_worktree"], record["class"]
    if not isinstance(other, bool) or other != (record["working_directory"] != record["code_root"]):
        problems.append(f"{path}: started_from_another_worktree says whether the working directory and the code root "
                        "differ")
    if not record["where"]:
        problems.append(f"{path}: no line shows where the run started")
    if other is True:
        if not record["code_root_commit_source"]:
            problems.append(f"{path}: a run from another worktree records the code root's commit from the packet")
        if record["at_the_time_record"] and given not in ("P(a)", "P(a+b)"):
            problems.append(f"{path}: a record made at the time gives P(a) or P(a+b), not {given}")
        if not record["at_the_time_record"] and given != "S":
            problems.append(f"{path}: without a record made at the time the file goes to S, not {given}")
    held = cls == "S" and bool(f["class"]["gaps"])
    if given != cls and not (held and given in PROOF):
        problems.append(f"{path}: R7 gives {given}, but the file's class is {cls}")
    if record["code_root_commit"] not in f["commits"]:
        problems.append(f"{path}: the code root's commit {record['code_root_commit']!r} is not one the file records")
    for c in _r7_citations(record):
        problem = _r7_citation_problem(repo, history, c)
        if problem:
            problems.append(f"{path}: {problem}")
    return problems


def check_r7(repo: Repo, declaration: dict[str, Any], history: dict[str, Any]) -> list[str]:
    """R7, file by file: every candidate and no other file carries a record, each record holds, and the history records
    exactly the lines the records cite at their commits. Without ``r7.files`` no per-file record is claimed."""
    records = declaration["r7"].get("files")
    problems: list[str] = []
    cited: set[str] = set()
    if records is not None:
        candidates = {p for p, f in declaration["files"].items() if f["r7_candidate"]}
        problems += [f"{p}: an R7 candidate without a record" for p in sorted(candidates - set(records))]
        problems += [f"{p}: a record, but not an R7 candidate" for p in sorted(set(records) - candidates)]
        for p in sorted(set(records) & candidates):
            problems += r7_record_problems(repo, declaration, history, p, records[p])
            cited |= {r7_line_key(c) for c in _r7_citations(records[p]) if c.get("kind") == "commit"}
    problems += [f"{key}: the history records a line that no R7 record cites"
                 for key in sorted(set(history.get("r7_lines", {})) - cited)]
    return problems


def check_file_set(repo: Repo, declaration: dict[str, Any], inventory: dict[str, Any]) -> list[str]:
    """Check 6: the file rows are exactly the tracked files under docs/data."""
    tracked = repo.tracked(DATA_DIR)
    problems = []
    for name, listed in (("the declaration", sorted(declaration["files"])),
                         ("the inventory", [r["path"] for r in inventory["files"]])):
        problems += [f"{p}: tracked and not in {name}" for p in tracked if p not in set(listed)]
        problems += [f"{p}: in {name} and not tracked" for p in listed if p not in set(tracked)]
        if listed != sorted(listed):
            problems.append(f"{name}: the file rows are not sorted by path")
    return problems


def _stem(path: str) -> str:
    rel = path[len(DATA_DIR) + 1:]
    return rel.rsplit(".", 1)[0]


def check_closure(repo: Repo, declaration: dict[str, Any]) -> list[str]:
    """Check 7: R and H files are F rows; every F row is in the input closure of some R or H row or cited by none."""
    files = declaration["files"]
    problems = []
    seed = set()
    for row in declaration["register"]["rows"]:
        problems += [f"row {row['id']}: {p} is not a file row" for p in row["files"] if p not in files]
        seed |= {p for p in row["files"] if p in files}
    for row in declaration["hypotheses"]:
        for name in row["files"] + row["beside"]:
            if f"{DATA_DIR}/{name}" not in files:
                problems.append(f"{row['id']}: {name} is not a file row")
            else:
                seed.add(f"{DATA_DIR}/{name}")
    for path, f in sorted(files.items()):
        for i in f["inputs"]:
            if i not in files:
                problems.append(f"{path}: its input {i} is not a file row")
            elif _stem(i).rsplit("/", 1)[-1] not in repo.read_text(path):
                problems.append(f"{path}: its input {i} is not named in it")
    reach: set[str] = set()
    todo = sorted(seed)
    while todo:
        p = todo.pop()
        if p in reach or p not in files:
            continue
        reach.add(p)
        todo += files[p]["inputs"]
    outside = set(files) - reach
    declared = set(declaration["cited_by_none"])
    problems += [f"{p}: in no input closure and not listed as cited by none" for p in sorted(outside - declared)]
    problems += [f"{p}: listed as cited by none and in an input closure" for p in sorted(declared - outside)]
    return problems


def check_completeness(repo: Repo, declaration: dict[str, Any]) -> list[str]:
    """Check 8, R1.2: every registered hypothesis has an H row, and every H row (all of them since the paper master's
    answer Q-code of 2026-12-14, not only H1-H4's) has a tracked results file under docs/data, a quoted tracked record,
    a docs/inventory record, or is not computed or withdrawn with a reason."""
    problems = []
    for hid in registered_hypotheses(repo.read_text(REGISTRATION_PATH)):
        if not any(r["hypothesis"] == hid for r in declaration["hypotheses"]):
            problems.append(f"{hid}: registered, and no H row")
    cache: dict[str, Any] = {}
    for row in declaration["hypotheses"]:
        has_files = bool(row["files"]) and all(repo.is_tracked(f"{DATA_DIR}/{f}") for f in row["files"])
        has_record = any(status_source_kind(s) in ("quotation", "record")
                         and status_source_problem(repo, cache, s) is None for s in row["status_source"])
        reason = row.get("reason") or {}
        has_reason = (row["status"] in ("not computed", "withdrawn") and str(reason.get("text", "")).strip() != ""
                      and bool(reason.get("anchors"))
                      and all(anchor_problem(repo, a) is None for a in reason["anchors"]))
        if not (has_files or has_record or has_reason):
            label = f"{row['id']} ({row['hypothesis']})" if row["hypothesis"] else row["id"]
            problems.append(f"{label}: neither a tracked results file, a quoted tracked record, a docs/inventory "
                            f"record nor a reasoned not computed or withdrawn")
    return problems


def check_cut_references(repo: Repo, declaration: dict[str, Any]) -> list[str]:
    """Round R1.2 (2026-12-14): an H row or a Not row may name cuts by their ids; each must be on the cut list."""
    ids = {c["id"] for c in declaration["cuts"]}
    problems = []
    for prefix, rows in (("", declaration["hypotheses"]), ("Not row ", declaration["not_rows"])):
        for row in rows:
            cuts = row.get("cuts", [])
            if not isinstance(cuts, list) or not all(isinstance(c, str) for c in cuts):
                problems.append(f"{prefix}{row['id']}: its cuts are not a list of cut ids")
                continue
            problems += [f"{prefix}{row['id']}: names cut {c!r}, which the cut list does not hold"
                         for c in cuts if c not in ids]
    return problems


def _node_problem(repo: Repo, node: str) -> str | None:
    path, _, name = node.partition("::")
    if not path.startswith("tests/") or not repo.is_tracked(path):
        return f"{path} is not a tracked test file"
    if not re.search(r"^\s*def " + re.escape(name.split("[")[0]) + r"\(", repo.read_text(path), re.M):
        return f"{node} does not exist"
    return None


def check_regeneration(repo: Repo, declaration: dict[str, Any]) -> list[str]:
    """Check 9: every regeneration names a real test node or a command its module defines (read, never run)."""
    problems: list[str] = []
    for path, f in sorted(declaration["files"].items()):
        r = f["regeneration"]
        if r["class"] not in REGENERATION_CLASSES:
            problems.append(f"{path}: regeneration class {r['class']!r} is unknown")
        if r["class"].startswith("Y") and not (r["nodes"] or r["commands"]):
            problems.append(f"{path}: regenerable, and names no command or test")
        for node in r["nodes"] + [t["node"] for t in f["recompute_tests"]]:
            p = _node_problem(repo, node)
            if p:
                problems.append(f"{path}: {p}")
        for c in r["commands"]:
            if not repo.is_tracked(c["module"]):
                problems.append(f"{path}: {c['module']} is not tracked")
                continue
            source = repo.read_text(c["module"])
            for w in c["words"]:
                quoted = re.search(r"[\"']" + re.escape(w) + r"[\"']", source)
                if not quoted:
                    problems.append(f"{path}: {c['module']} defines no {w!r}")
    return problems


def check_baselines_and_cuts(repo: Repo, declaration: dict[str, Any]) -> list[str]:
    """Check 10: tasks 1.3 and 1.5 against the repository."""
    problems: list[str] = []
    for b in declaration["baselines"]:
        tag = f"baseline {b['method']}"
        if not b["configuration_files"]:
            problems.append(f"{tag}: no configuration file")
        problems += [f"{tag}: {cf} is not tracked" for cf in b["configuration_files"] if not repo.is_tracked(cf)]
        if b["source_class"] not in SOURCE_CLASSES:
            problems.append(f"{tag}: source {b['source_class']!r} is none of {SOURCE_CLASSES}")
        for d in b["documents"]:
            if not repo.is_tracked(d["document"]):
                problems.append(f"{tag}: {d['document']} is not tracked")
            elif not section_exists(repo.read_text(d["document"]), d["section"]):
                problems.append(f"{tag}: {d['document']} has no section {d['section']!r}")
        problems += [f"{tag}: {p}" for p in (anchor_problem(repo, a) for a in b.get("anchors", [])) if p]
        problems += [f"{tag}: {p}" for p in (quote_problem(repo, q) for q in b["quotes"]) if p]
    for n in declaration["baselines_notes"]:
        problems += [f"note {n['addition']}: {p}" for p in (anchor_problem(repo, a) for a in n["anchors"]) if p]
    ids = [c["id"] for c in declaration["cuts"]]
    problems += [f"cut {i}: the id is not unique" for i, n in Counter(ids).items() if n > 1]
    for c in declaration["cuts"]:
        tag = f"cut {c['id']}"
        if not c["recorded_reason"].strip():
            problems.append(f"{tag}: no recorded reason")
        if c["reason_kind"] not in REASON_KINDS:
            problems.append(f"{tag}: reason kind {c['reason_kind']!r} is none of {REASON_KINDS}")
        required = AUTHOR_REASONS.get(c["reason_kind"])
        if required is not None and c.get("author_reason") != required:
            date = c["reason_kind"][c["reason_kind"].index("(") + 1:-1]
            problems.append(f"{tag}: recorded after the fact, without the author's reason of {date}")
        if not c["anchors"]:
            problems.append(f"{tag}: its source has no anchor")
        problems += [f"{tag}: {p}" for p in (anchor_problem(repo, a) for a in c["anchors"]) if p]
        problems += [f"{tag}: {p}" for p in (quote_problem(repo, q) for q in c["quotes"]) if p]
        problems += [f"{tag}: {d} is not tracked" for d in c["docs_data"] if not repo.is_tracked(d)]
    if AUTHOR_REASON not in repo.flat_text(PLAN_PATH):
        problems.append(f"{PLAN_PATH} does not hold the author's reason of 2026-12-08")
    return problems


def check_guards(repo: Repo, declaration: dict[str, Any]) -> list[str]:
    """Gated (full history): every declared guard line is present at its recorded commit, under its condition."""
    problems = []
    for path, f in sorted(declaration["files"].items()):
        guard = f["clean_tree"].get("guard")
        if not guard:
            continue
        shown = repo.git("show", f"{guard['commit']}:{guard['module']}", check=False)
        if shown.returncode != 0:
            problems.append(f"{path}: {guard['module']} is not readable at {guard['commit']}")
            continue
        p = _guard_line_problem(shown.stdout, guard)
        if p:
            problems.append(f"{path}: {guard['module']}@{guard['commit'][:12]}: {p}")
    return problems


def check_register(repo: Repo, declaration: dict[str, Any], text: str) -> list[str]:
    """Gated (``paper_register``): the transcription against ``LOGIC_M2.md``, row by row, each problem led by its row."""
    problems: list[str] = []
    parsed = {r["id"]: r for r in parse_register(text)}
    data_files = repo.tracked(DATA_DIR)
    transcribed = {r["id"]: r for r in declaration["register"]["rows"]}
    problems += [f"row {i}: in the register and not transcribed" for i in sorted(set(parsed) - set(transcribed))]
    problems += [f"row {i}: transcribed and not in the register" for i in sorted(set(transcribed) - set(parsed))]
    for rid in sorted(set(parsed) & set(transcribed), key=int):
        row, mine = parsed[rid], transcribed[rid]
        files, others = register_citations(row["evidence"], data_files)
        label = row["label"].split(";")[0].strip()
        for field, theirs, ours in (("label", label, mine["label"]),
                                    ("rows cited", register_row_references(row["evidence"]), mine["via_rows"]),
                                    ("registered hypothesis", row["hypothesis"], mine["hypothesis_cell"]),
                                    ("files", files, mine["files"]), ("other sources", others, mine["other_sources"])):
            if theirs != ours:
                problems.append(f"row {rid}: {field}: the register has {theirs!r}, the transcription {ours!r}")
        unmapped = [o for o in others if o not in declaration["register"]["other_sources"]]
        problems += [f"row {rid}: the citation {o!r} maps to no listed other source" for o in unmapped]
    status = parse_register_status_table(text)
    if status != declaration["register"]["status_table"]:
        problems.append("status table: the register's \"Status of each registered hypothesis\" differs from the "
                        "transcription")
    return problems


def _capture_line(root: Path, declared_root: str, capture: str, number: int) -> str | None:
    path = Path(capture)
    if str(path).startswith(declared_root.rstrip("/") + "/"):
        path = root / Path(capture).relative_to(declared_root)
    elif capture.startswith("output/"):
        path = root / capture[len("output/"):]
    if not path.is_file():
        return None
    lines = path.read_text(encoding="utf-8").splitlines()
    return lines[number - 1] if 0 < number <= len(lines) else None


def r7_output_problems(declaration: dict[str, Any], root: Path) -> list[str]:
    """Gated (``campaign_output``): every R7 record's line under output/ is there, in a file of the declared sha256."""
    problems = []
    for path, record in sorted((declaration["r7"].get("files") or {}).items()):
        for c in _r7_citations(record):
            if c.get("kind") != "output":
                continue
            name = str(c.get("path"))
            target = root / name[len("output/"):]
            if not name.startswith("output/") or not target.is_file():
                problems.append(f"{path}: {name} is absent")
                continue
            data = target.read_bytes()
            if hashlib.sha256(data).hexdigest() != c.get("sha256"):
                problems.append(f"{path}: {name}: sha256 {hashlib.sha256(data).hexdigest()}, declared {c.get('sha256')}")
            lines, n = data.decode("utf-8").split("\n"), c.get("line")
            if not isinstance(n, int) or not 0 < n <= len(lines) or str(c.get("text")) not in lines[n - 1]:
                problems.append(f"{path}: {name}:{n} does not contain {c.get('text')!r}")
    return problems


def check_output_facts(repo: Repo, declaration: dict[str, Any], root: Path,
                       load_checkpoint: Callable[[Path], dict[str, Any]]) -> list[str]:
    """Gated (``campaign_output``): the facts read from ``output/`` hold. ``load_checkpoint`` reads one checkpoint
    (the caller's torch); this module imports no torch."""
    facts = declaration["output_facts"]
    problems: list[str] = []
    for record in declaration["ci_records"]:
        for j in record.get("junit", []):
            path = root / j["path"]
            if not path.is_file():
                problems.append(f"{record['run']}: {path} is absent")
                continue
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != j["sha256"]:
                problems.append(f"{record['run']} {j['leg']}: sha256 {hashlib.sha256(data).hexdigest()}, declared "
                                f"{j['sha256']}")
            suites = ET.fromstring(data).iter("testsuite")
            totals = Counter()
            cases = []
            for s in suites:
                for key in ("tests", "failures", "errors", "skipped"):
                    totals[key] += int(s.get(key, 0))
                cases += [c for c in s.iter("testcase") if c.get("classname") == record["testcase"]["classname"]
                          and c.get("name") == record["testcase"]["name"]]
            if dict(totals) != record["totals"]:
                problems.append(f"{record['run']} {j['leg']}: totals {dict(totals)}, declared {record['totals']}")
            if len(cases) != 1 or any(child.tag in ("failure", "error", "skipped") for child in cases[0]):
                problems.append(f"{record['run']} {j['leg']}: the test case did not pass once")
    declared_root = facts["output_root"]
    for art in facts["capture_artifacts"]:
        doc = json.loads(repo.read_text(art))
        for s in doc["sessions"]:
            line = _capture_line(root, declared_root, s["capture"], s["line"])
            want = f"token consumed; stage {s['stage']} {s['stamp']} from {s['run_tree']} at {s['code_commit']};"
            if line is None or not line.startswith(want):
                problems.append(f"{art}: {s['capture']} line {s['line']} is not {want!r}")
        for key in ("evaluation_code_commit", "d4rl_session"):
            block = doc.get(key)
            if not block:
                continue
            for token_line in block["token_lines"]:
                capture, _, number = token_line.rpartition(" line ")
                line = _capture_line(root, declared_root, capture, int(number))
                ok = (line is not None and line.startswith(f"token consumed; stage {block['stage']} ")
                      and f" from {block['run_tree']} at {block['code_commit']};" in line)
                if not ok:
                    problems.append(f"{art}#/{key}: {token_line} does not name {block['code_commit']}")
    for c in facts["capture_first_lines"]:
        doc = json.loads(repo.read_text(c["artifact"]))
        line = _capture_line(root, declared_root, pointer_get(doc, c["capture_pointer"]), 1)
        if line != pointer_get(doc, c["pointer"]):
            problems.append(f"{c['artifact']}#{c['pointer']}: not the capture's first line")
    few = facts["few_shot"]
    runs = json.loads(repo.read_text(few["artifact"]))["runs"]
    if len(runs) != few["runs"]:
        problems.append(f"{few['artifact']}: {len(runs)} runs, declared {few['runs']}")
    for name, run in sorted(runs.items()):
        path = root / run["checkpoint"]
        if not path.is_file():
            problems.append(f"{few['artifact']} {name}: {path} is absent")
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest() != run["checkpoint_sha256"]:
            problems.append(f"{few['artifact']} {name}: the checkpoint's sha256 differs from the record's")
        provenance = load_checkpoint(path).get("provenance", {})
        if provenance.get("git_commit") != few["git_commit"] or \
                provenance.get("runtime", {}).get("git_dirty") is not few["git_dirty"]:
            problems.append(f"{few['artifact']} {name}: provenance {provenance.get('git_commit')!r}, git_dirty "
                            f"{provenance.get('runtime', {}).get('git_dirty')!r}")
    return problems + r7_output_problems(declaration, root)


def ungated_problems(repo: Repo, declaration: dict[str, Any], history: dict[str, Any],
                     inventory: dict[str, Any]) -> list[str]:
    """Every ungated check, with check 1 (the committed outputs equal a fresh build) first."""
    problems = []
    built = build_inventory(repo, declaration, history)
    if dumps(built) != repo.read_text(JSON_PATH):
        problems.append(f"{JSON_PATH}: differs from a fresh build")
    if render_markdown(built) != repo.read_text(MARKDOWN_PATH):
        problems.append(f"{MARKDOWN_PATH}: differs from a fresh render")
    for check in (check_counts,):
        problems += check(declaration)
    for check2 in (check_status_sources, check_statuses, check_closure, check_completeness, check_regeneration,
                   check_baselines_and_cuts, check_flags, check_other_sources, check_gap_records, check_cut_references):
        problems += check2(repo, declaration)
    problems += check_digests(repo, inventory)
    problems += check_commit_scan(repo, declaration, history)
    problems += check_r7(repo, declaration, history)
    problems += check_file_set(repo, declaration, inventory)
    return problems


# ================================================================================================== command line
def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m offline.evidence_inventory", description=__doc__.split("\n")[0])
    parser.add_argument("--repo-root", default=str(REPO_ROOT), help="the repository to read (default: this one)")
    sub = parser.add_subparsers(dest="command", required=True)
    h = sub.add_parser("history", help="write the history file (full clone only)")
    h.add_argument("--out", default=None, help=f"where to write it (default: {HISTORY_PATH} in the repository)")
    b = sub.add_parser("build", help="write the inventory's JSON and Markdown")
    b.add_argument("--out-dir", default=None, help="where to write both files (default: docs/inventory/)")
    sub.add_parser("check", help="run every ungated check and print each problem")
    args = parser.parse_args(argv)
    repo = Repo(Path(args.repo_root))
    declaration = json.loads(repo.read_text(DECLARATION_PATH))
    if declaration.get("format_version") != DECLARATION_FORMAT:
        print(f"{DECLARATION_PATH}: format {declaration.get('format_version')!r}, expected {DECLARATION_FORMAT!r}",
              file=sys.stderr)
        return 2
    if args.command == "history":
        if repo.git("rev-parse", "--is-shallow-repository").stdout.strip() == "true":
            print("history needs the full history; this checkout is shallow", file=sys.stderr)
            return 2
        out = Path(args.out) if args.out else repo.root / HISTORY_PATH
        _write(out, dumps(build_history(repo, declaration)))
        print(f"wrote {out}")
        return 0
    history = json.loads(repo.read_text(HISTORY_PATH))
    if args.command == "build":
        inventory = build_inventory(repo, declaration, history)
        out_dir = Path(args.out_dir) if args.out_dir else repo.root / Path(JSON_PATH).parent
        _write(out_dir / Path(JSON_PATH).name, dumps(inventory))
        _write(out_dir / Path(MARKDOWN_PATH).name, render_markdown(inventory))
        print(f"wrote {out_dir / Path(JSON_PATH).name} and {out_dir / Path(MARKDOWN_PATH).name}")
        return 0
    inventory = json.loads(repo.read_text(JSON_PATH))
    problems = ungated_problems(repo, declaration, history, inventory)
    for p in problems:
        print(p)
    print(f"{len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
