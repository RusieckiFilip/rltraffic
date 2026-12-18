"""M4 data layer: every number the seven main-text objects show, taken from committed files by a stated rule.

Format version: ``m4-objects/1.0`` (the files this layer writes under ``manuscript/generated/``).

What this layer reads: committed files only -- ``docs/data/*.json``, ``docs/inventory/register_check.json``, the
scenario files under ``scenarios/``, ``PREREGISTRATION.md`` (by amendment, the quoted text found by content) and
the transcriptions under ``manuscript/inputs/``. It imports only the standard library and numpy, so the CI tests can
run it (``make_objects.py --data-only``). It never reads ``paper/`` or ``output/``.

Alignment convention: an average travel time shown for a method is ``working.controller_level + final.point`` of
the method's part-1 quantity in ``p8_1_final_statistic.json`` (the behaviour policy's level plus the final point of
the method's difference from it), counted from the scheduled departure (the record's ``creation`` clock) unless the
element says entry (``entry``). A difference keeps the record's orientation; the only sign reversals are Fig.
context's K = 20 minus K = 1 and K = 20 minus K = 2 (the record stores K = 1 minus K = 20 and K = 2 minus K = 20),
each marked on its elements (``reversed``), as the briefs allow.

Every shown number is an *element*: an id, a rule (``terms``: a sum of record values times coefficients, each named by
file and JSON pointer; ``mean`` / ``sd1`` / ``arm_mean``: the three reductions the briefs allow, the last the plain
mean of one field over the rows an arm holds; or a counting rule over a scenario file), the value, a format code and
the string shown. ``sources.json`` lists every element with its rule, file and pointer; the CI tests resolve each one
again by their own route. An element that no object prints (kept for the text, or for a check) carries
``printed: false`` and the reason; every other element is printed somewhere, which ``Elements.check_printed`` proves.

Round 2 (2026-12-18): every caption opens with a two-line placeholder for the conclusion sentence, then a technical
part (``with_placeholder``; ``caption_words`` counts it); the seven rows of Tab. results without a p8_1 interval take
their leader separation from the exploratory driver ``m4_separation.py`` (passed in by ``make_objects.py``; this
module never imports it); Fig. networks' bottom panel takes its numbers from ``panel_facts`` (mockup r26's
``facts()``), counted from the two roadnet files.

Round 3 (2026-12-18): each of the seven main captions opens with the author's accepted sentence instead of the
placeholder (``Conclusions``, from ``manuscript/inputs/conclusions.json``): its counted numbers are elements (Fig.
networks' 16 and 8, and four in the object ``conclusions``), the filled sentence must equal the accepted one character
for character, and the checks of the brief's A.4 run on the records (each raises on failure; ``Conclusions.doc``
records what each read). The appendix captions keep the placeholder; ``caption_parts`` splits any caption into its
opening and its technical part.

Round 4 (2026-12-18, the fixes after gate R4), each change listed here:
- Tab. results' sentence is the author's new one; ``conclusions.json`` records the change.
- Tab. status: H3's second clause on Grid 4x4 carries a ``pointer`` to Tab. transfer. ``tab_status.json``'s
  ``checks`` records that the register's status cell still gives both reasons (``_h3_grid_check``).
- Fig. context's trend carries its ``weights``: the elements ``fig_context.weight.k<K>``, the coefficients of the trend
  quantity's arms in p8_1 in the order of K, replacing round 1's unprinted weights from p5_3c. ``fig_context.json``'s
  ``checks`` records that they are the centred ranks of K and that, applied to the K averages, they give the trend's
  point (``_context_weight_checks``).
- ``fig_networks.json``'s ``street_labels`` gives each street label's place (``_street_labels``).

Every one of these checks raises on failure.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FORMAT_VERSION = "m4-objects/1.0"
MINUS = "\u2212"

P81 = "docs/data/p8_1_final_statistic.json"
RC = "docs/inventory/register_check.json"
P53C = "docs/data/p5_3c_context_sweep.json"
P52S = "docs/data/p5_2_statements.json"
P92 = "docs/data/p9_2_sumo_anchors.json"
P73A = "docs/data/p7_3a_zero_shot.json"
P73B = "docs/data/p7_3b_anchor.json"
P73C = "docs/data/p7_3c_grid4x4.json"
P73D = "docs/data/p7_3d_grid4x4.json"
PREREG = "PREREGISTRATION.md"
HZ1_ROADNET = "scenarios/hangzhou_1x1_bc-tyc_18041610_1h/roadnet.json"
HZ1_FLOW = "scenarios/hangzhou_1x1_bc-tyc_18041610_1h/flow.json"
GRID_ROADNET = "scenarios/grid4x4/grid4x4_roadnet_red.json"
HZ4_ROADNET = "scenarios/hangzhou_4x4_gudang_18041610_1h/roadnet_4X4.json"
HZ4_FLOW = "scenarios/hangzhou_4x4_gudang_18041610_1h/hangzhou_4x4_gudang_18041610_1h.json"
A3_QUOTE = "the declared MAPPO training budget B is raised once, 500 \u2192 1000 episodes"
# The registration's general rule for intervals (its Descriptives); the source of the interval level printed.
LEVEL_QUOTE = "mean \u00b1 95% CI. **Effect sizes are mandatory**"
P46 = "docs/data/p4_6_declaration.json"
P52D = "docs/data/p5_2_declaration_mappo1000.json"
# Round 3: the accepted sentences, the status transcription, the anchors, the spatial footprint record, and the
# registration's definition of the normalised score's two ends (its section 3.4).
CONCLUSIONS = "manuscript/inputs/conclusions.json"
STATUS_TABLE = "manuscript/inputs/status_table.json"
ANCHORS = "manuscript/inputs/register_anchors.json"
P52F = "docs/data/p5_2_spatial_footprint.json"
RHO_QUOTE = "fixed-time = 0, MaxPressure = 1"

NETWORKS: dict[str, tuple[str, ...]] = {
    "hz1x1": ("random_fresh", "fixedtime", "maxpressure", "mappo500", "mappo1000"),
    "grid4x4": ("random_fresh", "fixedtime", "maxpressure", "mappo1000"),
    "hz4x4": ("random_fresh", "fixedtime", "maxpressure", "mappo1000"),
}
METHODS = ("DT", "BC", "%BC", "IQL")
METHOD_ID = {"DT": "DT", "BC": "BC", "%BC": "pBC", "IQL": "IQL"}
METHOD_KEYS: dict[str, dict[str, str]] = {
    "hz1x1": {"DT": "dt", "BC": "bc", "%BC": "bc_top10", "IQL": "iql"},
    "grid4x4": {"DT": "dt_nomix", "BC": "bc_m", "%BC": "bc_top10_perix_m", "IQL": "iql_m"},
    "hz4x4": {"DT": "dt_nomix", "BC": "bc_m", "%BC": "bc_top10_perix_m", "IQL": "iql_m"},
}
KIND_OF_DATASET = {"random_fresh": "random", "fixedtime": "fixed-time", "maxpressure": "MaxPressure",
                   "mappo500": "MAPPO", "mappo1000": "MAPPO"}
# The seven rows whose leader and runner-up have no final interval of their difference in p8_1 (plan section 6.2);
# round 2 takes theirs from the exploratory driver (manuscript/objects/m4_separation.py).
SEVEN_ROWS = (("hz1x1", "random_fresh"), ("hz1x1", "maxpressure"), ("hz1x1", "mappo500"), ("hz1x1", "mappo1000"),
              ("grid4x4", "random_fresh"), ("grid4x4", "fixedtime"), ("grid4x4", "maxpressure"))
EXPLORATORY_FILE = "manuscript/generated/data/leader_separation_exploratory.json"
# Where a final interval of the leader-runner-up difference exists, by row (plan section 6.1).
FINAL_DIFFERENCE = {("hz1x1", "fixedtime"): "p5.row1.hz1x1.fixedtime.creation",
                    ("grid4x4", "mappo1000"): "p4.row12.dt_minus_bc_m.creation",
                    ("hz4x4", "random_fresh"): "p5.row23.hz4x4.random_fresh.creation",
                    ("hz4x4", "fixedtime"): "p5.row23.hz4x4.fixedtime.creation",
                    ("hz4x4", "maxpressure"): "p5.row23.hz4x4.maxpressure.creation",
                    ("hz4x4", "mappo1000"): "p5.row23.hz4x4.mappo1000.creation"}

# Colours: grey and one colour per figure (style rule J); the DT is drawn in INK1 wherever it is drawn.
INK1, INK2, INK3 = "#191919", "#666666", "#8a8a8a"
DT_COLOUR = INK1
ACCENT_OVERVIEW = "#6a4ce2"
BLUE_NETWORKS = "#257de0"

# Every caption opens with this placeholder: the first line is filled to the margin, the second is a full dotted
# line, and the technical part starts on the third, so the measurement holds two full lines for the sentence.
PLACEHOLDER = (r"\textit{[Conclusion sentence: written by the paper master with the author.]}"
               r"\dotfill\mbox{}\newline\mbox{}\dotfill\mbox{}\newline")
# The simulator's rule for a phase the signal can pick: a file phase longer than this is a green the agent may pick, a
# shorter one a transition (envs/phase_control.py, TRANSITION_PHASE_MAX_DURATION; a test reads it from that file).
TRANSITION_MAX_S = 5


# --------------------------------------------------------------------------------------------------------------
# records
# --------------------------------------------------------------------------------------------------------------

def jp(*parts: Any) -> str:
    """A JSON pointer (RFC 6901) from its parts."""
    return "".join("/" + str(p).replace("~", "~0").replace("/", "~1") for p in parts)


class Store:
    """Committed files by repository-relative path, loaded once."""

    def __init__(self, root: Path = ROOT) -> None:
        self.root = root
        self._cache: dict[str, Any] = {}

    def get(self, rel: str) -> Any:
        if rel not in self._cache:
            path = self.root / rel
            text = path.read_text(encoding="utf-8")
            self._cache[rel] = json.loads(text) if rel.endswith(".json") else text
        return self._cache[rel]

    def at(self, rel: str, ptr: str) -> Any:
        doc = self.get(rel)
        if ptr in ("", "/"):
            return doc
        for raw in ptr.lstrip("/").split("/"):
            tok = raw.replace("~1", "/").replace("~0", "~")
            doc = doc[int(tok)] if isinstance(doc, list) else doc[tok]
        return doc

    def sha256(self, rel: str) -> str:
        return hashlib.sha256((self.root / rel).read_bytes()).hexdigest()


def fmt(value: float, code: str) -> str:
    """Format codes: ``fN`` plain, ``sN`` signed (``+`` on positives), N decimals, U+2212 for minus, never a signed
    zero; ``i`` an integer with thousands commas; ``w<suffix>`` a small integer as a word plus the suffix; ``o<suffix>``
    a unit fraction as the word for its part (0.1: "tenth") plus the suffix."""
    kind, rest = code[0], code[1:]
    if kind == "i":
        n = int(round(value))
        text = f"{abs(n):,}"
        return (MINUS + text) if n < 0 else text
    if kind == "w":
        words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
        return words[int(round(value))] + rest
    if kind == "o":
        parts = {2: "half", 3: "third", 4: "quarter", 5: "fifth", 10: "tenth"}
        n = int(round(1.0 / value))
        if abs(n * value - 1.0) > 1e-12:
            raise ValueError(f"{value} is not a unit fraction")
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


def tex(text: str) -> str:
    """A shown string as LaTeX text."""
    return (text.replace("_", r"\_").replace("%", r"\%").replace(MINUS, "$-$").replace("\u00d7", r"$\times$")
            .replace("\u03c1", r"$\rho$").replace("\u2192", r"$\rightarrow$"))


def signalised(roadnet: dict) -> list[dict]:
    return [i for i in roadnet["intersections"] if i["roadLinks"] and not i.get("virtual", False)]


# --------------------------------------------------------------------------------------------------------------
# elements
# --------------------------------------------------------------------------------------------------------------

class Elements:
    """Every shown number, by object, with its rule; the source of ``sources.json``."""

    def __init__(self, store: Store) -> None:
        self.store = store
        self.objects: dict[str, dict[str, Any]] = {}
        self._qidx = {q["qid"]: i for i, q in enumerate(store.get(P81)["quantities"])}
        self._shown: set[str] = set()
        self._conclusions: Conclusions | None = None

    @property
    def conclusions(self) -> Conclusions:
        """Round 3: the accepted sentences and the checks of A.4, one collector per build."""
        if self._conclusions is None:
            self._conclusions = Conclusions(self)
        return self._conclusions

    # -- registration --------------------------------------------------------------------------------------
    def _put(self, obj: str, eid: str, element: dict, rows: list) -> str:
        block = self.objects.setdefault(obj, {"rows": [], "elements": {}})
        if eid in block["elements"]:
            raise ValueError(f"duplicate element {eid}")
        for other in self.objects.values():
            if eid in other["elements"]:
                raise ValueError(f"element {eid} already belongs to another object")
        element["shown"] = fmt(element["value"], element["fmt"])
        element["rows"] = list(rows)
        block["elements"][eid] = element
        for r in rows:
            if r not in block["rows"]:
                block["rows"].append(r)
        return eid

    def terms(self, obj: str, eid: str, terms: list[tuple[str, str, int]], code: str, rows: list,
              note: str = "") -> str:
        value = float(sum(c * float(self.store.at(f, p)) for f, p, c in terms))
        element = {"rule": "terms", "terms": [{"file": f, "pointer": p, "coef": c} for f, p, c in terms],
                   "value": value, "fmt": code}
        if note:
            element["note"] = note
        return self._put(obj, eid, element, rows)

    def reduce(self, obj: str, eid: str, kind: str, rel: str, ptr: str, code: str, rows: list,
               note: str = "") -> str:
        raw = self.store.at(rel, ptr)
        arr = np.asarray(list(raw.values()) if isinstance(raw, dict) else raw, dtype=np.float64)
        value = float(np.mean(arr)) if kind == "mean" else float(np.std(arr, ddof=1))
        element = {"rule": kind, "file": rel, "pointer": ptr, "value": value, "fmt": code}
        if note:
            element["note"] = note
        return self._put(obj, eid, element, rows)

    def rule(self, obj: str, eid: str, kind: str, value: float, code: str, rows: list, **extra: Any) -> str:
        element = {"rule": kind, **extra, "value": float(value), "fmt": code}
        return self._put(obj, eid, element, rows)

    def arm_rows(self, rel: str, ptr: str, select: dict) -> list[dict]:
        """The rows an arm holds: a list of rows filtered by ``select`` (every key equal), or a by-draw map
        (draw -> {anchor: row}) read at ``select["anchor"]`` in draw order."""
        raw = self.store.at(rel, ptr)
        if isinstance(raw, dict):
            return [raw[d][select["anchor"]] for d in sorted(raw)]
        return [r for r in raw if all(r.get(k) == v for k, v in select.items())]

    def arm_mean(self, obj: str, eid: str, rel: str, ptr: str, select: dict, field: str, n: int, code: str,
                 rows: list) -> str:
        """The third allowed reduction: the plain mean (``math.fsum`` / n) of one field over the rows an arm holds."""
        arm = self.arm_rows(rel, ptr, select)
        if len(arm) != n or n == 0:
            raise ValueError(f"{eid}: {len(arm)} rows where the self-check counted {n}")
        value = math.fsum(float(r[field]) for r in arm) / len(arm)
        element = {"rule": "arm_mean", "file": rel, "pointer": ptr, "select": dict(select), "field": field, "n": n,
                   "value": value, "fmt": code}
        return self._put(obj, eid, element, rows)

    def unprinted(self, eid: str, why: str) -> None:
        """Mark an element that no object prints (kept in the data for the text or for a check)."""
        if eid in self._shown:
            raise ValueError(f"{eid} is printed; it cannot be marked unprinted")
        element = self.get(eid)
        element["printed"] = False
        element["not_printed_because"] = why

    def mark_reversed(self, eid: str, kind: str, record_holds: str) -> None:
        """An element that shows the record's number with its sign reversed (the two reversals the briefs allow)."""
        if kind not in ("k20_minus_k1", "k20_minus_k2"):
            raise ValueError(f"reversal {kind!r} is not allowed")
        self.get(eid)["reversed"] = {"kind": kind, "record_holds": record_holds}

    def check_printed(self) -> None:
        """Every element of every object is printed (shown by a builder) or marked unprinted, never both; the macros
        of ``numbers`` are printed by definition (``numbers.tex`` writes each one)."""
        for obj, block in self.objects.items():
            if obj == "numbers":
                continue
            for eid, element in block["elements"].items():
                shown, marked = eid in self._shown, element.get("printed", True) is False
                if shown == marked:
                    raise ValueError(f"{eid}: shown {shown}, marked unprinted {marked}; exactly one must hold")

    # -- p8_1 helpers ---------------------------------------------------------------------------------------
    def q(self, qid: str) -> dict:
        return self.store.get(P81)["quantities"][self._qidx[qid]]

    def qp(self, qid: str, *parts: Any) -> str:
        return jp("quantities", self._qidx[qid], *parts)

    def get(self, eid: str) -> dict:
        for block in self.objects.values():
            if eid in block["elements"]:
                return block["elements"][eid]
        raise KeyError(eid)

    def shown(self, eid: str) -> str:
        """The string an object prints for the element (recorded: the element is printed)."""
        element = self.get(eid)
        if element.get("printed", True) is False:
            raise ValueError(f"{eid} is marked unprinted and cannot be shown")
        self._shown.add(eid)
        return element["shown"]

    def value(self, eid: str) -> float:
        return self.get(eid)["value"]

    # -- outputs --------------------------------------------------------------------------------------------
    def files(self) -> dict[str, str]:
        named: set[str] = set()
        for block in self.objects.values():
            for e in block["elements"].values():
                named |= {t["file"] for t in e.get("terms", [])}
                if "file" in e:
                    named.add(e["file"])
        return {rel: self.store.sha256(rel) for rel in sorted(named)}

    def file_sha256(self, rel: str) -> str:
        return self.store.sha256(rel)

    def sources(self) -> dict:
        return {"format_version": FORMAT_VERSION,
                "what": "every element (shown number) of every object: its register rows, its rule, the committed "
                        "file(s) and JSON pointer(s) it comes from, its value, its format code and the string shown",
                "objects": self.objects, "files": self.files()}

    def values_of(self, obj: str) -> list[dict]:
        return [{"id": eid, "shown": e["shown"], "fmt": e["fmt"]}
                for eid, e in self.objects.get(obj, {"elements": {}})["elements"].items()]


# --------------------------------------------------------------------------------------------------------------
# shared design numbers
# --------------------------------------------------------------------------------------------------------------

def build_design(el: Elements) -> None:
    store = el.store
    el.rule("design", "design.unseen_flows", "draw_count", _draws(store), "i", [], file=P81,
            pointer=jp("method", "draws"))
    el.terms("design", "design.seeds", [(P81, jp("method", "seed_slots"), 1)], "i", [])
    el.terms("design", "design.replicates", [(P81, jp("method", "n_replicates"), 1)], "i", [])
    for idx, name in ((0, "design.mappo_short"), (1, "design.mappo_long")):
        el.rule("design", name, "quote", _quote_number(store, A3_QUOTE, idx), "i", [], file=PREREG, quote=A3_QUOTE,
                index=idx, amendment="A3")
    el.rule("design", "design.interval_level", "quote", _quote_number(store, LEVEL_QUOTE, 0), "i", [], file=PREREG,
            quote=LEVEL_QUOTE, index=0, section="the registration's Descriptives")
    el.terms("design", "design.top_fraction_pct", [(P46, jp("tiers", "mappo1000", "top_decile_fraction"), 100)], "i",
             [], note="per cent of the episodes %BC keeps")
    el.terms("design", "design.top_fraction_word", [(P46, jp("tiers", "mappo1000", "top_decile_fraction"), 1)], "o",
             [], note="the part of the episodes %BC keeps, as a word (M14: 'the best tenth of episodes')")
    el.terms("design", "design.seeds_word", [(P81, jp("method", "seed_slots"), 1)], "w", [])
    env = jp("env_settings")
    # Round 3 (B.3): Fig. networks' caption reads "in one recorded hour".
    el.rule("design", "design.episode_hour_words", "product_hours",
            float(store.at(P46, env + "/max_steps")) * float(store.at(P46, env + "/delta_time")) / 3600.0,
            "w recorded hour", [],
            terms=[{"file": P46, "pointer": env + "/max_steps", "coef": 1},
                   {"file": P46, "pointer": env + "/delta_time", "coef": 1}])
    if el.value("design.episode_hour_words") != 1.0:
        raise ValueError("the caption's 'hour' is singular: the episode must last one hour")
    # Round 3 (B.2): the two ends of the normalised score, read from the registration's definition (its section 3.4).
    for eid, index in (("design.rho_fixedtime", 0), ("design.rho_maxpressure", 1)):
        el.rule("design", eid, "quote", _quote_number(store, RHO_QUOTE, index), "i", [], file=PREREG, quote=RHO_QUOTE,
                index=index, section="the registration's section 3.4, the definition of the normalised score")
    quantities = store.get(P81)["quantities"]
    kinds = {KIND_OF_DATASET[q["qid"].split(".")[2]] for q in quantities if q["part"] == 1}
    el.rule("design", "design.behaviour_kinds_word", "count_kinds", len(kinds), "w", [], file=P81,
            kinds=KIND_OF_DATASET)
    el.terms("design", "design.heads_one", [(P52D, jp("n_head_by_method", "dt_nomix"), 1)], "w", [16])
    el.terms("design", "design.heads_four", [(P52D, jp("n_head_by_method", "dt_nomix_h4"), 1)], "w", [10])
    # Round 2's short captions print none of these four (each stays in the data for the text).
    el.unprinted("design.replicates", "the bootstrap's replicates belong to the methods text (M20); captions say only "
                                      "'95 % final interval' (round 2, D.3)")
    el.unprinted("design.top_fraction_pct", "Fig. overview's caption says 'the best tenth' (design.top_fraction_word)")
    el.unprinted("design.heads_one", "left out of Tab. spatial attention's short caption (round 2, D)")
    el.unprinted("design.heads_four", "left out of Tab. transfer's short caption (round 2, D); the text says which DT "
                                      "was transferred on Grid 4x4")
    el.unprinted("design.behaviour_kinds_word", "Fig. overview's caption no longer opens with the behaviour policies' "
                                                "kinds (round 3, B.4); the figure itself shows them")


def _draws(store: Store) -> float:
    lo, hi = store.at(P81, jp("method", "draws"))
    return float(hi - lo + 1)


def _quote_number(store: Store, quote: str, index: int) -> float:
    text = store.get(PREREG)
    if text.count(quote) != 1:
        raise ValueError(f"quote not found exactly once in {PREREG}: {quote!r}")
    return float(re.findall(r"\d[\d,]*", quote)[index].replace(",", ""))


def caption_n(el: Elements) -> str:
    """The n of every caption (round 2, D.1), from the design elements."""
    return (f"{el.shown('design.seeds')} seeds $\\times$ {el.shown('design.unseen_flows')} unseen perturbed "
            f"traffic flows")


def final_interval(el: Elements, plural: bool = False) -> str:
    """The one name of the final statistic's interval in a caption (round 2, D.3); the method is in the text (M20)."""
    return f"{el.shown('design.interval_level')}\\,\\% final interval" + ("s" if plural else "")


def registered_rule(el: Elements) -> str:
    """The one name of the registered rule's interval in a caption (round 2, D.3)."""
    return f"registered rule: {el.shown('design.seeds_word')} trained models fixed"


def with_placeholder(technical: str) -> str:
    """A caption: the placeholder, then the technical part (a space ends the placeholder's last control word). Since
    round 3 only the appendix captions open this way (A.7)."""
    return PLACEHOLDER + " " + technical


_SYMBOLS = (("\\ddagger", "\u2021"), ("\\dagger", "\u2020"), ("\\times", "\u00d7"), ("\\rho", "\u03c1"),
            ("\\ast", "\u2217"), ("\\downarrow", "\u2193"), ("\\rightarrow", "\u2192"), ("\\ldots", "\u2026"))


def reader_text(latex: str) -> str:
    """The text a reader sees in a caption (round 2, D.9): a reference is one token ("N"), a label nothing, spacing
    commands are spaces, symbols their characters; every other command, brace, dollar and superscript mark goes."""
    s = re.sub(r"\\ref\{[^}]*\}", "N", latex)
    s = re.sub(r"\\label\{[^}]*\}", "", s)
    # Round 3 (D): the em dash "---" is read before the en dash "--".
    s = (s.replace("\\,", " ").replace("~", " ").replace("\\ ", " ").replace("\\%", "%").replace("---", "\u2014")
         .replace("--", "\u2013"))
    for command, char in _SYMBOLS:
        s = s.replace(command, char)
    s = re.sub(r"\\[A-Za-z]+\*?", "", s)
    for mark in "{}$^":
        s = s.replace(mark, "")
    return " ".join(s.split())


def caption_parts(latex_caption: str, opening: str) -> str:
    """The technical part of a caption that opens with ``opening`` (the placeholder, or since round 3 a main
    caption's sentence in LaTeX) followed by one space; anything else stops the build."""
    if not latex_caption.startswith(opening + " "):
        raise ValueError("a caption must open with its sentence or the placeholder, then one space")
    return latex_caption[len(opening) + 1:]


def caption_words(latex_caption: str, opening: str = PLACEHOLDER) -> int:
    """D.9's count: the technical part's words (the opening excluded; round 3, A.6: after the sentence of a main
    caption), split on spaces."""
    return len(reader_text(caption_parts(latex_caption, opening)).split(" "))


# --------------------------------------------------------------------------------------------------------------
# Round 3: the conclusion sentences
# --------------------------------------------------------------------------------------------------------------

class Conclusions:
    """The seven accepted sentences (round 3, A). Each main caption opens with its sentence: the slots of
    ``conclusions.json`` are filled with their elements' shown strings, and the result must equal the accepted sentence
    character for character, else the build stops (a sentence that cannot stand is reported, never rephrased). The
    checks of A.4 run where their records are read; each raises on failure and is recorded with what it read."""

    def __init__(self, el: Elements) -> None:
        self.el = el
        self.source = el.store.get(CONCLUSIONS)
        self.objects: dict[str, dict] = self.source["objects"]
        self.rendered: dict[str, dict] = {}
        self.checks: list[dict] = []

    def check(self, obj: str, what: str, holds: bool, read: dict) -> None:
        self.checks.append({"object": obj, "check": what, "holds": bool(holds), "read": read})
        if not holds:
            raise ValueError(f"A.4 check fails for {obj}: {what} (read: {read})")

    def caption(self, obj: str, technical: str) -> str:
        """The caption of a main object: its sentence in LaTeX, one space, the technical part."""
        entry = self.objects[obj]
        slots = {slot: spec["element"] for slot, spec in entry["slots"].items()}
        filled = entry["with_slots"].format(**{slot: self.el.shown(eid) for slot, eid in slots.items()})
        if filled != entry["accepted"]:
            raise ValueError(f"{obj}: the sentence filled from its elements reads {filled!r}, not the accepted "
                             f"{entry['accepted']!r}")
        sentence_tex = tex(filled)
        if reader_text(sentence_tex) != filled:
            raise ValueError(f"{obj}: the sentence's LaTeX does not read back as the accepted sentence")
        self.rendered[obj] = {"accepted": entry["accepted"], "printed": filled, "tex": sentence_tex,
                              "slots": {slot: {"element": eid, "shown": self.el.get(eid)["shown"],
                                               "rule": entry["slots"][slot]["rule"]} for slot, eid in slots.items()}}
        return sentence_tex + " " + technical

    def doc(self) -> dict:
        if set(self.rendered) != set(self.objects):
            raise ValueError(f"sentences not rendered: {sorted(set(self.objects) - set(self.rendered))}")
        return {"format_version": FORMAT_VERSION, "object": "conclusion sentences",
                "what": "each main caption's sentence as printed (its slots filled from their elements), and every "
                        "check of the round-3 brief's A.4 with what it read from the records",
                "source": {"file": CONCLUSIONS, "sha256": self.el.store.sha256(CONCLUSIONS)},
                "accepted": self.source["accepted"], "sentences": dict(sorted(self.rendered.items())),
                "checks": self.checks, "values": self.el.values_of("conclusions")}


# --------------------------------------------------------------------------------------------------------------
# Tab. results and leader separation
# --------------------------------------------------------------------------------------------------------------

ROW_LABEL = {"random_fresh": "random", "fixedtime": "fixed-time plan", "maxpressure": "MaxPressure controller",
             "mappo500": "MAPPO after {short} episodes", "mappo1000": "MAPPO"}
GROUP_TITLE = {"hz1x1": "Single intersection", "grid4x4": "Grid 4$\\times$4",
               "hz4x4": "Hangzhou 4$\\times$4$^\\ddagger$ (counted from the scheduled departure / from entry into "
                        "the network)"}
MARK_ADDED = "$^\\ddagger$"
DAGGER = "$^\\dagger$"


def _row_label(el: Elements, net: str, ds: str) -> str:
    if ds == "mappo1000" and net == "hz1x1":
        return f"MAPPO after {el.shown('design.mappo_long')} episodes"
    label = ROW_LABEL[ds].format(short=el.shown("design.mappo_short"))
    return label + (MARK_ADDED if ds == "random_fresh" else "")


def build_results(el: Elements, exploratory: dict) -> tuple[dict, dict]:
    """Tab. results (13 rows x 5 columns) and the leader separation of its 13 rows: six from p8_1, seven from the
    exploratory driver's payload (``exploratory``, written as ``EXPLORATORY_FILE``)."""
    seven = {(r["network"], r["dataset"]): r for r in exploratory["rows"]}
    if set(seven) != set(SEVEN_ROWS) or len(seven) != len(exploratory["rows"]):
        raise ValueError("the exploratory payload does not hold exactly the seven rows of plan 6.2")
    rows_out, sep_rows = [], []
    for net, datasets in NETWORKS.items():
        clocks = ("creation", "entry") if net == "hz4x4" else ("creation",)
        for ds in datasets:
            reg_rows = [1, 2, 3, 4, 5, 7, 12, 13, 20, 26, 31] + ([23, 18] if net == "hz4x4" else [])
            policy: dict[str, Any] = {"dagger": {}, "bold": False}
            cells: dict[str, dict] = {}
            atts: dict[str, dict[str, float]] = {c: {} for c in clocks}
            for clock in clocks:
                levels = set()
                for method in METHODS:
                    qid = f"p1.{net}.{ds}.{METHOD_KEYS[net][method]}.{clock}"
                    q = el.q(qid)
                    levels.add(float(q["working"]["controller_level"]))
                    eid = el.terms("tab_results", f"tab_results.{net}.{ds}.{METHOD_ID[method]}.{clock}",
                                   [(P81, el.qp(qid, "working", "controller_level"), 1),
                                    (P81, el.qp(qid, "final", "point"), 1)], "f1", reg_rows)
                    cell = cells.setdefault(method, {"dagger": {}})
                    cell[clock] = eid
                    cell["dagger"][clock] = float(q["final"]["ci95"][1]) < 0
                    atts[clock][method] = el.value(eid)
                if len(levels) != 1:
                    raise ValueError(f"behaviour level differs between methods on {net} {ds} {clock}")
                qid_dt = f"p1.{net}.{ds}.{METHOD_KEYS[net]['DT']}.{clock}"
                policy[clock] = el.terms("tab_results", f"tab_results.{net}.{ds}.policy.{clock}",
                                         [(P81, el.qp(qid_dt, "working", "controller_level"), 1)], "f1", reg_rows)
                policy["dagger"][clock] = False
            order = sorted(METHODS, key=lambda m: atts["creation"][m])
            leader, runner = order[0], order[1]
            sep = _separation(el, net, ds, leader, runner, seven.get((net, ds)))
            if net == "hz4x4":
                order_e = sorted(METHODS, key=lambda m: atts["entry"][m])
                if order_e[:2] != order[:2]:
                    raise ValueError(f"entry definition changes the leader or runner-up on {net} {ds}")
            sep_rows.append(sep)
            bold = [leader] + ([runner] if sep["separation"] == "not separated" else [])
            rows_out.append({"network": net, "dataset": ds, "label": _row_label(el, net, ds), "policy": policy,
                             "cells": cells, "bold": bold})
    _results_conclusions(el, rows_out)
    tab = {"format_version": FORMAT_VERSION, "object": "Tab. results", "rows": rows_out,
           "values": el.values_of("tab_results")}
    leader_sep = {"format_version": FORMAT_VERSION, "object": "leader separation of Tab. results",
                  "rule": "a row's leader and runner-up are separated only when BOTH final intervals of their "
                          "difference (the mean's and the IQM's) exclude zero (the author's rule, 2026-12-17); the "
                          "primary seed decides. Six rows take the intervals from p8_1; the seven rows p8_1 holds no "
                          "interval for take them from " + EXPLORATORY_FILE + " (exploratory, added after the "
                          "results, changing no registered verdict). Grid 4x4's three registered-rule intervals "
                          "stand beside and decide no bold",
                  "rows": sep_rows}
    return tab, leader_sep


def _results_conclusions(el: Elements, rows: list[dict]) -> None:
    """Round 3 (A.3, A.4): the two counted numbers of Tab. results' sentence and its two checks."""
    alone = [[r["network"], r["dataset"]] for r in rows if r["bold"] == ["DT"]]
    el.rule("conclusions", "conclusions.tab_results.dt_alone_bold", "count_dt_alone_bold", len(alone), "i", [],
            file=P81, counted=alone,
            note="the rows of Tab. results whose bold set is the DT alone (round 3, A.3); each row's bold set comes "
                 "from p8_1 and, for the seven rows without a p8_1 interval, from " + EXPLORATORY_FILE)
    part1 = {tuple(q["qid"].split(".")[1:3]) for q in el.store.get(P81)["quantities"] if q["part"] == 1}
    if part1 != {(r["network"], r["dataset"]) for r in rows} or len(part1) != len(rows):
        raise ValueError("the rows of Tab. results are not the datasets of p8_1's part 1")
    el.rule("conclusions", "conclusions.tab_results.rows", "count_datasets_one_policy", len(part1), "i", [5],
            file=P81, note="the rows of Tab. results (round 3, A.3): the datasets one behaviour policy collected "
                           "(p8_1, part 1), one row each")
    c = el.conclusions
    c.check("tab_results", "the DT alone is bold in exactly two rows", len(alone) == 2, {"rows": alone})
    gains = {}
    for r in rows:
        if r["dataset"] == "random_fresh":
            continue
        qid = f"p1.{r['network']}.{r['dataset']}.{METHOD_KEYS[r['network']]['DT']}.creation"
        gains[qid] = float(el.q(qid)["final"]["pct"]["point"])
    best = min(gains, key=gains.get)
    anchor = {a["id"]: a for a in el.store.get(ANCHORS)["anchors"]}["macro:DTGridMappoPct"]
    decimals = len(anchor["number"].split(".")[1]) if "." in anchor["number"] else 0
    shown = fmt(gains[best], f"s{decimals}")
    c.check("tab_results", "over the ten datasets from non-random behaviour policies, the DT's largest gain over its "
                           "policy (final.pct of its part-1 quantity, scheduled departure) equals the anchor "
                           "macro:DTGridMappoPct at the register's rounding",
            len(gains) == 10 and int(anchor["row"]) == 31 and shown == anchor["number"],
            {"datasets": len(gains), "largest_gain_qid": best, "largest_gain_pct": gains[best], "shown": shown,
             "anchor": {"id": anchor["id"], "row": anchor["row"], "number": anchor["number"]}})


def _separation(el: Elements, net: str, ds: str, leader: str, runner: str, exploratory: dict | None) -> dict:
    row: dict[str, Any] = {"network": net, "dataset": ds, "leader": leader, "runner_up": runner,
                           "definition": "counted from the scheduled departure"}
    qid = FINAL_DIFFERENCE.get((net, ds))
    if qid is None:
        if exploratory is None:
            raise ValueError(f"no final interval in p8_1 and no exploratory row: {net} {ds}")
        if (exploratory["leader"], exploratory["runner_up"]) != (leader, runner):
            raise ValueError(f"{net} {ds}: the driver's leader and runner-up {exploratory['leader']}, "
                             f"{exploratory['runner_up']} are not the table's {leader}, {runner}")
        final = exploratory["final"]
        row["exploratory"] = True
        row["label"] = exploratory["label"]
        row["final_mean"] = {"source": exploratory["qid"], "file": EXPLORATORY_FILE,
                             "difference": f"{exploratory['left']} minus {exploratory['right']}",
                             "point": final["point"], "ci95": final["ci95"]}
        row["final_iqm"] = {"source": exploratory["qid"], "file": EXPLORATORY_FILE, "point": final["iqm"]["point"],
                            "ci95": final["iqm"]["ci95"]}
        row["check_seed"] = {"ci95": exploratory["check_seed_intervals"]["ci95"],
                             "iqm_ci95": exploratory["check_seed_intervals"]["iqm.ci95"],
                             "separation": exploratory["separation_check_seed"]}
        separated = _excludes_zero(final["ci95"]) and _excludes_zero(final["iqm"]["ci95"])
        row["separation"] = "separated" if separated else "not separated"
        if row["separation"] != exploratory["separation"]:
            raise ValueError(f"{net} {ds}: the rule reads {row['separation']}, the driver {exploratory['separation']}")
    else:
        row["exploratory"] = False
        q = el.q(qid)
        mean_ci, iqm_ci = q["final"]["ci95"], q["final"]["iqm"]["ci95"]
        row["final_mean"] = {"source": qid, "file": P81, "pointer": el.qp(qid, "final"),
                             "point": q["final"]["point"], "ci95": mean_ci}
        row["final_iqm"] = {"source": qid, "file": P81, "pointer": el.qp(qid, "final", "iqm"),
                            "point": q["final"]["iqm"]["point"], "ci95": iqm_ci}
        separated = _excludes_zero(mean_ci) and _excludes_zero(iqm_ci)
        row["separation"] = "separated" if separated else "not separated"
        if net == "hz4x4":
            qe = el.q(qid.replace(".creation", ".entry"))
            sep_e = _excludes_zero(qe["final"]["ci95"]) and _excludes_zero(qe["final"]["iqm"]["ci95"])
            if sep_e != separated:
                raise ValueError(f"the entry definition changes the separation on {net} {ds}")
            row["entry"] = {"source": qe["qid"], "ci95": qe["final"]["ci95"], "iqm_ci95": qe["final"]["iqm"]["ci95"],
                            "separation": "separated" if sep_e else "not separated"}
    if net == "grid4x4" and ds in ("random_fresh", "fixedtime", "maxpressure"):
        stored = el.store.at(RC, jp("grid4x4", ds, "dt_minus_best_matched"))
        row["registered_rule"] = {"file": RC, "pointer": jp("grid4x4", ds, "dt_minus_best_matched"),
                                  "other_method": stored[0], "point": stored[1], "interval": stored[1:],
                                  "interval_form": "the point, then the low and the high end (as stored)",
                                  "label": "registered rule: the five trained models held fixed, only the traffic "
                                           "varies (row 26); decides no bold"}
    return row


def _excludes_zero(ci: list) -> bool:
    return ci[0] > 0 or ci[1] < 0


def results_tex(el: Elements, tab: dict) -> str:
    body: list[str] = []
    current = None
    for row in tab["rows"]:
        net = row["network"]
        if net != current:
            if current is not None:
                body.append("\\midrule")
            body.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{GROUP_TITLE[net]}}}}} \\\\[3pt]")
            current = net
        cells = [_cell(el, row["policy"], net, bold=False)]
        for method in METHODS:
            cells.append(_cell(el, row["cells"][method], net, bold=method in row["bold"]))
        body.append(f"\\quad {row['label']} & " + " & ".join(cells) + " \\\\")
    # Round 2 (D, G): the bold sentence carries the double dagger (the rule and the seven rows' separation were added
    # after the results); the legend has no clause on equal exposure; the 4x4 methods' sentence carries its own mark.
    # Round 3 (B.1): the dagger legend names its rule; the author's one exception to the 50 words (56).
    text = (
        "Average travel time (s). Bold$^\\ddagger$: fastest method. Where two methods are bold, "
        f"{el.shown('design.seeds_word')} seeds cannot separate them, so neither won clearly. ${{}}^\\dagger$: faster "
        f"than Policy, {final_interval(el)} excluding zero (Tab.~\\ref{{tab:policy-differences}}). $^\\ddagger$: added "
        "after the results. 4$\\times$4 networks$^\\ddagger$: per-intersection \\%BC, IQL without target dropout, "
        f"equal exposure. {caption_n(el)}.")
    return _table_float("tab:results", el.conclusions.caption("tab_results", text), "@{}lccccc@{}", "4.2pt",
                        "Policy that collected the data & Policy & DT & BC & \\%BC & IQL \\\\", body,
                        preamble="\\providecommand{\\one}[2]{#1\\rlap{#2}}\n"
                                 "\\providecommand{\\pair}[4]{#1#2 / #3#4}\n")


def _cell(el: Elements, cell: dict, net: str, bold: bool) -> str:
    def one(clock: str) -> tuple[str, str]:
        s = tex(el.shown(cell[clock]))
        return (f"\\textbf{{{s}}}" if bold else s), (DAGGER if cell["dagger"][clock] else "")

    if net == "hz4x4":
        a, da = one("creation")
        b, db = one("entry")
        return f"\\pair{{{a}}}{{{da}}}{{{b}}}{{{db}}}"
    a, da = one("creation")
    return f"\\one{{{a}}}{{{da}}}"


def _table_float(label: str, caption: str, colspec: str, tabcolsep: str, header: str, body: list[str],
                 preamble: str = "", size: str = "\\footnotesize", after: str = "") -> str:
    return (f"% M4 generated ({FORMAT_VERSION}) by manuscript/objects/make_objects.py; do not edit by hand.\n"
            "\\begin{table}[t]\n"
            "\\captionsetup{font=small,labelfont=bf,skip=4pt}\n"
            + preamble +
            f"\\caption{{{caption}}}\n"
            f"\\label{{{label}}}\n"
            f"\\centering{size}\\setlength{{\\tabcolsep}}{{{tabcolsep}}}\n"
            f"\\begin{{tabular}}{{{colspec}}}\n"
            "\\toprule\n"
            f"{header}\n"
            "\\midrule\n"
            + "\n".join(body) + "\n"
            "\\bottomrule\n"
            "\\end{tabular}\n"
            + after +
            "\\end{table}\n")


# --------------------------------------------------------------------------------------------------------------
# Fig. context
# --------------------------------------------------------------------------------------------------------------

def build_context(el: Elements) -> dict:
    obj, rows8 = "fig_context", [8]
    trend, k1k20 = "p4.row8.trend.creation", "p4.row8.k1_minus_k20.creation"
    family = jp("confirmatory", "family")
    levels = [int(k) for k in el.store.at(P53C, family + "/levels")]
    level_ids = [el.terms(obj, f"fig_context.level.{i}", [(P53C, family + f"/levels/{i}", 1)], "i", rows8)
                 for i in range(len(levels))]
    # Round 4 (C.1, gate R4 remark 3): the trend's weights, printed under its label, are the coefficients of the five
    # K arms of the trend quantity in p8_1, each arm found by the K its key names, in the order of the figure's K.
    # They replace round 1's unprinted weights read from p5_3c's registered contrast (one set of weights, p8_1's).
    arm_of_k: dict[int, int] = {}
    for j, arm in enumerate(el.q(trend)["arms"]):
        match = re.fullmatch(r"mappo1000_k(\d+)_b64", arm["key"])
        if match is None or int(match.group(1)) in arm_of_k:
            raise ValueError(f"the trend's arm {arm['key']!r} names no K, or a K twice")
        arm_of_k[int(match.group(1))] = j
    if sorted(arm_of_k) != sorted(levels):
        raise ValueError(f"the trend's arms name K = {sorted(arm_of_k)}; the figure's K are {levels}")
    weight_ids = [el.terms(obj, f"fig_context.weight.k{k}",
                           [(P81, el.qp(trend, "arms", arm_of_k[k], "coefficient"), 1)], "i", rows8,
                           note=f"the trend's weight on K = {k}: the coefficient of its arm in p8_1")
                  for k in levels]
    if str(levels[1]) not in el.store.at(P53C, family + "/G"):
        raise ValueError("the registered comparison G is not keyed by the second context length")

    def interval(prefix: str, qid: str, sign: int, *path: str) -> dict:
        base = (*path,)
        if sign == 1:
            parts = {"point": (*base, "point"), "low": (*base, "ci95", 0), "high": (*base, "ci95", 1)}
        else:  # K = 20 - K = 1: the record's K = 1 - K = 20 with the sign reversed and the ends swapped
            parts = {"point": (*base, "point"), "low": (*base, "ci95", 1), "high": (*base, "ci95", 0)}
        out = {k: el.terms(obj, f"{prefix}.{k}", [(P81, el.qp(qid, *v), sign)], "s2", rows8,
                           note="sign reversed from the record's k1_minus_k20" if sign == -1 else "")
               for k, v in parts.items()}
        if sign == -1:
            for eid in out.values():
                el.mark_reversed(eid, "k20_minus_k1", "K = 1 minus K = 20 (p8_1, p4.row8.k1_minus_k20.creation)")
        return out

    k_list = ", ".join(el.shown(e) for e in level_ids)
    k_first, k_second, k_last = el.shown(level_ids[0]), el.shown(level_ids[1]), el.shown(level_ids[-1])
    rows = [dict(key="trend", label=f"Trend over K = {k_list}",
                 **interval("fig_context.trend", trend, 1, "final")),
            dict(key="k20_minus_k1", label=f"K = {k_last} minus K = {k_first}",
                 **interval("fig_context.k20_minus_k1", k1k20, -1, "final"))]
    iqm = {"trend": interval("fig_context.iqm.trend", trend, 1, "final", "iqm"),
           "k20_minus_k1": interval("fig_context.iqm.k20_minus_k1", k1k20, -1, "final", "iqm")}
    for block in iqm.values():
        for eid in block.values():
            el.unprinted(eid, "the IQM reading goes to the text of 4.3a (round 2, D.5)")
    k_means = []
    for k in levels:
        eid = el.reduce(obj, f"fig_context.mean_k{k}", "mean", P53C,
                        jp("per_draw_means", f"mappo1000_k{k}_b64", "att_engine"), "f2", rows8,
                        note="the mean of the 100 per-draw means (allowed reduction 1)")
        k_means.append({"K": k, "id": eid})
    rows[0]["weights"] = [{"K": k, "id": eid} for k, eid in zip(levels, weight_ids)]
    checks = _context_weight_checks(el, levels, weight_ids, el.q(trend)["final"]["point"])
    # The second allowed reversal (round 2, THE CHECK): the record holds K = 2 minus K = 20; the figure's caption shows
    # K = 20 minus K = 2, so every term is multiplied by -1 and the two ends swap.
    g2 = ("confirmatory", "family", "G", str(levels[1]))
    reg = {}
    for key, ptr in (("point", "mean"), ("low", "ci95_high"), ("high", "ci95_low")):
        reg[key] = el.terms(obj, f"fig_context.registered.k20_minus_k2.{key}", [(P53C, jp(*g2, ptr), -1)], "s2",
                            rows8, note="sign reversed from the record's K = 2 minus K = 20, ends swapped")
        el.mark_reversed(reg[key], "k20_minus_k2", f"K = {levels[1]} minus K = {levels[-1]} ({P53C}, "
                                                   f"{jp(*g2)})")
    outcome = el.store.at(P53C, jp("confirmatory", "outcome"))
    text = {
        "strip_title": "Context length K",
        "strip_ylabel": "Average travel time of the DT (s)",
        "header": "Longer minus shorter context",
        "left": "\u2190 longer context faster",
        "right": "longer context slower \u2192",
        "interval_header": f"Difference (s), {el.shown('design.interval_level')} % interval",
        "axis": "difference in average travel time (s)",
        "row_trend": rows[0]["label"],
        "row_trend_weights": "weights " + ", ".join(el.shown(eid) for eid in weight_ids),
        "row_k20": rows[1]["label"],
    }
    for k, e in zip(levels, k_means):
        text[f"k_{k}"] = el.shown(e["id"])
    for r in rows:
        text[f"value_{r['key']}"] = f"{el.shown(r['point'])}  [{el.shown(r['low'])}, {el.shown(r['high'])}]"
    # Round 2 (D.5): the trend and K = 20 minus K = 1 with their final intervals, K = 20 minus K = 2 by the registered
    # rule; the H4 test and the IQM reading go to the text of 4.3a.
    technical = (
        f"DT by context length $K$, single intersection, MAPPO after {el.shown('design.mappo_long')} episodes: "
        f"average travel time (s), the trend and $K={k_last}$ minus $K={k_first}$ with "
        f"{final_interval(el, plural=True)}; $K={k_last}$ minus $K={k_second}$: {tex(el.shown(reg['point']))} "
        f"[{tex(el.shown(reg['low']))}, {tex(el.shown(reg['high']))}]~s ({registered_rule(el)}). "
        f"{caption_n(el)}.")
    # Round 3 (A.4): the sentence says H4 was contradicted; the register's status, as transcribed, must say Refuted.
    h4 = {(w["hypothesis"], w["part"]): w["quote"] for w in el.store.get(STATUS_TABLE)["status_words"]}[("H4", "")]
    el.conclusions.check("fig_context", "H4's status in status_table.json is Refuted", h4.startswith("Refuted"),
                         {"H4": h4})
    return {"format_version": FORMAT_VERSION, "object": "Fig. context", "rows": rows, "k_means": k_means,
            "iqm": iqm, "registered_k20_minus_k2": reg, "outcome": outcome, "text": text,
            "strings": list(text.values()), "scale_labels": ["\u22121", "0", "+1", "+2", "+3"],
            "caption": el.conclusions.caption("fig_context", technical), "checks": checks,
            "values": el.values_of(obj)}


def _context_weight_checks(el: Elements, levels: list[int], weight_ids: list[str], point: float) -> list[dict]:
    """Round 4 (C.1): the trend's weights, in the order of K, are the centred ranks of the five K (A26(d)'s rank
    contrast), and the sum of each weight times the figure's K average (the mean of the 100 per-draw means) equals the
    trend's point in p8_1 within 1e-9 s; both read from the records. Either failing stops the build."""
    coefficients = [el.value(eid) for eid in weight_ids]
    centred = [r - (len(levels) + 1) / 2 for r in range(1, len(levels) + 1)]
    means = [el.value(f"fig_context.mean_k{k}") for k in levels]
    total = float(sum(c * m for c, m in zip(coefficients, means)))
    tolerance = 1e-9
    checks = [
        {"check": "the trend's weights, in the order of K, are the centred ranks of the five K (rank - (n + 1)/2)",
         "holds": coefficients == centred,
         "read": {"K": levels, "coefficients": coefficients, "centred_ranks": centred}},
        {"check": "the sum of each weight times the figure's K average equals the trend's point within 1e-9 s",
         "holds": abs(total - point) <= tolerance,
         "read": {"K": levels, "coefficients": coefficients, "k_averages": means, "point": point, "sum": total,
                  "abs_difference": abs(total - point), "tolerance": tolerance}},
    ]
    failed = [c for c in checks if not c["holds"]]
    if failed:
        raise ValueError(f"round 4, C.1: stop and report: {failed}")
    return checks


# --------------------------------------------------------------------------------------------------------------
# Tab. spatial attention
# --------------------------------------------------------------------------------------------------------------

SPATIAL_LABEL = {"fixedtime": "fixed-time plan", "maxpressure": "MaxPressure controller", "mappo1000": "MAPPO"}


def build_spatial(el: Elements) -> dict:
    obj, rows16 = "tab_spatial_attention", [16]
    rows6 = [6, 16]  # row 6 states the registered variant's results on the three datasets
    rows = []
    for ds in ("fixedtime", "maxpressure", "mappo1000"):
        q3 = f"p3.dt_spatial.grid4x4.{ds}.creation"
        q1 = f"p1.grid4x4.{ds}.dt_nomix.creation"
        if el.q(q3)["working"]["controller_level"] != el.q(q1)["working"]["controller_level"]:
            raise ValueError(f"levels differ between parts 1 and 3 on {ds}")
        row = {"dataset": ds, "label": SPATIAL_LABEL[ds],
               "policy": el.terms(obj, f"{obj}.{ds}.policy", [(P81, el.qp(q3, "working", "controller_level"), 1)],
                                  "f1", rows6),
               "dt": el.terms(obj, f"{obj}.{ds}.dt", [(P81, el.qp(q1, "working", "controller_level"), 1),
                                                      (P81, el.qp(q1, "final", "point"), 1)], "f1", rows6),
               "dt_spatial": el.terms(obj, f"{obj}.{ds}.dt_spatial",
                                      [(P81, el.qp(q3, "working", "controller_level"), 1),
                                       (P81, el.qp(q3, "final", "point"), 1)], "f1", rows6),
               "difference": {k: el.terms(obj, f"{obj}.{ds}.difference.{k}", [(P81, el.qp(q3, *p), 1)], "s2", rows6)
                              for k, p in (("point", ("final", "point")), ("low", ("final", "ci95", 0)),
                                           ("high", ("final", "ci95", 1)))}}
        rows.append(row)
    c16 = "p4.row16.dt_spatial_minus_dt.creation"
    with_minus_without = {k: el.terms(obj, f"{obj}.with_minus_without.{k}", [(P81, el.qp(c16, *p), 1)], "s2", rows16)
                          for k, p in (("point", ("final", "point")), ("low", ("final", "ci95", 0)),
                                       ("high", ("final", "ci95", 1)))}
    spread = {
        "dt_spatial": el.reduce(obj, f"{obj}.spread.dt_spatial", "sd1", P52S,
                                jp("cells", "p5_1:dt_spatial@grid4x4_mappo1000", "att_engine", "per_seed_means"),
                                "f2", rows16, note="SD (ddof 1) of the five per-seed means (allowed reduction 2)"),
        "dt": el.reduce(obj, f"{obj}.spread.dt", "sd1", P52S,
                        jp("cells", "p5_1:dt_nomix@grid4x4_mappo1000", "att_engine", "per_seed_means"), "f2", rows16,
                        note="SD (ddof 1) of the five per-seed means (allowed reduction 2)")}
    body = []
    for row in rows:
        d = row["difference"]
        body.append(f"\\quad {row['label']} & {tex(el.shown(row['policy']))} & {tex(el.shown(row['dt']))} & "
                    f"{tex(el.shown(row['dt_spatial']))} & {tex(el.shown(d['point']))} "
                    f"[{tex(el.shown(d['low']))}, {tex(el.shown(d['high']))}] \\\\")
    w = with_minus_without
    # Round 3 (A.3, A.4): the sentence's "two" (the table's rows minus one, the rows being the datasets p8_1's part 3
    # holds the DT with spatial attention for) and its two checks.
    pattern = r"p3\.dt_spatial\.grid4x4\.([a-z0-9_]+)\.creation"
    held = {m.group(1) for q in el.store.get(P81)["quantities"] if (m := re.fullmatch(pattern, q["qid"]))}
    if held != {r["dataset"] for r in rows}:
        raise ValueError(f"the rows of Tab. spatial attention {[r['dataset'] for r in rows]} are not p8_1's {held}")
    el.rule("conclusions", "conclusions.tab_spatial_attention.other_rows", "count_quantities", len(held) - 1, "w", [],
            file=P81, match=pattern, minus=1,
            note="the rows of Tab. spatial attention minus one, as a word (round 3, A.3)")
    chosen = el.store.at(P52F, "/paper_sentences")
    el.conclusions.check("tab_spatial_attention", "p5_2_spatial_footprint.json chose the TRIVIAL sentence, not the "
                                                  "NON-TRIVIAL one",
                         chosen["TRIVIAL"]["chosen"] is True and chosen["NON-TRIVIAL"]["chosen"] is False,
                         {"TRIVIAL.chosen": chosen["TRIVIAL"]["chosen"],
                          "NON-TRIVIAL.chosen": chosen["NON-TRIVIAL"]["chosen"]})
    gaps = {r["dataset"]: el.value(r["dt_spatial"]) - el.value(r["dt"]) for r in rows
            if r["dataset"] in ("fixedtime", "maxpressure")}
    el.conclusions.check("tab_spatial_attention", "on the fixed-time and MaxPressure datasets the table's DT and DT "
                                                  "with spatial attention differ by less than 1 s",
                         len(gaps) == 2 and all(abs(v) < 1.0 for v in gaps.values()),
                         {"dt_spatial_minus_dt_s": gaps})
    # Round 2 (D.6): the contrast as a final interval, with no word on the MAPPO policies; the seed spread stays.
    # Round 3 (B.5): the spread names its two arms.
    technical = (
        "Grid 4$\\times$4: average travel time (s); differences with "
        f"{final_interval(el, plural=True)}. With minus without spatial attention on the MAPPO dataset: "
        f"{tex(el.shown(w['point']))} [{tex(el.shown(w['low']))}, {tex(el.shown(w['high']))}]~s "
        f"({final_interval(el)}); spread over seeds (SD): {el.shown(spread['dt_spatial'])}~s with, "
        f"{el.shown(spread['dt'])}~s without spatial attention. {caption_n(el)}.")
    caption = el.conclusions.caption("tab_spatial_attention", technical)
    tex_out = _table_float("tab:spatial", caption, "@{}lcccc@{}", "6pt",
                           "Policy that collected the data & Policy & DT & DT with spatial attention & "
                           "With spatial attention $-$ policy \\\\", body)
    return {"format_version": FORMAT_VERSION, "object": "Tab. spatial attention", "rows": rows,
            "with_minus_without": with_minus_without, "spread": spread, "tex": tex_out,
            "values": el.values_of(obj)}


# --------------------------------------------------------------------------------------------------------------
# Tab. transfer
# --------------------------------------------------------------------------------------------------------------

def build_transfer(el: Elements) -> dict:
    obj = "tab_transfer"
    store = el.store
    a_idx = _row_index(store.at(P73A, jp("rho", "by_subject_arm")), "mappo1000", "b_mean_k100")
    pa_idx = _row_index(store.at(P92, jp("pairs", "mp1to1_ftkcf", "p7_3a", "by_subject_arm")), "mappo1000",
                        "b_mean_k100")
    ft9, rho9 = "p4.row9.best_tier.dt_minus_fixedtime.sumo", "p4.row9.best_tier.rho.sumo"
    ft10, rho10 = "p4.row10.grid4x4.dt_minus_fixedtime.sumo", "p4.row10.grid4x4.rho.sumo"

    def final(qid: str) -> dict:
        return {"file": P81, "point": el.qp(qid, "final", "point"), "low": el.qp(qid, "final", "ci95", 0),
                "high": el.qp(qid, "final", "ci95", 1), "rule": "final"}

    def paired(rel: str, *base: Any) -> dict:
        return {"file": rel, "point": jp(*base, "mean_difference"), "low": jp(*base, "ci95_low"),
                "high": jp(*base, "ci95_high"), "rule": "over the draws"}

    def rho(rel: str, *base: Any) -> dict:
        return {"file": rel, "point": jp(*base, "mean"), "low": jp(*base, "ci95_low"), "high": jp(*base, "ci95_high"),
                "rule": "over the draws"}

    a_base = ("rho", "by_subject_arm", a_idx)
    pa_base = ("pairs", "mp1to1_ftkcf", "p7_3a", "by_subject_arm", pa_idx)
    b_base = ("rho", "by_subject_arm", 0)
    pb_base = ("pairs", "mp1to1_ftkcf", "p7_3b", "by_subject_arm", 0)
    d_base = ("rho", "registered_arm")
    pd_base = ("pairs", "mp1to1_ftkcf", "p7_3d", "rho", "registered_arm")
    spec = [
        ("hz1x1_transferred", "fixedtime", [9], final(ft9),
         paired(P92, *pa_base, "paired_att", "e_sumo", "fixedtime")),
        ("hz1x1_transferred", "maxpressure", [14], paired(P73A, *a_base, "paired_att", "e_sumo", "maxpressure"),
         paired(P92, *pa_base, "paired_att", "e_sumo", "maxpressure")),
        ("hz1x1_transferred", "rho", [9], final(rho9), rho(P92, *pa_base, "e_sumo")),
        ("hz1x1_sumo_trained", "fixedtime", [30], paired(P73B, *b_base, "paired_att", "e_sumo", "fixedtime"),
         paired(P92, *pb_base, "paired_att", "e_sumo", "fixedtime")),
        ("hz1x1_sumo_trained", "maxpressure", [30], paired(P73B, *b_base, "paired_att", "e_sumo", "maxpressure"),
         paired(P92, *pb_base, "paired_att", "e_sumo", "maxpressure")),
        ("hz1x1_sumo_trained", "rho", [30], rho(P73B, *b_base, "e_sumo"), rho(P92, *pb_base, "e_sumo")),
        ("grid4x4_transferred", "fixedtime", [10], final(ft10),
         paired(P92, *pd_base, "paired_att", "e_sumo", "fixedtime")),
        ("grid4x4_transferred", "maxpressure", [14], paired(P73D, *d_base, "paired_att", "e_sumo", "maxpressure"),
         paired(P92, *pd_base, "paired_att", "e_sumo", "maxpressure")),
        ("grid4x4_transferred", "rho", [10], final(rho10), rho(P92, *pd_base, "e_sumo")),
    ]
    # The pairs must be the ones the brief names (stop otherwise).
    pairs = store.at(P92, jp("pairs"))
    for net in ("cityflow1x1", "cityflow_grid4x4"):
        if pairs["registered"]["anchors"][net] != {"fixedtime": "fixedtime", "maxpressure": "maxpressure"}:
            raise ValueError("the registered anchor pair is not (per-link MaxPressure, fixed-time k = 4)")
        if pairs["mp1to1_ftkcf"]["anchors"][net] != {"fixedtime": "fixedtime_kcf", "maxpressure": "maxpressure_1to1"}:
            raise ValueError("the aligned anchor pair is not (per-lane MaxPressure, fixed-time at CityFlow's cycle)")
    rows = []
    for subject, comparison, reg_rows, registered, aligned in spec:
        cells = {}
        for pair, src in (("registered", registered), ("mp1to1_ftkcf", aligned)):
            code = "f2" if comparison == "rho" else "s1"
            rows_here = reg_rows + ([14] if pair == "mp1to1_ftkcf" else [])
            if pair == "mp1to1_ftkcf" and subject == "hz1x1_transferred" and comparison == "rho":
                rows_here = rows_here + [30]  # row 30 states the aligned anchors' rho of this DT
            cell = {"interval_rule": src["rule"]}
            for k in ("point", "low", "high"):
                cell[k] = el.terms(obj, f"{obj}.{subject}.{comparison}.{pair}.{k}", [(src["file"], src[k], 1)], code,
                                   rows_here)
            cells[pair] = cell
        rows.append({"subject": subject, "comparison": comparison, "cells": cells})
    notes = _transfer_notes(el)
    return {"format_version": FORMAT_VERSION, "object": "Tab. transfer", "pairs": ["registered", "mp1to1_ftkcf"],
            "rows": rows, "notes": notes, "values": el.values_of(obj)}


def _row_index(rows: list, subject: str, arm: str) -> int:
    hits = [i for i, r in enumerate(rows) if r.get("subject") == subject and r.get("arm") == arm]
    if len(hits) != 1:
        raise ValueError(f"expected one row for {subject}/{arm}, found {len(hits)}")
    return hits[0]


def _transfer_notes(el: Elements) -> dict:
    obj, r15 = "tab_transfer", [15]
    reg = ("register_row_15_gap_closure_resampled", "registered")
    res = ("register_row_15_gap_closure_resampled", "resampled", "primary", "interval")
    notes = {
        "closure_registered": {k: el.terms(obj, f"{obj}.note.closure_registered.{k}", [(RC, jp(*reg, *p), 1)], "f2", r15)
                               for k, p in (("point", ("point_estimate",)), ("low", ("interval", 0)),
                                            ("high", ("interval", 1)))},
        "closure_resampled": {"point": el.terms(obj, f"{obj}.note.closure_resampled.point",
                                                [(RC, jp(*reg, "point_estimate"), 1)], "f2", r15),
                              "low": el.terms(obj, f"{obj}.note.closure_resampled.low", [(RC, jp(*res, 0), 1)], "f2",
                                              r15),
                              "high": el.terms(obj, f"{obj}.note.closure_resampled.high", [(RC, jp(*res, 1), 1)],
                                               "f2", r15)},
        "fine_tuned": {k: el.terms(obj, f"{obj}.note.rho_ft_k{k}", [(P73C, jp("arms", f"ft_k{k}", "e_sumo", "mean"), 1)],
                                   "f3", r15) for k in (5, 20, 100)},
        "fine_tuned_k100_ci": {k: el.terms(obj, f"{obj}.note.rho_ft_k100.{k}",
                                           [(P73C, jp("arms", "ft_k100", "e_sumo", p), 1)], "f3", r15)
                               for k, p in (("low", "ci95_low"), ("high", "ci95_high"))},
        "scratch": {k: el.terms(obj, f"{obj}.note.rho_scratch.{k}", [(P73C, jp("arms", "scratch_k100", "e_sumo", p), 1)],
                                "f3", r15) for k, p in (("point", "mean"), ("low", "ci95_low"), ("high", "ci95_high"))},
        "transfer_gain": {k: el.terms(obj, f"{obj}.note.transfer_gain.{k}", [(P73C, jp("transfer", p), 1)], "s2", r15)
                          for k, p in (("point", "delta"), ("low", "lo"), ("high", "hi"))},
        "k_episodes": {k: el.terms(obj, f"{obj}.note.k{k}", [(P73C, jp("arms", f"ft_k{k}", "k"), 1)], "i", r15)
                       for k in (5, 20, 100)},
    }
    # Round 2 (D.8): one footnote line under the table (k = 100, fine-tuned and from scratch); the rest goes to the
    # text of 4.4c.
    why = "goes to the text of 4.4c (round 2, D.8)"
    for key in ("closure_registered", "closure_resampled", "transfer_gain"):
        for eid in notes[key].values():
            el.unprinted(eid, why)
    for k in (5, 20):
        el.unprinted(notes["fine_tuned"][k], why)
        el.unprinted(notes["k_episodes"][k], why)
    return notes


def transfer_tex(el: Elements, tab: dict) -> str:
    subject_label = {"hz1x1_transferred": "Single intersection, DT transferred zero-shot",
                     "hz1x1_sumo_trained": "Single intersection, DT trained in SUMO",
                     "grid4x4_transferred": "Grid 4$\\times$4, DT transferred zero-shot"}
    comparison_label = {"fixedtime": "DT $-$ fixed-time plan (s)", "maxpressure": "DT $-$ MaxPressure controller (s)",
                        "rho": "normalised score $\\rho$"}
    body, current = [], None
    for row in tab["rows"]:
        if row["subject"] != current:
            if current is not None:
                body.append("\\midrule")
            body.append(f"\\multicolumn{{3}}{{@{{}}l}}{{\\textit{{{subject_label[row['subject']]}}}}} \\\\[3pt]")
            current = row["subject"]
        cells = []
        for pair in ("registered", "mp1to1_ftkcf"):
            c = row["cells"][pair]
            mark = "$^{\\ast}$" if c["interval_rule"] == "final" else ""
            cells.append(f"{tex(el.shown(c['point']))} [{tex(el.shown(c['low']))}, {tex(el.shown(c['high']))}]{mark}")
        body.append(f"\\quad {comparison_label[row['comparison']]} & " + " & ".join(cells) + " \\\\")
    n = tab["notes"]
    s = el.shown
    # Round 3 (A.4): every interval of the transferred DT below zero against the fixed-time plan (both networks, both
    # pairs) and, on the single intersection, against the MaxPressure controller (both pairs).
    cells = {(r["subject"], r["comparison"]): r["cells"] for r in tab["rows"]}
    for what, keys in (("fixed-time plan, both networks", [("hz1x1_transferred", "fixedtime"),
                                                            ("grid4x4_transferred", "fixedtime")]),
                       ("MaxPressure controller, single intersection", [("hz1x1_transferred", "maxpressure")])):
        read = {f"{subject}.{pair}": [el.value(c["low"]), el.value(c["high"])]
                for subject, comparison in keys for pair, c in cells[(subject, comparison)].items()}
        el.conclusions.check("tab_transfer", f"every interval of the transferred DT minus the {what} lies below zero, "
                                             "under both pairs", len(read) == 2 * len(keys) and
                             all(high < 0 for _, high in read.values()), {"intervals_s": read})
    # Round 2 (D.8): a short caption, and one footnote line under the table with its numbers from the records.
    # Round 3 (B.2): the normalised score's two ends, read from the registration.
    technical = (
        "Transfer to SUMO: DT minus each reference controller (s) and the normalised score $\\rho$ "
        f"({s('design.rho_fixedtime')}: fixed-time plan, {s('design.rho_maxpressure')}: MaxPressure), per pair of "
        f"reference controllers. $^{{\\ast}}$: {final_interval(el)}; others: {registered_rule(el)}. "
        f"$^\\ddagger$: added after the results. {caption_n(el)}.")
    footnote = (
        f"\\par\\smallskip{{\\footnotesize Fine-tuned on {s(n['k_episodes'][100])} SUMO episodes (Grid 4$\\times$4): "
        f"$\\rho$ {s(n['fine_tuned'][100])} [{s(n['fine_tuned_k100_ci']['low'])}, "
        f"{s(n['fine_tuned_k100_ci']['high'])}]; trained from scratch with the same recipe: $\\rho$ "
        f"{s(n['scratch']['point'])} [{s(n['scratch']['low'])}, {s(n['scratch']['high'])}].\\par}}\n")
    return _table_float("tab:transfer", el.conclusions.caption("tab_transfer", technical), "@{}lcc@{}", "5pt",
                        "& Registered pair & Per-lane MaxPressure, tuned cycle$^\\ddagger$ \\\\", body, after=footnote)


# --------------------------------------------------------------------------------------------------------------
# Tab. status
# --------------------------------------------------------------------------------------------------------------

STATUS_ROWS = (
    ("H1", "Performance rises monotonically with the data's normalised return",
     [("first clause", "registered and not computed")]),
    ("", "The DT exceeds its behaviour policy on the mid-quality datasets",
     [("second clause", "no registered test; descriptively it is not supported")]),
    ("H2", "Shift-augmented data help the DT more than MAPPO", [("", "Withdrawn (A25(a)), not tested")]),
    ("H3", "Zero-shot transfer is better than the fixed-time plan",
     [("clause 1, single intersection", "confirmed"), ("clause 1, Grid 4x4", "confirmed")]),
    ("", "\u2026 is worse than the MaxPressure controller",
     [("clause 2, single intersection", "refuted"), ("clause 2, Grid 4x4", "not computed")]),
    ("", "\u2026 closes the gap substantially by {k} SUMO episodes of fine-tuning",
     [("clause 3, single intersection", "not computed"), ("clause 3, Grid 4x4", "confirmed")]),
    ("H4", "Performance improves with context length K up to a plateau", [("", "Refuted")]),
    ("DataLight", "Mixing trajectories from multiple agents may confuse a DT", [("", "Not computed: no registered test")]),
)
# Tab. status (round 2, F): the two status columns' widths; a status the register gives for the whole hypothesis
# spans both (their widths plus the two paddings between them).
STATUS_COLUMN = "1.3in"
STATUS_SPAN = "\\dimexpr 2.6in+2\\tabcolsep\\relax"
# Round 3 (D): H4 (the context sweep) and the budget test ran on the single intersection only, so their status
# stands in that column and Grid 4x4 shows the dash the legend explains; every other row keeps its scope.
SINGLE_INTERSECTION_ONLY = ("H4", "budget")
NOT_RUN = "---"
# Round 4 (B, gate R4 remark 2): H3's second clause on Grid 4x4 points to Tab. transfer, where the inequality is
# reported; the status word stays as the register gives it, and the register's cell must still say both phrases.
STATUS_POINTERS = {("H3", "clause 2, Grid 4x4"): {"words": "reported in", "label": "tab:transfer"}}
H3_GRID_PHRASES = ("not computed on the grid", "reported as the inequality it is")


def _status_scope(hypothesis: str) -> str:
    if hypothesis == "H3":
        return "per network"
    return "single intersection" if hypothesis in SINGLE_INTERSECTION_ONLY else "both networks"


def build_status(el: Elements, store: Store) -> dict:
    tr = store.get("manuscript/inputs/status_table.json")
    words = {(w["hypothesis"], w["part"]): w["quote"] for w in tr["status_words"]}
    k = el.terms("tab_status", "tab_status.k", [(P73C, jp("arms", "ft_k100", "k"), 1)], "i", [15],
                 note="the SUMO episodes of fine-tuning by which H3's third clause asks the gap to close")
    rows = []
    for hyp, text, parts in STATUS_ROWS:
        key_h = hyp or rows[-1]["hypothesis"]
        shown = []
        for part, word in parts:
            quote = words[(key_h, part)]
            if word.lower() not in quote.lower():
                raise ValueError(f"status word {word!r} not in its transcribed quote {quote!r}")
            shown.append({"part": part, "word": word, "quote": quote})
            if (key_h, part) in STATUS_POINTERS:
                shown[-1]["pointer"] = dict(STATUS_POINTERS[(key_h, part)])
        if "{k}" in text:
            text = text.format(k=el.shown(k))
        rows.append({"hypothesis": key_h, "label": hyp, "text": text, "status": shown,
                     "per_network": key_h == "H3", "scope": _status_scope(key_h)})
    budget = tr["budget_test"]
    rows.append({"hypothesis": "budget", "label": "Budget test",
                 "text": "A longer training budget on the single intersection's MAPPO dataset after "
                         f"{el.shown('design.mappo_long')} episodes leaves the order of the offline methods unchanged",
                 "status": [{"part": "row 22", "word": budget["label_quote"], "quote": budget["label_cell"]},
                            {"part": "row 22", "word": budget["status_quote"], "quote": budget["number_cell"]}],
                 "per_network": False, "scope": _status_scope("budget")})
    _status_conclusions(el, tr, words)
    pointed = [(r["hypothesis"], s["part"]) for r in rows for s in r["status"] if "pointer" in s]
    if sorted(pointed) != sorted(STATUS_POINTERS):
        raise ValueError(f"the status pointers stand at {pointed}, not at {sorted(STATUS_POINTERS)}")
    return {"format_version": FORMAT_VERSION, "object": "Tab. status", "rows": rows,
            "source": tr["source"], "checks": [_h3_grid_check(tr)], "values": el.values_of("tab_status")}


def _h3_grid_check(tr: dict) -> dict:
    """Round 4 (B.2): the register's status cell of H3, as transcribed, must still say that the second clause is not
    computed on the grid and is reported as the inequality it is (the pointer to Tab. transfer stands for both);
    otherwise the build stops."""
    (row,) = [r for r in tr["rows"] if r["hypothesis_cell"].startswith("H3:")]
    found = {phrase: phrase in row["status_cell"] for phrase in H3_GRID_PHRASES}
    check = {"check": "H3's register status cell still contains 'not computed on the grid' and 'reported as the "
                      "inequality it is' (round 4, B.2)",
             "holds": all(found.values()), "read": {"status_cell": row["status_cell"], "found": found}}
    if not check["holds"]:
        raise ValueError(f"round 4, B.2: stop and report: {check}")
    return check


def _status_conclusions(el: Elements, tr: dict, words: dict[tuple[str, str], str]) -> None:
    """Round 3 (A.3, A.4): Tab. status's "four" and the five checks of its sentence, read from the transcription."""
    labels = []
    for row in tr["rows"]:
        m = re.match(r"H\d+(?=:)", row["hypothesis_cell"])
        if m and m.group(0) not in labels:
            labels.append(m.group(0))
    el.rule("conclusions", "conclusions.tab_status.registered_hypotheses", "count_registered_hypotheses", len(labels),
            "w", [], file=STATUS_TABLE, counted=labels,
            note="the registered hypotheses H1 to H4 in status_table.json (rows whose hypothesis cell opens with H "
                 "and a number), as a word (round 3, A.3)")
    c = el.conclusions
    by_h: dict[str, list[str]] = {}
    for (h, _), quote in words.items():
        by_h.setdefault(h, []).append(quote)
    c.check("tab_status", "H1's first clause reads 'registered and not computed'",
            "registered and not computed" in words[("H1", "first clause")], {"H1 first clause": words[("H1",
                                                                                                    "first clause")]})
    c.check("tab_status", "H2 reads 'Withdrawn (A25(a)), not tested'",
            words[("H2", "")] == "Withdrawn (A25(a)), not tested", {"H2": words[("H2", "")]})
    h3 = {part: quote for (h, part), quote in words.items() if h == "H3"}
    c.check("tab_status", "H3 has at least one clause that reads 'confirmed' and at least one that does not",
            any("confirmed" in q for q in h3.values()) and any("confirmed" not in q for q in h3.values()), {"H3": h3})
    c.check("tab_status", "H4 reads 'Refuted'", words[("H4", "")].startswith("Refuted"), {"H4": words[("H4", "")]})
    confirmed = {f"{h} ({part or 'whole'})": q for (h, part), q in words.items()
                 if h in ("H1", "H2", "H4") and "confirmed" in q}
    c.check("tab_status", "no clause of H1, H2 or H4 reads 'confirmed'", not confirmed,
            {"clauses_read": {h: len(by_h[h]) for h in ("H1", "H2", "H4")}, "reading_confirmed": confirmed})


def _status_word(word: str) -> str:
    word = word.replace("Withdrawn (A25(a)), not tested", "withdrawn, not tested")
    return word[0].lower() + word[1:]


def _status_cell(status: dict) -> str:
    """One per-network status cell: the status word, and since round 4 (B) a pointer where one stands."""
    words = _status_word(status["word"])
    if "pointer" in status:
        words += f"; {status['pointer']['words']} Tab.~\\ref{{{status['pointer']['label']}}}"
    return words


def _status_cells(row: dict) -> list[str]:
    """The status cells of one row: one per network where the register gives one (H3's clauses), else one cell
    spanning both status columns."""
    if row["per_network"]:
        if [s["part"].split(", ", 1)[1] for s in row["status"]] != ["single intersection", "Grid 4x4"]:
            raise ValueError(f"{row['hypothesis']}: the per-network statuses are not single intersection, Grid 4x4")
        return [f"\\raggedright {_status_cell(s)}" for s in row["status"]]
    if any("pointer" in s for s in row["status"]):
        raise ValueError(f"{row['hypothesis']}: a pointer stands only in a per-network cell")
    if row["hypothesis"] == "budget":
        label, status = row["status"][0]["word"], row["status"][1]["word"]
        words = f"{_status_word(label.split(' (', 1)[0])}; {_status_word(status.rstrip('.'))}"
    else:
        words = "; ".join(_status_word(s["word"]) for s in row["status"])
    if row["scope"] == "single intersection":
        return [f"\\raggedright {words}", f"\\raggedright {NOT_RUN}"]
    return [f"\\multicolumn{{2}}{{p{{{STATUS_SPAN}}}@{{}}}}{{\\raggedright {words}}}"]


def status_tex(el: Elements, tab: dict) -> str:
    body = []
    for row in tab["rows"]:
        label = {"DataLight": "DataLight's", "budget": "Budget"}.get(row["label"], row["label"])
        text = row["text"].replace("\u2026", "\\ldots{}").replace("4x4", "4$\\times$4")
        cells = [label, f"\\raggedright {text}"] + _status_cells(row)
        body.append(" & ".join(cells) + " \\tabularnewline")
    # Round 3 (B.6): the dash of H4 and the budget test under Grid 4x4 is explained.
    if not any(NOT_RUN in line for line in body):
        raise ValueError("Tab. status shows no dash, so its caption must not explain one")
    technical = (
        "Status of the registered hypotheses H1--H4, of DataLight's hypothesis and of the budget test "
        f"({registered_rule(el)}); H3 per network. {NOT_RUN}: not run on this network. {caption_n(el)}.")
    return _table_float("tab:status", el.conclusions.caption("tab_status", technical),
                        f"@{{}}lp{{2.75in}}p{{{STATUS_COLUMN}}}p{{{STATUS_COLUMN}}}@{{}}", "4.2pt",
                        "& Registered hypothesis or test & Single intersection & Grid 4$\\times$4 \\\\", body,
                        preamble="\\hyphenpenalty=10000\\exhyphenpenalty=10000\n")


# --------------------------------------------------------------------------------------------------------------
# Fig. overview
# --------------------------------------------------------------------------------------------------------------

EPISODE_SOURCES = (
    ("docs/data/p4_6_declaration.json", ("tiers", "fixedtime", "training_streams")),
    ("docs/data/p4_6_declaration.json", ("tiers", "maxpressure", "training_streams")),
    ("docs/data/p4_6_declaration.json", ("tiers", "mappo500", "training_streams")),
    ("docs/data/p4_6_declaration.json", ("tiers", "mappo1000", "training_streams")),
    ("docs/data/p9_1_random_fresh.json", ("declarations", "hz1x1", "training_streams")),
    ("docs/data/p9_1_random_fresh.json", ("declarations", "grid4x4", "p5_2_format_declaration", "episodes_selected")),
    ("docs/data/p9_3_declaration.json", ("tiers", "random_fresh", "episode_count")),
    ("docs/data/p9_3_declaration.json", ("tiers", "fixedtime", "episode_count")),
    ("docs/data/p9_3_declaration.json", ("tiers", "maxpressure", "episode_count")),
    ("docs/data/p9_3_declaration.json", ("tiers", "mappo1000", "episode_count")),
)


def build_overview(el: Elements) -> dict:
    obj = "fig_overview"
    store = el.store
    grid_sources = _grid_episode_sources(store)
    mixed = [("docs/data/p9_1_mixture.json", jp("declaration", "design_facts", "pool", "mappo1000"), 1),
             ("docs/data/p9_1_mixture.json", jp("declaration", "design_facts", "pool", "mappo500"), 1)]
    episode_terms = [(f, jp(*p), 1) for f, p in EPISODE_SOURCES] + grid_sources
    values = {float(store.at(f, p)) for f, p, _ in episode_terms}
    if len(values) != 1:
        raise ValueError(f"the datasets do not all hold the same number of episodes: {values}")
    mix_vals = {float(store.at(f, p)) for f, p, _ in mixed}
    if len(mix_vals) != 1:
        raise ValueError("the mixed dataset's two halves differ in size")
    if 2 * mix_vals.copy().pop() != values.copy().pop():
        raise ValueError("the mixed dataset does not hold as many episodes as the others")
    quantities = store.get(P81)["quantities"]
    one_policy = {tuple(q["qid"].split(".")[1:3]) for q in quantities if q["part"] == 1}
    overlap = {tuple(q["qid"].split(".")[2:4]) for q in quantities if q["qid"].startswith("p3.overlap.")}
    kinds = {KIND_OF_DATASET[ds] for _, ds in one_policy}
    env = ("docs/data/p4_6_declaration.json", "env_settings")
    numbers = {
        "behaviour_kinds": el.rule(obj, "fig_overview.behaviour_kinds", "count_kinds", len(kinds), "i", [],
                                   file=P81, kinds=KIND_OF_DATASET),
        "datasets": el.rule(obj, "fig_overview.datasets", "count_datasets", len(one_policy | overlap), "i", [],
                            file=P81),
        "episodes_per_dataset": el.rule(obj, "fig_overview.episodes_per_dataset", "equal_all", values.pop(), "i", [],
                                        terms=[{"file": f, "pointer": p, "coef": 1} for f, p, _ in episode_terms]),
        "episode_hours": el.rule(obj, "fig_overview.episode_hours", "product_hours",
                                 float(store.at(env[0], jp(env[1], "max_steps"))) * float(
                                     store.at(env[0], jp(env[1], "delta_time"))) / 3600.0, "w-hour", [],
                                 terms=[{"file": env[0], "pointer": jp(env[1], "max_steps"), "coef": 1},
                                        {"file": env[0], "pointer": jp(env[1], "delta_time"), "coef": 1}]),
        "mappo_short": el.rule(obj, "fig_overview.mappo_short", "quote", _quote_number(store, A3_QUOTE, 0), "i", [],
                               file=PREREG, quote=A3_QUOTE, index=0, amendment="A3"),
        "mappo_long": el.rule(obj, "fig_overview.mappo_long", "quote", _quote_number(store, A3_QUOTE, 1), "i", [],
                              file=PREREG, quote=A3_QUOTE, index=1, amendment="A3"),
        "mixed_each": el.rule(obj, "fig_overview.mixed_each", "equal_all", mix_vals.pop(), "i", [1, 31],
                              terms=[{"file": f, "pointer": p, "coef": 1} for f, p, _ in mixed]),
        "unseen_flows": el.rule(obj, "fig_overview.unseen_flows", "draw_count", _draws(store), "i", [], file=P81,
                                pointer=jp("method", "draws")),
    }
    for key, rel in (("single_intersections", HZ1_ROADNET), ("grid_intersections", GRID_ROADNET),
                     ("hz4x4_intersections", HZ4_ROADNET)):
        numbers[key] = el.rule(obj, f"fig_overview.{key}", "count_signalised", len(signalised(store.get(rel))), "i",
                               [], file=rel)
    s = {k: el.shown(v) for k, v in numbers.items()}
    text = {
        "head_policies": "Behaviour policies", "head_datasets": "Datasets", "head_methods": "Offline methods",
        "head_evaluation": "Evaluation",
        "policy_0": "fixed-time plan", "policy_1": "MaxPressure controller", "policy_2": "MAPPO",
        "policy_3": "random policy",
        "kinds": f"{s['behaviour_kinds']} kinds of policy",
        "net_0": "single\nintersection", "net_1": "Grid\n4\u00d74", "net_2": "Hangzhou\n4\u00d74",
        "sq_short": s["mappo_short"], "sq_mixed": "mixed", "sq_long": s["mappo_long"],
        "collect": "collect",
        "datasets_line": f"{s['datasets']} datasets, {s['episodes_per_dataset']} {s['episode_hours']} episodes each",
        "mappo_note": (f"{s['mappo_short']}, {s['mappo_long']}: MAPPO after {s['mappo_short']} and after "
                       f"{s['mappo_long']} training episodes;\nmixed: {s['mixed_each']} episodes from each of these "
                       "two datasets"),
        "train": "train\noffline", "one_at_a_time": "one dataset at a time",
        "method_0": "DT", "method_1": "BC", "method_2": "%BC", "method_3": "IQL",
        "flows": f"{s['unseen_flows']} unseen perturbed traffic flows",
        "metric": "metric: average travel time",
        "claim": "each method vs. the behaviour\npolicy that collected its data,\non the same flows",
        "accent_path": "each behaviour policy is run on the same flows,\nas the reference for the methods trained on its data",
        "inset_title": "Networks, simulated in CityFlow",
        "inset_name_0": "the single intersection", "inset_name_1": "Grid 4\u00d74", "inset_name_2": "Hangzhou 4\u00d74",
        "inset_count_0": f"{s['single_intersections']} intersection",
        "inset_count_1": f"{s['grid_intersections']} intersections",
        "inset_count_2": f"{s['hz4x4_intersections']} intersections",
        "sumo": "SUMO", "zero_shot": "zero-shot transfer",
    }
    # Round 2 (D.2): the one place where DT, BC, %BC, IQL and MAPPO are spelt out (the skeleton's Terms and M14).
    # Round 3 (B.4): the first sentence went (the conclusion sentence says it); %BC's tenth is by return.
    technical = (
        "DT: Decision Transformer; BC: behaviour cloning; \\%BC: BC on the best "
        f"{el.shown('design.top_fraction_word')} of episodes by return; IQL: implicit Q-learning; MAPPO: multi-agent "
        "proximal policy optimisation.")
    return {"format_version": FORMAT_VERSION, "object": "Fig. overview", "numbers": numbers, "text": text,
            "strings": list(text.values()), "scale_labels": [],
            "caption": el.conclusions.caption("fig_overview", technical), "values": el.values_of(obj)}


def _grid_episode_sources(store: Store) -> list[tuple[str, str, int]]:
    out = []
    for ds in ("fixedtime", "maxpressure", "mappo1000"):
        rel = f"docs/data/p5_2_declaration_{ds}.json"
        doc = store.get(rel)
        key = "episodes_selected" if "episodes_selected" in doc else None
        if key is None:
            raise ValueError(f"{rel} holds no episodes_selected")
        out.append((rel, jp(key), 1))
    return out


# --------------------------------------------------------------------------------------------------------------
# Fig. networks
# --------------------------------------------------------------------------------------------------------------

ATTRIBUTION = ("Map data \u00a9 OpenStreetMap contributors, available under the Open Database License "
               "(https://www.openstreetmap.org/copyright).")


def _side_of(rn: dict, road_id: str, centre: tuple[float, float]) -> str:
    """The compass side a road comes from, seen from the intersection (the figure layer's rule, re-implemented here
    so that the data layer never imports matplotlib)."""
    rd = next(r for r in rn["roads"] if r["id"] == road_id)
    x, y = rd["points"][0]["x"] - centre[0], rd["points"][0]["y"] - centre[1]
    ang = int(round((math.degrees(math.atan2(y, x)) % 360) / 90.0)) * 90 % 360
    return {0: "E", 90: "N", 180: "W", 270: "S"}[ang]


def panel_facts(rn: dict) -> dict:
    """Mockup r26's ``facts()``: counted from one roadnet file; every signalised intersection must agree, or this
    raises. The incoming lanes per approach, the movements (road links), the right-turn links, the phases the signal
    can pick (a file phase longer than ``TRANSITION_MAX_S``), their straight and left movements in order, and whether
    every right-turn link is open in every phase the signal can pick."""
    seen = set()
    roads = {r["id"]: r for r in rn["roads"]}
    for i0 in signalised(rn):
        c = (i0["point"]["x"], i0["point"]["y"])
        links = i0["roadLinks"]
        lanes_in = {len(roads[rl["startRoad"]]["lanes"]) for rl in links}
        picks = [ph for ph in i0["trafficLight"]["lightphases"] if ph["time"] > TRANSITION_MAX_S]
        rights = [k for k, rl in enumerate(links) if rl["type"] == "turn_right"]
        pairs = tuple(tuple(sorted((_side_of(rn, links[k]["startRoad"], c), links[k]["type"])
                                   for k in ph["availableRoadLinks"] if links[k]["type"] != "turn_right"))
                      for ph in picks)
        seen.add((tuple(sorted(lanes_in)), len(links), len(rights), len(picks), pairs,
                  all(all(k in ph["availableRoadLinks"] for k in rights) for ph in picks)))
    if len(seen) != 1:
        raise ValueError("the signalised intersections of this file differ")
    lanes_in, movements, rights, picks, pairs, right_in_every = seen.pop()
    if len(lanes_in) != 1:
        raise ValueError("the approaches of this file differ in their number of lanes")
    return {"lanes_in": lanes_in[0], "movements": movements, "right_turns": rights, "picks": picks, "pairs": pairs,
            "right_in_every_phase": right_in_every}


def _panel(el: Elements, obj: str) -> dict:
    """The bottom panel's elements (round 2, E.5): counted from the two roadnet files by ``panel_facts``."""
    store, rows_m09 = el.store, ["M09"]
    facts = {"single": (HZ1_ROADNET, panel_facts(store.get(HZ1_ROADNET))),
             "hz4x4": (HZ4_ROADNET, panel_facts(store.get(HZ4_ROADNET)))}
    fs, fh = facts["single"][1], facts["hz4x4"][1]
    if fs["pairs"] != fh["pairs"] or fs["picks"] != fh["picks"]:
        raise ValueError("the two files' phases differ in their straight and left movements")
    if fs["right_turns"] != 0 or not (fh["right_turns"] > 0 and fh["right_in_every_phase"]):
        raise ValueError("the note on the right turn does not hold for these files")
    panel: dict[str, Any] = {"transition_max_s": TRANSITION_MAX_S,
                             "transition_max_source": "envs/phase_control.py, TRANSITION_PHASE_MAX_DURATION"}
    for name, (rel, f) in facts.items():
        panel[name] = {field: el.rule(obj, f"fig_networks.panel.{name}.{field}", "roadnet_panel", f[field], "i",
                                      rows_m09, file=rel, field=field, transition_max_s=TRANSITION_MAX_S)
                       for field in ("lanes_in", "movements", "right_turns", "picks")}
    panel["others_word"] = el.rule(obj, "fig_networks.panel.others", "roadnet_panel", fs["picks"] - 1, "w",
                                   rows_m09, file=HZ1_ROADNET, field="others", transition_max_s=TRANSITION_MAX_S,
                                   note="the phases the signal can pick, minus the one it picks")
    panel["decision_interval"] = el.terms(obj, "fig_networks.panel.decision_interval",
                                          [(P46, jp("env_settings", "delta_time"), 1)], "i", rows_m09,
                                          note="seconds between two decisions")
    panel["right_in_every_phase"] = {"single": fs["right_in_every_phase"], "hz4x4": fh["right_in_every_phase"]}
    panel["same_straight_and_left_movements"] = True
    for name in ("single", "hz4x4"):
        el.unprinted(panel[name]["right_turns"], "counted for the note's check; the note prints no number")
    el.unprinted(panel["hz4x4"]["picks"], "equal to the single intersection's (checked); the title prints that one")
    return panel


def build_networks(el: Elements) -> dict:
    obj = "fig_networks"
    store = el.store
    rn1, rn4 = store.get(HZ1_ROADNET), store.get(HZ4_ROADNET)
    sig1, sig4 = signalised(rn1), signalised(rn4)
    times1 = [p["time"] for p in sig1[0]["trafficLight"]["lightphases"]]
    times4 = [p["time"] for p in sig4[0]["trafficLight"]["lightphases"]]
    if any([p["time"] for p in i["trafficLight"]["lightphases"]] != times4 for i in sig4):
        raise ValueError("Hangzhou 4x4's intersections differ in their phases")
    green = max(times1)
    ids1 = {i["id"] for i in sig1}
    xs = sorted({i["point"]["x"] for i in sig4})
    ys = sorted({i["point"]["y"] for i in sig4})
    rows_m09 = ["M09"]
    facts = {
        "single.signalised": el.rule(obj, "fig_networks.single.signalised", "count_signalised", len(sig1), "i",
                                     rows_m09, file=HZ1_ROADNET),
        "single.roads": el.rule(obj, "fig_networks.single.roads", "count_roads", len(rn1["roads"]), "i", rows_m09,
                                file=HZ1_ROADNET),
        "single.lanes": el.rule(obj, "fig_networks.single.lanes", "count_lanes",
                                sum(len(r["lanes"]) for r in rn1["roads"]), "i", rows_m09, file=HZ1_ROADNET),
        "single.incoming_lanes": el.rule(obj, "fig_networks.single.incoming_lanes", "count_incoming_lanes",
                                         sum(len(r["lanes"]) for r in rn1["roads"] if r["endIntersection"] in ids1),
                                         "i", rows_m09, file=HZ1_ROADNET),
        "single.phases": el.rule(obj, "fig_networks.single.phases", "count_phases", len(times1), "i", rows_m09,
                                 file=HZ1_ROADNET),
        "single.clearance_s": el.rule(obj, "fig_networks.single.clearance_s", "phase_time_first", times1[0], "i",
                                      rows_m09, file=HZ1_ROADNET),
        "single.greens": el.rule(obj, "fig_networks.single.greens", "count_phases_of_time",
                                 sum(1 for t in times1 if t == green), "i", rows_m09, file=HZ1_ROADNET, time=green),
        "single.vehicles": el.rule(obj, "fig_networks.single.vehicles", "count_flow_entries",
                                   len(store.get(HZ1_FLOW)), "i", rows_m09, file=HZ1_FLOW),
        "hz4x4.signalised": el.rule(obj, "fig_networks.hz4x4.signalised", "count_signalised", len(sig4), "i",
                                    rows_m09, file=HZ4_ROADNET),
        "hz4x4.roads": el.rule(obj, "fig_networks.hz4x4.roads", "count_roads", len(rn4["roads"]), "i", rows_m09,
                               file=HZ4_ROADNET),
        "hz4x4.lanes": el.rule(obj, "fig_networks.hz4x4.lanes", "count_lanes",
                               sum(len(r["lanes"]) for r in rn4["roads"]), "i", rows_m09, file=HZ4_ROADNET),
        "hz4x4.greens": el.rule(obj, "fig_networks.hz4x4.greens", "count_phases_of_time",
                                sum(1 for t in times4 if t == max(times4)), "i", rows_m09, file=HZ4_ROADNET,
                                time=max(times4)),
        "hz4x4.vehicles": el.rule(obj, "fig_networks.hz4x4.vehicles", "count_flow_entries",
                                  len(store.get(HZ4_FLOW)), "i", rows_m09, file=HZ4_FLOW),
        "hz4x4.spacing_x_m": el.rule(obj, "fig_networks.hz4x4.spacing_x_m", "spacing_x",
                                     _single_step(xs), "i", rows_m09, file=HZ4_ROADNET),
        "hz4x4.spacing_y_m": el.rule(obj, "fig_networks.hz4x4.spacing_y_m", "spacing_y",
                                     _single_step(ys), "i", rows_m09, file=HZ4_ROADNET),
    }
    facts["single.green_s"] = _green_seconds(el, obj, rows_m09)
    for f in (HZ1_FLOW, HZ4_FLOW):
        if not all(v["startTime"] == v["endTime"] for v in store.get(f)):
            raise ValueError(f"{f}: an entry is not one vehicle")
    # Round 2 (D.7): the short caption keeps these facts briefly; the others stay in the data, unprinted.
    for key in ("single.signalised", "single.roads", "single.lanes", "single.incoming_lanes", "single.phases",
                "single.clearance_s", "single.greens", "single.green_s", "hz4x4.roads", "hz4x4.lanes",
                "hz4x4.greens"):
        el.unprinted(facts[key], "left out of the short caption (round 2, D.7); the figure prints none of it")
    panel = _panel(el, obj)
    _networks_conclusions(el, panel)
    declaration = store.get("docs/data/p9_3_declaration.json")
    crossings = store.get("manuscript/inputs/hz4x4_crossings.json")
    s = el.shown
    single, hz = panel["single"], panel["hz4x4"]
    text = {
        "title_map": "Hangzhou 4×4 on the street map (Gudang Sub-district)",
        "title_grid": f"the same {s(facts['hz4x4.signalised'])} intersections in the simulator",
        "attribution": ATTRIBUTION,
        "scale_bar": "1 km", "north": "N",
        "dim_x": f"{s(facts['hz4x4.spacing_x_m'])} m", "dim_y": f"{s(facts['hz4x4.spacing_y_m'])} m",
        "title_single": f"The signal picks one of {s(single['picks'])} phases",
        "single_line": (f"Every {s(panel['decision_interval'])} s the signal picks one phase (blue); the data show\n"
                        f"what followed that choice, not what the other {s(panel['others_word'])} would do."),
        # Round 3 (C): round 2's note, in two lines centred under the phase icons.
        "note_right_1": "Hangzhou 4×4: a right turn, from its own lane,",
        "note_right_2": "is permitted in every phase.",
        "label_single": "The single intersection",
        "label_single_sub": f"{s(single['lanes_in'])} lanes in per side, {s(single['movements'])} movements",
        "label_hz4x4": "Each Hangzhou 4×4 intersection",
        "label_hz4x4_sub": f"{s(hz['lanes_in'])} lanes in per side, {s(hz['movements'])} movements",
        **{f"row_street_{i}": n for i, n in enumerate(crossings["row_streets"])},
        **{f"column_street_{i}": n for i, n in enumerate(crossings["column_streets"])},
    }
    # Round 3 (B.3): "one recorded hour"; the bottom panel's sentence names its two intersections and the title's 8.
    technical = (
        f"Top: Hangzhou 4$\\times$4$^\\ddagger$, {s(facts['hz4x4.signalised'])} signalised intersections (positions: "
        f"Wei et al.,~2019), {s(facts['hz4x4.vehicles'])} vehicles in {s('design.episode_hour_words')} (single "
        f"intersection: {s(facts['single.vehicles'])}). Bottom: the single intersection and one Hangzhou "
        f"4$\\times$4 intersection at one scale, the {s(single['picks'])} phases, and in blue every movement the "
        "picked phase permits. $^\\ddagger$: added after the results.")
    return {"format_version": FORMAT_VERSION, "object": "Fig. networks", "facts": facts, "panel": panel,
            "text": text, "strings": list(text.values()), "scale_labels": ["1 km"],
            "registered_sentence": {"file": "docs/data/p9_3_declaration.json", "pointer": jp("paper_sentence"),
                                    "text": declaration["paper_sentence"],
                                    "shown": "no: kept in the data, out of the caption (round 2, D.7)"},
            "marker": {"hz4x4": True}, "crossings": crossings["crossings_lat_lon"],
            "street_labels": _street_labels(crossings),
            "caption": el.conclusions.caption(obj, technical), "values": el.values_of(obj)}


# Round 4 (D, gate R4 remark 6): the street label whose drawn box crossed the map's frame in round 3, and why it moves.
MOVED_STREET_LABELS = {
    "Xueyuan Rd": "gate R4, remark 6: its box crossed the map's right frame; it now ends at the map's right edge, as "
                  "far inside the frame as the other labels stand inside theirs",
}


def _street_labels(crossings: dict) -> list[dict]:
    """Where the figure layer places each street label of the map (round 4, D). A row street's label stands at the
    map's left edge, just above its street; a column street's at the map's top edge, just right of its street; the
    figure layer turns each place into coordinates with round 3's offsets. Only the labels named in
    ``MOVED_STREET_LABELS`` take another place: the map's right edge, right-aligned."""
    labels = [{"key": f"row_street_{i}", "text": name, "x": "map left edge", "y": "its street", "ha": "left",
               "va": "bottom"} for i, name in enumerate(crossings["row_streets"])]
    for j, name in enumerate(crossings["column_streets"]):
        entry = {"key": f"column_street_{j}", "text": name, "x": "its street", "y": "map top edge", "ha": "left",
                 "va": "top"}
        if name in MOVED_STREET_LABELS:
            entry.update(x="map right edge", ha="right", moved=MOVED_STREET_LABELS[name])
        labels.append(entry)
    if sorted(e["text"] for e in labels if "moved" in e) != sorted(MOVED_STREET_LABELS):
        raise ValueError("a street label to be moved is not a street of the map")
    return labels


def _networks_conclusions(el: Elements, panel: dict) -> None:
    """Round 3 (A.4): the two checks of Fig. networks' sentence. The two 4x4 files place their signalised
    intersections on a regular 4 x 4 lattice (four x and four y values, one step on each axis), and every signal of
    the three files has as many phases to pick as the title prints (round 2's rule: a phase longer than
    ``TRANSITION_MAX_S``)."""
    lattice = {}
    for rel in (HZ4_ROADNET, GRID_ROADNET):
        sig = signalised(el.store.get(rel))
        xs, ys = sorted({i["point"]["x"] for i in sig}), sorted({i["point"]["y"] for i in sig})
        steps = [{round(b - a, 6) for a, b in zip(v, v[1:])} for v in (xs, ys)]
        lattice[rel] = {"signalised": len(sig), "x": xs, "y": ys, "step_x_m": sorted(steps[0]),
                        "step_y_m": sorted(steps[1])}
    el.conclusions.check("fig_networks", "the 16 signalised intersections of each 4x4 file take four x and four y "
                                         "values, equally spaced on each axis",
                         all(v["signalised"] == 16 and len(v["x"]) == 4 and len(v["y"]) == 4
                             and len(v["step_x_m"]) == 1 and len(v["step_y_m"]) == 1 for v in lattice.values()),
                         lattice)
    picks = {rel: sorted({sum(1 for ph in i["trafficLight"]["lightphases"] if ph["time"] > TRANSITION_MAX_S)
                          for i in signalised(el.store.get(rel))}) for rel in (HZ1_ROADNET, GRID_ROADNET, HZ4_ROADNET)}
    title = el.value(panel["single"]["picks"])
    el.conclusions.check("fig_networks", "the roadnet files of all three networks have as many phases the signal can "
                                         "pick as the title prints, by round 2's rule",
                         all(v == [title] for v in picks.values()),
                         {"title_picks": title, "picks_per_file": picks, "transition_max_s": TRANSITION_MAX_S})


def _green_seconds(el: Elements, obj: str, rows: list) -> str:
    rn = el.store.get(HZ1_ROADNET)
    idx = _index_signalised(rn)
    times = [p["time"] for p in rn["intersections"][idx]["trafficLight"]["lightphases"]]
    k = times.index(max(times))
    return el.terms(obj, "fig_networks.single.green_s",
                    [(HZ1_ROADNET, jp("intersections", idx, "trafficLight", "lightphases", k, "time"), 1)], "i", rows)


def _index_signalised(rn: dict) -> int:
    hits = [i for i, x in enumerate(rn["intersections"]) if x["roadLinks"] and not x.get("virtual", False)]
    if len(hits) != 1:
        raise ValueError("expected one signalised intersection")
    return hits[0]


def _single_step(coords: list) -> float:
    steps = {round(b - a, 6) for a, b in zip(coords, coords[1:])}
    if len(steps) != 1:
        raise ValueError(f"the grid is not evenly spaced: {steps}")
    return float(steps.pop())


# --------------------------------------------------------------------------------------------------------------
# style and figure floats
# --------------------------------------------------------------------------------------------------------------

def style() -> dict:
    return {"format_version": FORMAT_VERSION, "dt_colour": DT_COLOUR,
            "what": "every drawn element whose colour stands for a method or carries a meaning, by figure",
            "notes": ["Fig. overview draws the four offline methods alike, as in the approved v10: one grey box and "
                      "the text ink each. No colour encodes a method there, so the four boxes are not listed.",
                      "The DT is the only method drawn as data in the seven objects (Fig. context); the tables carry "
                      "no colour."],
            "elements": [
                {"figure": "fig_overview", "element": "evaluation path", "method": None, "colour": ACCENT_OVERVIEW},
                {"figure": "fig_networks", "element": "selected phase", "method": None, "colour": BLUE_NETWORKS},
                {"figure": "fig_context", "element": "points and intervals of the DT", "method": "DT",
                 "colour": DT_COLOUR},
            ]}


def figure_float(name: str, label: str, caption: str, width: str) -> str:
    return (f"% M4 generated ({FORMAT_VERSION}) by manuscript/objects/make_objects.py; do not edit by hand.\n"
            "\\begin{figure}[t]\n"
            "\\centering\n"
            f"\\includegraphics[width={width}]{{figures/{name}.pdf}}\n"
            "\\captionsetup{font=small,labelfont=bf,skip=4pt}\n"
            f"\\caption{{{caption}}}\n"
            f"\\label{{{label}}}\n"
            "\\end{figure}\n")
