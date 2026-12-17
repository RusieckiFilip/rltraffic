"""M4 data layer: every number the seven main-text objects show, taken from committed files by a stated rule.

Format version: ``m4-objects/1.0`` (the files this layer writes under ``manuscript/generated/``).

What this layer reads: committed files only -- ``docs/data/*.json``, ``docs/inventory/register_check.json``, the
scenario files under ``scenarios/``, ``PREREGISTRATION.md`` (by amendment, the quoted text found by content) and
the transcriptions under ``manuscript/inputs/``. It imports only the standard library and numpy, so the CI tests can
run it (``make_objects.py --data-only``). It never reads ``paper/`` or ``output/``.

Alignment convention: an average travel time shown for a method is ``working.controller_level + final.point`` of
the method's part-1 quantity in ``p8_1_final_statistic.json`` (the behaviour policy's level plus the final point of
the method's difference from it), counted from the scheduled departure (the record's ``creation`` clock) unless the
element says entry (``entry``). A difference keeps the record's orientation; the only sign reversal is K = 20 minus
K = 1 (the record stores K = 1 minus K = 20), as the brief allows.

Every shown number is an *element*: an id, a rule (``terms``: a sum of record values times coefficients, each named by
file and JSON pointer; ``mean`` / ``sd1``: the two reductions the brief allows; or a counting rule over a scenario
file), the value, a format code and the string shown. ``sources.json`` lists every element with its rule, file and
pointer; the CI tests resolve each one again by their own route.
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
# The seven rows whose leader and runner-up have no final interval of their difference (plan section 6.2).
PENDING = (("hz1x1", "random_fresh"), ("hz1x1", "maxpressure"), ("hz1x1", "mappo500"), ("hz1x1", "mappo1000"),
           ("grid4x4", "random_fresh"), ("grid4x4", "fixedtime"), ("grid4x4", "maxpressure"))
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

CONCLUSION = r"\textit{[Conclusion sentence: written by the paper master with the author.]}"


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
    zero; ``i`` an integer with thousands commas; ``w<suffix>`` a small integer as a word plus the suffix."""
    kind, rest = code[0], code[1:]
    if kind == "i":
        n = int(round(value))
        text = f"{abs(n):,}"
        return (MINUS + text) if n < 0 else text
    if kind == "w":
        words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
        return words[int(round(value))] + rest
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
        return self.get(eid)["shown"]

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
    el.terms("design", "design.seeds_word", [(P81, jp("method", "seed_slots"), 1)], "w", [])
    env = jp("env_settings")
    el.rule("design", "design.episode_hour_words", "product_hours",
            float(store.at(P46, env + "/max_steps")) * float(store.at(P46, env + "/delta_time")) / 3600.0, "w hour", [],
            terms=[{"file": P46, "pointer": env + "/max_steps", "coef": 1},
                   {"file": P46, "pointer": env + "/delta_time", "coef": 1}])
    quantities = store.get(P81)["quantities"]
    kinds = {KIND_OF_DATASET[q["qid"].split(".")[2]] for q in quantities if q["part"] == 1}
    el.rule("design", "design.behaviour_kinds_word", "count_kinds", len(kinds), "w", [], file=P81,
            kinds=KIND_OF_DATASET)
    el.terms("design", "design.heads_one", [(P52D, jp("n_head_by_method", "dt_nomix"), 1)], "w", [16])
    el.terms("design", "design.heads_four", [(P52D, jp("n_head_by_method", "dt_nomix_h4"), 1)], "w", [10])


def _draws(store: Store) -> float:
    lo, hi = store.at(P81, jp("method", "draws"))
    return float(hi - lo + 1)


def _quote_number(store: Store, quote: str, index: int) -> float:
    text = store.get(PREREG)
    if text.count(quote) != 1:
        raise ValueError(f"quote not found exactly once in {PREREG}: {quote!r}")
    return float(re.findall(r"\d[\d,]*", quote)[index].replace(",", ""))


def caption_n(el: Elements) -> str:
    """The n of every caption, from the design elements."""
    return (f"n = {el.shown('design.seeds')} seeds $\\times$ {el.shown('design.unseen_flows')} unseen perturbed "
            f"traffic flows")


def caption_final(el: Elements) -> str:
    return (f"Intervals: {el.shown('design.interval_level')}\\,\\% intervals of the final statistic, a bootstrap "
            "over seeds and traffic flows (on the MAPPO datasets also over the MAPPO policies that collected them), "
            f"{el.shown('design.replicates')} replicates")


# --------------------------------------------------------------------------------------------------------------
# Tab. results and leader separation
# --------------------------------------------------------------------------------------------------------------

ROW_LABEL = {"random_fresh": "random", "fixedtime": "fixed-time plan", "maxpressure": "MaxPressure controller",
             "mappo500": "MAPPO after {short} episodes", "mappo1000": "MAPPO"}
GROUP_TITLE = {"hz1x1": "Single intersection", "grid4x4": "Grid 4$\\times$4",
               "hz4x4": "Hangzhou 4$\\times$4$^\\ddagger$ (counted from the scheduled departure / from entry into "
                        "the network)"}
MARK_ADDED = "$^\\ddagger$"
MARK_PENDING = "$^{?}$"
DAGGER = "$^\\dagger$"


def _row_label(el: Elements, net: str, ds: str) -> str:
    if ds == "mappo1000" and net == "hz1x1":
        return f"MAPPO after {el.shown('design.mappo_long')} episodes"
    label = ROW_LABEL[ds].format(short=el.shown("design.mappo_short"))
    return label + (MARK_ADDED if ds == "random_fresh" else "")


def build_results(el: Elements) -> tuple[dict, dict]:
    """Tab. results (13 rows x 5 columns) and the leader separation of its 13 rows."""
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
            sep = _separation(el, net, ds, leader, runner)
            if net == "hz4x4":
                order_e = sorted(METHODS, key=lambda m: atts["entry"][m])
                if order_e[:2] != order[:2]:
                    raise ValueError(f"entry definition changes the leader or runner-up on {net} {ds}")
            sep_rows.append(sep)
            bold = [leader] + ([runner] if sep["separation"] == "not separated" else [])
            rows_out.append({"network": net, "dataset": ds, "label": _row_label(el, net, ds), "policy": policy,
                             "cells": cells, "bold": bold, "draft_mark": (net, ds) in PENDING})
    tab = {"format_version": FORMAT_VERSION, "object": "Tab. results", "rows": rows_out,
           "values": el.values_of("tab_results")}
    leader_sep = {"format_version": FORMAT_VERSION, "object": "leader separation of Tab. results",
                  "rule": "a row's leader and runner-up are separated only when BOTH final intervals of their "
                          "difference (the mean's and the IQM's) exclude zero (the author's rule, 2026-12-17); the "
                          "registered-rule interval is shown where no final interval exists and decides no bold",
                  "rows": sep_rows}
    return tab, leader_sep


def _separation(el: Elements, net: str, ds: str, leader: str, runner: str) -> dict:
    row: dict[str, Any] = {"network": net, "dataset": ds, "leader": leader, "runner_up": runner,
                           "definition": "counted from the scheduled departure"}
    qid = FINAL_DIFFERENCE.get((net, ds))
    if qid is None:
        if (net, ds) not in PENDING:
            raise ValueError(f"no final interval and not pending: {net} {ds}")
        row["final_mean"] = "none"
        row["final_iqm"] = "none"
        row["separation"] = "pending"
    else:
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
                                           "varies (row 26); shown, decides no bold"}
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
        label = row["label"] + (MARK_PENDING if row["draft_mark"] else "")
        body.append(f"\\quad {label} & " + " & ".join(cells) + " \\\\")
    caption = (
        "\\textbf{DRAFT.} Average travel time (s, $\\downarrow$ is better) of the policy that collected each dataset "
        "and of each offline method trained on it, on the same "
        f"{el.shown('design.unseen_flows')} unseen perturbed traffic flows; mean of {el.shown('design.seeds')} seeds "
        f"$\\times$ {el.shown('design.unseen_flows')} episodes. One row per dataset. Travel time is counted from "
        "each vehicle's scheduled departure; on Hangzhou 4$\\times$4 also from its entry into the network. "
        "{\\bfseries Bold}: the fastest offline method in the row. Where two methods are bold, "
        f"{el.shown('design.seeds_word')} seeds cannot separate them, so neither won clearly. ${{}}^\\dagger$: faster "
        "than the policy that collected the data, with the whole "
        f"{el.shown('design.interval_level')}\\,\\% interval of the difference on the faster side (intervals in the "
        "appendix). On the "
        "4$\\times$4 networks, \\%BC is per-intersection \\%BC and IQL is IQL without target dropout. "
        f"{caption_final(el)}; {caption_n(el)}. DT: the Decision Transformer, without spatial attention (the variant "
        "with it: Tab.~spatial attention); BC: behaviour cloning; \\%BC: behaviour cloning on the "
        f"{el.shown('design.top_fraction_pct')}\\,\\% of episodes with the highest return; IQL: implicit Q-learning; "
        "MAPPO: multi-agent proximal policy "
        "optimisation. ${}^\\ddagger$: added after the results (Hangzhou 4$\\times$4; the random data, collected "
        "again; on the 4$\\times$4 networks, BC, \\%BC and IQL trained so that each method saw each training "
        "decision about as often as the DT). \\textbf{DRAFT note:} ${}^{?}$ marks the rows where no final "
        "interval of the difference between the two fastest methods exists yet; there the fastest method alone is "
        "bold until the paper master rules on the plan for those intervals. " + CONCLUSION)
    return _table_float("tab:results", caption, "@{}lccccc@{}", "4.2pt",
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
                 preamble: str = "", size: str = "\\footnotesize") -> str:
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
            "\\end{table}\n")


# --------------------------------------------------------------------------------------------------------------
# Fig. context
# --------------------------------------------------------------------------------------------------------------

def build_context(el: Elements) -> dict:
    obj, rows8 = "fig_context", [8]
    trend, k1k20 = "p4.row8.trend.creation", "p4.row8.k1_minus_k20.creation"
    family = jp("confirmatory", "family")
    levels = [int(k) for k in el.store.at(P53C, family + "/levels")]
    weights = el.store.at(P53C, family + "/contrast")
    level_ids = [el.terms(obj, f"fig_context.level.{i}", [(P53C, family + f"/levels/{i}", 1)], "i", rows8)
                 for i in range(len(levels))]
    weight_ids = [el.terms(obj, f"fig_context.weight.{i}", [(P53C, family + f"/contrast/{i}", 1)], "f0", rows8)
                  for i in range(len(weights))]
    k_list = ", ".join(el.shown(e) for e in level_ids)
    w_list = ", ".join(tex(el.shown(e)) for e in weight_ids)
    k_first, k_last = el.shown(level_ids[0]), el.shown(level_ids[-1])
    if str(levels[1]) not in el.store.at(P53C, family + "/G"):
        raise ValueError("the registered comparison G is not keyed by the second context length")

    def interval(prefix: str, qid: str, sign: int, *path: str) -> dict:
        base = (*path,)
        if sign == 1:
            parts = {"point": (*base, "point"), "low": (*base, "ci95", 0), "high": (*base, "ci95", 1)}
        else:  # K = 20 - K = 1: the record's K = 1 - K = 20 with the sign reversed and the ends swapped
            parts = {"point": (*base, "point"), "low": (*base, "ci95", 1), "high": (*base, "ci95", 0)}
        return {k: el.terms(obj, f"{prefix}.{k}", [(P81, el.qp(qid, *v), sign)], "s2", rows8,
                            note="sign reversed from the record's k1_minus_k20" if sign == -1 else "")
                for k, v in parts.items()}

    rows = [dict(key="trend", label=f"Trend over K = {k_list}",
                 **interval("fig_context.trend", trend, 1, "final")),
            dict(key="k20_minus_k1", label=f"K = {k_last} minus K = {k_first}",
                 **interval("fig_context.k20_minus_k1", k1k20, -1, "final"))]
    iqm = {"trend": interval("fig_context.iqm.trend", trend, 1, "final", "iqm"),
           "k20_minus_k1": interval("fig_context.iqm.k20_minus_k1", k1k20, -1, "final", "iqm")}
    k_means = []
    for k in levels:
        eid = el.reduce(obj, f"fig_context.mean_k{k}", "mean", P53C,
                        jp("per_draw_means", f"mappo1000_k{k}_b64", "att_engine"), "f2", rows8,
                        note="the mean of the 100 per-draw means (allowed reduction 1)")
        k_means.append({"K": k, "id": eid})
    trend_from_means = float(sum(w * el.value(f"fig_context.mean_k{k}") for w, k in zip(weights, levels)))
    if not math.isclose(trend_from_means, el.q(trend)["final"]["point"], abs_tol=1e-9):
        raise ValueError("the weighted means do not sum to the trend's point")
    reg = {}
    for key, ptr in (("point", "mean"), ("low", "ci95_low"), ("high", "ci95_high")):
        reg[key] = el.terms(obj, f"fig_context.registered.k2_minus_k20.{key}",
                            [(P53C, jp("confirmatory", "family", "G", "2", ptr), 1)], "s2", rows8)
    outcome = el.store.at(P53C, jp("confirmatory", "outcome"))
    text = {
        "strip_title": "Context length K",
        "strip_ylabel": "Average travel time of the DT (s)",
        "header": "Longer minus shorter context",
        "left": "\u2190 longer context faster",
        "right": "longer context slower \u2192",
        "interval_header": f"Difference (s), {el.shown('design.interval_level')} % interval",
        "axis": "seconds",
        "row_trend": rows[0]["label"],
        "row_k20": rows[1]["label"],
    }
    for k, e in zip(levels, k_means):
        text[f"k_{k}"] = el.shown(e["id"])
    for r in rows:
        text[f"value_{r['key']}"] = f"{el.shown(r['point'])}  [{el.shown(r['low'])}, {el.shown(r['high'])}]"
    caption = (
        "\\textbf{DRAFT.} Context length K of the DT on the single intersection's MAPPO dataset after "
        f"{el.shown('design.mappo_long')} episodes. Top: the DT's average travel time for each K, counted from the "
        f"scheduled departure, the mean over the {el.shown('design.unseen_flows')} unseen perturbed traffic flows of "
        f"the mean of {el.shown('design.seeds')} seeds, without an interval. Rows: the trend over K = {k_list} "
        f"(weights {w_list}) and K = {k_last} minus K = {k_first}, both read as longer context minus shorter; point "
        f"and {caption_final(el)[len('Intervals: '):]}; {caption_n(el)}. H4's registered test (one-sided, the "
        f"{el.shown('design.seeds_word')} trained models held fixed and only the traffic varying, Holm-adjusted) "
        f"rejected none of its comparisons, outcome ({outcome}): refuted; its comparison of "
        f"K = {el.shown(level_ids[1])} with K = {k_last}, K = {el.shown(level_ids[1])} minus K = {k_last}, was "
        f"{tex(el.shown(reg['point']))} [{tex(el.shown(reg['low']))}, {tex(el.shown(reg['high']))}]~s. The "
        "interquartile mean reads both rows as differing from zero (trend "
        f"{tex(el.shown(iqm['trend']['point']))} [{tex(el.shown(iqm['trend']['low']))}, "
        f"{tex(el.shown(iqm['trend']['high']))}], K = 20 minus K = 1 {tex(el.shown(iqm['k20_minus_k1']['point']))} "
        f"[{tex(el.shown(iqm['k20_minus_k1']['low']))}, {tex(el.shown(iqm['k20_minus_k1']['high']))}]~s), so no "
        "conclusion on the direction is drawn. " + CONCLUSION)
    return {"format_version": FORMAT_VERSION, "object": "Fig. context", "rows": rows, "k_means": k_means,
            "iqm": iqm, "registered_k2_minus_k20": reg, "outcome": outcome, "text": text,
            "strings": list(text.values()), "scale_labels": ["\u22121", "0", "+1", "+2", "+3"],
            "caption": caption, "values": el.values_of(obj)}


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
    caption = (
        "\\textbf{DRAFT.} Spatial attention on Grid 4$\\times$4: average travel time (s, $\\downarrow$ is better) of "
        "the policy that collected each dataset, of the DT and of the DT with spatial attention, counted from the "
        "scheduled departure, and the difference of the variant with spatial attention from the policy. "
        f"{caption_final(el)}; {caption_n(el)}. The variant with spatial attention is the registered one; the DT "
        "without it, used in the other tables, was chosen after the results on Grid 4$\\times$4. With minus without "
        f"spatial attention on the MAPPO dataset: {tex(el.shown(w['point']))} [{tex(el.shown(w['low']))}, "
        f"{tex(el.shown(w['high']))}]~s ({el.shown('design.heads_one')} attention head, final). Spread across seeds "
        "on the MAPPO dataset, the "
        f"standard deviation of the {el.shown('design.seeds')} per-seed means: {el.shown(spread['dt_spatial'])}~s "
        f"with spatial attention against {el.shown(spread['dt'])}~s without. DT: Decision Transformer; MAPPO: "
        "multi-agent proximal policy optimisation. " + CONCLUSION)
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
    caption = (
        "\\textbf{DRAFT.} Transfer to SUMO: the DT trained in CityFlow and run in SUMO without SUMO training data "
        "(zero-shot; its target return rescaled with a MaxPressure probe run in SUMO) and, on the single "
        "intersection, a DT trained in SUMO on the MaxPressure controller's data, against the fixed-time plan and "
        "the MaxPressure controller, and the normalised score $\\rho$ (0: the fixed-time plan, 1: the MaxPressure "
        "controller). Average travel time counted from the scheduled departure. Two pairs of reference controllers: "
        "the registered pair, per-link MaxPressure and the fixed-time plan at the registered cycle; and per-lane "
        "MaxPressure with the fixed-time plan at the cycle tuned in CityFlow$^\\ddagger$ ($^\\ddagger$: added after "
        f"the results). On Grid 4$\\times$4 the transferred model is the DT with {el.shown('design.heads_four')} "
        "attention heads from the MAPPO "
        "dataset. Intervals: $^{\\ast}$ the final statistic (a bootstrap over seeds and traffic flows, "
        f"{s('design.replicates')} replicates); all others over the {s('design.unseen_flows')} traffic flows with "
        f"the {s('design.seeds')} trained models held fixed; {caption_n(el)}. Fine-tuning on Grid 4$\\times$4 "
        f"(not in the table): after {s(n['k_episodes'][5])}, {s(n['k_episodes'][20])} and {s(n['k_episodes'][100])} "
        f"SUMO episodes $\\rho$ was {s(n['fine_tuned'][5])}, {s(n['fine_tuned'][20])} and {s(n['fine_tuned'][100])} "
        f"[{s(n['fine_tuned_k100_ci']['low'])}, {s(n['fine_tuned_k100_ci']['high'])}]; the fine-tuned models closed "
        f"{s(n['closure_registered']['point'])} [{s(n['closure_registered']['low'])}, "
        f"{s(n['closure_registered']['high'])}] of the gap to per-link MaxPressure as registered (the "
        f"{s('design.seeds_word')} fine-tuned models held fixed) and {s(n['closure_resampled']['point'])} [{s(n['closure_resampled']['low'])}, "
        f"{s(n['closure_resampled']['high'])}] with seeds and flows resampled$^\\ddagger$; training from scratch "
        f"with the same recipe reached $\\rho$ {s(n['scratch']['point'])} [{s(n['scratch']['low'])}, "
        f"{s(n['scratch']['high'])}], so the transferred weights were worth {tex(s(n['transfer_gain']['point']))} "
        f"[{tex(s(n['transfer_gain']['low']))}, {tex(s(n['transfer_gain']['high']))}] in $\\rho$. DT: Decision "
        "Transformer; SUMO and CityFlow: the two traffic simulators. " + CONCLUSION)
    return _table_float("tab:transfer", caption, "@{}lcc@{}", "5pt",
                        "& Registered pair & Per-lane MaxPressure, tuned cycle$^\\ddagger$ \\\\", body)


# --------------------------------------------------------------------------------------------------------------
# Tab. status
# --------------------------------------------------------------------------------------------------------------

STATUS_ROWS = (
    ("H1", "Performance rises monotonically with the data's normalised return", [("first clause", "not computed")]),
    ("", "The DT exceeds its behaviour policy on the mid-quality datasets",
     [("second clause", "no registered test; descriptively it is not supported")]),
    ("H2", "Shift-augmented data help the DT more than MAPPO", [("", "Withdrawn (A25(a)), not tested")]),
    ("H3", "Zero-shot transfer is better than the fixed-time plan",
     [("clause 1, single intersection", "confirmed"), ("clause 1, Grid 4x4", "confirmed")]),
    ("", "\u2026 is worse than the MaxPressure controller",
     [("clause 2, single intersection", "refuted"), ("clause 2, Grid 4x4", "not computed")]),
    ("", "\u2026 closes the gap substantially by k = 100 episodes",
     [("clause 3, single intersection", "not computed"), ("clause 3, Grid 4x4", "confirmed")]),
    ("H4", "Performance improves with context length K up to a plateau", [("", "Refuted")]),
    ("DataLight", "Mixing trajectories from multiple agents may confuse a DT", [("", "Not computed: no registered test")]),
)


def build_status(el: Elements, store: Store) -> dict:
    tr = store.get("manuscript/inputs/status_table.json")
    words = {(w["hypothesis"], w["part"]): w["quote"] for w in tr["status_words"]}
    rows = []
    for hyp, text, parts in STATUS_ROWS:
        key_h = hyp or rows[-1]["hypothesis"]
        shown = []
        for part, word in parts:
            quote = words[(key_h, part)]
            if word.lower() not in quote.lower():
                raise ValueError(f"status word {word!r} not in its transcribed quote {quote!r}")
            shown.append({"part": part, "word": word, "quote": quote})
        rows.append({"hypothesis": key_h, "label": hyp, "text": text, "status": shown})
    budget = tr["budget_test"]
    rows.append({"hypothesis": "budget", "label": "Budget test",
                 "text": "A longer training budget on the single intersection's MAPPO dataset after "
                         f"{el.shown('design.mappo_long')} episodes leaves the order of the offline methods unchanged",
                 "status": [{"part": "row 22", "word": budget["label_quote"], "quote": budget["label_cell"]},
                            {"part": "row 22", "word": budget["status_quote"], "quote": budget["number_cell"]}]})
    return {"format_version": FORMAT_VERSION, "object": "Tab. status", "rows": rows,
            "source": tr["source"], "values": []}


def _status_word_tex(hyp: str, status: list[dict]) -> str:
    def norm(word: str) -> str:
        word = word.replace("Withdrawn (A25(a)), not tested", "withdrawn, not tested")
        return word[0].lower() + word[1:]

    if hyp == "H3":
        single = norm(status[0]["word"])
        grid = norm(status[1]["word"])
        return f"single intersection: {single}; Grid 4$\\times$4: {grid}"
    if hyp == "budget":
        return "registered test; five of six pairwise orders held; DT against BC is unresolved at both budgets"
    return "; ".join(norm(s["word"]) for s in status)


def status_tex(el: Elements, tab: dict) -> str:
    body = []
    for row in tab["rows"]:
        label = {"DataLight": "DataLight's", "budget": "Budget"}.get(row["label"], row["label"])
        text = row["text"].replace("\u2026", "\\ldots").replace("4x4", "4$\\times$4")
        body.append(f"{label} & {text} & {_status_word_tex(row['hypothesis'], row['status'])} \\\\")
    caption = (
        "\\textbf{DRAFT.} Status of each registered hypothesis (H1--H4), of DataLight's hypothesis and of the "
        "budget test, as the registered rules decide them; the status words are those of the register. H3 is "
        "reported clause by clause on each network, because the registration gives no verdict on H3 as a whole. "
        f"The registered tests hold the {el.shown('design.seeds_word')} trained models fixed and vary only the "
        "traffic. DT: Decision "
        "Transformer; BC: behaviour cloning; MAPPO: multi-agent proximal policy optimisation; k: SUMO episodes of "
        "fine-tuning; K: context length. " + CONCLUSION)
    return _table_float("tab:status", caption, "@{}lp{2.85in}p{2.35in}@{}", "4.2pt",
                        "& Registered hypothesis or test & Status \\\\", body)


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
    caption = (
        f"\\textbf{{DRAFT.}} The study: {el.shown('design.behaviour_kinds_word')} kinds of behaviour policy collect the "
        "datasets on the single intersection, Grid 4$\\times$4 and Hangzhou 4$\\times$4; each "
        "offline method is trained on one dataset at a time and evaluated against the behaviour policy that "
        "collected its data, on the same unseen perturbed traffic flows; the single intersection and Grid "
        "4$\\times$4 are also transferred to SUMO. DT: Decision Transformer; BC: behaviour cloning; \\%BC: behaviour "
        f"cloning on the {el.shown('design.top_fraction_pct')}\\,\\% of episodes with the highest return; IQL: "
        "implicit Q-learning; MAPPO: multi-agent "
        "proximal policy optimisation; SUMO and CityFlow: the two traffic simulators. The accent colour marks the "
        "evaluation path (colour only; it does not survive printing in black and white). " + CONCLUSION)
    return {"format_version": FORMAT_VERSION, "object": "Fig. overview", "numbers": numbers, "text": text,
            "strings": list(text.values()), "scale_labels": [], "caption": caption,
            "values": el.values_of(obj)}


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
    declaration = store.get("docs/data/p9_3_declaration.json")
    s = {k: el.shown(v) for k, v in facts.items()}
    crossings = store.get("manuscript/inputs/hz4x4_crossings.json")
    text = {
        "title_map": "Hangzhou 4\u00d74 on the street map (Gudang Sub-district)",
        "title_grid": f"the same {s['hz4x4.signalised']} intersections in the simulator",
        "attribution": ATTRIBUTION,
        "scale_bar": "1 km", "north": "N",
        "dim_x": f"{s['hz4x4.spacing_x_m']} m", "dim_y": f"{s['hz4x4.spacing_y_m']} m",
        "title_single": f"The single intersection and its {s['single.greens']} phases",
        "single_line": "one phase is selected at each decision; the selected phase is marked by colour only",
        **{f"row_street_{i}": n for i, n in enumerate(crossings["row_streets"])},
        **{f"column_street_{i}": n for i, n in enumerate(crossings["column_streets"])},
    }
    caption = (
        "\\textbf{DRAFT.} The networks. Top: Hangzhou 4$\\times$4$^\\ddagger$ on the street map beside the same "
        f"intersections in the simulator, numbered alike; {s['hz4x4.signalised']} signalised intersections, "
        f"{s['hz4x4.roads']} roads, {s['hz4x4.lanes']} lanes, the same {s['hz4x4.greens']} selectable green phases "
        f"per intersection, {s['hz4x4.vehicles']} vehicles in {el.shown('design.episode_hour_words')} of recorded "
        "traffic; CityFlow only. "
        "Positions of the intersections as marked by Wei et al.\\ (2019, Fig.~3), numbers matched by position. "
        "Bottom: the single intersection, "
        f"{s['single.signalised']} signalised intersection, {s['single.roads']} roads, {s['single.lanes']} lanes "
        f"({s['single.incoming_lanes']} incoming), {s['single.phases']} phases in the file (a {s['single.clearance_s']}~s "
        f"clearance and {s['single.greens']} greens of {s['single.green_s']}~s), {s['single.vehicles']} vehicles in "
        f"{el.shown('design.episode_hour_words')} of recorded traffic; also transferred to SUMO. The selected phase is "
        "marked by colour only (it does "
        "not survive printing in black and white). $^\\ddagger$: added after the results. "
        f"Registered: ``{tex(declaration['paper_sentence'])}'' " + CONCLUSION)
    return {"format_version": FORMAT_VERSION, "object": "Fig. networks", "facts": facts, "text": text,
            "strings": list(text.values()), "scale_labels": ["1 km"],
            "registered_sentence": {"file": "docs/data/p9_3_declaration.json", "pointer": jp("paper_sentence"),
                                    "text": declaration["paper_sentence"]},
            "marker": {"hz4x4": True}, "crossings": crossings["crossings_lat_lon"], "caption": caption,
            "values": el.values_of(obj)}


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
