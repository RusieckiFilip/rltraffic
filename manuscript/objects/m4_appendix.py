"""M4 appendix drafts (outside the measurement): the differences from the policy (round 2, B), the mixed dataset, the
main tables counted from entry into the network, the IQL targets, the demand shift, the cost, and the intersections
the global %BC filter kept.

Format version: ``m4-objects/1.0``. Imports only the standard library and numpy (through ``m4_data``).

Alignment convention: as ``m4_data``. Since round 2 a number no committed record stores as a value, but whose
per-episode rows a record holds, is the third allowed reduction: the plain mean of one field over the rows an arm holds
(``Elements.arm_mean``, ``math.fsum`` over n). Before any such element exists, its arm passes the self-check
(``SelfCheck``): the mean of the same rows on the scheduled-departure field must equal what a committed record stores
for that arm -- on the single intersection and Grid 4x4 the policy's level, or the method's level plus its final point,
in ``p8_1_final_statistic.json``; in SUMO a final point of ``p4.row9`` or ``p4.row10`` or a stored paired
``mean_difference`` -- within 1e-9 s; a failure, or an arm with nothing to check against, raises. The arms and the
checks are written to ``data/appendix_self_check.json``. A cell whose number no committed record holds, neither as a
value nor as rows, is a *gap*: it is drawn as "gap" and listed in ``data/appendix_gaps.json``. A stored summary is used
for an arm only when its scheduled-departure mean equals that arm's value in ``p8_1_final_statistic.json`` (level +
final point) within 1e-6 s, which shows that it is the same arm (round 1; those cells are unchanged).
"""

from __future__ import annotations

import json
import math
from typing import Any

from m4_data import (FORMAT_VERSION, METHOD_ID, METHOD_KEYS, METHODS, NETWORKS, P52S, P73A, P73B, P73D, P81, P92, RC,
                     Elements, _row_index, _row_label, _table_float, caption_n, final_interval, jp, registered_rule,
                     tex, with_placeholder)

P93 = "docs/data/p9_3_hz4x4.json"
P91M = "docs/data/p9_1_mixture.json"
P92D = "docs/data/p9_2_demand_shift.json"
P82 = "docs/data/p8_2_compute.json"
DATA = "docs/data/"
GAP = "\\textit{gap}"
# Tab. results' sentence on the 4x4 networks' methods, repeated where a table shows those methods' cells again.
FOUR_BY_FOUR = ("4$\\times$4 networks$^\\ddagger$: per-intersection \\%BC, IQL without target dropout, equal "
                "exposure.")
TOLERANCE_S = 1e-9
CREATION_FIELD = {"p9_1": "att_engine", "sumo": "e_sumo"}


class Gaps:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, obj: str, cell: str, why: str) -> None:
        self.rows.append({"object": obj, "cell": cell, "why": why})


def _same_arm(el: Elements, stored: float, qid: str) -> bool:
    q = el.q(qid)
    return abs(float(stored) - (float(q["working"]["controller_level"]) + float(q["final"]["point"]))) < 1e-6


# ------------------------------------------------------------------------------------------------------------------
# the third reduction's self-check (round 2, C)
# ------------------------------------------------------------------------------------------------------------------

class SelfCheck:
    """The arms whose rows an element averages, each checked against a stored value before any element uses it."""

    def __init__(self, el: Elements) -> None:
        self.el = el
        self.arms: dict[str, dict] = {}
        self.checks: list[dict] = []
        self._place: dict[tuple[str, str, str], str] = {}

    def arm(self, aid: str, rel: str, ptr: str, select: dict, field: str) -> str:
        """Register an arm (its rows: ``rel`` at ``ptr``, filtered by ``select``) with the mean of ``field``, the
        scheduled-departure field its check compares. One arm per place; a second name for the same place is the
        first one."""
        place = (rel, ptr, json.dumps(select, sort_keys=True))
        if place in self._place:
            return self._place[place]
        if aid in self.arms:
            raise ValueError(f"arm {aid} names two places")
        rows = self.el.arm_rows(rel, ptr, select)
        if not rows:
            raise ValueError(f"arm {aid}: no rows at {rel}#{ptr} for {select}")
        self.arms[aid] = {"file": rel, "pointer": ptr, "select": dict(select), "field": field, "n": len(rows),
                          "mean": math.fsum(float(r[field]) for r in rows) / len(rows)}
        self._place[place] = aid
        return aid

    def check(self, what: str, terms: list[tuple[str, int]], rel: str, pointers: list[tuple[str, int]]) -> None:
        computed = math.fsum(c * self.arms[a]["mean"] for a, c in terms)
        stored = math.fsum(c * float(self.el.store.at(rel, p)) for p, c in pointers)
        holds = abs(computed - stored) <= TOLERANCE_S
        self.checks.append({"what": what, "terms": [{"arm": a, "coef": c} for a, c in terms],
                            "against": {"file": rel, "pointers": [{"pointer": p, "coef": c} for p, c in pointers]},
                            "computed": computed, "stored": stored, "difference": computed - stored, "holds": holds})
        if not holds:
            raise ValueError(f"self-check failed, {what}: {computed!r} computed against {stored!r} stored")

    def mean_of(self, obj: str, eid: str, aid: str, field: str, code: str, rows: list) -> str:
        """An element: the plain mean of ``field`` over a checked arm's rows."""
        if not any(t["arm"] == aid for c in self.checks for t in c["terms"]):
            raise ValueError(f"{eid}: arm {aid} has passed no check; nothing is shown from it")
        a = self.arms[aid]
        return self.el.arm_mean(obj, eid, a["file"], a["pointer"], a["select"], field, a["n"], code, rows)

    def document(self) -> dict:
        return {"format_version": FORMAT_VERSION, "object": "the self-check of the plain mean of an arm's rows",
                "rule": "each arm's mean of its scheduled-departure field (att_engine; e_sumo in SUMO) must equal what "
                        "a committed record stores for it, within tolerance_s; only then do elements average its rows "
                        "(the third allowed reduction, round 2 C)",
                "tolerance_s": TOLERANCE_S, "arms": self.arms, "checks": self.checks, "values": []}


def _part1_arm(sc: SelfCheck, arm: dict, aid: str) -> str:
    """An arm of a part-1 quantity: its rows in the p9_1 record that holds its key."""
    return sc.arm(aid, DATA + arm["files"][0], jp("records", arm["key"]), {}, CREATION_FIELD["p9_1"])


def part1_arms(el: Elements, sc: SelfCheck, net: str, ds: str, col: str) -> str:
    """The checked arm of one cell of the single intersection or Grid 4x4: the method against its level plus its final
    point, the policy (the same arm in the four methods' quantities) against its level."""
    qids = {m: f"p1.{net}.{ds}.{METHOD_KEYS[net][m]}.creation" for m in METHODS}
    if col == "policy":
        arms = {(el.q(q)["arms"][1]["key"], tuple(el.q(q)["arms"][1]["files"])) for q in qids.values()}
        levels = {float(el.q(q)["working"]["controller_level"]) for q in qids.values()}
        if len(arms) != 1 or len(levels) != 1:
            raise ValueError(f"{net} {ds}: the four methods' quantities name different policies")
        qid = qids["DT"]
        aid = _part1_arm(sc, el.q(qid)["arms"][1], f"{net}.{ds}.policy")
        if not any(c["terms"] == [{"arm": aid, "coef": 1}] for c in sc.checks):
            sc.check(f"{net} {ds} policy: mean against the level of {qid}", [(aid, 1)], P81,
                     [(el.qp(qid, "working", "controller_level"), 1)])
        return aid
    qid = qids[col]
    aid = _part1_arm(sc, el.q(qid)["arms"][0], f"{net}.{ds}.{METHOD_ID[col]}")
    if not any(c["terms"] == [{"arm": aid, "coef": 1}] for c in sc.checks):
        sc.check(f"{net} {ds} {col}: mean against the level plus the final point of {qid}", [(aid, 1)], P81,
                 [(el.qp(qid, "working", "controller_level"), 1), (el.qp(qid, "final", "point"), 1)])
    return aid


def sumo_arms(el: Elements, sc: SelfCheck) -> dict[str, str]:
    """The SUMO arms of the transfer table and their twelve checks: DT minus each anchor, from the means, against the
    stored final point (p4.row9, p4.row10) or paired mean difference."""
    field = CREATION_FIELD["sumo"]

    def cells(rel: str, subject: str | None, arm: str, aid: str) -> str:
        return sc.arm(aid, rel, jp("cells"), {"subject": subject, "arm": arm}, field)

    def by_draw(net: str, anchor: str, aid: str) -> str:
        return sc.arm(aid, P92, jp("anchors", "sumo", net, "by_draw"), {"anchor": anchor}, field)

    a = {"A_dt": cells(P73A, "mappo1000", "b_mean_k100", "sumo.single_zero_shot.dt"),
         "A_ft": cells(P73A, None, "fixedtime", "sumo.single_zero_shot.fixedtime"),
         "A_mp": cells(P73A, None, "maxpressure", "sumo.single_zero_shot.maxpressure"),
         "B_dt": cells(P73B, "anchor_k200", "naive_in_domain", "sumo.single_trained_in_sumo.dt"),
         "B_ft": cells(P73B, None, "fixedtime", "sumo.single_trained_in_sumo.fixedtime"),
         "B_mp": cells(P73B, None, "maxpressure", "sumo.single_trained_in_sumo.maxpressure"),
         "D_dt": cells(P73D, "mappo1000_dt_nomix_h4", "b_mean_k100", "sumo.grid_zero_shot.dt"),
         "D_ft": cells(P73D, None, "fixedtime", "sumo.grid_zero_shot.fixedtime"),
         "D_mp": cells(P73D, None, "maxpressure", "sumo.grid_zero_shot.maxpressure"),
         "S_kcf": by_draw("cityflow1x1", "fixedtime_kcf", "sumo.single.fixedtime_tuned_cycle"),
         "S_1to1": by_draw("cityflow1x1", "maxpressure_1to1", "sumo.single.maxpressure_per_lane"),
         "G_kcf": by_draw("cityflow_grid4x4", "fixedtime_kcf", "sumo.grid.fixedtime_tuned_cycle"),
         "G_1to1": by_draw("cityflow_grid4x4", "maxpressure_1to1", "sumo.grid.maxpressure_per_lane")}
    ia = _row_index(el.store.at(P73A, "/rho/by_subject_arm"), "mappo1000", "b_mean_k100")
    ipa = _row_index(el.store.at(P92, "/pairs/mp1to1_ftkcf/p7_3a/by_subject_arm"), "mappo1000", "b_mean_k100")
    paired = ("paired_att", "e_sumo")
    pairs = ("pairs", "mp1to1_ftkcf")
    checks = (
        ("A_dt", "A_ft", P81, el.qp("p4.row9.best_tier.dt_minus_fixedtime.sumo", "final", "point")),
        ("A_dt", "A_mp", P73A, jp("rho", "by_subject_arm", ia, *paired, "maxpressure", "mean_difference")),
        ("A_dt", "S_kcf", P92, jp(*pairs, "p7_3a", "by_subject_arm", ipa, *paired, "fixedtime", "mean_difference")),
        ("A_dt", "S_1to1", P92, jp(*pairs, "p7_3a", "by_subject_arm", ipa, *paired, "maxpressure", "mean_difference")),
        ("B_dt", "B_ft", P73B, jp("rho", "by_subject_arm", 0, *paired, "fixedtime", "mean_difference")),
        ("B_dt", "B_mp", P73B, jp("rho", "by_subject_arm", 0, *paired, "maxpressure", "mean_difference")),
        ("B_dt", "S_kcf", P92, jp(*pairs, "p7_3b", "by_subject_arm", 0, *paired, "fixedtime", "mean_difference")),
        ("B_dt", "S_1to1", P92, jp(*pairs, "p7_3b", "by_subject_arm", 0, *paired, "maxpressure", "mean_difference")),
        ("D_dt", "D_ft", P81, el.qp("p4.row10.grid4x4.dt_minus_fixedtime.sumo", "final", "point")),
        ("D_dt", "D_mp", P73D, jp("rho", "registered_arm", *paired, "maxpressure", "mean_difference")),
        ("D_dt", "G_kcf", P92, jp(*pairs, "p7_3d", "rho", "registered_arm", *paired, "fixedtime", "mean_difference")),
        ("D_dt", "G_1to1", P92, jp(*pairs, "p7_3d", "rho", "registered_arm", *paired, "maxpressure",
                                  "mean_difference")),
    )
    for left, right, rel, ptr in checks:
        sc.check(f"SUMO: {a[left]} minus {a[right]}", [(a[left], 1), (a[right], -1)], rel, [(ptr, 1)])
    return a


# ------------------------------------------------------------------------------------------------------------------
# Tab. policy differences (round 2, B)
# ------------------------------------------------------------------------------------------------------------------

def build_policy_differences(el: Elements) -> dict:
    """Every method cell of Tab. results as the difference from the policy in per cent: the mean and the IQM, each with
    its 95 % final interval, straight from p8_1 part 1 at the register's percentage rounding (s1)."""
    obj, rows_reg = "appendix_tab_policy_differences", [31]
    body, cells = [], []
    blocks = [("hz1x1", "creation", "Single intersection"), ("grid4x4", "creation", "Grid 4$\\times$4"),
              ("hz4x4", "creation", "Hangzhou 4$\\times$4$^\\ddagger$, counted from the scheduled departure"),
              ("hz4x4", "entry", "Hangzhou 4$\\times$4$^\\ddagger$, counted from entry into the network")]
    for bi, (net, clock, title) in enumerate(blocks):
        if bi:
            body.append("\\midrule")
        body.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\[3pt]")
        for ds in NETWORKS[net]:
            lines = {"mean": [], "iqm": []}
            for m in METHODS:
                qid = f"p1.{net}.{ds}.{METHOD_KEYS[net][m]}.{clock}"
                cell: dict[str, Any] = {"network": net, "dataset": ds, "method": m, "clock": clock, "qid": qid}
                for stat, block in (("mean", "pct"), ("iqm", "iqm_pct")):
                    ids = {k: el.terms(obj, f"{obj}.{net}.{ds}.{METHOD_ID[m]}.{clock}.{stat}.{k}",
                                       [(P81, el.qp(qid, "final", block, *p), 1)], "s1", rows_reg)
                           for k, p in (("point", ("point",)), ("low", ("ci95", 0)), ("high", ("ci95", 1)))}
                    cell[stat] = ids
                    lines[stat].append(f"{tex(el.shown(ids['point']))} [{tex(el.shown(ids['low']))}, "
                                       f"{tex(el.shown(ids['high']))}]")
                cells.append(cell)
            body.append(f"\\quad {_row_label(el, net, ds)} & mean & " + " & ".join(lines["mean"]) + " \\\\")
            body.append("& IQM & " + " & ".join(lines["iqm"]) + " \\\\")
    text = ("Method minus Policy (Tab.~\\ref{tab:results}), in per cent of Policy's average travel time: mean and "
            f"interquartile mean (IQM), each with its {final_interval(el)}. {FOUR_BY_FOUR} $^\\ddagger$: added after "
            f"the results. {caption_n(el)}.")
    tex_out = _table_float("tab:policy-differences", with_placeholder(text), "@{}llcccc@{}", "3pt",
                           "Dataset & & DT & BC & \\%BC & IQL \\\\", body, size="\\scriptsize")
    return {"tex": tex_out, "cells": cells, "values": el.values_of(obj)}


# ------------------------------------------------------------------------------------------------------------------
# Tab. mixed dataset
# ------------------------------------------------------------------------------------------------------------------

def build_mixed(el: Elements, sc: SelfCheck) -> dict:
    obj, rows_reg = "appendix_tab_mixed_dataset", [1, 31]
    body = []
    for name, ds, words in (("mappo_long", "mappo1000", "design.mappo_long"),
                            ("mappo_short", "mappo500", "design.mappo_short")):
        qid = f"p1.hz1x1.{ds}.dt.creation"
        lvl = el.terms(obj, f"{obj}.behaviour.{name}", [(P81, el.qp(qid, "working", "controller_level"), 1)], "f1",
                       rows_reg)
        entry = sc.mean_of(obj, f"{obj}.behaviour.{name}.entry", part1_arms(el, sc, "hz1x1", ds, "policy"), "att_ours",
                           "f1", rows_reg)
        body.append(f"\\quad MAPPO after {el.shown(words)} episodes (behaviour policy) & {el.shown(lvl)} & "
                    f"{el.shown(entry)} & & \\\\")
    levels = el.store.at(P91M, "/levels")
    for method, key in (("DT", "dt"), ("BC", "bc"), ("%BC", "bc_top10"), ("IQL", "iql")):
        qid = f"p3.overlap.hz1x1.mix_m1000_m500.{key}.creation"
        q = el.q(qid)
        att = el.terms(obj, f"{obj}.{METHOD_ID[method]}.att", [(P81, el.qp(qid, "working", "controller_level"), 1),
                                                              (P81, el.qp(qid, "final", "point"), 1)], "f1", rows_reg)
        if not _same_arm(el, levels[key]["att_engine"], qid):
            raise ValueError(f"p9_1_mixture.json levels.{key} is not the arm of {qid}")
        entry = el.terms(obj, f"{obj}.{METHOD_ID[method]}.entry", [(P91M, jp("levels", key, "att_ours"), 1)], "f1",
                         rows_reg)
        diff = {k: el.terms(obj, f"{obj}.{METHOD_ID[method]}.difference.{k}", [(P81, el.qp(qid, *p), 1)], "s2", rows_reg)
                for k, p in (("point", ("final", "point")), ("low", ("final", "ci95", 0)),
                             ("high", ("final", "ci95", 1)))}
        pct = {k: el.terms(obj, f"{obj}.{METHOD_ID[method]}.pct.{k}", [(P81, el.qp(qid, *p), 1)], "s1", rows_reg)
               for k, p in (("point", ("final", "pct", "point")), ("low", ("final", "pct", "ci95", 0)),
                            ("high", ("final", "pct", "ci95", 1)))}
        dag = "$^\\dagger$" if float(q["final"]["ci95"][1]) < 0 else ""
        body.append(f"\\quad {tex(method)} & {el.shown(att)}{dag} & {el.shown(entry)} & "
                    f"{tex(el.shown(diff['point']))} [{tex(el.shown(diff['low']))}, {tex(el.shown(diff['high']))}] & "
                    f"{tex(el.shown(pct['point']))} [{tex(el.shown(pct['low']))}, {tex(el.shown(pct['high']))}] \\\\")
    # Round 3 (B.7): the dagger's legend stands only where the table shows a dagger.
    legend = "; $^\\dagger$: faster (Tab.~\\ref{tab:results})" if any("\\dagger" in line for line in body) else ""
    text = (f"Mixed dataset, single intersection (half MAPPO after {el.shown('design.mappo_long')} episodes, half "
            f"after {el.shown('design.mappo_short')}): average travel time (s) from the scheduled departure and from "
            f"entry into the network; difference from MAPPO after {el.shown('design.mappo_long')} episodes (s, \\%), "
            f"{final_interval(el, plural=True)}{legend}. {caption_n(el)}.")
    return {"tex": _table_float("tab:mixed", with_placeholder(text), "@{}lcccc@{}", "4.2pt",
                                "& Scheduled departure & Entry & Difference (s) & Difference (\\%) \\\\", body),
            "values": el.values_of(obj)}


# ------------------------------------------------------------------------------------------------------------------
# the main tables counted from entry into the network
# ------------------------------------------------------------------------------------------------------------------

def _hz4x4_cell(el: Elements, key: str, ds: str) -> str | None:
    cells = el.store.at(P93, "/cells")
    name = f"p9_3:{key}@{ds}"
    return name if name in cells else None


def build_results_entry(el: Elements, gaps: Gaps, sc: SelfCheck) -> dict:
    obj = "appendix_tab_results_entry"
    body, current = [], None
    statements = el.store.at(P52S, "/cells")
    for net, datasets in NETWORKS.items():
        for ds in datasets:
            if net != current:
                if current is not None:
                    body.append("\\midrule")
                title = {"hz1x1": "Single intersection", "grid4x4": "Grid 4$\\times$4",
                         "hz4x4": "Hangzhou 4$\\times$4$^\\ddagger$"}[net]
                body.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\[3pt]")
                current = net
            cells = []
            for col in ("policy",) + METHODS:
                cells.append(_entry_cell(el, gaps, sc, obj, statements, net, ds, col))
            body.append(f"\\quad {_row_label(el, net, ds)} & " + " & ".join(cells) + " \\\\")
    text = (f"Tab.~\\ref{{tab:results}} counted from entry into the network: average travel time (s), in brackets "
            f"vehicles never entered per episode (mean of episodes). {FOUR_BY_FOUR} $^\\ddagger$: added after the "
            f"results. {caption_n(el)}.")
    return {"tex": _table_float("tab:results-entry", with_placeholder(text), "@{}lccccc@{}", "4.2pt",
                                "Dataset & Policy & DT & BC & \\%BC & IQL \\\\", body),
            "values": el.values_of(obj)}


def _entry_cell(el: Elements, gaps: Gaps, sc: SelfCheck, obj: str, statements: dict, net: str, ds: str,
                col: str) -> str:
    cid = f"{obj}.{net}.{ds}.{METHOD_ID.get(col, col)}"
    # The rows whose Evidence column names the record: p8_1 and p9_3_hz4x4.json in rows 18 and 23 (Hangzhou 4x4),
    # p5_2_statements.json in row 16 (Grid 4x4), the three p9_1 records in row 5; the register states none of these
    # entry values itself.
    rows_reg = [18, 23] if net == "hz4x4" else [16]
    if net == "hz4x4":
        key = METHOD_KEYS[net][col] if col != "policy" else None
        qid = f"p1.{net}.{ds}.{METHOD_KEYS[net]['DT' if col == 'policy' else col]}.entry"
        terms = [(P81, el.qp(qid, "working", "controller_level"), 1)]
        if col != "policy":
            terms.append((P81, el.qp(qid, "final", "point"), 1))
        att = el.terms(obj, cid + ".att", terms, "f1", rows_reg)
        cell_name = _hz4x4_cell(el, key, ds) if key else _hz4x4_cell(el, "behaviour", ds)
        if cell_name is None:
            gaps.add(obj, f"{net} {ds} {col}: vehicles never entered", "no stored cell in p9_3_hz4x4.json")
            return f"{el.shown(att)} ({GAP})"
        ne = el.terms(obj, cid + ".never_entered", [(P93, jp("cells", cell_name, "companions", "never_entered_mean"),
                                                     1)], "f1", rows_reg)
        return f"{el.shown(att)} ({el.shown(ne)})"
    if net == "grid4x4":
        key = {"policy": "behaviour", "DT": "dt_nomix"}.get(col)
        name = None
        if key is not None:
            name = (f"p5_1:{key}@grid4x4_mappo1000" if ds == "mappo1000" else f"p5_2:{key}@{ds}")
        qid = f"p1.{net}.{ds}.{METHOD_KEYS[net]['DT']}.creation"
        if name and name in statements:
            stored = statements[name]["att_engine"]["mean"]
            expected = (float(el.q(qid)["working"]["controller_level"]) if col == "policy" else None)
            same = (abs(float(stored) - expected) < 1e-6) if expected is not None else _same_arm(el, stored, qid)
            if same:
                att = el.terms(obj, cid + ".att", [(P52S, jp("cells", name, "att_ours", "mean"), 1)], "f1", rows_reg)
                ne = el.terms(obj, cid + ".never_entered",
                              [(P52S, jp("cells", name, "companions", "never_entered_mean"), 1)], "f1", rows_reg)
                return f"{el.shown(att)} ({el.shown(ne)})"
    # Round 2 (C): the plain mean of the arm's rows, after the arm's self-check.
    aid = part1_arms(el, sc, net, ds, col)
    att = sc.mean_of(obj, cid + ".att", aid, "att_ours", "f1", [5])
    ne = sc.mean_of(obj, cid + ".never_entered", aid, "never_entered", "f1", [5])
    return f"{el.shown(att)} ({el.shown(ne)})"


# ------------------------------------------------------------------------------------------------------------------
# Tab. transfer counted from entry into the network (the entry twin of SUMO's travel time)
# ------------------------------------------------------------------------------------------------------------------

def build_transfer_entry(el: Elements, sc: SelfCheck) -> dict:
    obj = "appendix_tab_transfer_entry"
    arms = sumo_arms(el, sc)
    a_idx = _row_index(el.store.at(P73A, "/rho/by_subject_arm"), "mappo1000", "b_mean_k100")
    pa_idx = _row_index(el.store.at(P92, "/pairs/mp1to1_ftkcf/p7_3a/by_subject_arm"), "mappo1000", "b_mean_k100")
    subjects = (("Single intersection, DT transferred zero-shot", P73A, ("rho", "by_subject_arm", a_idx),
                 ("pairs", "mp1to1_ftkcf", "p7_3a", "by_subject_arm", pa_idx), [9, 30], "A", "S", [9]),
                ("Single intersection, DT trained in SUMO", P73B, ("rho", "by_subject_arm", 0),
                 ("pairs", "mp1to1_ftkcf", "p7_3b", "by_subject_arm", 0), [30], "B", "S", [30]),
                ("Grid 4$\\times$4, DT transferred zero-shot", P73D, ("rho", "registered_arm"),
                 ("pairs", "mp1to1_ftkcf", "p7_3d", "rho", "registered_arm"), [10, 14], "D", "G", [10]))
    body = []
    for si, (label, rel, base, pbase, rows_reg, own, per_lane, rows_never) in enumerate(subjects):
        if si:
            body.append("\\midrule")
        body.append(f"\\multicolumn{{3}}{{@{{}}l}}{{\\textit{{{label}}}}} \\\\[3pt]")
        for comp, lab in (("fixedtime", "DT $-$ fixed-time plan (s)"), ("maxpressure", "DT $-$ MaxPressure controller (s)"),
                          ("rho", "normalised score $\\rho$")):
            cells = []
            for pair, (f, b) in (("registered", (rel, base)), ("mp1to1_ftkcf", (P92, pbase))):
                if comp == "rho":
                    keys = (("point", ("att_env", "mean")), ("low", ("att_env", "ci95_low")),
                            ("high", ("att_env", "ci95_high")))
                    code = "f3"
                else:
                    keys = (("point", ("paired_att", "att_env", comp, "mean_difference")),
                            ("low", ("paired_att", "att_env", comp, "ci95_low")),
                            ("high", ("paired_att", "att_env", comp, "ci95_high")))
                    code = "s1"
                ids = {k: el.terms(obj, f"{obj}.{si}.{comp}.{pair}.{k}", [(f, jp(*b, *p), 1)], code, rows_reg)
                       for k, p in keys}
                cells.append(f"{tex(el.shown(ids['point']))} [{tex(el.shown(ids['low']))}, "
                             f"{tex(el.shown(ids['high']))}]")
            body.append(f"\\quad {lab} & " + " & ".join(cells) + " \\\\")
        # Round 2 (C): the vehicles that never entered per episode, the plain mean of each arm's rows; the DT is the
        # same under both pairs, each pair has its own reference controllers.
        dt = sc.mean_of(obj, f"{obj}.{si}.never_entered.dt", arms[f"{own}_dt"], "n_never_entered", "f2", rows_never)
        ft = sc.mean_of(obj, f"{obj}.{si}.never_entered.fixedtime.registered", arms[f"{own}_ft"], "n_never_entered",
                        "f1", rows_never)
        mp = sc.mean_of(obj, f"{obj}.{si}.never_entered.maxpressure.registered", arms[f"{own}_mp"],
                        "n_never_entered", "f1", rows_never)
        kcf = sc.mean_of(obj, f"{obj}.{si}.never_entered.fixedtime.mp1to1_ftkcf", arms[f"{per_lane}_kcf"],
                         "n_never_entered", "f1", rows_never)
        one = sc.mean_of(obj, f"{obj}.{si}.never_entered.maxpressure.mp1to1_ftkcf", arms[f"{per_lane}_1to1"],
                         "n_never_entered", "f1", rows_never)
        body.append(f"\\quad Never entered per episode: DT & {el.shown(dt)} & {el.shown(dt)} \\\\")
        body.append(f"\\quad Never entered per episode: fixed-time plan & {el.shown(ft)} & {el.shown(kcf)} \\\\")
        body.append(f"\\quad Never entered per episode: MaxPressure controller & {el.shown(mp)} & {el.shown(one)} \\\\")
    text = (f"Tab.~\\ref{{tab:transfer}} with the travel time in SUMO counted from entry into the network, and the "
            f"vehicles that never entered per episode (means of the episodes), with intervals ({registered_rule(el)}). "
            f"$^\\ddagger$: added after the results. {caption_n(el)}.")
    return {"tex": _table_float("tab:transfer-entry", with_placeholder(text), "@{}lcc@{}", "5pt",
                                "& Registered pair & Per-lane MaxPressure, tuned cycle$^\\ddagger$ \\\\", body),
            "values": el.values_of(obj)}


# ------------------------------------------------------------------------------------------------------------------
# Tab. IQL targets (row 21), Tab. demand shift (row 24), Tab. cost (row 25), the kept intersections (row 17)
# ------------------------------------------------------------------------------------------------------------------

IQLT_TIERS = ("random_fresh", "fixedtime", "maxpressure", "mappo500", "mappo1000", "mix_m1000_m500")


def build_iql_targets(el: Elements, gaps: Gaps) -> dict:
    obj, rows_reg = "appendix_tab_iql_targets", [21]
    body = []
    for tier in IQLT_TIERS:
        base = ("v2_8", "iql_t_minus_iql", "hz1x1", tier)
        ids = {k: el.terms(obj, f"{obj}.{tier}.{k}", [(RC, jp(*base, i), 1)], code, rows_reg)
               for k, i, code in (("point", 0, "s2"), ("low", 1, "s2"), ("high", 2, "s2"), ("pct", 3, "s1"))}
        label = {"random_fresh": "random$^\\ddagger$", "fixedtime": "fixed-time plan",
                 "maxpressure": "MaxPressure controller",
                 "mappo500": f"MAPPO after {el.shown('design.mappo_short')} episodes",
                 "mappo1000": f"MAPPO after {el.shown('design.mappo_long')} episodes",
                 "mix_m1000_m500": "the mixed dataset"}[tier]
        body.append(f"\\quad {label} & {tex(el.shown(ids['point']))} [{tex(el.shown(ids['low']))}, "
                    f"{tex(el.shown(ids['high']))}] & {tex(el.shown(ids['pct']))} \\\\")
    body.append("\\midrule")
    body.append(f"\\multicolumn{{3}}{{@{{}}l}}{{D4RL calibration (halfcheetah-medium-expert-v2): {GAP}}} \\\\")
    gaps.add(obj, "the D4RL calibration", "a marked gap by the brief")
    text = ("IQL without target dropout minus IQL on each dataset of the single intersection: average travel time, "
            f"difference in seconds, with its interval ({registered_rule(el)}), and in per cent. $^\\ddagger$: added "
            "after the results. "
            "DRAFT: the D4RL calibration is a gap.")
    return {"tex": _table_float("tab:iql-targets", with_placeholder(text), "@{}lcc@{}", "6pt",
                                "Dataset & Difference (s) & Difference (\\%) \\\\", body), "values": el.values_of(obj)}


def build_demand_shift(el: Elements) -> dict:
    obj, rows_reg = "appendix_tab_demand_shift", [24]
    files = el.store.at(P92D, "/files")
    base_rc = ("v2_8", "demand_shift_best_tier", "files")
    body = []
    methods = (("DT", "dt"), ("BC", "bc"), ("%BC", "bc_top10"), ("IQL", "iql"), ("IQL without target dropout", "iql_t"))
    for fi, fname in enumerate(files):
        if fi:
            body.append("\\midrule")
        veh = el.terms(obj, f"{obj}.{fname}.vehicles",
                       [(P92D, jp("audit", "record", "files", fname, "checks", "vehicles", "n_vehicles"), 1)], "i",
                       rows_reg)
        body.append(f"\\multicolumn{{3}}{{@{{}}l}}{{\\textit{{Demand file {fname}, {el.shown(veh)} vehicles}}}} \\\\[3pt]")
        for label, key in methods:
            cells = []
            for anchor in ("minus_maxpressure", "minus_fixed_time"):
                ptr = (*base_rc, fname, "att_engine", "contrasts", key, anchor)
                ids = {k: el.terms(obj, f"{obj}.{fname}.{key}.{anchor}.{k}", [(RC, jp(*ptr, i), 1)], "s2", rows_reg)
                       for k, i in (("point", 0), ("low", 1), ("high", 2))}
                cells.append(f"{tex(el.shown(ids['point']))} [{tex(el.shown(ids['low']))}, "
                             f"{tex(el.shown(ids['high']))}]")
            body.append(f"\\quad {tex(label)} & " + " & ".join(cells) + " \\\\")
    text = ("Demand shift, single intersection: the methods trained on the MAPPO dataset after "
            f"{el.shown('design.mappo_long')} episodes, run without retraining on other intersections' recorded "
            "demand (one block per file); each minus the MaxPressure controller and minus the fixed-time plan: "
            f"average travel time (s), with intervals ({registered_rule(el)}).")
    return {"tex": _table_float("tab:demand-shift", with_placeholder(text), "@{}lcc@{}", "6pt",
                                "Method & Method $-$ MaxPressure controller (s) & Method $-$ fixed-time plan (s) \\\\",
                                body),
            "values": el.values_of(obj)}


def build_cost(el: Elements, gaps: Gaps) -> dict:
    obj, rows_reg = "appendix_tab_cost", [25]
    rows = el.store.at(P82, "/rows")
    body = []
    for row_id, label in (("hz1x1.dt_k20", "Single intersection, DT"), ("hz1x1.bc", "Single intersection, BC"),
                          ("hz1x1.maxpressure", "Single intersection, MaxPressure controller"),
                          ("grid4x4.dt_nomix", "Grid 4$\\times$4, DT"), ("grid4x4.bc", "Grid 4$\\times$4, BC"),
                          ("grid4x4.maxpressure", "Grid 4$\\times$4, MaxPressure controller")):
        hits = [i for i, r in enumerate(rows) if r.get("id") == row_id]
        if len(hits) != 1:
            gaps.add(obj, row_id, "no such row in p8_2_compute.json")
            body.append(f"\\quad {label} & {GAP} & {GAP} \\\\")
            continue
        i = hits[0]
        params_ptr = jp("rows", i, "parameters", "deployed", "value")
        try:
            value = el.store.at(P82, params_ptr)
            params = tex(el.shown(el.terms(obj, f"{obj}.{row_id}.parameters", [(P82, params_ptr, 1)], "i", rows_reg))) \
                if value is not None else "--"
        except (KeyError, TypeError):
            params = "--"
        lat = el.terms(obj, f"{obj}.{row_id}.latency", [(P82, jp("rows", i, "inference", "cpu", "median_ms", "value"),
                                                        1)], "f3", rows_reg)
        body.append(f"\\quad {label} & {params} & {el.shown(lat)} \\\\")
    text = ("Cost: parameters of the deployed model and the median time per decision on the CPU (ms); on Grid "
            "4$\\times$4 per decision of the whole network. One laptop; not a benchmark.")
    return {"tex": _table_float("tab:cost", with_placeholder(text), "@{}lcc@{}", "6pt",
                                "& Parameters & Median ms per decision \\\\", body), "values": el.values_of(obj)}


def kept_intersections_tex(gaps: Gaps) -> str:
    gaps.add("appendix_list_kept_intersections", "the intersections the global %BC filter kept",
             "only docs/returns/P5.1-gate2.md holds them ('not recomputed', row 17); no committed record")
    return ("% M4 generated (m4-objects/1.0) by manuscript/objects/make_objects.py; do not edit by hand.\n"
            "\\paragraph{The intersections the global \\%BC filter kept.} "
            "DRAFT: \\textit{gap}: no committed record holds the list.\n")


def build_appendix(el: Elements) -> tuple[dict[str, str], dict]:
    gaps = Gaps()
    sc = SelfCheck(el)
    out = {"appendix_tab_policy_differences": build_policy_differences(el),
           "appendix_tab_mixed_dataset": build_mixed(el, sc),
           "appendix_tab_results_entry": build_results_entry(el, gaps, sc),
           "appendix_tab_transfer_entry": build_transfer_entry(el, sc),
           "appendix_tab_iql_targets": build_iql_targets(el, gaps),
           "appendix_tab_demand_shift": build_demand_shift(el),
           "appendix_tab_cost": build_cost(el, gaps)}
    tex_out = {name: block["tex"] for name, block in out.items()}
    tex_out["appendix_list_kept_intersections"] = kept_intersections_tex(gaps)
    data: dict[str, Any] = {name: {"format_version": FORMAT_VERSION, "object": name, "values": block["values"]}
                            for name, block in out.items()}
    data["appendix_tab_policy_differences"]["cells"] = out["appendix_tab_policy_differences"]["cells"]
    data["appendix_self_check"] = sc.document()
    data["appendix_gaps"] = {"format_version": FORMAT_VERSION, "object": "the gaps of the appendix drafts",
                             "gaps": gaps.rows, "values": []}
    return tex_out, data
