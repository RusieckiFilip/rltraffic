"""M4 appendix drafts (outside the measurement): the mixed dataset, the main tables counted from entry into the network,
the IQL targets, the demand shift, the cost, and the intersections the global %BC filter kept.

Format version: ``m4-objects/1.0``. Imports only the standard library and numpy (through ``m4_data``).

Alignment convention: as ``m4_data``. A cell whose number no committed record stores (as a value, not as per-episode
rows that would need a new reduction) is a *gap*: it is drawn as "gap" and listed in ``data/appendix_gaps.json``. A
stored summary is used for an arm only when its scheduled-departure mean equals that arm's value in
``p8_1_final_statistic.json`` (level + final point) within 1e-6 s, which shows that it is the same arm.
"""

from __future__ import annotations

from typing import Any

from m4_data import (CONCLUSION, FORMAT_VERSION, METHOD_ID, METHOD_KEYS, METHODS, NETWORKS, P52S, P73A, P73B, P81,
                     P92, RC, Elements, _row_index, _row_label, _table_float, caption_final, caption_n, jp, tex)

P93 = "docs/data/p9_3_hz4x4.json"
P91M = "docs/data/p9_1_mixture.json"
P91T = "docs/data/p9_1_iql_targets.json"
P92D = "docs/data/p9_2_demand_shift.json"
P82 = "docs/data/p8_2_compute.json"
GAP = "\\textit{gap}"


class Gaps:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, obj: str, cell: str, why: str) -> None:
        self.rows.append({"object": obj, "cell": cell, "why": why})


def _same_arm(el: Elements, stored: float, qid: str) -> bool:
    q = el.q(qid)
    return abs(float(stored) - (float(q["working"]["controller_level"]) + float(q["final"]["point"]))) < 1e-6


# ------------------------------------------------------------------------------------------------------------------
# Tab. mixed dataset
# ------------------------------------------------------------------------------------------------------------------

def build_mixed(el: Elements, gaps: Gaps) -> dict:
    obj, rows_reg = "appendix_tab_mixed_dataset", [1, 31]
    body = []
    lvl_long = el.terms(obj, f"{obj}.behaviour.mappo_long", [(P81, el.qp("p1.hz1x1.mappo1000.dt.creation", "working",
                                                                        "controller_level"), 1)], "f1", rows_reg)
    lvl_short = el.terms(obj, f"{obj}.behaviour.mappo_short", [(P81, el.qp("p1.hz1x1.mappo500.dt.creation", "working",
                                                                          "controller_level"), 1)], "f1", rows_reg)
    body.append(f"\\quad MAPPO after {el.shown('design.mappo_long')} episodes (behaviour policy) & "
                f"{el.shown(lvl_long)} & {GAP} & & \\\\")
    body.append(f"\\quad MAPPO after {el.shown('design.mappo_short')} episodes (behaviour policy) & "
                f"{el.shown(lvl_short)} & {GAP} & & \\\\")
    gaps.add(obj, "behaviour policies, counted from entry into the network",
             "no committed record stores these two means; only per-episode rows")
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
    caption = (
        "\\textbf{DRAFT (appendix).} The mixed dataset on the single intersection: half of its episodes from MAPPO "
        f"after {el.shown('design.mappo_long')} episodes and half from MAPPO after {el.shown('design.mappo_short')}. "
        "Average travel time (s) counted from the scheduled departure and from entry into the network (the latter "
        "over the draws, as stored), and each method's difference from the better behaviour policy, MAPPO after "
        f"{el.shown('design.mappo_long')} episodes, in seconds and in per cent. {caption_final(el)}; {caption_n(el)}. "
        "$^\\dagger$ as in Tab.~results. \\textit{gap}: no committed record stores the number. " + CONCLUSION)
    return {"tex": _table_float("tab:mixed", caption, "@{}lcccc@{}", "4.2pt",
                                "& Scheduled departure & Entry & Difference (s) & Difference (\\%) \\\\", body),
            "values": el.values_of(obj)}


# ------------------------------------------------------------------------------------------------------------------
# the main tables counted from entry into the network
# ------------------------------------------------------------------------------------------------------------------

def _hz4x4_cell(el: Elements, key: str, ds: str) -> str | None:
    cells = el.store.at(P93, "/cells")
    name = f"p9_3:{key}@{ds}"
    return name if name in cells else None


def build_results_entry(el: Elements, gaps: Gaps) -> dict:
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
                cells.append(_entry_cell(el, gaps, obj, statements, net, ds, col))
            body.append(f"\\quad {_row_label(el, net, ds)} & " + " & ".join(cells) + " \\\\")
    caption = (
        "\\textbf{DRAFT (appendix).} Tab.~results counted from entry into the network: average travel time (s) and, "
        "in brackets, the vehicles that never entered the network per episode (the mean over the episodes), where a "
        "committed record stores them. On Hangzhou 4$\\times$4 the values are the final statistic's (as in "
        "Tab.~results); on the single intersection and Grid 4$\\times$4 no final interval exists in this definition, "
        "so the values come from the records the register names, without daggers and without bold. "
        f"{caption_n(el)}. \\textit{{gap}}: no committed record stores the number (only per-episode rows, whose mean "
        "would be a new reduction). " + CONCLUSION)
    return {"tex": _table_float("tab:results-entry", caption, "@{}lccccc@{}", "4.2pt",
                                "Dataset & Policy & DT & BC & \\%BC & IQL \\\\", body),
            "values": el.values_of(obj)}


def _entry_cell(el: Elements, gaps: Gaps, obj: str, statements: dict, net: str, ds: str, col: str) -> str:
    cid = f"{obj}.{net}.{ds}.{METHOD_ID.get(col, col)}"
    # The rows whose Evidence column names the record: p8_1 and p9_3_hz4x4.json in rows 18 and 23 (Hangzhou 4x4),
    # p5_2_statements.json in row 16 (Grid 4x4); the register states none of these entry values itself.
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
        gaps.add(obj, f"{net} {ds} {col}", "no stored summary of this arm in the entry definition")
        return GAP
    gaps.add(obj, f"{net} {ds} {col}", "no stored summary of this arm in the entry definition")
    return GAP


# ------------------------------------------------------------------------------------------------------------------
# Tab. transfer counted from entry into the network (the entry twin of SUMO's travel time)
# ------------------------------------------------------------------------------------------------------------------

def build_transfer_entry(el: Elements, gaps: Gaps) -> dict:
    obj = "appendix_tab_transfer_entry"
    a_idx = _row_index(el.store.at(P73A, "/rho/by_subject_arm"), "mappo1000", "b_mean_k100")
    pa_idx = _row_index(el.store.at(P92, "/pairs/mp1to1_ftkcf/p7_3a/by_subject_arm"), "mappo1000", "b_mean_k100")
    subjects = (("Single intersection, DT transferred zero-shot", P73A, ("rho", "by_subject_arm", a_idx),
                 ("pairs", "mp1to1_ftkcf", "p7_3a", "by_subject_arm", pa_idx), [9, 30]),
                ("Single intersection, DT trained in SUMO", P73B, ("rho", "by_subject_arm", 0),
                 ("pairs", "mp1to1_ftkcf", "p7_3b", "by_subject_arm", 0), [30]),
                ("Grid 4$\\times$4, DT transferred zero-shot", "docs/data/p7_3d_grid4x4.json", ("rho", "registered_arm"),
                 ("pairs", "mp1to1_ftkcf", "p7_3d", "rho", "registered_arm"), [10, 14]))
    body = []
    for si, (label, rel, base, pbase, rows_reg) in enumerate(subjects):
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
    caption = (
        "\\textbf{DRAFT (appendix).} Tab.~transfer with SUMO's travel time counted from entry into the network (the "
        "twin of the definition in the main table). Intervals over the "
        f"{el.shown('design.unseen_flows')} traffic flows with the {el.shown('design.seeds')} trained models held "
        "fixed (no final statistic exists in this definition). Vehicles that never entered: not shown; the records "
        "store them per cell only (gap). " + CONCLUSION)
    gaps.add(obj, "vehicles never entered, per subject and anchor", "stored per cell (seed and draw) only")
    return {"tex": _table_float("tab:transfer-entry", caption, "@{}lcc@{}", "5pt",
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
    caption = (
        "\\textbf{DRAFT (appendix).} IQL without target dropout minus the registered IQL on each of the single "
        "intersection's datasets of the main text: average travel time counted from the scheduled departure, "
        f"difference in seconds with its interval over the traffic flows ({el.shown('design.seeds')} trained models "
        "held fixed) and in per cent. The D4RL calibration is a gap in this draft. " + CONCLUSION)
    return {"tex": _table_float("tab:iql-targets", caption, "@{}lcc@{}", "6pt",
                                "Dataset & Difference (s) & Difference (\\%) \\\\", body), "values": el.values_of(obj)}


def build_demand_shift(el: Elements, gaps: Gaps) -> dict:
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
    caption = (
        "\\textbf{DRAFT (appendix).} Demand shift on the single intersection: the offline methods trained on the "
        f"MAPPO dataset after {el.shown('design.mappo_long')} episodes, run without retraining on the recorded "
        "demand of other intersections (one block per demand file); each method minus the MaxPressure controller and "
        "minus the fixed-time "
        "plan (s), average travel time counted from the scheduled departure, with intervals over the traffic flows "
        f"({el.shown('design.seeds')} trained models held fixed). " + CONCLUSION)
    return {"tex": _table_float("tab:demand-shift", caption, "@{}lcc@{}", "6pt",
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
    caption = (
        "\\textbf{DRAFT (appendix).} Cost: parameters of the deployed model and the median time per decision on the "
        "CPU (ms); on Grid 4$\\times$4 per decision of the whole network. One laptop; not a benchmark. "
        + CONCLUSION)
    return {"tex": _table_float("tab:cost", caption, "@{}lcc@{}", "6pt", "& Parameters & Median ms per decision \\\\",
                                body), "values": el.values_of(obj)}


def kept_intersections_tex(gaps: Gaps) -> str:
    gaps.add("appendix_list_kept_intersections", "the intersections the global %BC filter kept",
             "only docs/returns/P5.1-gate2.md holds them ('not recomputed', row 17); no committed record")
    return ("% M4 generated (m4-objects/1.0) by manuscript/objects/make_objects.py; do not edit by hand.\n"
            "\\paragraph{DRAFT (appendix): the intersections the global \\%BC filter kept (register row 17).} "
            "\\textit{gap}: no committed record holds the list; it stands only in a return packet and was not "
            "recomputed. " + CONCLUSION + "\n")


def build_appendix(el: Elements) -> tuple[dict[str, str], dict]:
    gaps = Gaps()
    out = {"appendix_tab_mixed_dataset": build_mixed(el, gaps),
           "appendix_tab_results_entry": build_results_entry(el, gaps),
           "appendix_tab_transfer_entry": build_transfer_entry(el, gaps),
           "appendix_tab_iql_targets": build_iql_targets(el, gaps),
           "appendix_tab_demand_shift": build_demand_shift(el, gaps),
           "appendix_tab_cost": build_cost(el, gaps)}
    tex_out = {name: block["tex"] for name, block in out.items()}
    tex_out["appendix_list_kept_intersections"] = kept_intersections_tex(gaps)
    data: dict[str, Any] = {name: {"format_version": FORMAT_VERSION, "object": name, "values": block["values"]}
                            for name, block in out.items()}
    data["appendix_gaps"] = {"format_version": FORMAT_VERSION, "object": "the gaps of the appendix drafts",
                             "gaps": gaps.rows, "values": []}
    return tex_out, data
