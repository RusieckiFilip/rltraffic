"""M4 numbers: one LaTeX macro per evidence number of the skeleton's 4.0-4.4e, each from a committed record by a rule.

Format version: ``m4-objects/1.0``. Imports only the standard library and numpy (through ``m4_data``).

Alignment convention: a macro keeps the record's sign and orientation (a difference ``A - B`` stays ``A - B``; a
percentage is ``100 (method - behaviour policy) / behaviour policy``, negative when the method was faster). A number
that the skeleton states as a gain or a lead, and that no record holds with that sign, gets no macro: reversing a
sign is allowed only for K = 20 minus K = 1 (the brief). Every such number is listed in ``NO_MACRO`` with the reason,
and the report hands the list to the paper master.

Macro names are letters only (LaTeX). Each macro's value is its element's shown string, with the minus and plus
signs in math mode.
"""

from __future__ import annotations

from typing import Any

from m4_data import (A3_QUOTE, MINUS, P73A, P73B, P73C, P73D, P81, PREREG, RC, Elements, _draws, _quote_number, jp)

P46 = "docs/data/p4_6_declaration.json"
P44 = "docs/data/p4_4_baselines.json"
P82 = "docs/data/p8_2_compute.json"
P91B = "docs/data/p9_1_budget.json"
P91E = "docs/data/p9_1_exposure_parity.json"
P94 = "docs/data/p9_4_zero_shot.json"
P52F = "docs/data/p5_2_spatial_footprint.json"

PCT = ("final", "pct")


def _q(qid: str, *path: Any) -> tuple:
    return ("q", qid, path)


def _p(rel: str, *parts: Any) -> tuple:
    return ("ptr", rel, parts)


def _triple(name: str, qid: str, base: tuple, codes: tuple[str, str, str], rows: list) -> list:
    return [(name, rows, codes[0], _q(qid, *base, "point")),
            (name + "Low", rows, codes[1], _q(qid, *base, "ci95", 0)),
            (name + "High", rows, codes[2], _q(qid, *base, "ci95", 1))]


def _triple_ptr(name: str, rel: str, base: tuple, keys: tuple, codes: tuple[str, str, str], rows: list) -> list:
    return [(name + suffix, rows, code, _p(rel, *base, key)) for suffix, key, code in
            zip(("", "Low", "High"), keys, codes)]


# (macro name, register rows, format code, source)
SPEC: list[tuple] = [
    # 4.0 and the dataset names
    ("UnseenFlows", [], "i", ("draws",)),
    ("SeedsWord", [], "w", _p(P81, "method", "seed_slots")),
    ("MappoEpisodesShort", [], "i", ("quote", 0)),
    ("MappoEpisodesLong", [], "i", ("quote", 1)),
    ("DatasetsOnePolicy", [5], "i", ("count_one_policy",)),
    # 4.1a
    *_triple("DTMaxSlowerPct", "p1.hz4x4.maxpressure.dt_nomix.creation", PCT, ("s1", "f1", "f1"), [5]),
    *_triple("DTGridMappoPct", "p1.grid4x4.mappo1000.dt_nomix.creation", PCT, ("s1", "s1", "s1"), [31]),
    *_triple("BCGridMaxPressurePct", "p1.grid4x4.maxpressure.bc_m.creation", PCT, ("s1", "s1", "s1"), [31]),
    ("DTSingleMappoFiveHundredPctLow", [31], "s1", _q("p1.hz1x1.mappo500.dt.creation", *PCT, "ci95", 0)),
    *_triple("SpatialGridMappoPct", "p3.dt_spatial.grid4x4.mappo1000.creation", PCT, ("s1", "f1", "f1"), [6]),
    # 4.1b
    *_triple("BCHangzhouFixedPct", "p1.hz4x4.fixedtime.bc_m.creation", PCT, ("s1", "f1", "f1"), [31]),
    ("IQLSingleMappoThousandPct", [31], "s1", _q("p1.hz1x1.mappo1000.iql.creation", *PCT, "point")),
    ("IQLSingleMaxPressurePct", [31], "s1", _q("p1.hz1x1.maxpressure.iql.creation", *PCT, "point")),
    *_triple("IQLMixedPct", "p3.overlap.hz1x1.mix_m1000_m500.iql.creation", PCT, ("s1", "s1", "s1"), [31]),
    # 4.1c
    ("ReplaySingle", [7], "i", _p(RC, "fixed_time_replay", "hz1x1", "dt", 0)),
    ("ReplaySingleOf", [7], "i", _p(RC, "fixed_time_replay", "hz1x1", "dt", 1)),
    ("ReplayGrid", [7], "i", _p(RC, "fixed_time_replay", "grid4x4", "dt", 0)),
    ("ReplayGridOf", [7], "i", _p(RC, "fixed_time_replay", "grid4x4", "dt", 1)),
    ("ReplayHangzhou", [7], "i", _p(RC, "fixed_time_replay", "hz4x4", "dt_nomix", 0)),
    ("ReplayHangzhouOf", [7], "i", _p(RC, "fixed_time_replay", "hz4x4", "dt_nomix", 1)),
    # 4.1d
    *_triple("IQLSingleRandomPct", "p1.hz1x1.random_fresh.iql.creation", PCT, ("s1", "s1", "s1"), [20]),
    *_triple("DTSingleRandomPct", "p1.hz1x1.random_fresh.dt.creation", PCT, ("s1", "s1", "s1"), [20]),
    ("DTGridRandomPct", [31], "s1", _q("p1.grid4x4.random_fresh.dt_nomix.creation", *PCT, "point")),
    # 4.2a
    *_triple_ptr("DTMinusPBCGridRandom", RC, ("grid4x4", "random_fresh", "dt_minus_best_matched"), (1, 2, 3),
                 ("s2", "s2", "s2"), [26]),
    ("PBCHangzhouFixedPct", [7], "f1", _q("p1.hz4x4.fixedtime.bc_top10_perix_m.creation", *PCT, "point")),
    ("IQLHangzhouFixedPct", [7], "f0", _q("p1.hz4x4.fixedtime.iql_m.creation", *PCT, "point")),
    ("PBCHangzhouFixedEntryPct", [7], "f1", _q("p1.hz4x4.fixedtime.bc_top10_perix_m.entry", *PCT, "point")),
    ("IQLHangzhouFixedEntryPct", [7], "f0", _q("p1.hz4x4.fixedtime.iql_m.entry", *PCT, "point")),
    *_triple_ptr("DTMinusIQLGridFixed", RC, ("grid4x4", "fixedtime", "dt_minus_best_matched"), (1, 2, 3),
                 ("s2", "s2", "s2"), [26]),
    ("EquivalenceMargin", [2], "f2", _p(P44, "equivalence_margin_delta")),
    # 4.2c
    *[(f"BudgetDiff{m}", [22], "s2", ("budget", m)) for m in ("DT", "BC", "PBC", "IQL")],
    *_triple("BudgetFinalDTMinusIQL", "p2.check_100k.dt_minus_iql.creation", ("final",), ("s2", "s2", "s2"), [22]),
    ("IQLTargetsMinPct", [21], "s1", _p(RC, "v2_8", "iql_t_minus_iql", "summary",
                                         "six_single_intersection_tiers_of_the_main_text", "min_pct")),
    ("IQLTargetsMaxPct", [21], "s1", _p(RC, "v2_8", "iql_t_minus_iql", "summary",
                                         "six_single_intersection_tiers_of_the_main_text", "max_pct")),
    # 4.2d
    *_triple("DTMinusBCGridMappo", "p4.row12.dt_minus_bc_m.creation", ("final",), ("s2", "s2", "s2"), [12]),
    ("DTMinusBCGridMappoRegisteredExposure", [12], "s2",
     _p(P91E, "sentence_contrasts", "original", 0, "by_definition", "att_engine", "mean_difference")),
    ("GlobalFilterMinusBehaviour", [17], "s2", _p(RC, "gap_to_behaviour_policy", "grid4x4", "mappo1000", "bc_top10_m",
                                                   0)),
    ("PerIntersectionFilterMinusBehaviour", [17], "s2", _q("p1.grid4x4.mappo1000.bc_top10_perix_m.creation", "final",
                                                            "point")),
    # 4.2e
    ("PBCMinusDTHangzhouRandom", [18], "s2", _q("p5.row23.hz4x4.random_fresh.creation", "final", "point")),
    ("PBCMinusDTHangzhouRandomEntry", [18], "s2", _q("p5.row23.hz4x4.random_fresh.entry", "final", "point")),
    # 4.3a
    ("ContextLengthMain", [8], "i", _p(P46, "context_length")),
    *_triple("DTMinusAblated", "p4.row27.dt_minus_dt_nortg.creation", ("final",), ("s2", "s2", "s2"), [27]),
    ("ParametersDT", [25], "i", ("compute", "hz1x1.dt_k20", "parameters")),
    ("ParametersBC", [25], "i", ("compute", "hz1x1.bc", "parameters")),
    ("LatencyDT", [25], "f2", ("compute", "hz1x1.dt_k20", "latency")),
    ("LatencyBC", [25], "f2", ("compute", "hz1x1.bc", "latency")),
    # 4.3b
    ("NeighbourInfluence", [16], "f3", _p(P52F, "summary", "median_r_spatial")),
    ("InfluenceThreshold", [16], "f2", _p(P52F, "summary", "threshold")),
    ("SpreadFourHeadSpatial", [16], "f2", _p(P52F, "summary", "att_sd_across_seeds", "dt_spatial_h4")),
    ("SpreadFourHeadWithout", [16], "f2", _p(P52F, "summary", "att_sd_across_seeds", "dt_nomix_h4")),
    ("WithMinusWithoutSpatial", [16], "s2", _q("p4.row16.dt_spatial_minus_dt.creation", "final", "point")),
    # 4.4a
    ("RhoSingle", [9], "f2", _q("p4.row9.best_tier.rho.sumo", "final", "point")),
    ("RhoGrid", [10], "f3", _q("p4.row10.grid4x4.rho.sumo", "final", "point")),
    ("WinsSingle", [9], "i", ("wins", "single")),
    ("WinsGrid", [10], "i", ("wins", "grid")),
    ("DrawsTransfer", [9], "i", ("wins", "draws")),
    ("GridMinusTunedCycle", [10], "s1", _p(RC, "transfer_sumo_seconds", "grid4x4", "fixedtime_kcf", 0)),
    # 4.4b
    ("GridMinusPerLink", [14], "s1", _p(RC, "transfer_sumo_seconds", "grid4x4", "maxpressure", 0)),
    ("GridMinusPerLane", [14], "s1", _p(RC, "transfer_sumo_seconds", "grid4x4", "maxpressure_1to1", 0)),
    # 4.4c
    ("RhoSumoTrained", [30], "f2", _p(P73B, "rho", "by_subject_arm", 0, "e_sumo", "mean")),
    ("FineTuneEpisodes", [15], "i", _p(P73C, "arms", "ft_k100", "k")),
    ("ClosureRegistered", [15], "f2", _p(RC, "register_row_15_gap_closure_resampled", "registered", "point_estimate")),
    ("ClosureRegisteredLow", [15], "f2", _p(RC, "register_row_15_gap_closure_resampled", "registered", "interval", 0)),
    ("ClosureRegisteredHigh", [15], "f2", _p(RC, "register_row_15_gap_closure_resampled", "registered", "interval",
                                             1)),
    ("ClosureResampledLow", [15], "f2", _p(RC, "register_row_15_gap_closure_resampled", "resampled", "primary",
                                           "interval", 0)),
    ("ClosureResampledHigh", [15], "f2", _p(RC, "register_row_15_gap_closure_resampled", "resampled", "primary",
                                            "interval", 1)),
    ("TransferWorth", [15], "s2", _p(P73C, "transfer", "delta")),
    ("RhoScratch", [15], "f3", _p(P73C, "arms", "scratch_k100", "e_sumo", "mean")),
    ("FineTuneEpisodesFive", [15], "i", _p(P73C, "arms", "ft_k5", "k")),
    ("FineTuneEpisodesTwenty", [15], "i", _p(P73C, "arms", "ft_k20", "k")),
    ("RhoFineTunedFive", [15], "f3", _p(P73C, "arms", "ft_k5", "e_sumo", "mean")),
    ("RhoFineTunedTwenty", [15], "f3", _p(P73C, "arms", "ft_k20", "e_sumo", "mean")),
    ("RhoFineTunedHundred", [15], "f3", _p(P73C, "arms", "ft_k100", "e_sumo", "mean")),
    # 4.4d
    *_triple_ptr("RhoCalibratedMinusSource", RC, ("transfer_sumo_seconds", "hz1x1_mappo1000",
                                                  "rho_calibrated_minus_source_prompt"), (0, 1, 2),
                 ("s3", "s3", "s3"), [11]),
    ("MixtureCalibratedMinusSource", [11], "s2", _p(P94, "r4", "paired", "e_sumo", "mean_difference")),
    # 4.4e
    ("DemandShiftFasterThanPlan", [24], "i", _p(RC, "v2_8", "demand_shift_best_tier", "counts_of_15",
                                                 "att_engine:faster_than_fixed_time")),
]

# Evidence numbers of 4.0-4.4e that get no macro, and why (the report lists them).
NO_MACRO: list[dict] = [
    {"where": "4.1a, 4.1b", "number": "3 of 10 (BC slower on 3 of 10 non-random datasets)",
     "why": "a count over ten quantities; no record stores it, and counting would be a new reduction"},
    {"where": "4.1b", "number": "2.1-10.5 % (IQL's range on the single intersection)",
     "why": "the ends have macros (IQLSingleMappoThousandPct, IQLSingleMaxPressurePct); the range is the paper's"},
    {"where": "4.2a", "number": "9.3-108 % and 8.0-116 % (Hangzhou 4x4, fixed-time)",
     "why": "the ends have macros; the range is the paper's"},
    {"where": "4.2a", "number": "0.02 s (the two definitions give the same contrasts within 0.02 s)",
     "why": "a maximum over contrasts the register computed in register_check.py; no committed record stores it"},
    {"where": "4.2c", "number": "2.5 times as many steps; 100,000 and 40,000 steps",
     "why": "the budgets are not stored as numbers in the records the register names for row 22; 2.5 is a ratio"},
    {"where": "4.2d", "number": "320 kept trajectories; 8 of the 16 intersections",
     "why": "only docs/returns/P5.1-gate2.md holds them ('not recomputed', row 17); no committed record"},
    {"where": "4.3a", "number": "about four times BC's decision time; 1.6 times its parameters",
     "why": "ratios of two macros (LatencyDT / LatencyBC, ParametersDT / ParametersBC); a ratio is a new number"},
    {"where": "4.4c", "number": "62 % (the closure as a percentage)",
     "why": "the same number as ClosureRegistered (0.62); a percentage format is the paper's choice"},
    {"where": "4.4d", "number": "50 % (the corrected 50 % mixed dataset)", "why": "a name, not a measured number"},
    {"where": "4.4e", "number": "of 15 (the number of contrasts)",
     "why": "the record stores the count of faster contrasts under a key that names 15; the total is not a value"},
    {"where": "4.1c", "number": "the three totals 'of 500' have macros (ReplaySingleOf, ReplayGridOf, ReplayHangzhouOf)",
     "why": "listed for completeness: each total is its own stored number"},
    {"where": "4.0, 4.1a-4.4e", "number": "row, section, amendment and date numbers; 'five seeds'; '2 of 13'; "
                                          "'2nd to 4th of 4'",
     "why": "not evidence numbers: references, words or counts of the prose"},
]


def _compute_row(el: Elements, row_id: str) -> int:
    rows = el.store.at(P82, "/rows")
    hits = [i for i, r in enumerate(rows) if r.get("id") == row_id]
    if len(hits) != 1:
        raise ValueError(f"p8_2_compute.json: expected one row {row_id}")
    return hits[0]


def _budget_index(el: Elements, method: str) -> tuple[int, str]:
    arm = {"DT": "dt", "BC": "bc", "PBC": "bc_top10", "IQL": "iql"}[method]
    diffs = el.store.at(P91B, jp("tiers", "mappo1000", "differences"))
    hits = [i for i, d in enumerate(diffs) if d.get("arm") == arm]
    if len(hits) != 1:
        raise ValueError(f"p9_1_budget.json: expected one difference for {arm}, found {len(hits)}")
    return hits[0], jp("by_definition", "att_engine", "mean_difference")


def build_numbers(el: Elements) -> dict:
    obj = "numbers"
    store = el.store
    a_idx = [i for i, r in enumerate(store.at(P73A, "/rho/by_subject_arm"))
             if r.get("subject") == "mappo1000" and r.get("arm") == "b_mean_k100"]
    if len(a_idx) != 1:
        raise ValueError("p7_3a_zero_shot.json: expected one registered arm")
    for name, rows, code, src in SPEC:
        eid = f"macro:{name}"
        kind = src[0]
        if kind == "q":
            el.terms(obj, eid, [(P81, el.qp(src[1], *src[2]), 1)], code, rows)
        elif kind == "ptr":
            el.terms(obj, eid, [(src[1], jp(*src[2]), 1)], code, rows)
        elif kind == "draws":
            el.rule(obj, eid, "draw_count", _draws(store), code, rows, file=P81, pointer=jp("method", "draws"))
        elif kind == "quote":
            el.rule(obj, eid, "quote", _quote_number(store, A3_QUOTE, src[1]), code, rows, file=PREREG,
                    quote=A3_QUOTE, index=src[1], amendment="A3")
        elif kind == "count_one_policy":
            quantities = store.get(P81)["quantities"]
            n = len({tuple(q["qid"].split(".")[1:3]) for q in quantities if q["part"] == 1})
            el.rule(obj, eid, "count_datasets_one_policy", n, code, rows, file=P81)
        elif kind == "budget":
            i, key = _budget_index(el, src[1])
            el.terms(obj, eid, [(P91B, jp("tiers", "mappo1000", "differences", i) + key, 1)], code, rows)
        elif kind == "compute":
            i = _compute_row(el, src[1])
            ptr = (jp("rows", i, "parameters", "deployed", "value") if src[2] == "parameters"
                   else jp("rows", i, "inference", "cpu", "median_ms", "value"))
            el.terms(obj, eid, [(P82, ptr, 1)], code, rows)
        elif kind == "wins":
            if src[1] == "single":
                ptr = (P73A, jp("rho", "by_subject_arm", a_idx[0], "paired_att", "e_sumo", "fixedtime", "wins"))
            elif src[1] == "grid":
                ptr = (P73D, jp("rho", "registered_arm", "paired_att", "e_sumo", "fixedtime", "wins"))
            else:
                ptr = (P73A, jp("rho", "by_subject_arm", a_idx[0], "paired_att", "e_sumo", "fixedtime",
                                "n_shared_draws"))
            el.terms(obj, eid, [(ptr[0], ptr[1], 1)], code, rows)
        else:
            raise ValueError(f"unknown source kind {kind!r} for {name}")
    return {"format_version": "m4-objects/1.0", "object": "numbers.tex", "no_macro": NO_MACRO,
            "values": el.values_of(obj)}


def macro_value(shown: str) -> str:
    return shown.replace(MINUS, "\\ensuremath{-}").replace("+", "\\ensuremath{+}")


def numbers_tex(el: Elements) -> str:
    lines = ["% M4 generated (m4-objects/1.0) by manuscript/objects/make_objects.py; do not edit by hand.",
             "% One macro per evidence number of the skeleton's 4.0-4.4e, each from a committed record by a rule;",
             "% sources.json (object 'numbers') names the file and JSON pointer of each."]
    for eid, element in el.objects["numbers"]["elements"].items():
        name = eid[len("macro:"):]
        if not name.isalpha():
            raise ValueError(f"macro name {name!r} is not letters only")
        src = element.get("terms") or [{"file": element.get("file", ""), "pointer": element.get("pointer", "")}]
        lines.append(f"% {src[0]['file']} {src[0]['pointer']}")
        lines.append(f"\\newcommand{{\\{name}}}{{{macro_value(element['shown'])}}}")
    return "\n".join(lines) + "\n"
