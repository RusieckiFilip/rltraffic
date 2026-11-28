"""P8.1: every working value against the claims register (``docs/plans/p8.1.md`` section 6).

The register is the paper track's: ``paper/register_check.json`` (its keys, two decimals; percentages one) and the
numbers printed in ``paper/LOGIC_M2.md``'s rows.  Both are read in place, never copied into the repository, so this
test needs ``RLTRAFFIC_PAPER_DIR`` and is skipped without it.

**Agreement** at the register's printed precision *p*: (A) ``round(working, p)`` is the printed number; or (B) the
printed number is reproduced from the rounded inputs the register used, each such case named in :data:`ROUNDED_INPUTS`
with its inputs.  Any other mismatch fails.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

import offline.final_statistic as fs

DATA = Path(__file__).resolve().parents[1] / "docs" / "data"
_PAPER = os.environ.get("RLTRAFFIC_PAPER_DIR")


def _register_absent() -> str | None:
    if not _PAPER:
        return "needs RLTRAFFIC_PAPER_DIR: the paper track's register_check.json, read in place and never copied"
    if not (Path(_PAPER) / "register_check.json").is_file():
        return f"{Path(_PAPER) / 'register_check.json'} is absent"
    return None


HZ_TIERS = ("random_fresh", "fixedtime", "maxpressure", "mappo500", "mappo1000")
GRID_TIERS = ("random_fresh", "fixedtime", "maxpressure", "mappo1000")
HZ44_TIERS = ("mappo1000", "maxpressure", "fixedtime", "random_fresh")
METRIC = {"creation": "att_engine", "entry": "att_ours"}
VERDICT = {"matches": "matches", "dt_better": "dt_genuinely_better", "baseline_better": "baseline_genuinely_better",
           "inconclusive": "inconclusive_at_this_power"}

#: The numbers printed only in LOGIC_M2.md's rows (row and text), as (mean, low, high) or a point, with their
#: decimals; ``#pct`` marks a percentage of the controller.
LOGIC_ROWS: dict[str, tuple[str, tuple[float, ...], int]] = {
    "p4.row8.trend.creation": ("row 8: +1.28 [+0.69, +1.86] s", (1.28, 0.69, 1.86), 2),
    "p4.row8.k1_minus_k20.creation": ("row 8: -0.41 [-0.66, -0.17] s", (-0.41, -0.66, -0.17), 2),
    "p4.row27.dt_minus_dt_nortg.creation": ("row 27: +0.12 [-0.13, +0.37] s", (0.12, -0.13, 0.37), 2),
    "p4.row9.best_tier.dt_minus_fixedtime.sumo": ("row 9: -460.5 [-463.6, -457.4] s", (-460.5, -463.6, -457.4), 1),
    "p4.row9.best_tier.rho.sumo": ("row 9: rho 1.89 [1.86, 1.92]", (1.89, 1.86, 1.92), 2),
    "p4.row9.mix50_fresh.dt_minus_fixedtime.sumo": ("row 9: -408.82 [-415.75, -401.88] s", (-408.82, -415.75, -401.88),
                                                    2),
    "p4.row9.mix50_fresh.rho.sumo": ("row 9: rho 1.675 [1.643, 1.708]", (1.675, 1.643, 1.708), 3),
    "p4.row10.grid4x4.dt_minus_fixedtime.sumo": ("row 10: -120.4 [-122.1, -118.8] s", (-120.4, -122.1, -118.8), 1),
    "p4.row10.grid4x4.rho.sumo": ("row 10: rho 0.885 [0.874, 0.897]", (0.885, 0.874, 0.897), 3),
    "p3.overlap.hz1x1.mix_m1000_m500.dt.creation#pct": ("row 31 scope: the DT +0.3 %", (0.3,), 1),
    "p3.overlap.hz1x1.mix_m1000_m500.bc.creation#pct": ("row 31 scope: BC +0.4 %", (0.4,), 1),
    "p3.overlap.hz1x1.mix_m1000_m500.bc_top10.creation#pct": ("row 31 scope: %BC -1.3 %", (-1.3,), 1),
    "p3.overlap.hz1x1.mix_m1000_m500.iql.creation#pct": ("row 31 scope: IQL -1.5 %", (-1.5,), 1),
    "p3.best_controller.hz1x1.mappo1000.dt.creation": ("row 5: +1.40 s against the best of them", (1.40,), 2),
    "p3.best_controller.hz1x1.mappo1000.dt.creation#pct": ("row 5: 1.4 % against the best of them", (1.4,), 1),
}

#: Case (B): printed numbers reproduced from the rounded inputs the register used.  qid -> (register paths of the
#: rounded inputs, how they combine, the printed number).
ROUNDED_INPUTS: dict[str, tuple[tuple[tuple[str, ...], ...], str, float]] = {
    "p3.best_controller.hz1x1.mappo1000.dt.creation": (
        (("hz1x1", "mappo1000", "levels", "dt"), ("seed_means_mappo1000_hz1x1", "mappo1000", "202")),
        "first - second", 1.40),
}


def lookup(register: dict[str, Any], path: tuple[str, ...]) -> Any:
    node: Any = register
    for key in path:
        node = node[key]
    return node


def register_references(register: dict[str, Any]) -> dict[str, list[tuple[str, tuple[float, ...], int]]]:
    """qid -> [(where, printed numbers, decimals)], from register_check.json's keys."""
    refs: dict[str, list[tuple[str, tuple[float, ...], int]]] = {}

    def add(qid: str, where: str, numbers: Any, decimals: int) -> None:
        refs.setdefault(qid, []).append((where, tuple(float(x) for x in numbers), decimals))

    gaps = register["gap_to_behaviour_policy"]
    for tier in HZ_TIERS:
        for m in ("dt", "bc", "bc_top10", "iql"):
            entry = gaps["hz1x1"][tier][m]
            add(f"p1.hz1x1.{tier}.{m}.creation", f"gap_to_behaviour_policy.hz1x1.{tier}.{m}", entry[:3], 2)
            add(f"p1.hz1x1.{tier}.{m}.creation#pct", f"gap_to_behaviour_policy.hz1x1.{tier}.{m}[3]", entry[3:], 1)
        entry = gaps["hz1x1"][tier]["iql_t"]
        add(f"p3.iql_t.hz1x1.{tier}.creation", f"gap_to_behaviour_policy.hz1x1.{tier}.iql_t", entry[:3], 2)
        add(f"p3.iql_t.hz1x1.{tier}.creation#pct", f"gap_to_behaviour_policy.hz1x1.{tier}.iql_t[3]", entry[3:], 1)
    for tier in GRID_TIERS:
        for m, key in (("dt_nomix", "dt"), ("bc_m", "bc_m"), ("bc_top10_perix_m", "bc_top10_perix_m"),
                       ("iql_m", "iql_m")):
            entry = gaps["grid4x4"][tier][key]
            add(f"p1.grid4x4.{tier}.{m}.creation", f"gap_to_behaviour_policy.grid4x4.{tier}.{key}", entry[:3], 2)
            add(f"p1.grid4x4.{tier}.{m}.creation#pct", f"gap_to_behaviour_policy.grid4x4.{tier}.{key}[3]", entry[3:], 1)
    for tier in ("mappo1000", "maxpressure", "fixedtime"):
        entry = gaps["grid4x4"][tier]["dt_spatial"]
        add(f"p3.dt_spatial.grid4x4.{tier}.creation", f"gap_to_behaviour_policy.grid4x4.{tier}.dt_spatial", entry[:3], 2)
        add(f"p3.dt_spatial.grid4x4.{tier}.creation#pct", f"gap_to_behaviour_policy.grid4x4.{tier}.dt_spatial[3]",
            entry[3:], 1)
    for tier in HZ44_TIERS:
        for clock, metric in METRIC.items():
            for m in ("dt_nomix", "bc_m", "bc_top10_perix_m", "iql_m"):
                entry = gaps["hz4x4"][tier][metric][m]
                add(f"p1.hz4x4.{tier}.{m}.{clock}", f"gap_to_behaviour_policy.hz4x4.{tier}.{metric}.{m}", entry[:3], 2)
                add(f"p1.hz4x4.{tier}.{m}.{clock}#pct", f"gap_to_behaviour_policy.hz4x4.{tier}.{metric}.{m}[3]",
                    entry[3:], 1)
            perix = register["v2_8"]["hz4x4_main_table"][tier][metric]["perix_minus_dt"]
            add(f"p5.row23.hz4x4.{tier}.{clock}", f"v2_8.hz4x4_main_table.{tier}.{metric}.perix_minus_dt", perix, 2)
    checks = register["best_tier_hz1x1_checks"]
    for clock, metric in METRIC.items():
        add(f"p2.row2.dt_minus_bc.{clock}", f"dt_minus_bc_{metric}", register[f"dt_minus_bc_{metric}"], 2)
        add(f"p2.row3.dt_minus_bc_top10.{clock}", f"dt_minus_bc_top10_{metric}", register[f"dt_minus_bc_top10_{metric}"], 2)
        add(f"p2.row3.dt_minus_iql.{clock}", f"dt_minus_iql_{metric}", register[f"dt_minus_iql_{metric}"], 2)
        add(f"p2.row3.dt_minus_iql_t.{clock}", f"dt_minus_iql_t_{metric}", register[f"dt_minus_iql_t_{metric}"], 2)
        add(f"p2.row2.recovered_fraction.{clock}", f"recovered_fraction_bc_{metric}",
            [register[f"recovered_fraction_bc_{metric}"]], 4)
        block = checks[metric]["recovered_fraction_bc"]
        add(f"p2.row2.recovered_fraction.{clock}#ends", f"best_tier_hz1x1_checks.{metric}.recovered_fraction_bc",
            [block["point"], *block["at_ends_of_dt_minus_bc_interval"]], 2)
        add(f"p2.row3.bc_minus_bc_top10.{clock}",
            f"best_tier_hz1x1_checks.{metric}.forecast_bc_top10_within_margin_of_bc.paired_mean_bc_minus_bc_top10",
            [checks[metric]["forecast_bc_top10_within_margin_of_bc"]["paired_mean_bc_minus_bc_top10"]], 2)
        for m in ("bc", "bc_top10", "iql"):
            add(f"p2.check_100k.dt_minus_{m}.{clock}", f"best_tier_hz1x1_checks.{metric}.at_100k_steps.dt_minus_{m}.ci",
                checks[metric]["at_100k_steps"][f"dt_minus_{m}"]["ci"], 2)
    prompt = checks["prompt_sensitivity_att_ours"]
    add("p2.check_prompt.best_minus_registered.entry", "prompt_sensitivity_att_ours.best_minus_registered_prompt",
        prompt["best_minus_registered_prompt"], 2)
    for m in ("bc", "bc_top10", "iql"):
        add(f"p2.check_prompt.dt_minus_{m}.entry", f"prompt_sensitivity_att_ours.dt_at_best_prompt_minus_{m}.ci",
            prompt[f"dt_at_best_prompt_minus_{m}"]["ci"], 2)
    add("p4.row12.dt_minus_bc_m.creation", "grid_dt_minus_bc_matched", register["grid_dt_minus_bc_matched"], 2)
    add("p4.row12.dt_minus_iql_m.creation", "grid_dt_minus_iql_matched", register["grid_dt_minus_iql_matched"], 2)
    add("p4.row16.dt_spatial_minus_dt.creation", "grid4x4.mappo1000.dt_spatial_minus_dt",
        register["grid4x4"]["mappo1000"]["dt_spatial_minus_dt"], 2)
    add("p4.row9.best_tier.dt_minus_fixedtime.sumo", "transfer_sumo_seconds.hz1x1_mappo1000.dt_minus_fixedtime",
        register["transfer_sumo_seconds"]["hz1x1_mappo1000"]["dt_minus_fixedtime"], 2)
    add("p4.row10.grid4x4.dt_minus_fixedtime.sumo", "transfer_sumo_seconds.grid4x4.fixedtime",
        register["transfer_sumo_seconds"]["grid4x4"]["fixedtime"], 2)
    tiers = {"random_fresh": "random_fresh", "fixedtime": "fixedtime", "maxpressure": "maxpressure",
             "mappo500": "mappo500", "mappo1000": "mappo1000", "mix_m1000_m500": "mix_m1000_m500"}
    for tier in tiers:
        entry = register["hz1x1"][tier]["dt_minus_best_other"]
        add(f"p5.row1.hz1x1.{tier}.creation", f"hz1x1.{tier}.dt_minus_best_other", entry[1:], 2)
    for name, (where, numbers, decimals) in LOGIC_ROWS.items():
        add(name, f"LOGIC_M2.md {where}", numbers, decimals)
    return refs


def working_numbers(working: dict[str, Any], suffix: str) -> tuple[float, ...]:
    if suffix == "#pct":
        pct = working["pct"]
        return pct["point"], pct["ci95_low"], pct["ci95_high"]
    if suffix == "#ends":
        return (working["point"], *working["at_ends_of_dt_minus_bc_interval"])
    if "point" in working and "mean" not in working:
        return (working["point"],)
    return working["mean"], working["ci95_low"], working["ci95_high"]


@pytest.mark.skipif(_register_absent() is not None, reason=str(_register_absent()))
def test_every_working_value_agrees_with_the_register_to_its_rounding() -> None:
    register = json.loads((Path(str(_PAPER)) / "register_check.json").read_bytes())
    store = fs.RecordStore(DATA)
    quantities = {q.qid: q for q in fs.declared_quantities()}
    working = {qid: fs.working_value(q, store) for qid, q in quantities.items()}
    refs = register_references(register)
    for name in refs:
        assert name.split("#")[0] in quantities, name
    agree_a, agree_b, failures = 0, [], []
    for name, entries in sorted(refs.items()):
        qid, _, suffix = name.partition("#")
        suffix = "#" + suffix if suffix else ""
        mine = working_numbers(working[qid], suffix)
        for where, printed, decimals in entries:
            ours = tuple(round(x, decimals) for x in mine[:len(printed)])
            if ours == printed:
                agree_a += 1
                continue
            if qid in ROUNDED_INPUTS and suffix == "":
                paths, how, number = ROUNDED_INPUTS[qid]
                first, second = (float(lookup(register, p)) for p in paths)
                assert how == "first - second" and round(first - second, decimals) == number == printed[0]
                agree_b.append((qid, where, printed, ours))
                continue
            failures.append((name, where, printed, ours))
    assert failures == []
    assert [entry[0] for entry in agree_b] == sorted(ROUNDED_INPUTS)
    total = sum(len(entries) for entries in refs.values())
    assert agree_a + len(agree_b) == total == 210


@pytest.mark.skipif(_register_absent() is not None, reason=str(_register_absent()))
def test_the_registered_verdicts_of_rows_2_and_3_are_the_working_intervals_verdicts() -> None:
    register = json.loads((Path(str(_PAPER)) / "register_check.json").read_bytes())
    store = fs.RecordStore(DATA)
    quantities = {q.qid: q for q in fs.declared_quantities()}
    checks = register["best_tier_hz1x1_checks"]
    pairs = []
    for clock, metric in METRIC.items():
        for m, qid in (("bc", "p2.row2.dt_minus_bc"), ("bc_top10", "p2.row3.dt_minus_bc_top10"),
                       ("iql", "p2.row3.dt_minus_iql"), ("iql_t", "p2.row3.dt_minus_iql_t")):
            pairs.append((f"{qid}.{clock}", checks[metric][f"dt_minus_{m}"]["verdict"]))
        for m in ("bc", "bc_top10", "iql"):
            pairs.append((f"p2.check_100k.dt_minus_{m}.{clock}", checks[metric]["at_100k_steps"][f"dt_minus_{m}"]["verdict"]))
    for m in ("bc", "bc_top10", "iql"):
        pairs.append((f"p2.check_prompt.dt_minus_{m}.entry",
                      checks["prompt_sensitivity_att_ours"][f"dt_at_best_prompt_minus_{m}"]["verdict"]))
    assert len(pairs) == 17
    for qid, verdict in pairs:
        assert fs.working_value(quantities[qid], store)["reading"] == {"a6": VERDICT[verdict]}, qid


@pytest.mark.skipif(_register_absent() is not None, reason=str(_register_absent()))
def test_row_1_s_fixed_learners_are_the_register_s_fastest_other_learners() -> None:
    register = json.loads((Path(str(_PAPER)) / "register_check.json").read_bytes())
    quantities = {q.qid: q for q in fs.declared_quantities()}
    names = {"iql": ("iql",), "bc_top10": ("bc_top10",)}
    for tier in ("random_fresh", "fixedtime", "maxpressure", "mappo500", "mappo1000", "mix_m1000_m500"):
        fastest = register["hz1x1"][tier]["dt_minus_best_other"][0]
        right = quantities[f"p5.row1.hz1x1.{tier}.creation"].terms[1][1].key
        assert any(right.endswith(f":{n}") or f":{n}@" in right for n in names[fastest]), (tier, fastest, right)
