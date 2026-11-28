"""P8.1 on the COMMITTED records: the loader, the declared list, the seed groups and the WORKING values.

No bootstrap replicate is computed here (``docs/plans/p8.1.md``: none on real records before the plan's tag and the
author's approval).  The working values are the register's estimator and are already known; every one that an artifact
already stores is compared with that artifact's number under ``==``.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import offline.final_statistic as fs
from offline.transfer_curve import rho as registered_rho

DATA = Path(__file__).resolve().parents[1] / "docs" / "data"


@pytest.fixture(scope="module")
def store() -> fs.RecordStore:
    return fs.RecordStore(DATA)


def file_rows(name: str, key: str) -> list[dict[str, Any]]:
    """One key's records from ONE named file, not from the merged store."""
    payload = json.loads((DATA / name).read_bytes())
    block = payload["records"] if "records" in payload else payload["episodes"]
    return block[key]


# ----------------------------------------------------------------------------------------------------------------------
# The brief's five anchors (creation clock; the fourth also on the entry clock)
# ----------------------------------------------------------------------------------------------------------------------

ANCHORS = [
    ("p9_1_iql_targets.json", "p4_4:madt", "p4_4:bc", "creation", (-0.20, -0.46, 0.07)),
    ("p9_1_exposure_parity.json", "p5_1:dt_nomix@grid4x4_mappo1000", "p5_1:behaviour@grid4x4_mappo1000", "creation",
     (-2.44, -2.59, -2.29)),
    ("p9_1_exposure_parity.json", "p9_1:grid4x4:bc_m@maxpressure", "p5_2:behaviour@maxpressure", "creation",
     (-2.99, -3.61, -2.37)),
    ("p9_3_hz4x4.json", "p9_3:dt_nomix@maxpressure", "p9_3:behaviour@maxpressure", "creation", (4.54, 4.06, 5.02)),
    ("p9_3_hz4x4.json", "p9_3:dt_nomix@maxpressure", "p9_3:behaviour@maxpressure", "entry", (4.49, 4.02, 4.97)),
    ("p9_1_random_fresh.json", "p9_1:hz1x1:iql@random_fresh", "p9_1:hz1x1:behaviour@random_fresh", "creation",
     (-252.54, -258.71, -246.37)),
]


@pytest.mark.parametrize(("name", "left", "right", "clock", "expected"), ANCHORS)
def test_the_brief_s_anchors_reproduce_from_the_named_file(name: str, left: str, right: str, clock: str,
                                                           expected: tuple[float, float, float]) -> None:
    field = fs.CLOCK_FIELDS[clock]
    a = fs.arm_grid(file_rows(name, left), field=field, label=left, group="left")
    b = fs.arm_grid(file_rows(name, right), field=field, label=right, group="right")
    working = fs.working_combination([(1, a), (-1, b)])
    assert working["n"] == 100
    assert (round(working["mean"], 2), round(working["ci95_low"], 2), round(working["ci95_high"], 2)) == expected


# ----------------------------------------------------------------------------------------------------------------------
# The declared list
# ----------------------------------------------------------------------------------------------------------------------


def test_the_declared_list_has_the_plan_s_129_values_with_unique_ids() -> None:
    quantities = fs.declared_quantities()
    assert len(quantities) == 129
    assert len({q.qid for q in quantities}) == 129
    assert Counter(q.part for q in quantities) == {1: 68, 2: 22, 3: 13, 4: 12, 5: 14}
    assert Counter(q.kind for q in quantities) == {"gap": 81, "difference": 42, "contrast": 1, "rho": 3,
                                                   "fraction": 2}
    for q in quantities:
        assert q.kind in fs.KINDS
        assert (q.controller is not None) == (q.kind == "gap")
        if q.kind == "gap":
            assert q.terms[-1] == (-1, q.controller)


def test_the_declared_list_is_the_one_the_plan_records() -> None:
    """``docs/plans/p8.1.md`` records this digest (Amendment A1): a change to any id, term, clock, controller, reading,
    paired seed group or unresampled arm after the author's approval fails here."""
    assert fs.declared_list_digest() == "c5e8eff55b1c26605be091fd0e0e0c1630dc6eb4efe4828be401169322835f53"


def test_part_one_is_thirteen_tiers_by_four_learners_and_hangzhou_s_entry_clock() -> None:
    part1 = [q for q in fs.declared_quantities() if q.part == 1]
    by_network = Counter((q.qid.split(".")[1], q.clock) for q in part1)
    assert by_network == {("hz1x1", "creation"): 20, ("grid4x4", "creation"): 16, ("hz4x4", "creation"): 16,
                          ("hz4x4", "entry"): 16}
    tiers = {(q.qid.split(".")[1], q.qid.split(".")[2]) for q in part1}
    assert len(tiers) == 13


def test_every_declared_arm_loads_on_its_100_draws_with_its_stored_seeds(store: fs.RecordStore) -> None:
    seen: set[fs.ArmRef] = set()
    for q in fs.declared_quantities():
        for _, ref in q.terms:
            seen.add(ref)
    assert len(seen) > 100
    for ref in sorted(seen, key=lambda r: r.label):
        grid = store.arm(ref)
        assert grid.values.shape == (5, 100) and grid.values.dtype == np.float64
        assert np.isfinite(grid.values).all()
        deterministic = (ref.source, ref.key) in fs.DETERMINISTIC_ARMS
        if deterministic or ref.seed is not None:
            assert grid.group is None
            assert all((grid.values[j] == grid.values[0]).all() for j in range(5))
        else:
            assert grid.n_seeds == 5 and grid.stored_seeds == fs.SEEDS and grid.group is not None


def test_the_quantities_whose_arms_share_a_seed_group_are_exactly_the_planned_pairs() -> None:
    paired: dict[str, str] = {}
    for q in fs.declared_quantities():
        groups = [fs.seed_group(ref) for _, ref in q.terms if fs.seed_group(ref) is not None]
        shared = {g for g in groups if groups.count(g) > 1}
        if shared:
            assert len(shared) == 1
            paired[q.qid] = shared.pop()
    assert paired == {
        "p2.row2.dt_minus_bc.creation": "hz1x1_best_tier_dt",
        "p2.row2.dt_minus_bc.entry": "hz1x1_best_tier_dt",
        "p2.row2.recovered_fraction.creation": "hz1x1_best_tier_dt",
        "p2.row2.recovered_fraction.entry": "hz1x1_best_tier_dt",
        "p2.check_100k.dt_minus_bc.creation": "hz1x1_best_tier_100k",
        "p2.check_100k.dt_minus_bc.entry": "hz1x1_best_tier_100k",
        "p2.check_prompt.best_minus_registered.entry": "hz1x1_best_tier_dt",
        "p2.check_prompt.dt_minus_bc.entry": "hz1x1_best_tier_dt",
        "p4.row8.trend.creation": "hz1x1_best_tier_dt",
        "p4.row8.k1_minus_k20.creation": "hz1x1_best_tier_dt",
        "p4.row16.dt_spatial_minus_dt.creation": "grid4x4_best_tier_onehead_dt",
        "p4.row27.dt_minus_dt_nortg.creation": "hz1x1_best_tier_dt",
    }


def test_seed_groups_of_single_arms() -> None:
    assert fs.seed_group(fs.ArmRef("p9_1", "p4_4:madt", "creation")) == "hz1x1_best_tier_dt"
    assert fs.seed_group(fs.ArmRef("p7_3a", "mappo1000/b_mean_k100", "rho")) == "hz1x1_best_tier_dt"
    assert fs.seed_group(fs.ArmRef("p9_1", "p4_4:bc", "entry")) == "hz1x1_best_tier_dt"
    assert fs.seed_group(fs.ArmRef("p9_1", "p4_4:bc_top10", "entry")) == "p9_1:p4_4:bc_top10"
    assert fs.seed_group(fs.ArmRef("p9_1", "p4_4:iql", "creation")) == "p9_1:p4_4:iql"
    assert fs.seed_group(fs.ArmRef("p9_1", "p9_1:hz1x1:bc_100k@mappo1000", "creation")) == "hz1x1_best_tier_100k"
    assert fs.seed_group(fs.ArmRef("p9_1", "p9_1:hz1x1:iql_100k@mappo1000", "creation")) == (
        "p9_1:p9_1:hz1x1:iql_100k@mappo1000")
    assert fs.seed_group(fs.ArmRef("p9_1", "p4_4:mappo1000", "creation")) == "p9_1:p4_4:mappo1000"
    assert fs.seed_group(fs.ArmRef("p9_1", "p4_4:mappo1000", "creation", seed=202)) is None
    assert fs.seed_group(fs.ArmRef("p9_1", "p4_6:behaviour@fixedtime", "creation")) is None
    assert fs.seed_group(fs.ArmRef("p9_3", "p9_3:behaviour@maxpressure", "entry")) is None
    assert fs.seed_group(fs.ArmRef("p9_2", "cityflow1x1/fixedtime", "sumo")) is None


def test_the_best_controller_is_seed_202_and_the_best_prompt_is_dt_g0_by_their_working_levels(
    store: fs.RecordStore,
) -> None:
    controllers = store.arm(fs.ArmRef("p9_1", "p4_4:mappo1000", "creation"))
    levels = {seed: float(np.mean(controllers.stored[j])) for j, seed in enumerate(controllers.stored_seeds)}
    assert min(levels, key=levels.get) == 202
    prompts = {f"dt_g{i}": float(np.mean(store.arm(fs.ArmRef("p4_3", f"dt_g{i}", "entry")).stored)) for i in range(9)}
    assert min(prompts, key=prompts.get) == "dt_g0"
    q = {x.qid: x for x in fs.declared_quantities()}
    assert q["p3.best_controller.hz1x1.mappo1000.dt.creation"].controller == fs.ArmRef(
        "p9_1", "p4_4:mappo1000", "creation", seed=202)


# ----------------------------------------------------------------------------------------------------------------------
# The loader's checks
# ----------------------------------------------------------------------------------------------------------------------


def test_a_key_held_by_two_files_must_hold_identical_records(tmp_path: Path) -> None:
    rows = [{"seed": s, "draw_id": d, "att_engine": 100.0 + d * 1e-3 + s * 1e-6, "att_ours": 104.0}
            for s in fs.SEEDS for d in fs.DRAWS]
    for name in fs.P9_1_FILES:
        (tmp_path / name).write_text(json.dumps({"records": {"k": rows}}), encoding="utf-8")
    assert fs.RecordStore(tmp_path).source_files(fs.ArmRef("p9_1", "k", "creation")) == fs.P9_1_FILES
    changed = [dict(r) for r in rows]
    changed[7]["att_engine"] = changed[7]["att_engine"] + 1.0
    (tmp_path / fs.P9_1_FILES[3]).write_text(json.dumps({"records": {"k": changed}}), encoding="utf-8")
    with pytest.raises(ValueError, match="differ"):
        fs.RecordStore(tmp_path).arm(fs.ArmRef("p9_1", "k", "creation"))


def test_every_sumo_cell_s_rho_is_the_registered_formula_of_its_draw_s_anchors() -> None:
    checked = 0
    for name, subject, anchors in (("p7_3a_zero_shot.json", "mappo1000", None),
                                   ("p7_3d_grid4x4.json", "mappo1000_dt_nomix_h4", None),
                                   ("p9_4_zero_shot.json", "mix50_fresh", "cityflow1x1")):
        cells = json.loads((DATA / name).read_bytes())["cells"]
        if anchors is None:
            ft = {c["draw_id"]: c["e_sumo"] for c in cells if c["arm"] == "fixedtime"}
            mp = {c["draw_id"]: c["e_sumo"] for c in cells if c["arm"] == "maxpressure"}
        else:
            by_draw = json.loads((DATA / "p9_2_sumo_anchors.json").read_bytes())["anchors"]["sumo"][anchors]["by_draw"]
            ft = {int(d): v["fixedtime"]["e_sumo"] for d, v in by_draw.items()}
            mp = {int(d): v["maxpressure"]["e_sumo"] for d, v in by_draw.items()}
        for c in cells:
            if c["arm"] == "b_mean_k100" and c["subject"] == subject:
                assert c["rho_e_sumo"] == registered_rho(c["e_sumo"], ft[c["draw_id"]], mp[c["draw_id"]])
                checked += 1
    assert checked == 1500


def test_the_loader_refuses_a_sumo_cell_whose_rho_is_not_its_anchors_formula(tmp_path: Path) -> None:
    cells = [{"arm": "fixedtime", "subject": None, "seed": None, "draw_id": d, "e_sumo": 600.0 + d * 0.01}
             for d in fs.DRAWS]
    cells += [{"arm": "maxpressure", "subject": None, "seed": None, "draw_id": d, "e_sumo": 350.0} for d in fs.DRAWS]
    for s in fs.SEEDS:
        for d in fs.DRAWS:
            x = 140.0 + s * 1e-3
            cells.append({"arm": "b_mean_k100", "subject": "mappo1000", "seed": s, "draw_id": d, "e_sumo": x,
                          "rho_e_sumo": registered_rho(x, 600.0 + d * 0.01, 350.0)})
    (tmp_path / "p7_3a_zero_shot.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    ref = fs.ArmRef("p7_3a", "mappo1000/b_mean_k100", "rho")
    assert fs.RecordStore(tmp_path).arm(ref).values.shape == (5, 100)
    cells[-1]["rho_e_sumo"] = cells[-1]["rho_e_sumo"] + 1e-12
    (tmp_path / "p7_3a_zero_shot.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    with pytest.raises(ValueError, match="rho"):
        fs.RecordStore(tmp_path).arm(ref)


def test_the_prompt_sweep_has_no_creation_clock(store: fs.RecordStore) -> None:
    with pytest.raises(ValueError, match="entry clock only"):
        store.arm(fs.ArmRef("p4_3", "dt_g0", "creation"))


# ----------------------------------------------------------------------------------------------------------------------
# Working values equal to the numbers the artifacts already store
# ----------------------------------------------------------------------------------------------------------------------


def working_of(store: fs.RecordStore, qid: str) -> dict[str, Any]:
    q = {x.qid: x for x in fs.declared_quantities()}[qid]
    return fs.working_value(q, store)


def test_row_8_s_working_values_are_the_sweep_artifact_s_confirmatory_numbers(store: fs.RecordStore) -> None:
    family = json.loads((DATA / "p5_3c_context_sweep.json").read_bytes())["confirmatory"]["family"]
    for qid, block in (("p4.row8.trend.creation", family["S"]), ("p4.row8.k1_minus_k20.creation", family["G"]["1"])):
        working = working_of(store, qid)
        assert (working["mean"], working["std"], working["ci95_low"], working["ci95_high"]) == (
            block["mean"], block["std"], block["ci95_low"], block["ci95_high"])


def test_rho_s_working_values_are_the_transfer_artifacts_numbers(store: fs.RecordStore) -> None:
    p7_3a = json.loads((DATA / "p7_3a_zero_shot.json").read_bytes())["rho"]["by_subject_arm"]
    best = next(e for e in p7_3a if e["subject"] == "mappo1000" and e["arm"] == "b_mean_k100")["e_sumo"]
    grid = json.loads((DATA / "p7_3d_grid4x4.json").read_bytes())["rho"]["registered_arm"]["e_sumo"]
    mixture = json.loads((DATA / "p9_4_zero_shot.json").read_bytes())["r3"]["calibrated"]["registered"]["e_sumo"]
    for qid, block in (("p4.row9.best_tier.rho.sumo", best), ("p4.row10.grid4x4.rho.sumo", grid),
                       ("p4.row9.mix50_fresh.rho.sumo", mixture)):
        working = working_of(store, qid)
        assert (working["mean"], working["std"], working["ci95_low"], working["ci95_high"]) == (
            block["mean"], block["std"], block["ci95_low"], block["ci95_high"])


def test_the_sumo_seconds_working_values_are_the_transfer_artifacts_numbers(store: fs.RecordStore) -> None:
    p7_3a = json.loads((DATA / "p7_3a_zero_shot.json").read_bytes())["rho"]["by_subject_arm"]
    best = next(e for e in p7_3a if e["subject"] == "mappo1000" and e["arm"] == "b_mean_k100")
    grid = json.loads((DATA / "p7_3d_grid4x4.json").read_bytes())["rho"]["registered_arm"]
    mixture = json.loads((DATA / "p9_4_zero_shot.json").read_bytes())["r1"]["calibrated"]["fixedtime_k4"]["e_sumo"]
    for qid, block in (("p4.row9.best_tier.dt_minus_fixedtime.sumo", best["paired_att"]["e_sumo"]["fixedtime"]),
                       ("p4.row10.grid4x4.dt_minus_fixedtime.sumo", grid["paired_att"]["e_sumo"]["fixedtime"]),
                       ("p4.row9.mix50_fresh.dt_minus_fixedtime.sumo", mixture)):
        working = working_of(store, qid)
        assert (working["mean"], working["ci95_low"], working["ci95_high"]) == (
            block["mean_difference"], block["ci95_low"], block["ci95_high"])


def test_every_working_value_exists_on_100_draws(store: fs.RecordStore) -> None:
    for q in fs.declared_quantities():
        working = fs.working_value(q, store)
        if q.kind == "fraction":
            assert np.isfinite(working["point"]) and len(working["at_ends_of_dt_minus_bc_interval"]) == 2
            continue
        assert working["n"] == 100
        assert working["ci95_low"] <= working["mean"] <= working["ci95_high"]
        if q.kind == "gap":
            assert set(working["pct"]) == {"point", "ci95_low", "ci95_high"}


def test_the_fixed_time_replays_have_a_working_gap_of_zero_and_identical_cells(store: fs.RecordStore) -> None:
    """On the grid both arms store five seeds, so the working gap is exactly 0.0.  On the single intersection the
    plan is one run per draw: the register's estimator averages the DT's five identical values against one value and
    leaves a floating-point residue on one draw (``register_check.json`` prints its low end as -0.0), so the working
    gap is 0.00 at the register's precision; the final statistic broadcasts the run to five identical rows, and the
    500 cells below being identical is what makes its gap exactly zero."""
    for qid in ("p1.grid4x4.fixedtime.dt_nomix.creation", "p3.dt_spatial.grid4x4.fixedtime.creation"):
        working = working_of(store, qid)
        assert (working["mean"], working["ci95_low"], working["ci95_high"]) == (0.0, 0.0, 0.0)
    working = working_of(store, "p1.hz1x1.fixedtime.dt.creation")
    assert (round(working["mean"], 2), round(working["ci95_low"], 2), round(working["ci95_high"], 2)) == (0.0, 0.0, 0.0)
    dt = store.arm(fs.ArmRef("p9_1", "p4_6:dt@fixedtime", "creation"))
    plan = store.arm(fs.ArmRef("p9_1", "p4_6:behaviour@fixedtime", "creation"))
    assert dt.n_seeds == 5 and plan.n_seeds == 1
    assert (dt.values == plan.values).all()
