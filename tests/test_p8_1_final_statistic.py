"""P8.1: the bootstrap engine on SYNTHETIC data only (``docs/plans/p8.1.md`` sections 3 and 8).

No test here touches a committed record: a replicate on real records may not exist before the plan's tag and the
author's approval.  Every estimator is recomputed by an independent route -- plain Python floats in the reduction order
the module documents -- and compared under ``==``.
"""

from __future__ import annotations

import hashlib
import math
from fractions import Fraction
from typing import Any

import numpy as np
import pytest

import offline.final_statistic as fs
from offline.context_sweep import rank_contrast
from offline.offline_baselines import DELTA_ATT, delta_verdict, equivalence_verdict, recovered_fraction

DRAWS = list(range(1000, 1100))
SEEDS = [101, 202, 303, 404, 505]


# ----------------------------------------------------------------------------------------------------------------------
# Synthetic records and plain-Python routes
# ----------------------------------------------------------------------------------------------------------------------


def synthetic_rows(base: float, scale: float, salt: int, *, seeds: list[int | None] | None = None) -> list[dict[str, Any]]:
    """Per-episode records with distinct, non-round values (a seed effect, a draw effect and a residual)."""
    rng = np.random.default_rng(salt)
    rows = []
    for seed in seeds if seeds is not None else SEEDS:
        seed_effect = float(rng.normal(0.0, scale))
        for draw in DRAWS:
            value = base + seed_effect + 0.01 * (draw - 1000) + float(rng.normal(0.0, scale))
            rows.append({"seed": seed, "draw_id": draw, "att_engine": value, "att_ours": value + 4.0})
    return rows


def py_mean(grid: list[list[float]]) -> float:
    """The module's documented mean, in plain Python floats."""
    column = list(grid[0])
    for j in range(1, 5):
        column = [column[k] + grid[j][k] for k in range(100)]
    per_draw = [value / 5 for value in column]
    total = per_draw[0]
    for k in range(1, 100):
        total = total + per_draw[k]
    return total / 100


def py_iqm(grid: list[list[float]]) -> float:
    """The module's documented IQM, in plain Python floats."""
    values = sorted(value for row in grid for value in row)
    total = values[125]
    for i in range(126, 375):
        total = total + values[i]
    return total / 250


def py_grid(values: np.ndarray, seed_slots: list[int], draw_cols: list[int]) -> list[list[float]]:
    return [[float(values[s][d]) for d in draw_cols] for s in seed_slots]


def py_interval(values: list[float]) -> tuple[float, float]:
    ordered = sorted(values)
    count = len(ordered)
    lower = -(-count * 25 // 1000)
    upper = -(-count * 975 // 1000)
    return ordered[lower - 1], ordered[upper - 1]


class FakeStore:
    """A store of synthetic arms, the duck type ``evaluate_quantity`` reads."""

    def __init__(self, arms: dict[fs.ArmRef, fs.ArmGrid]) -> None:
        self._arms = arms

    def arm(self, ref: fs.ArmRef) -> fs.ArmGrid:
        return self._arms[ref]

    def source_files(self, ref: fs.ArmRef) -> tuple[str, ...]:
        return (f"synthetic/{ref.source}.json",)

    def inputs(self) -> dict[str, str]:
        return {"synthetic.json": "0" * 64}


# ----------------------------------------------------------------------------------------------------------------------
# The record -> grid layer
# ----------------------------------------------------------------------------------------------------------------------


def test_arm_grid_orders_seeds_ascending_and_draws_by_id_whatever_the_record_order() -> None:
    rows = synthetic_rows(100.0, 1.0, 1)
    shuffled = [rows[i] for i in np.random.default_rng(7).permutation(len(rows))]
    grid = fs.arm_grid(shuffled, field="att_engine", label="a", group="g")
    assert grid.values.shape == (5, 100) and grid.values.dtype == np.float64
    assert grid.stored_seeds == tuple(SEEDS) and grid.n_seeds == 5
    for j, seed in enumerate(SEEDS):
        for k, draw in enumerate(DRAWS):
            expected = next(r["att_engine"] for r in rows if r["seed"] == seed and r["draw_id"] == draw)
            assert grid.values[j, k] == expected
    assert (grid.stored == grid.values).all()


def test_a_run_per_draw_is_broadcast_to_five_identical_rows() -> None:
    rows = synthetic_rows(300.0, 2.0, 2, seeds=[None])
    grid = fs.arm_grid(rows, field="att_engine", label="ft", group=None)
    assert grid.n_seeds == 1 and grid.stored.shape == (1, 100) and grid.values.shape == (5, 100)
    for j in range(5):
        assert (grid.values[j] == grid.stored[0]).all()


def test_a_run_per_draw_marked_as_resampled_is_refused() -> None:
    with pytest.raises(ValueError, match="nothing to resample"):
        fs.arm_grid(synthetic_rows(300.0, 2.0, 2, seeds=[None]), field="att_engine", label="ft", group="g")


def test_a_held_seed_is_that_seed_s_run_broadcast_and_never_resampled() -> None:
    rows = synthetic_rows(99.0, 1.0, 3)
    grid = fs.arm_grid(rows, field="att_engine", label="best", group=None, hold_seed=202)
    expected = [r["att_engine"] for r in sorted(rows, key=lambda r: r["draw_id"]) if r["seed"] == 202]
    assert grid.stored_seeds == (202,) and list(grid.stored[0]) == expected
    with pytest.raises(ValueError, match="held seed"):
        fs.arm_grid(rows, field="att_engine", label="best", group="g", hold_seed=202)
    with pytest.raises(ValueError, match="not stored"):
        fs.arm_grid(rows, field="att_engine", label="best", group=None, hold_seed=999)


def test_a_deterministic_arm_with_five_identical_stored_seeds_is_accepted_and_otherwise_refused() -> None:
    one = synthetic_rows(200.0, 1.0, 4, seeds=[None])
    five = [dict(r, seed=s) for s in SEEDS for r in one]
    grid = fs.arm_grid(five, field="att_engine", label="mp", group=None, deterministic=True)
    assert grid.n_seeds == 5 and all((grid.values[j] == grid.values[0]).all() for j in range(5))
    broken = [dict(r) for r in five]
    broken[-1]["att_engine"] = broken[-1]["att_engine"] + 1e-9
    with pytest.raises(ValueError, match="not identical"):
        fs.arm_grid(broken, field="att_engine", label="mp", group=None, deterministic=True)
    with pytest.raises(ValueError, match="deterministic"):
        fs.arm_grid(five, field="att_engine", label="mp", group="g", deterministic=True)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda rows: rows[:-1], "exactly once"),
        (lambda rows: rows + [dict(rows[0])], "exactly once"),
        (lambda rows: [dict(r, draw_id=r["draw_id"] + 1) if r["draw_id"] == 1099 else r for r in rows], "draws"),
        (lambda rows: [dict(r, seed=606) if r["seed"] == 505 else r for r in rows], "seeds"),
        (lambda rows: [dict(r, att_engine=float("nan")) if i == 3 else r for i, r in enumerate(rows)], "finite"),
        (lambda rows: [dict(r, att_engine=True) if i == 3 else r for i, r in enumerate(rows)], "finite"),
        (lambda rows: [{k: v for k, v in r.items() if k != "att_engine"} if i == 3 else r for i, r in enumerate(rows)],
         "att_engine"),
    ],
)
def test_arm_grid_refuses_an_incomplete_or_inconsistent_record_set(mutate: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        fs.arm_grid(mutate(synthetic_rows(100.0, 1.0, 5)), field="att_engine", label="a", group="g")


# ----------------------------------------------------------------------------------------------------------------------
# The replicate indices
# ----------------------------------------------------------------------------------------------------------------------


def test_the_draw_indices_are_the_plan_s_generator_call() -> None:
    expected = np.random.default_rng(np.random.SeedSequence(20261128, spawn_key=(0,))).integers(0, 100, size=(37, 100))
    got = fs.draw_indices(20261128, 37)
    assert got.dtype == np.int64 and got.shape == (37, 100) and (got == expected).all()


def test_a_group_s_seed_indices_are_the_plan_s_generator_call_keyed_by_the_group_s_name() -> None:
    group = "p9_1:p4_4:bc"
    key = int.from_bytes(hashlib.sha256(group.encode("utf-8")).digest()[:8], "big")
    expected = np.random.default_rng(np.random.SeedSequence(20261128, spawn_key=(1, key))).integers(0, 5, size=(37, 5))
    got = fs.group_seed_indices(20261128, group, 37)
    assert got.dtype == np.int64 and got.shape == (37, 5) and (got == expected).all()


def test_replicate_indices_are_shared_across_the_analysis_and_independent_of_request_order() -> None:
    first = fs.ReplicateIndices(20261128, 23)
    second = fs.ReplicateIndices(20261128, 23)
    a1, b1 = first.seeds("group_a"), first.seeds("group_b")
    b2, a2 = second.seeds("group_b"), second.seeds("group_a")
    assert (a1 == a2).all() and (b1 == b2).all() and (first.draws == second.draws).all()
    assert first.seeds("group_a") is a1
    assert not (a1 == b1).all()
    other = fs.ReplicateIndices(20261129, 23)
    assert not (other.draws == first.draws).all() and not (other.seeds("group_a") == a1).all()
    identity = first.seeds(None)
    assert identity.shape == (23, 5) and all(list(row) == [0, 1, 2, 3, 4] for row in identity)


def test_replicate_grids_index_the_arm_by_its_group_s_seeds_and_the_shared_draws() -> None:
    rows = synthetic_rows(100.0, 1.0, 6)
    grid = fs.arm_grid(rows, field="att_engine", label="a", group="g")
    indices = fs.ReplicateIndices(11, 9)
    grids = fs.replicate_grids(grid, indices)
    assert grids.shape == (9, 5, 100)
    seeds, draws = indices.seeds("g"), indices.draws
    for b in range(9):
        assert py_grid(grid.values, list(seeds[b]), list(draws[b])) == grids[b].tolist()


def test_two_arms_of_one_group_get_the_same_seed_choice_and_two_groups_do_not() -> None:
    marker = [dict(r, att_engine=float(r["seed"])) for r in synthetic_rows(0.0, 1.0, 7)]
    indices = fs.ReplicateIndices(13, 50)
    left = fs.replicate_grids(fs.arm_grid(marker, field="att_engine", label="l", group="paired"), indices)
    right = fs.replicate_grids(fs.arm_grid(marker, field="att_engine", label="r", group="paired"), indices)
    alone = fs.replicate_grids(fs.arm_grid(marker, field="att_engine", label="x", group="alone"), indices)
    assert (left[:, :, 0] == right[:, :, 0]).all()
    assert not (left[:, :, 0] == alone[:, :, 0]).all()


# ----------------------------------------------------------------------------------------------------------------------
# The estimators, in the documented reduction order
# ----------------------------------------------------------------------------------------------------------------------


def test_the_mean_and_the_iqm_follow_the_documented_reduction_order_exactly() -> None:
    grid = fs.arm_grid(synthetic_rows(101.0, 3.0, 8), field="att_engine", label="a", group="g")
    indices = fs.ReplicateIndices(17, 12)
    grids = fs.replicate_grids(grid, indices)
    means, iqms = fs.grid_means(grids), fs.grid_iqms(grids)
    for b in range(12):
        replicate = grids[b].tolist()
        assert means[b] == py_mean(replicate)
        assert iqms[b] == py_iqm(replicate)


def test_the_point_estimates_are_the_same_formulas_at_the_identity() -> None:
    grid = fs.arm_grid(synthetic_rows(101.0, 3.0, 9), field="att_engine", label="a", group="g")
    point = fs.identity_grid(grid)
    assert point.shape == (1, 5, 100)
    assert fs.grid_means(point)[0] == py_mean(grid.values.tolist())
    assert fs.grid_iqms(point)[0] == py_iqm(grid.values.tolist())


def test_the_iqm_of_a_broadcast_run_equals_the_mean_of_its_middle_fifty_as_rationals() -> None:
    grid = fs.arm_grid(synthetic_rows(300.0, 5.0, 10, seeds=[None]), field="att_engine", label="ft", group=None)
    five = sorted(Fraction(v) for row in grid.values.tolist() for v in row)
    one = sorted(Fraction(v) for v in grid.stored[0].tolist())
    assert sum(five[125:375]) / 250 == sum(one[25:75]) / 50


def test_combine_sums_coefficient_times_values_left_to_right_from_zero() -> None:
    rng = np.random.default_rng(14)
    columns = [rng.normal(100.0, 5.0, size=31) for _ in range(5)]
    got = fs.combine(list(zip((-2, -1, 0, 1, 2), columns)))
    for b in range(31):
        total = 0.0
        for c, column in zip((-2, -1, 0, 1, 2), columns):
            total = total + c * float(column[b])
        assert got[b] == total
        assert got[b] == rank_contrast({k: float(column[b]) for k, column in zip((1, 2, 5, 10, 20), columns)})
    difference = fs.combine([(1, columns[0]), (-1, columns[1])])
    assert (difference == columns[0] - columns[1]).all()


def test_the_percentage_is_formed_inside_each_replicate() -> None:
    rng = np.random.default_rng(15)
    gap, level = rng.normal(-2.0, 1.0, size=40), rng.normal(150.0, 3.0, size=40)
    got = fs.percentage(gap, level)
    assert [float(v) for v in got] == [(float(g) / float(lv)) * 100.0 for g, lv in zip(gap, level)]


def test_the_fraction_is_the_registered_function_in_each_replicate_and_counts_its_denominators() -> None:
    rng = np.random.default_rng(16)
    reference = rng.normal(101.3, 0.8, size=200)
    dt = rng.normal(100.7, 0.2, size=200)
    arm = rng.normal(100.9, 0.2, size=200)
    dt[5] = reference[5]
    values, nonpositive, zero = fs.fraction_values(reference, arm, dt)
    denominators = reference - dt
    assert nonpositive == int((denominators <= 0).sum()) and zero == 1 and nonpositive > 1
    assert math.isnan(values[5])
    for b in range(200):
        if b != 5:
            assert values[b] == recovered_fraction(float(reference[b]), float(arm[b]), float(dt[b]))


@pytest.mark.parametrize(("nonpositive", "count", "expected"),
                         [(9, 400, True), (10, 400, False), (0, 10_000, True), (249, 10_000, True), (250, 10_000, False)])
def test_a_fraction_is_bounded_while_fewer_than_2_5_percent_of_its_denominators_are_not_positive(
    nonpositive: int, count: int, expected: bool,
) -> None:
    assert fs.bounded(nonpositive, count) is expected


def test_the_percentile_interval_is_the_two_order_statistics() -> None:
    rng = np.random.default_rng(18)
    values = rng.normal(0.0, 1.0, size=10_000)
    assert fs.percentile_interval(values) == py_interval([float(v) for v in values])
    ordered = sorted(float(v) for v in values)
    assert fs.percentile_interval(values) == (ordered[249], ordered[9749])
    small = rng.normal(0.0, 1.0, size=40)
    assert fs.percentile_interval(small) == (sorted(small.tolist())[0], sorted(small.tolist())[38])
    with pytest.raises(ValueError, match="finite"):
        fs.percentile_interval(np.array([0.0, float("nan"), 1.0]))


# ----------------------------------------------------------------------------------------------------------------------
# Readings
# ----------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("low", "high", "expected"),
    [(-2.0, -1.0, "faster"), (1.0, 2.0, "slower"), (-1.0, 1.0, "level"), (0.0, 0.0, "level"), (-1.0, 0.0, "level"),
     (0.0, 1.0, "level"), (-1e-300, -1e-301, "faster")],
)
def test_side_of_zero(low: float, high: float, expected: str) -> None:
    assert fs.side_of_zero(low, high) == expected


def test_the_a6_interval_verdict_agrees_with_both_registered_functions_on_symmetric_intervals() -> None:
    means = [float(m) for m in np.linspace(-2.0, 2.0, 161)] + [-DELTA_ATT, DELTA_ATT, 0.0, -0.3263, 0.3263]
    halves = [0.0, 0.05, 0.3, 0.3, DELTA_ATT, 1.0]
    checked = 0
    for mean in means:
        for half in halves:
            low, high = mean - half, mean + half
            assert fs.a6_interval_verdict(low, high) == equivalence_verdict(mean, half)
            assert fs.a6_interval_verdict(low, high, neutral=True) == delta_verdict(mean, half)
            checked += 1
    assert checked == 166 * 6
    assert fs.a6_interval_verdict(-DELTA_ATT, DELTA_ATT) == "matches"
    assert fs.a6_interval_verdict(-2.0, -DELTA_ATT) == "inconclusive_at_this_power"
    assert fs.a6_interval_verdict(-2.0, -0.7) == "dt_genuinely_better"
    assert fs.a6_interval_verdict(0.7, 2.0) == "baseline_genuinely_better"
    assert fs.a6_interval_verdict(0.7, 2.0, neutral=True) == "right_genuinely_better"


def test_the_a6_reading_withholds_a_verdict_the_margin_s_rounding_or_proximity_would_decide() -> None:
    """The registered guards (``offline_baselines.baselines_artifact`` and the P4.5 artifact): a verdict that differs
    between DELTA_ATT and DELTA_ATT_DERIVATION, or an end within DELTA_PROXIMITY_TOLERANCE of the margin, is withheld."""
    from offline.offline_baselines import DELTA_ATT_DERIVATION, DELTA_PROXIMITY_TOLERANCE

    clear = fs.a6_reading(-0.46, 0.07)
    assert clear["verdict"] == clear["verdict_at_registered_delta"] == "matches" and clear["withheld"] is None
    assert clear["distance_from_interval_ends_to_delta"] == min(abs(-0.46 + DELTA_ATT), abs(-0.46 - DELTA_ATT),
                                                                abs(0.07 + DELTA_ATT), abs(0.07 - DELTA_ATT))
    near = fs.a6_reading(-0.2, DELTA_ATT - DELTA_PROXIMITY_TOLERANCE / 2)
    assert near["verdict"] is None and near["verdict_at_registered_delta"] == "matches"
    assert "within" in near["withheld"]
    between = (DELTA_ATT + DELTA_ATT_DERIVATION) / 2
    rounding = fs.a6_reading(-0.2, between)
    assert rounding["verdict_at_registered_delta"] == "matches"
    assert rounding["verdict_at_full_precision_delta"] == "inconclusive_at_this_power"
    assert rounding["verdict"] is None and "rounding" in rounding["withheld"]
    neutral = fs.a6_reading(DELTA_ATT + 0.0004, 2.0, neutral=True)
    assert neutral["verdict"] is None and neutral["verdict_at_registered_delta"] == "right_genuinely_better"
    edge = fs.a6_reading(0.0, DELTA_ATT - DELTA_PROXIMITY_TOLERANCE * 1.5)
    assert edge["verdict"] == "matches" and edge["withheld"] is None


def test_the_a6_interval_verdict_reads_an_asymmetric_interval_by_its_two_ends() -> None:
    assert fs.a6_interval_verdict(-0.62, 0.10) == "matches"
    assert fs.a6_interval_verdict(-0.64, 0.10) == "inconclusive_at_this_power"
    assert fs.a6_interval_verdict(0.62, 0.70) == "inconclusive_at_this_power"
    assert fs.a6_interval_verdict(0.63, 0.70) == "baseline_genuinely_better"


@pytest.mark.parametrize(
    ("low", "high", "above_zero", "below_one"),
    [(1.86, 1.92, True, False), (0.87, 0.90, True, True), (-0.1, 0.2, False, True), (0.5, 1.0, True, False)],
)
def test_rho_reading_is_h3_s_two_inequalities_on_the_interval(low: float, high: float, above_zero: bool,
                                                             below_one: bool) -> None:
    assert fs.rho_reading(low, high) == {"rho > 0": above_zero, "rho < 1": below_one}


def test_a_working_value_averages_the_stored_seeds_not_the_broadcast_rows() -> None:
    """The register's estimator: one value per draw for a run per draw.  For this value numpy's mean of five copies
    is not the value itself, so averaging the broadcast rows would change the working number."""
    from offline.dt_gate import mean_ci95

    value = 238.58357738604312
    assert float(np.mean(np.array([value] * 5, dtype=np.float64))) != value
    run = fs.arm_grid([{"seed": None, "draw_id": d, "att_engine": value} for d in DRAWS], field="att_engine",
                      label="run", group=None)
    expected = mean_ci95([value] * 100)
    working = fs.working_combination([(1, run)])
    assert (working["mean"], working["std"]) == (expected.mean, expected.std)


# ----------------------------------------------------------------------------------------------------------------------
# One quantity end to end, against the plain-Python route
# ----------------------------------------------------------------------------------------------------------------------

LEARNER = fs.ArmRef("syn", "learner", "creation")
OTHER = fs.ArmRef("syn", "other", "creation")
CONTROLLER = fs.ArmRef("syn", "controller", "creation")
FIXED = fs.ArmRef("syn", "fixed", "creation")
REPLAY = fs.ArmRef("syn", "replay", "creation")


def synthetic_store() -> FakeStore:
    fixed_rows = synthetic_rows(380.0, 4.0, 21, seeds=[None])
    replay_rows = [dict(r, seed=s) for s in SEEDS for r in fixed_rows]
    return FakeStore({
        LEARNER: fs.arm_grid(synthetic_rows(100.0, 1.5, 19), field="att_engine", label=LEARNER.label, group="learner"),
        OTHER: fs.arm_grid(synthetic_rows(100.4, 1.5, 22), field="att_engine", label=OTHER.label, group="other"),
        CONTROLLER: fs.arm_grid(synthetic_rows(101.0, 2.0, 20), field="att_engine", label=CONTROLLER.label,
                                group="controller"),
        FIXED: fs.arm_grid(fixed_rows, field="att_engine", label=FIXED.label, group=None),
        REPLAY: fs.arm_grid(replay_rows, field="att_engine", label=REPLAY.label, group="replay"),
    })


def test_a_gap_end_to_end_equals_the_plain_python_route() -> None:
    store = synthetic_store()
    quantity = fs.Quantity("syn.gap", 1, "31", "gap", "creation", ((1, LEARNER), (-1, CONTROLLER)), CONTROLLER,
                           fs.READING_SIDE_OF_ZERO)
    indices = fs.ReplicateIndices(31, 60)
    result = fs.evaluate_quantity(quantity, store, indices)
    a, c = store.arm(LEARNER).values, store.arm(CONTROLLER).values
    gaps, pcts, iqm_gaps, iqm_pcts = [], [], [], []
    for b in range(60):
        ga = py_grid(a, list(indices.seeds("learner")[b]), list(indices.draws[b]))
        gc = py_grid(c, list(indices.seeds("controller")[b]), list(indices.draws[b]))
        gap = (0.0 + 1 * py_mean(ga)) + -1 * py_mean(gc)
        iqm_gap = (0.0 + 1 * py_iqm(ga)) + -1 * py_iqm(gc)
        gaps.append(gap)
        pcts.append((gap / py_mean(gc)) * 100.0)
        iqm_gaps.append(iqm_gap)
        iqm_pcts.append((iqm_gap / py_iqm(gc)) * 100.0)
    point_gap = (0.0 + py_mean(a.tolist())) + -1 * py_mean(c.tolist())
    assert result["point"] == point_gap
    assert tuple(result["ci95"]) == py_interval(gaps)
    assert result["pct"]["point"] == (point_gap / py_mean(c.tolist())) * 100.0
    assert tuple(result["pct"]["ci95"]) == py_interval(pcts)
    assert tuple(result["iqm"]["ci95"]) == py_interval(iqm_gaps)
    assert tuple(result["iqm_pct"]["ci95"]) == py_interval(iqm_pcts)
    assert result["reading"] == {"side_of_zero": fs.side_of_zero(*py_interval(gaps))}
    assert result["n_replicates"] == 60


def test_a_gap_s_working_value_is_the_register_s_estimator_with_the_controller_s_level() -> None:
    from offline.dt_gate import mean_ci95

    store = synthetic_store()
    quantity = fs.Quantity("syn.gap", 1, "31", "gap", "creation", ((1, LEARNER), (-1, CONTROLLER)), CONTROLLER,
                           fs.READING_SIDE_OF_ZERO)
    a, c = store.arm(LEARNER).stored, store.arm(CONTROLLER).stored
    per_draw_a = [float(np.mean(np.array(a[:, k], dtype=np.float64))) for k in range(100)]
    per_draw_c = [float(np.mean(np.array(c[:, k], dtype=np.float64))) for k in range(100)]
    cell = mean_ci95([x - y for x, y in zip(per_draw_a, per_draw_c)])
    level = float(np.mean(np.asarray(per_draw_c, dtype=np.float64)))
    working = fs.working_value(quantity, store)
    assert (working["mean"], working["ci95_low"], working["ci95_high"]) == (cell.mean, cell.mean - cell.ci95,
                                                                           cell.mean + cell.ci95)
    assert working["pct"] == {"point": (100.0 * cell.mean) / level, "ci95_low": (100.0 * (cell.mean - cell.ci95)) / level,
                              "ci95_high": (100.0 * (cell.mean + cell.ci95)) / level}


def test_a_fraction_s_working_ends_hold_the_dt_s_margin_at_its_point() -> None:
    store = synthetic_store()
    quantity = fs.Quantity("syn.fraction", 2, "2", "fraction", "creation",
                           ((0, CONTROLLER), (0, OTHER), (0, LEARNER)), None, fs.READING_NONE)
    working = fs.working_value(quantity, store)
    margin = fs.working_combination([(1, store.arm(LEARNER)), (-1, store.arm(CONTROLLER))])["mean"]
    difference = fs.working_combination([(1, store.arm(LEARNER)), (-1, store.arm(OTHER))])
    assert working["at_ends_of_dt_minus_bc_interval"] == sorted(
        [(margin - difference["ci95_low"]) / margin, (margin - difference["ci95_high"]) / margin])
    levels = [float(np.mean(np.asarray([float(np.mean(np.array(store.arm(r).stored[:, k], dtype=np.float64)))
                                         for k in range(100)], dtype=np.float64))) for r in (CONTROLLER, OTHER, LEARNER)]
    assert working["point"] == recovered_fraction(*levels)


def test_an_a6_difference_carries_its_verdict_and_its_guard() -> None:
    store = synthetic_store()
    quantity = fs.Quantity("syn.diff", 2, "2", "difference", "creation", ((1, LEARNER), (-1, OTHER)), None,
                           fs.READING_A6)
    result = fs.evaluate_quantity(quantity, store, fs.ReplicateIndices(34, 60))
    guard = fs.a6_reading(*result["ci95"])
    assert result["a6_guard"] == guard and result["reading"] == {"a6": guard["verdict"]}
    working = fs.working_value(quantity, store)
    assert working["a6_guard"] == fs.a6_reading(working["ci95_low"], working["ci95_high"])
    assert working["reading"] == {"a6": working["a6_guard"]["verdict"]}


def test_an_exact_replay_gives_exactly_zero_in_every_replicate_and_reads_level() -> None:
    store = synthetic_store()
    quantity = fs.Quantity("syn.replay", 1, "31", "gap", "creation", ((1, REPLAY), (-1, FIXED)), FIXED,
                           fs.READING_SIDE_OF_ZERO)
    result = fs.evaluate_quantity(quantity, store, fs.ReplicateIndices(32, 80))
    assert result["point"] == 0.0 and tuple(result["ci95"]) == (0.0, 0.0)
    assert tuple(result["iqm"]["ci95"]) == (0.0, 0.0) and tuple(result["pct"]["ci95"]) == (0.0, 0.0)
    assert result["reading"] == {"side_of_zero": "level"}


def test_a_fraction_end_to_end_reports_its_denominators_and_bounds() -> None:
    store = synthetic_store()
    quantity = fs.Quantity("syn.fraction", 2, "2", "fraction", "creation",
                           ((0, CONTROLLER), (0, OTHER), (0, LEARNER)), None, fs.READING_NONE)
    indices = fs.ReplicateIndices(33, 400)
    result = fs.evaluate_quantity(quantity, store, indices)
    means, iqms = {}, {}
    for ref, group in ((CONTROLLER, "controller"), (OTHER, "other"), (LEARNER, "learner")):
        values = store.arm(ref).values
        grids = [py_grid(values, list(indices.seeds(group)[b]), list(indices.draws[b])) for b in range(400)]
        means[ref] = [py_mean(g) for g in grids]
        iqms[ref] = [py_iqm(g) for g in grids]
    denominators = [means[CONTROLLER][b] - means[LEARNER][b] for b in range(400)]
    nonpositive = sum(1 for d in denominators if d <= 0)
    assert 0 < nonpositive < 400
    assert result["nonpositive_denominators"] == nonpositive and result["zero_denominators"] == 0
    assert result["bounded"] == (nonpositive * 1000 < 25 * 400)
    expected = [recovered_fraction(means[CONTROLLER][b], means[OTHER][b], means[LEARNER][b]) for b in range(400)]
    assert tuple(result["ci95"]) == py_interval(expected)
    expected_iqm = [recovered_fraction(iqms[CONTROLLER][b], iqms[OTHER][b], iqms[LEARNER][b]) for b in range(400)]
    assert tuple(result["iqm"]["ci95"]) == py_interval(expected_iqm)
    point = recovered_fraction(py_mean(store.arm(CONTROLLER).values.tolist()), py_mean(store.arm(OTHER).values.tolist()),
                               py_mean(store.arm(LEARNER).values.tolist()))
    assert result["point"] == point
    assert result["reading"] == {}


def test_the_artifact_carries_every_quantity_and_the_monte_carlo_difference() -> None:
    store = synthetic_store()
    quantities = (
        fs.Quantity("syn.gap", 1, "31", "gap", "creation", ((1, LEARNER), (-1, CONTROLLER)), CONTROLLER,
                    fs.READING_SIDE_OF_ZERO),
        fs.Quantity("syn.diff", 2, "2", "difference", "creation", ((1, LEARNER), (-1, REPLAY)), None, fs.READING_A6),
    )
    artifact = fs.build_artifact(store, seed=41, check_seed=42, n_replicates=50, quantities=quantities)
    assert artifact["format_version"] == fs.FORMAT_VERSION
    assert [entry["qid"] for entry in artifact["quantities"]] == ["syn.gap", "syn.diff"]
    largest: dict[str, float] = {}
    for q in quantities:
        first = fs.evaluate_quantity(q, store, fs.ReplicateIndices(41, 50))
        second = fs.evaluate_quantity(q, store, fs.ReplicateIndices(42, 50))
        for key, family in (("ci95", "seconds/mean"), ("iqm", "seconds/iqm"), ("pct", "percent/mean"),
                            ("iqm_pct", "percent/iqm")):
            if key not in first:
                continue
            a = first[key] if key == "ci95" else first[key]["ci95"]
            b = second[key] if key == "ci95" else second[key]["ci95"]
            for end in range(2):
                largest[family] = max(largest.get(family, 0.0), abs(a[end] - b[end]))
    assert artifact["monte_carlo"]["check_seed"] == 42
    by_family = artifact["monte_carlo"]["by_unit_and_estimator"]
    assert sorted(by_family) == sorted(largest)
    assert {f: v["largest_abs_difference_between_interval_ends"] for f, v in by_family.items()} == largest
    assert by_family["percent/mean"]["n_intervals"] == 1 and by_family["seconds/mean"]["n_intervals"] == 2
    assert artifact["method"]["n_replicates"] == 50 and artifact["method"]["seed"] == 41


_DETERMINISM_SCRIPT = (
    "import hashlib, offline.final_statistic as fs, tests.test_p8_1_final_statistic as t\n"
    "q = (fs.Quantity('syn.gap', 1, '31', 'gap', 'creation', ((1, t.LEARNER), (-1, t.CONTROLLER)), t.CONTROLLER,\n"
    "                 fs.READING_SIDE_OF_ZERO),)\n"
    "a = fs.build_artifact(t.synthetic_store(), seed=5, check_seed=6, n_replicates=30, quantities=q)\n"
    "print(hashlib.sha256(fs.serialise(a)).hexdigest())\n"
)


def test_build_artifact_gives_the_same_bytes_in_separate_processes() -> None:
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    digests = [subprocess.run([sys.executable, "-c", _DETERMINISM_SCRIPT], cwd=root, capture_output=True, text=True,
                              check=True).stdout.strip() for _ in range(2)]
    quantities = (fs.Quantity("syn.gap", 1, "31", "gap", "creation", ((1, LEARNER), (-1, CONTROLLER)), CONTROLLER,
                              fs.READING_SIDE_OF_ZERO),)
    here = hashlib.sha256(fs.serialise(fs.build_artifact(synthetic_store(), seed=5, check_seed=6, n_replicates=30,
                                                         quantities=quantities))).hexdigest()
    assert digests[0] == digests[1] == here and len(here) == 64


def test_write_once_writes_atomically_refuses_other_bytes_and_creates_no_directory(tmp_path: Any) -> None:
    destination = tmp_path / "out.json"
    path = fs.write_once({"a": 1}, destination)
    assert path == destination and destination.read_bytes() == b'{\n "a": 1\n}\n'
    assert fs.write_once({"a": 1}, destination) == destination
    with pytest.raises(ValueError, match="different bytes"):
        fs.write_once({"a": 2}, destination)
    assert destination.read_bytes() == b'{\n "a": 1\n}\n'
    missing = tmp_path / "absent" / "out.json"
    with pytest.raises(FileNotFoundError, match="does not exist"):
        fs.write_once({"a": 1}, missing)
    assert not (tmp_path / "absent").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.json"]
