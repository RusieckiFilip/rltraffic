"""P8.1 -- the paper's final statistic: a hierarchical bootstrap over training seeds and demand draws.

Format versions: the artifact ``docs/data/p8_1_final_statistic.json`` is ``p8.1-final-statistic/1.0``; row 8's
per-episode file ``docs/data/p8_1_context_sweep_cells.json`` is ``p8.1-context-sweep-cells/1.0``.

WHAT IS COMPUTED, AND WHO DECIDED IT
------------------------------------
The list of quantities is the paper track's (``paper/LOGIC_M2.md`` version 2.13, "The final statistic: what it is
computed for", parts 1-5); the method is the author's (LOGIC_M2 versions 2.11-2.13 and his decisions of 2026-11-28);
``docs/plans/p8.1.md`` restates both, with the choices it had to make.  This module adds no quantity and no reading.

ALIGNMENT CONVENTION
--------------------
Every arm is a matrix of ``N_SLOTS`` = 5 seed slots (rows, the stored seeds in ascending order) by the 100 held-out
draws (columns, draw 1000 in column 0 through draw 1099 in column 99).  An arm stored as one run per draw (seed
``None``, or one stored seed held fixed) is that run broadcast to five identical rows.  Row ``j`` of an arm and row
``j`` of another arm of the SAME seed group are resampled together; rows of different groups never are.

THE REDUCTION ORDER (an independent route can repeat it and must get the same floats)
------------------------------------------------------------------------------------
In replicate ``b`` an arm's grid is ``G[j, k] = X[s_j, d_k]`` with ``s`` the group's five resampled seed slots (the
identity for an arm that is not resampled) and ``d`` the 100 resampled draw columns shared by every arm.

- mean: ``col = G[0, :]; col = col + G[j, :]`` for j = 1..4; ``per_draw = col / 5``; ``acc = per_draw[0];
  acc = acc + per_draw[k]`` for k = 1..99; ``mean = acc / 100``;
- IQM: the 500 values sorted ascending; ``acc = sorted[125]; acc = acc + sorted[i]`` for i = 126..374;
  ``iqm = acc / 250``;
- a combination of arms (a difference, a gap, row 8's contrast): ``total = 0.0; total = total + c * M`` over the
  terms in their declared order (the order of ``offline.context_sweep.rank_contrast``);
- a percentage: ``(gap / level) * 100.0`` in each replicate, ``level`` the controller's mean in that replicate;
- the recovered fraction: ``(reference - arm) / (reference - dt)``, as ``offline_baselines.recovered_fraction``;
- the 95 % interval: the ``ceil(0.025 B)``-th and ``ceil(0.975 B)``-th of the ``B`` sorted replicate values
  (the 250th and 9,750th of 10,000; Efron & Tibshirani 1993, section 13.3; numpy's ``inverted_cdf``).

THE WORKING VALUES (the register's estimator, beside every final value)
----------------------------------------------------------------------
Per draw the mean over the STORED seeds (``numpy.mean`` of the ascending-seed column, as
``offline.context_sweep.per_draw_means`` and ``offline.dt_gate._per_draw_means`` form it), the per-draw combination in
the terms' order, then ``offline.dt_gate.mean_ci95`` over the 100 draws; for rho the transfer artifacts' own route
(``offline.transfer_curve._seed_means_by_draw``: ``sum / len`` of the cells' ``rho_e_sumo``).

Nothing here computes a replicate on real records unless :func:`build_artifact` is called; the CLI's ``compute``
refuses to run before the tag ``p8.1-plan`` exists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

from offline.offline_baselines import (
    DELTA_ATT,
    DELTA_ATT_DERIVATION,
    DELTA_PROXIMITY_TOLERANCE,
    VERDICT_BASELINE_BETTER,
    VERDICT_DT_BETTER,
    VERDICT_INCONCLUSIVE,
    VERDICT_LEFT_BETTER,
    VERDICT_MATCHES,
    VERDICT_PAIR_INCONCLUSIVE,
    VERDICT_RIGHT_BETTER,
    VERDICT_WITHIN_DELTA,
    recovered_fraction,
)

__all__ = [
    "ARTIFACT_NAME",
    "ArmGrid",
    "ArmRef",
    "CHECK_SEED",
    "DRAWS",
    "FORMAT_VERSION",
    "N_REPLICATES",
    "N_SLOTS",
    "PRIMARY_SEED",
    "Quantity",
    "ROW8_FILE_NAME",
    "ROW8_FORMAT_VERSION",
    "RecordStore",
    "ReplicateIndices",
    "SEEDS",
    "a6_interval_verdict",
    "arm_grid",
    "build_artifact",
    "bounded",
    "build_row8_cells",
    "combine",
    "declared_list_digest",
    "declared_quantities",
    "draw_indices",
    "evaluate_quantity",
    "fraction_values",
    "grid_iqms",
    "grid_means",
    "group_seed_indices",
    "main",
    "percentage",
    "percentile_interval",
    "replicate_grids",
    "require_clean_tree",
    "require_plan_tag",
    "rho_reading",
    "row8_cells_payload",
    "seed_group",
    "serialise",
    "sha256_file",
    "side_of_zero",
    "working_combination",
    "working_value",
    "write_once",
]

FORMAT_VERSION = "p8.1-final-statistic/1.0"
ROW8_FORMAT_VERSION = "p8.1-context-sweep-cells/1.0"
ARTIFACT_NAME = "p8_1_final_statistic.json"
ROW8_FILE_NAME = "p8_1_context_sweep_cells.json"
PLAN_PATH = "docs/plans/p8.1.md"
#: The tag of the plan the computation follows: the first plan (``p8.1-plan``) as amended by A1, before any number.
PLAN_TAG = "p8.1-plan-a1"
LABEL = (
    "written after all results and before the final numbers; neither pre-registered nor confirmatory "
    "(docs/plans/p8.1.md); PREREGISTRATION.md A27(a) and A27(j) hand this statistic to the paper track"
)

#: The held-out pool (D4) and the training seeds (A27(a)).
DRAWS: tuple[int, ...] = tuple(range(1000, 1100))
SEEDS: tuple[int, ...] = (101, 202, 303, 404, 505)
N_SLOTS = 5
N_REPLICATES = 10_000
#: The generator seeds, written in the plan before any replicate exists (section 3.4).
PRIMARY_SEED = 20261128
CHECK_SEED = 20261129
#: The interval's ranks as integer fractions of B: ceil(25 B / 1000) and ceil(975 B / 1000).
CI_LOWER_PER_MILLE = 25
CI_UPPER_PER_MILLE = 975
#: The positions of the IQM's middle half in a sorted 500-value replicate (125 cut from each end).
IQM_START = 125
IQM_STOP = 375

#: The clocks and the record field each reads (``docs/plans/p8.1.md`` section 2.2).
CLOCK_FIELDS: dict[str, str] = {"creation": "att_engine", "entry": "att_ours", "sumo": "e_sumo", "rho": "rho_e_sumo"}
#: ``p4_3_rtg.json`` stores the entry clock under the field that carried ``att_ours`` before A11.
P4_3_ENTRY_FIELD = "att_horizon"

#: The five ``p9_1_*`` record files, in ``register_check.py``'s order: a key is taken from the first file holding it.
P9_1_FILES: tuple[str, ...] = (
    "p9_1_iql_targets.json",
    "p9_1_random_fresh.json",
    "p9_1_mixture.json",
    "p9_1_exposure_parity.json",
    "p9_1_budget.json",
)
#: Every other source and its file.
SOURCE_FILES: dict[str, str] = {
    "p9_3": "p9_3_hz4x4.json",
    "p4_3": "p4_3_rtg.json",
    "p5_3b": "p5_3b_nortg.json",
    "row8": ROW8_FILE_NAME,
    "p7_3a": "p7_3a_zero_shot.json",
    "p7_3d": "p7_3d_grid4x4.json",
    "p9_4": "p9_4_zero_shot.json",
    "p9_2": "p9_2_sumo_anchors.json",
}
SUMO_CELL_SOURCES: frozenset[str] = frozenset({"p7_3a", "p7_3d", "p9_4"})
#: p9_4's declared anchor source (``p9_4_zero_shot.json``, ``anchor_source``): the registered pair of p9_2's anchors.
P9_4_ANCHOR_SCENARIO = "cityflow1x1"
SWEEP_ARTIFACT_NAME = "p5_3c_context_sweep.json"

#: Row 8: the five context lengths, the registered rank contrast (A26(d)) and the sweep's arms.
ROW8_CONTEXT_LENGTHS: tuple[int, ...] = (1, 2, 5, 10, 20)
ROW8_CONTRAST: tuple[int, ...] = (-2, -1, 0, 1, 2)
ROW8_ARMS: tuple[str, ...] = tuple(f"mappo1000_k{k}_b64" for k in ROW8_CONTEXT_LENGTHS)
ROW8_FIELDS: tuple[str, ...] = ("att_engine", "att_ours", "created", "entered", "never_entered")
ROW8_CELLS_DIR = "output/p5_3c/cells"

#: Arms with nothing to resample: fixed-time and MaxPressure in CityFlow (one run per draw on the single
#: intersection; five identical stored seeds on the two 4x4 networks, checked under ``==`` at load) and the SUMO anchors.
DETERMINISTIC_ARMS: frozenset[tuple[str, str]] = frozenset({
    ("p9_1", "p4_6:behaviour@fixedtime"),
    ("p9_1", "p4_6:behaviour@maxpressure"),
    ("p9_1", "p5_2:behaviour@fixedtime"),
    ("p9_1", "p5_2:behaviour@maxpressure"),
    ("p9_3", "p9_3:behaviour@fixedtime"),
    ("p9_3", "p9_3:behaviour@maxpressure"),
    ("p7_3a", "anchor/fixedtime"),
    ("p7_3a", "anchor/maxpressure"),
    ("p7_3d", "anchor/fixedtime"),
    ("p7_3d", "anchor/maxpressure"),
    ("p9_2", "cityflow1x1/fixedtime"),
    ("p9_2", "cityflow1x1/maxpressure"),
})

#: The seed groups with more than one arm (``docs/plans/p8.1.md`` section 3.3, with the evidence).  Every other
#: resampled arm is a group of its own, named ``<source>:<key>``.
PAIRED_GROUPS: dict[str, frozenset[tuple[str, str]]] = {
    "hz1x1_best_tier_dt": frozenset({
        ("p9_1", "p4_4:madt"),
        ("p9_1", "p4_4:bc"),
        ("p4_3", "dt_g0"),
        ("p4_3", "dt_g5"),
        ("p7_3a", "mappo1000/b_mean_k100"),
        ("row8", "mappo1000_k1_b64"),
        ("row8", "mappo1000_k2_b64"),
        ("row8", "mappo1000_k5_b64"),
        ("row8", "mappo1000_k10_b64"),
        ("row8", "mappo1000_k20_b64"),
        ("p5_3b", "dt_nortg@mappo1000"),
    }),
    "hz1x1_best_tier_100k": frozenset({
        ("p9_1", "p9_1:hz1x1:dt_100k@mappo1000"),
        ("p9_1", "p9_1:hz1x1:bc_100k@mappo1000"),
    }),
    "grid4x4_best_tier_onehead_dt": frozenset({
        ("p9_1", "p5_1:dt_nomix@grid4x4_mappo1000"),
        ("p9_1", "p5_1:dt_spatial@grid4x4_mappo1000"),
    }),
}

#: The module docstring's reduction order, carried into the artifact.
REDUCTION_ORDER: dict[str, str] = {
    "grid": "G[j, k] = X[s_j, d_k]: s the group's five seed slots (the identity when not resampled), d the shared draws",
    "mean": "col = G[0]; col = col + G[j] for j = 1..4; per_draw = col / 5; acc = per_draw[0]; "
            "acc = acc + per_draw[k] for k = 1..99; mean = acc / 100",
    "iqm": "the 500 values sorted ascending; acc = sorted[125]; acc = acc + sorted[i] for i = 126..374; iqm = acc / 250",
    "combination": "total = 0.0; total = total + c * M over the terms in their declared order",
    "percentage": "(gap / level) * 100.0 in each replicate, level the controller's mean in that replicate",
    "fraction": "(reference - arm) / (reference - dt), as offline_baselines.recovered_fraction",
    "interval": "the ceil(0.025 B)-th and ceil(0.975 B)-th of the B sorted replicate values",
}

READING_SIDE_OF_ZERO = "side_of_zero"
READING_A6 = "a6"
READING_A6_NEUTRAL = "a6_neutral"
READING_RHO = "rho"
READING_NONE = "none"
READINGS: tuple[str, ...] = (READING_SIDE_OF_ZERO, READING_A6, READING_A6_NEUTRAL, READING_RHO, READING_NONE)
KINDS: tuple[str, ...] = ("gap", "difference", "contrast", "rho", "fraction")


@dataclass(frozen=True)
class ArmRef:
    """One arm on one clock: its source, its key there, the clock, and a stored seed held fixed (or ``None``)."""

    source: str
    key: str
    clock: str
    seed: int | None = None

    @property
    def label(self) -> str:
        held = "" if self.seed is None else f"[seed {self.seed}]"
        return f"{self.source}:{self.key}{held}|{self.clock}"


@dataclass(frozen=True)
class ArmGrid:
    """An arm's values on one clock: ``values`` is (5 seed slots, 100 draws) float64; ``stored`` the stored rows."""

    label: str
    group: str | None
    stored_seeds: tuple[int | None, ...]
    stored: np.ndarray
    values: np.ndarray

    @property
    def n_seeds(self) -> int:
        """The number of stored seeds (5), or 1 for a run per draw."""
        return len(self.stored_seeds)


@dataclass(frozen=True)
class Quantity:
    """One value of the list.  ``terms`` are (coefficient, arm) in their summation order; a gap's ``controller`` is
    the denominator of its percentage; a fraction's terms are (reference, arm, dt) with coefficient 0."""

    qid: str
    part: int
    row: str
    kind: str
    clock: str
    terms: tuple[tuple[int, ArmRef], ...]
    controller: ArmRef | None
    reading: str
    note: str = ""


# ======================================================================================================================
# Records -> grids
# ======================================================================================================================


def seed_group(ref: ArmRef) -> str | None:
    """The seed group *ref* is resampled in, or ``None`` when it is not resampled."""
    if ref.seed is not None or (ref.source, ref.key) in DETERMINISTIC_ARMS:
        return None
    for name, members in PAIRED_GROUPS.items():
        if (ref.source, ref.key) in members:
            return name
    return f"{ref.source}:{ref.key}"


def _finite_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def _frozen(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array


def arm_grid(
    rows: Sequence[Mapping[str, Any]],
    *,
    field: str,
    label: str,
    group: str | None,
    deterministic: bool = False,
    hold_seed: int | None = None,
) -> ArmGrid:
    """Build an arm's grid from per-episode records, refusing any incomplete or inconsistent set.

    The records must hold *field* as a finite number on every (seed, draw), the seeds exactly :data:`SEEDS` or one run
    per draw (seed ``None``), the draws exactly :data:`DRAWS`, each (seed, draw) exactly once.  A held seed and a
    deterministic arm are never resampled (``group`` must be ``None``); a deterministic arm's stored seeds must be
    identical under ``==`` on every draw.
    """
    if hold_seed is not None and group is not None:
        raise ValueError(f"{label}: a held seed is never resampled, so its group must be None, not {group!r}")
    if deterministic and group is not None:
        raise ValueError(f"{label}: a deterministic arm has nothing to resample, so its group must be None, "
                         f"not {group!r}")
    counts: Counter[tuple[Any, Any]] = Counter()
    values: dict[tuple[Any, Any], float] = {}
    for row in rows:
        if field not in row:
            raise ValueError(f"{label}: a record has no field {field!r}")
        value = row[field]
        if not _finite_number(value):
            raise ValueError(f"{label}: {field} of seed {row.get('seed')!r}, draw {row.get('draw_id')!r} is not a "
                             f"finite number: {value!r}")
        key = (row["seed"], row["draw_id"])
        counts[key] += 1
        values[key] = float(value)
    seed_set = {seed for seed, _ in counts}
    if seed_set == {None}:
        stored_seeds: tuple[int | None, ...] = (None,)
    elif seed_set == set(SEEDS):
        stored_seeds = SEEDS
    else:
        raise ValueError(f"{label}: the stored seeds are {sorted(seed_set, key=str)}, not {list(SEEDS)} or one run "
                         "per draw")
    draw_set = {draw for _, draw in counts}
    if draw_set != set(DRAWS):
        raise ValueError(f"{label}: the draws are not exactly {DRAWS[0]}-{DRAWS[-1]} ({len(draw_set)} distinct, "
                         f"{sorted(draw_set - set(DRAWS))[:3]} outside)")
    wrong = [key for key in product(stored_seeds, DRAWS) if counts.get(key, 0) != 1]
    if wrong:
        raise ValueError(f"{label}: every (seed, draw) must appear exactly once; {len(wrong)} do not (first "
                         f"{wrong[:3]})")
    if hold_seed is not None:
        if hold_seed not in stored_seeds:
            raise ValueError(f"{label}: seed {hold_seed} is not stored (stored: {list(stored_seeds)})")
        stored_seeds = (hold_seed,)
    stored = np.array([[values[(seed, draw)] for draw in DRAWS] for seed in stored_seeds], dtype=np.float64)
    if stored.shape[0] == 1 and group is not None:
        raise ValueError(f"{label}: a run per draw has nothing to resample, so its group must be None, not {group!r}")
    if deterministic and stored.shape[0] > 1:
        if not all((stored[j] == stored[0]).all() for j in range(1, stored.shape[0])):
            raise ValueError(f"{label}: a deterministic arm's stored seeds are not identical on every draw")
    grid = np.repeat(stored, N_SLOTS, axis=0) if stored.shape[0] == 1 else stored.copy()
    return ArmGrid(label=label, group=group, stored_seeds=stored_seeds, stored=_frozen(stored), values=_frozen(grid))


# ======================================================================================================================
# The replicate indices
# ======================================================================================================================


def _check_replicates(n_replicates: int) -> int:
    count = int(n_replicates)
    if isinstance(n_replicates, bool) or count != n_replicates or count < 1:
        raise ValueError(f"the number of replicates must be a positive integer, got {n_replicates!r}")
    return count


def _group_key(group: str) -> int:
    """The first eight bytes of sha256(group) as a big-endian integer: the group's spawn key."""
    return int.from_bytes(hashlib.sha256(group.encode("utf-8")).digest()[:8], "big")


def draw_indices(seed: int, n_replicates: int) -> np.ndarray:
    """The shared draw columns of every replicate: (n_replicates, 100) int64."""
    count = _check_replicates(n_replicates)
    generator = np.random.default_rng(np.random.SeedSequence(int(seed), spawn_key=(0,)))
    return generator.integers(0, len(DRAWS), size=(count, len(DRAWS))).astype(np.int64)


def group_seed_indices(seed: int, group: str, n_replicates: int) -> np.ndarray:
    """A seed group's slots in every replicate: (n_replicates, 5) int64, independent of every other group's."""
    count = _check_replicates(n_replicates)
    if not isinstance(group, str) or not group:
        raise ValueError(f"a seed group is a non-empty name, got {group!r}")
    generator = np.random.default_rng(np.random.SeedSequence(int(seed), spawn_key=(1, _group_key(group))))
    return generator.integers(0, N_SLOTS, size=(count, N_SLOTS)).astype(np.int64)


class ReplicateIndices:
    """The analysis's replicate indices: the draws once, each group's seeds once (computed on first use).

    An arm's replicate means and IQMs are cached here too, so every quantity that reads an arm reads the same numbers.
    """

    def __init__(self, seed: int, n_replicates: int) -> None:
        self.seed = int(seed)
        self.n_replicates = _check_replicates(n_replicates)
        self._draws = _frozen(draw_indices(self.seed, self.n_replicates))
        self._identity = _frozen(np.tile(np.arange(N_SLOTS, dtype=np.int64), (self.n_replicates, 1)))
        self._seeds: dict[str, np.ndarray] = {}
        self._statistics: dict[tuple[str, str | None, str], tuple[np.ndarray, np.ndarray]] = {}

    @property
    def draws(self) -> np.ndarray:
        return self._draws

    def seeds(self, group: str | None) -> np.ndarray:
        """The group's (B, 5) seed slots; the identity for ``None`` (an arm that is not resampled)."""
        if group is None:
            return self._identity
        if group not in self._seeds:
            self._seeds[group] = _frozen(group_seed_indices(self.seed, group, self.n_replicates))
        return self._seeds[group]

    def groups(self) -> list[str]:
        """The groups whose seed slots have been drawn, sorted."""
        return sorted(self._seeds)

    def arm_statistics(self, arm: ArmGrid) -> tuple[np.ndarray, np.ndarray]:
        """The arm's (B,) replicate means and IQMs, computed once per arm."""
        key = (arm.label, arm.group, hashlib.sha256(arm.values.tobytes()).hexdigest())
        if key not in self._statistics:
            grids = replicate_grids(arm, self)
            self._statistics[key] = (_frozen(grid_means(grids)), _frozen(grid_iqms(grids)))
        return self._statistics[key]


def replicate_grids(arm: ArmGrid, indices: ReplicateIndices) -> np.ndarray:
    """(B, 5, 100): the arm's grid in every replicate, ``G[b, j, k] = X[s[b, j], d[b, k]]``."""
    seeds = indices.seeds(arm.group)
    draws = indices.draws
    return arm.values[seeds[:, :, None], draws[:, None, :]]


def identity_grid(arm: ArmGrid) -> np.ndarray:
    """(1, 5, 100): the arm's grid at the identity indices, the point estimate's input."""
    return np.array(arm.values[None, :, :], dtype=np.float64)


# ======================================================================================================================
# The estimators
# ======================================================================================================================


def _check_grids(grids: np.ndarray) -> np.ndarray:
    array = np.asarray(grids, dtype=np.float64)
    if array.ndim != 3 or array.shape[1:] != (N_SLOTS, len(DRAWS)):
        raise ValueError(f"replicate grids are (B, {N_SLOTS}, {len(DRAWS)}), got {array.shape}")
    return array


def grid_means(grids: np.ndarray) -> np.ndarray:
    """The mean of each replicate grid, in the module's reduction order."""
    array = _check_grids(grids)
    column = array[:, 0, :].copy()
    for j in range(1, N_SLOTS):
        column = column + array[:, j, :]
    per_draw = column / N_SLOTS
    total = per_draw[:, 0].copy()
    for k in range(1, len(DRAWS)):
        total = total + per_draw[:, k]
    return total / len(DRAWS)


def grid_iqms(grids: np.ndarray) -> np.ndarray:
    """The IQM of each replicate grid: the mean of the middle 250 of its 500 sorted values."""
    array = _check_grids(grids)
    ordered = np.sort(array.reshape(array.shape[0], -1), axis=1)
    total = ordered[:, IQM_START].copy()
    for i in range(IQM_START + 1, IQM_STOP):
        total = total + ordered[:, i]
    return total / (IQM_STOP - IQM_START)


def combine(terms: Sequence[tuple[int, np.ndarray]]) -> np.ndarray:
    """``total = 0.0; total = total + c * values`` over *terms* in order."""
    if not terms:
        raise ValueError("a combination needs at least one term")
    total: np.ndarray | None = None
    for coefficient, values in terms:
        array = np.asarray(values, dtype=np.float64)
        if total is None:
            total = np.zeros_like(array)
        total = total + coefficient * array
    assert total is not None
    return total


def percentage(gap: np.ndarray, level: np.ndarray) -> np.ndarray:
    """``(gap / level) * 100.0``, elementwise."""
    return (np.asarray(gap, dtype=np.float64) / np.asarray(level, dtype=np.float64)) * 100.0


def fraction_values(reference: np.ndarray, arm: np.ndarray, dt: np.ndarray) -> tuple[np.ndarray, int, int]:
    """The recovered fraction per replicate, and the counts of denominators that are <= 0 and exactly 0.

    ``(reference - arm) / (reference - dt)``, the arithmetic of ``offline_baselines.recovered_fraction``; a replicate
    whose denominator is exactly 0 has no fraction and carries NaN.
    """
    ref = np.asarray(reference, dtype=np.float64)
    numerator = ref - np.asarray(arm, dtype=np.float64)
    denominator = ref - np.asarray(dt, dtype=np.float64)
    zero = int((denominator == 0.0).sum())
    nonpositive = int((denominator <= 0.0).sum())
    safe = np.where(denominator == 0.0, 1.0, denominator)
    values = np.where(denominator == 0.0, np.nan, numerator / safe)
    return values, nonpositive, zero


def bounded(nonpositive: int, count: int) -> bool:
    """A fraction's interval is bounded when fewer than 2.5 % of its replicates have a denominator <= 0, i.e. when
    the denominator's own percentile interval stays above zero (``docs/plans/p8.1.md``, choice C3)."""
    return int(nonpositive) * 1000 < CI_LOWER_PER_MILLE * int(count)


def percentile_interval(values: np.ndarray) -> tuple[float, float]:
    """The 95 % percentile interval: the ceil(0.025 B)-th and ceil(0.975 B)-th of the sorted values."""
    array = np.asarray(values, dtype=np.float64).ravel()
    if array.size == 0:
        raise ValueError("no replicate values")
    if not np.isfinite(array).all():
        raise ValueError(f"{int((~np.isfinite(array)).sum())} replicate values are not finite")
    ordered = np.sort(array)
    count = int(array.size)
    lower = -(-count * CI_LOWER_PER_MILLE // 1000)
    upper = -(-count * CI_UPPER_PER_MILLE // 1000)
    return float(ordered[lower - 1]), float(ordered[upper - 1])


# ======================================================================================================================
# Readings
# ======================================================================================================================


def side_of_zero(low: float, high: float) -> str:
    """``faster`` below zero, ``slower`` above, ``level`` otherwise (the register's Conventions)."""
    if float(high) < 0.0:
        return "faster"
    if float(low) > 0.0:
        return "slower"
    return "level"


def a6_interval_verdict(low: float, high: float, *, neutral: bool = False, delta: float | None = None) -> str:
    """A6's rule with A7(ii)'s fourth outcome on an interval ``[low, high]``.

    The arithmetic of ``offline_baselines.equivalence_verdict`` (``neutral=False``) and ``delta_verdict``
    (``neutral=True``), which take a symmetric half-width: ``[-delta, +delta]`` closed, below and above strict.
    """
    margin = DELTA_ATT if delta is None else float(delta)
    lo, hi = float(low), float(high)
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
        raise ValueError(f"[{low!r}, {high!r}] is not an interval")
    if lo >= -margin and hi <= margin:
        return VERDICT_WITHIN_DELTA if neutral else VERDICT_MATCHES
    if hi < -margin:
        return VERDICT_LEFT_BETTER if neutral else VERDICT_DT_BETTER
    if lo > margin:
        return VERDICT_RIGHT_BETTER if neutral else VERDICT_BASELINE_BETTER
    return VERDICT_PAIR_INCONCLUSIVE if neutral else VERDICT_INCONCLUSIVE


def rho_reading(low: float, high: float) -> dict[str, bool]:
    """H3's two inequalities on rho's interval: entirely above 0, entirely below 1."""
    return {"rho > 0": float(low) > 0.0, "rho < 1": float(high) < 1.0}


def a6_reading(low: float, high: float, *, neutral: bool = False) -> dict[str, Any]:
    """A6's verdict under the registered guards (``offline_baselines.baselines_artifact`` and the P4.5 artifact).

    The verdict at ``DELTA_ATT`` and at ``DELTA_ATT_DERIVATION``, and the distance of the interval's ends from
    ``+/- DELTA_ATT``.  Where the two verdicts differ, or an end lies within ``DELTA_PROXIMITY_TOLERANCE`` of the margin,
    the registered code refuses to emit a verdict ("report the CI and the distance instead"); here the verdict is
    WITHHELD (``None``) with the reason, so one such interval does not stop the other 128 values.
    """
    lo, hi = float(low), float(high)
    verdict = a6_interval_verdict(lo, hi, neutral=neutral)
    alternative = a6_interval_verdict(lo, hi, neutral=neutral, delta=DELTA_ATT_DERIVATION)
    distance = min(abs(lo + DELTA_ATT), abs(lo - DELTA_ATT), abs(hi + DELTA_ATT), abs(hi - DELTA_ATT))
    reasons = []
    if verdict != alternative:
        reasons.append(f"the verdict depends on delta's rounding ({verdict} at {DELTA_ATT}, {alternative} at "
                       f"{DELTA_ATT_DERIVATION})")
    if distance <= DELTA_PROXIMITY_TOLERANCE:
        reasons.append(f"an interval end lies {distance:.3e} from the margin, within {DELTA_PROXIMITY_TOLERANCE}")
    return {"verdict": None if reasons else verdict, "verdict_at_registered_delta": verdict,
            "verdict_at_full_precision_delta": alternative, "distance_from_interval_ends_to_delta": distance,
            "withheld": "; ".join(reasons) if reasons else None}


def _reading(rule: str, low: float, high: float) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """The reading of an interval and, for A6's rule, its guard record."""
    if rule == READING_SIDE_OF_ZERO:
        return {"side_of_zero": side_of_zero(low, high)}, None
    if rule in (READING_A6, READING_A6_NEUTRAL):
        guard = a6_reading(low, high, neutral=rule == READING_A6_NEUTRAL)
        return {rule: guard["verdict"]}, guard
    if rule == READING_RHO:
        return {"rho": rho_reading(low, high)}, None
    if rule == READING_NONE:
        return {}, None
    raise ValueError(f"no reading rule {rule!r}")


# ======================================================================================================================
# The committed records
# ======================================================================================================================


class RecordStore:
    """The committed records of ``docs/plans/p8.1.md`` section 2.1, each file read once, on first use."""

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self._json: dict[str, Any] = {}
        self._digests: dict[str, str] = {}
        self._p9_1: dict[str, Any] | None = None
        self._p9_1_files: dict[str, tuple[str, ...]] = {}
        self._grids: dict[ArmRef, ArmGrid] = {}

    def _load(self, name: str) -> Any:
        if name not in self._json:
            raw = (self.data_dir / name).read_bytes()
            self._digests[name] = hashlib.sha256(raw).hexdigest()
            self._json[name] = json.loads(raw)
        return self._json[name]

    def inputs(self) -> dict[str, str]:
        """``{file: sha256}`` of every file read so far."""
        return dict(sorted(self._digests.items()))

    def _p9_1_records(self) -> dict[str, Any]:
        if self._p9_1 is None:
            merged: dict[str, Any] = {}
            files: dict[str, tuple[str, ...]] = {}
            for name in P9_1_FILES:
                for key, rows in self._load(name)["records"].items():
                    if key in merged:
                        if merged[key] != rows:
                            raise ValueError(f"record key {key!r}: {name} and {files[key][0]} differ; a key held by "
                                             "two files must hold identical records")
                        files[key] = files[key] + (name,)
                    else:
                        merged[key] = rows
                        files[key] = (name,)
            self._p9_1, self._p9_1_files = merged, files
        return self._p9_1

    def source_files(self, ref: ArmRef) -> tuple[str, ...]:
        """The committed file(s) *ref* is read from (every ``p9_1_*`` file holding the key)."""
        if ref.source == "p9_1":
            self._p9_1_records()
            if ref.key not in self._p9_1_files:
                raise ValueError(f"no p9_1 record key {ref.key!r}")
            return self._p9_1_files[ref.key]
        if ref.source not in SOURCE_FILES:
            raise ValueError(f"no source {ref.source!r}")
        if ref.source == "p9_4" and ref.clock == "rho":
            return SOURCE_FILES["p9_4"], SOURCE_FILES["p9_2"]
        return (SOURCE_FILES[ref.source],)

    def _cityflow_field(self, ref: ArmRef) -> str:
        if ref.clock not in ("creation", "entry"):
            raise ValueError(f"{ref.label}: a CityFlow record has the creation or the entry clock, not {ref.clock!r}")
        return CLOCK_FIELDS[ref.clock]

    def _anchors(self, ref: ArmRef) -> tuple[dict[int, float], dict[int, float]]:
        """The registered anchors (fixed-time at k = 4, MaxPressure per-link) of every draw, on ``e_sumo``."""
        if ref.source == "p9_4":
            by_draw = self._load(SOURCE_FILES["p9_2"])["anchors"]["sumo"][P9_4_ANCHOR_SCENARIO]["by_draw"]
            fixed = {int(d): float(v["fixedtime"]["e_sumo"]) for d, v in by_draw.items()}
            pressure = {int(d): float(v["maxpressure"]["e_sumo"]) for d, v in by_draw.items()}
            return fixed, pressure
        cells = self._load(SOURCE_FILES[ref.source])["cells"]
        fixed = {int(c["draw_id"]): float(c["e_sumo"]) for c in cells if c["arm"] == "fixedtime" and c.get("subject") is None}
        pressure = {int(c["draw_id"]): float(c["e_sumo"]) for c in cells
                    if c["arm"] == "maxpressure" and c.get("subject") is None}
        return fixed, pressure

    def _rows(self, ref: ArmRef) -> tuple[list[dict[str, Any]], str]:
        if ref.clock not in CLOCK_FIELDS:
            raise ValueError(f"{ref.label}: no clock {ref.clock!r}")
        if ref.source == "p9_1":
            records = self._p9_1_records()
            if ref.key not in records:
                raise ValueError(f"no p9_1 record key {ref.key!r}")
            return list(records[ref.key]), self._cityflow_field(ref)
        if ref.source == "p9_3":
            return list(self._load(SOURCE_FILES["p9_3"])["episodes"][ref.key]), self._cityflow_field(ref)
        if ref.source == "p4_3":
            if ref.clock != "entry":
                raise ValueError(f"{ref.label}: p4_3_rtg.json holds the entry clock only ({P4_3_ENTRY_FIELD})")
            points = [p for p in self._load(SOURCE_FILES["p4_3"])["points"] if p["point_key"] == ref.key]
            if len(points) != 1:
                raise ValueError(f"{ref.label}: {len(points)} points named {ref.key!r} in p4_3_rtg.json")
            return list(points[0]["episodes"]), P4_3_ENTRY_FIELD
        if ref.source == "p5_3b":
            episodes = self._load(SOURCE_FILES["p5_3b"])["episodes"]
            return [e for e in episodes if e["arm"] == ref.key], self._cityflow_field(ref)
        if ref.source == "row8":
            return [c for c in self._load(ROW8_FILE_NAME)["cells"] if c["arm"] == ref.key], self._cityflow_field(ref)
        if ref.source == "p9_2":
            if ref.clock != "sumo":
                raise ValueError(f"{ref.label}: an anchor holds the SUMO clock only")
            scenario, _, arm = ref.key.partition("/")
            by_draw = self._load(SOURCE_FILES["p9_2"])["anchors"]["sumo"][scenario]["by_draw"]
            return [{"seed": None, "draw_id": int(d), "e_sumo": v[arm]["e_sumo"]} for d, v in by_draw.items()], "e_sumo"
        if ref.source in SUMO_CELL_SOURCES:
            cells = self._load(SOURCE_FILES[ref.source])["cells"]
            if ref.key.startswith("anchor/"):
                if ref.clock != "sumo":
                    raise ValueError(f"{ref.label}: an anchor holds the SUMO clock only")
                arm = ref.key.split("/", 1)[1]
                return [c for c in cells if c["arm"] == arm and c.get("subject") is None], "e_sumo"
            subject, _, arm = ref.key.partition("/")
            rows = [c for c in cells if c.get("subject") == subject and c["arm"] == arm]
            if ref.clock == "sumo":
                return rows, "e_sumo"
            if ref.clock == "rho":
                self._verify_rho(ref, rows)
                return rows, "rho_e_sumo"
            raise ValueError(f"{ref.label}: a SUMO cell has the sumo or the rho clock, not {ref.clock!r}")
        raise ValueError(f"no source {ref.source!r}")

    def _verify_rho(self, ref: ArmRef, rows: Sequence[Mapping[str, Any]]) -> None:
        """Refuse a cell whose stored ``rho_e_sumo`` is not ``transfer_curve.rho`` of its draw's registered anchors."""
        from offline.transfer_curve import rho

        fixed, pressure = self._anchors(ref)
        for row in rows:
            draw = int(row["draw_id"])
            expected = rho(float(row["e_sumo"]), fixed[draw], pressure[draw])
            if row.get("rho_e_sumo") != expected:
                raise ValueError(f"{ref.label}: seed {row.get('seed')}, draw {draw}: the stored rho_e_sumo "
                                 f"{row.get('rho_e_sumo')!r} is not rho of its draw's registered anchors ({expected!r})")

    def arm(self, ref: ArmRef) -> ArmGrid:
        """*ref*'s grid, built once."""
        if ref not in self._grids:
            rows, field = self._rows(ref)
            self._grids[ref] = arm_grid(rows, field=field, label=ref.label, group=seed_group(ref),
                                        deterministic=(ref.source, ref.key) in DETERMINISTIC_ARMS, hold_seed=ref.seed)
        return self._grids[ref]

    def registered_verdicts(self) -> dict[str, Any]:
        """The registered tests among parts 4 and 5, copied verbatim from their artifacts (A27(a)); never recomputed."""
        sweep = self._load(SWEEP_ARTIFACT_NAME)
        p7_3a = self._load(SOURCE_FILES["p7_3a"])
        p7_3d = self._load(SOURCE_FILES["p7_3d"])
        p9_4 = self._load(SOURCE_FILES["p9_4"])
        best = next(e for e in p7_3a["rho"]["by_subject_arm"] if e["subject"] == "mappo1000" and e["arm"] == "b_mean_k100")
        return {
            "p4.row8": {"file": SWEEP_ARTIFACT_NAME, "registered_in": sweep["confirmatory"]["registered_in"],
                        "outcome": sweep["confirmatory"]["outcome"], "holm": sweep["confirmatory"]["family"]["holm"],
                        "tests": sweep["confirmatory"]["family"]["tests"]},
            "p4.row9.best_tier": {"file": SOURCE_FILES["p7_3a"], "h3": p7_3a["h3"],
                                  "paired_att.e_sumo.fixedtime": best["paired_att"]["e_sumo"]["fixedtime"]},
            "p4.row9.mix50_fresh": {"file": SOURCE_FILES["p9_4"], "label": p9_4["label"],
                                    "r1.calibrated.fixedtime_k4.e_sumo": p9_4["r1"]["calibrated"]["fixedtime_k4"]["e_sumo"],
                                    "r3.calibrated.registered.readings": p9_4["r3"]["calibrated"]["registered"]["readings"]},
            "p4.row10.grid4x4": {"file": SOURCE_FILES["p7_3d"], "h3": p7_3d["h3"],
                                 "paired_att.e_sumo.fixedtime": p7_3d["rho"]["registered_arm"]["paired_att"]["e_sumo"]["fixedtime"],
                                 "robustness_without_draws_1020_1042": p7_3d["robustness_without_draws_1020_1042"]},
        }


# ======================================================================================================================
# The list (docs/plans/p8.1.md section 4)
# ======================================================================================================================


def _gap(qid: str, part: int, row: str, clock: str, learner: ArmRef, controller: ArmRef, note: str = "") -> Quantity:
    return Quantity(qid, part, row, "gap", clock, ((1, learner), (-1, controller)), controller, READING_SIDE_OF_ZERO,
                    note)


def _difference(qid: str, part: int, row: str, clock: str, left: ArmRef, right: ArmRef, reading: str,
                note: str = "") -> Quantity:
    return Quantity(qid, part, row, "difference", clock, ((1, left), (-1, right)), None, reading, note)


def declared_quantities() -> tuple[Quantity, ...]:
    """The list's 129 values, in the order of ``docs/plans/p8.1.md`` section 4."""
    out: list[Quantity] = []

    def p91(key: str, clock: str, seed: int | None = None) -> ArmRef:
        return ArmRef("p9_1", key, clock, seed)

    def p93(key: str, clock: str) -> ArmRef:
        return ArmRef("p9_3", key, clock)

    hz_tiers: dict[str, tuple[dict[str, str], str]] = {
        "random_fresh": ({m: f"p9_1:hz1x1:{m}@random_fresh" for m in ("dt", "bc", "bc_top10", "iql")},
                         "p9_1:hz1x1:behaviour@random_fresh"),
        "fixedtime": ({m: f"p4_6:{m}@fixedtime" for m in ("dt", "bc", "bc_top10", "iql")}, "p4_6:behaviour@fixedtime"),
        "maxpressure": ({m: f"p4_6:{m}@maxpressure" for m in ("dt", "bc", "bc_top10", "iql")},
                        "p4_6:behaviour@maxpressure"),
        "mappo500": ({m: f"p4_6:{m}@mappo500" for m in ("dt", "bc", "bc_top10", "iql")}, "p4_6:behaviour@mappo500"),
        "mappo1000": ({"dt": "p4_4:madt", "bc": "p4_4:bc", "bc_top10": "p4_4:bc_top10", "iql": "p4_4:iql"},
                      "p4_4:mappo1000"),
    }
    matched = ("bc_m", "bc_top10_perix_m", "iql_m")
    grid_tiers: dict[str, tuple[dict[str, str], str]] = {
        "random_fresh": ({"dt_nomix": "p9_1:grid4x4:dt_nomix@random_fresh",
                          **{m: f"p9_1:grid4x4:{m}@random_fresh" for m in matched}},
                         "p9_1:grid4x4:behaviour@random_fresh"),
        "fixedtime": ({"dt_nomix": "p5_2:dt_nomix@fixedtime", **{m: f"p9_1:grid4x4:{m}@fixedtime" for m in matched}},
                      "p5_2:behaviour@fixedtime"),
        "maxpressure": ({"dt_nomix": "p5_2:dt_nomix@maxpressure",
                         **{m: f"p9_1:grid4x4:{m}@maxpressure" for m in matched}}, "p5_2:behaviour@maxpressure"),
        "mappo1000": ({"dt_nomix": "p5_1:dt_nomix@grid4x4_mappo1000",
                       **{m: f"p9_1:grid4x4:{m}@mappo1000" for m in matched}}, "p5_1:behaviour@grid4x4_mappo1000"),
    }
    hz44_tiers = ("random_fresh", "fixedtime", "maxpressure", "mappo1000")
    hz44_learners = ("dt_nomix", "bc_m", "bc_top10_perix_m", "iql_m")

    # Part 1, row 31: each learner against the controller that collected its data.
    for tier, (learners, controller) in hz_tiers.items():
        for m, key in learners.items():
            out.append(_gap(f"p1.hz1x1.{tier}.{m}.creation", 1, "31", "creation", p91(key, "creation"),
                            p91(controller, "creation")))
    for tier, (learners, controller) in grid_tiers.items():
        for m, key in learners.items():
            out.append(_gap(f"p1.grid4x4.{tier}.{m}.creation", 1, "31", "creation", p91(key, "creation"),
                            p91(controller, "creation")))
    for clock in ("creation", "entry"):
        for tier in hz44_tiers:
            for m in hz44_learners:
                out.append(_gap(f"p1.hz4x4.{tier}.{m}.{clock}", 1, "31", clock, p93(f"p9_3:{m}@{tier}", clock),
                                p93(f"p9_3:behaviour@{tier}", clock)))

    # Part 2, rows 2 and 3: the best single-intersection tier.
    for clock in ("creation", "entry"):
        dt, bc, pbc = p91("p4_4:madt", clock), p91("p4_4:bc", clock), p91("p4_4:bc_top10", clock)
        iql, iql_t = p91("p4_4:iql", clock), p91("p9_1:hz1x1:iql_t@mappo1000", clock)
        out.append(_difference(f"p2.row2.dt_minus_bc.{clock}", 2, "2", clock, dt, bc, READING_A6))
        out.append(Quantity(f"p2.row2.recovered_fraction.{clock}", 2, "2", "fraction", clock,
                            ((0, p91("p4_4:mappo1000", clock)), (0, bc), (0, dt)), None, READING_NONE,
                            "A6 clarified: (MAPPO@1000 - BC) / (MAPPO@1000 - DT), the five controllers together"))
        out.append(_difference(f"p2.row3.dt_minus_bc_top10.{clock}", 2, "3", clock, dt, pbc, READING_A6))
        out.append(_difference(f"p2.row3.dt_minus_iql.{clock}", 2, "3", clock, dt, iql, READING_A6))
        out.append(_difference(f"p2.row3.dt_minus_iql_t.{clock}", 2, "3", clock, dt, iql_t, READING_A6))
        out.append(_difference(f"p2.row3.bc_minus_bc_top10.{clock}", 2, "3", clock, bc, pbc, READING_A6_NEUTRAL,
                               "the experiment plan's failed forecast that %BC lands within the margin of BC"))
    for clock in ("creation", "entry"):
        dt100 = p91("p9_1:hz1x1:dt_100k@mappo1000", clock)
        for m in ("bc", "bc_top10", "iql"):
            out.append(_difference(f"p2.check_100k.dt_minus_{m}.{clock}", 2, "2-3", clock, dt100,
                                   p91(f"p9_1:hz1x1:{m}_100k@mappo1000", clock), READING_A6))
    best_prompt = ArmRef("p4_3", "dt_g0", "entry")
    out.append(_difference("p2.check_prompt.best_minus_registered.entry", 2, "2-3", "entry", best_prompt,
                           ArmRef("p4_3", "dt_g5", "entry"), READING_SIDE_OF_ZERO,
                           "dt_g0 chosen after the fact on the same draws; the same five networks (paired)"))
    for m, key in (("bc", "p4_4:bc"), ("bc_top10", "p4_4:bc_top10"), ("iql", "p4_4:iql")):
        out.append(_difference(f"p2.check_prompt.dt_minus_{m}.entry", 2, "2-3", "entry", best_prompt,
                               p91(key, "entry"), READING_A6,
                               "at dt_g0, the best of the nine declared prompts, chosen after the fact on the same draws"))

    # Part 3, beside row 31.
    for tier, (_, controller) in hz_tiers.items():
        out.append(_gap(f"p3.iql_t.hz1x1.{tier}.creation", 3, "31", "creation", p91(f"p9_1:hz1x1:iql_t@{tier}", "creation"),
                        p91(controller, "creation")))
    for tier, key in (("mappo1000", "p5_1:dt_spatial@grid4x4_mappo1000"), ("maxpressure", "p5_2:dt_spatial@maxpressure"),
                      ("fixedtime", "p5_2:dt_spatial@fixedtime")):
        out.append(_gap(f"p3.dt_spatial.grid4x4.{tier}.creation", 3, "31", "creation", p91(key, "creation"),
                        p91(grid_tiers[tier][1], "creation")))
    for m in ("dt", "bc", "bc_top10", "iql"):
        out.append(_gap(f"p3.overlap.hz1x1.mix_m1000_m500.{m}.creation", 3, "31", "creation",
                        p91(f"p9_1:hz1x1:{m}@mix_m1000_m500", "creation"), p91("p4_4:mappo1000", "creation"),
                        "against the overlap mixture's better controller, the five MAPPO controllers after 1,000 episodes"))
    out.append(_gap("p3.best_controller.hz1x1.mappo1000.dt.creation", 3, "5", "creation", p91("p4_4:madt", "creation"),
                    p91("p4_4:mappo1000", "creation", seed=202),
                    "the best of the five controllers by working creation-clock level, held fixed (not resampled)"))

    # Part 4, headline results.
    sweep = [ArmRef("row8", arm, "creation") for arm in ROW8_ARMS]
    out.append(Quantity("p4.row8.trend.creation", 4, "8", "contrast", "creation",
                        tuple(zip(ROW8_CONTRAST, sweep)), None, READING_SIDE_OF_ZERO,
                        "A26(d)'s rank contrast over K = 1, 2, 5, 10, 20; the five K arms paired"))
    out.append(_difference("p4.row8.k1_minus_k20.creation", 4, "8", "creation", sweep[0], sweep[-1],
                           READING_SIDE_OF_ZERO))
    grid_dt = p91("p5_1:dt_nomix@grid4x4_mappo1000", "creation")
    out.append(_difference("p4.row12.dt_minus_bc_m.creation", 4, "12", "creation", grid_dt,
                           p91("p9_1:grid4x4:bc_m@mappo1000", "creation"), READING_SIDE_OF_ZERO))
    out.append(_difference("p4.row12.dt_minus_iql_m.creation", 4, "12", "creation", grid_dt,
                           p91("p9_1:grid4x4:iql_m@mappo1000", "creation"), READING_SIDE_OF_ZERO))
    out.append(_difference("p4.row16.dt_spatial_minus_dt.creation", 4, "16", "creation",
                           p91("p5_1:dt_spatial@grid4x4_mappo1000", "creation"), grid_dt, READING_SIDE_OF_ZERO,
                           "one head; paired: the same windows under one seed"))
    out.append(_difference("p4.row27.dt_minus_dt_nortg.creation", 4, "27", "creation", p91("p4_4:madt", "creation"),
                           ArmRef("p5_3b", "dt_nortg@mappo1000", "creation"), READING_SIDE_OF_ZERO,
                           "paired: the same windows under one seed"))
    for qid_part, row, source, subject, fixed in (
        ("row9.best_tier", "9", "p7_3a", "mappo1000", ArmRef("p7_3a", "anchor/fixedtime", "sumo")),
        ("row9.mix50_fresh", "9", "p9_4", "mix50_fresh", ArmRef("p9_2", f"{P9_4_ANCHOR_SCENARIO}/fixedtime", "sumo")),
        ("row10.grid4x4", "10", "p7_3d", "mappo1000_dt_nomix_h4", ArmRef("p7_3d", "anchor/fixedtime", "sumo")),
    ):
        out.append(_difference(f"p4.{qid_part}.dt_minus_fixedtime.sumo", 4, row, "sumo",
                               ArmRef(source, f"{subject}/b_mean_k100", "sumo"), fixed, READING_SIDE_OF_ZERO,
                               "the fixed-time plan at the registered cycle (k = 4)"))
        out.append(Quantity(f"p4.{qid_part}.rho.sumo", 4, row, "rho", "sumo",
                            ((1, ArmRef(source, f"{subject}/b_mean_k100", "rho")),), None, READING_RHO,
                            "rho under the registered anchors, per cell as stored"))

    # Part 5, rows 1 and 23.
    fastest = {"random_fresh": "p9_1:hz1x1:iql@random_fresh", "fixedtime": "p4_6:iql@fixedtime",
               "maxpressure": "p4_6:iql@maxpressure", "mappo500": "p4_6:bc_top10@mappo500",
               "mappo1000": "p4_4:bc_top10", "mix_m1000_m500": "p9_1:hz1x1:iql@mix_m1000_m500"}
    dts = {**{tier: learners["dt"] for tier, (learners, _) in hz_tiers.items()},
           "mix_m1000_m500": "p9_1:hz1x1:dt@mix_m1000_m500"}
    for tier, other in fastest.items():
        out.append(_difference(f"p5.row1.hz1x1.{tier}.creation", 5, "1", "creation", p91(dts[tier], "creation"),
                               p91(other, "creation"), READING_SIDE_OF_ZERO,
                               "the learner fastest in the working numbers: its identity held fixed, its five "
                               "seeds resampled like any learner's"))
    for tier in ("mappo1000", "maxpressure", "fixedtime", "random_fresh"):
        for clock in ("creation", "entry"):
            out.append(_difference(f"p5.row23.hz4x4.{tier}.{clock}", 5, "23", clock,
                                   p93(f"p9_3:bc_top10_perix_m@{tier}", clock), p93(f"p9_3:dt_nomix@{tier}", clock),
                                   READING_SIDE_OF_ZERO))
    for q in out:
        if q.kind not in KINDS or q.reading not in READINGS:
            raise ValueError(f"{q.qid}: kind {q.kind!r} or reading {q.reading!r} is not declared")
    return tuple(out)


def declared_list_digest(quantities: Sequence[Quantity] | None = None) -> str:
    """The sha256 of the declared design in canonical JSON: every id, part, row, kind, clock, term, controller and
    reading, the paired seed groups and the arms that are not resampled.  The plan records it, so a change to the
    list or to the pairing after the author's approval shows."""
    chosen = tuple(quantities) if quantities is not None else declared_quantities()

    def arm(ref: ArmRef | None) -> list[Any] | None:
        return None if ref is None else [ref.source, ref.key, ref.clock, ref.seed]

    canonical = {
        "quantities": [[q.qid, q.part, q.row, q.kind, q.clock, [[c, arm(ref)] for c, ref in q.terms], arm(q.controller),
                        q.reading] for q in chosen],
        "paired_groups": {name: sorted(list(member) for member in members) for name, members in sorted(PAIRED_GROUPS.items())},
        "deterministic_arms": sorted(list(member) for member in DETERMINISTIC_ARMS),
    }
    return hashlib.sha256(json.dumps(canonical, separators=(",", ":"), sort_keys=True).encode("utf-8")).hexdigest()


# ======================================================================================================================
# Working values (the register's estimator)
# ======================================================================================================================


def _per_draw_seed_means(grid: ArmGrid) -> list[float]:
    """``numpy.mean`` of each draw's column of STORED values, seeds ascending, float64."""
    return [float(np.mean(np.array(grid.stored[:, k], dtype=np.float64))) for k in range(len(DRAWS))]


def _ci(series: Sequence[float]) -> dict[str, Any]:
    from offline.dt_gate import mean_ci95

    cell = mean_ci95(series)
    return {"n": cell.n, "mean": cell.mean, "std": cell.std, "ci95_low": cell.mean - cell.ci95,
            "ci95_high": cell.mean + cell.ci95}


def working_combination(terms: Sequence[tuple[int, ArmGrid]]) -> dict[str, Any]:
    """The register's estimator for a combination of arms: per-draw seed means over the STORED seeds, the per-draw
    combination in the terms' order, then ``offline.dt_gate.mean_ci95``."""
    means = [(coefficient, _per_draw_seed_means(grid)) for coefficient, grid in terms]
    series = []
    for k in range(len(DRAWS)):
        total = 0.0
        for coefficient, values in means:
            total = total + coefficient * values[k]
        series.append(total)
    return _ci(series)


def _level(grid: ArmGrid) -> float:
    return float(np.mean(np.asarray(_per_draw_seed_means(grid), dtype=np.float64)))


def working_value(quantity: Quantity, store: Any) -> dict[str, Any]:
    """The register's estimator: per-draw seed means, the per-draw combination, ``dt_gate.mean_ci95``."""
    if quantity.kind == "fraction":
        reference, arm, dt = (store.arm(ref) for _, ref in quantity.terms)
        margin = working_combination([(1, dt), (-1, reference)])["mean"]
        difference = working_combination([(1, dt), (-1, arm)])
        ends = sorted([(margin - difference["ci95_low"]) / margin, (margin - difference["ci95_high"]) / margin])
        return {"point": recovered_fraction(_level(reference), _level(arm), _level(dt)),
                "dt_minus_reference_mean": margin, "dt_minus_arm": difference,
                "at_ends_of_dt_minus_bc_interval": ends,
                "note": "the interval holds the DT's margin over its behaviour policy at its point estimate "
                        "(register_check.py's convention)"}
    if quantity.kind == "rho":
        grid = store.arm(quantity.terms[0][1])
        series = [sum(float(v) for v in grid.stored[:, k]) / grid.stored.shape[0] for k in range(len(DRAWS))]
        working = _ci(series)
    else:
        working = working_combination([(coefficient, store.arm(ref)) for coefficient, ref in quantity.terms])
    if quantity.kind == "gap":
        assert quantity.controller is not None
        level = _level(store.arm(quantity.controller))
        working["controller_level"] = level
        working["pct"] = {"point": (100.0 * working["mean"]) / level, "ci95_low": (100.0 * working["ci95_low"]) / level,
                          "ci95_high": (100.0 * working["ci95_high"]) / level}
    working["reading"], guard = _reading(quantity.reading, working["ci95_low"], working["ci95_high"])
    if guard is not None:
        working["a6_guard"] = guard
    return working


# ======================================================================================================================
# The final statistic
# ======================================================================================================================


def evaluate_quantity(quantity: Quantity, store: Any, indices: ReplicateIndices) -> dict[str, Any]:
    """The final statistic of one quantity: point, 95 % interval, IQM, percentage, reading."""
    count = indices.n_replicates
    terms = []
    for coefficient, ref in quantity.terms:
        grid = store.arm(ref)
        means, iqms = indices.arm_statistics(grid)
        point = identity_grid(grid)
        terms.append((coefficient, means, iqms, float(grid_means(point)[0]), float(grid_iqms(point)[0])))
    result: dict[str, Any] = {"qid": quantity.qid, "kind": quantity.kind, "clock": quantity.clock,
                              "n_replicates": count}
    if quantity.kind == "fraction":
        (_, m_ref, q_ref, p_ref, pq_ref), (_, m_arm, q_arm, p_arm, pq_arm), (_, m_dt, q_dt, p_dt, pq_dt) = terms
        values, nonpositive, zero = fraction_values(m_ref, m_arm, m_dt)
        iqm_values, iqm_nonpositive, iqm_zero = fraction_values(q_ref, q_arm, q_dt)
        result["point"] = recovered_fraction(p_ref, p_arm, p_dt)
        result["ci95"] = list(percentile_interval(values)) if zero == 0 else None
        result["nonpositive_denominators"] = nonpositive
        result["zero_denominators"] = zero
        result["bounded"] = bounded(nonpositive, count)
        result["iqm"] = {"point": recovered_fraction(pq_ref, pq_arm, pq_dt),
                         "ci95": list(percentile_interval(iqm_values)) if iqm_zero == 0 else None,
                         "nonpositive_denominators": iqm_nonpositive, "zero_denominators": iqm_zero,
                         "bounded": bounded(iqm_nonpositive, count)}
        result["reading"] = {}
        return result
    values = combine([(c, m) for c, m, _, _, _ in terms])
    iqm_values = combine([(c, q) for c, _, q, _, _ in terms])
    point = float(combine([(c, np.array([p])) for c, _, _, p, _ in terms])[0])
    iqm_point = float(combine([(c, np.array([pq])) for c, _, _, _, pq in terms])[0])
    low, high = percentile_interval(values)
    result["point"] = point
    result["ci95"] = [low, high]
    result["iqm"] = {"point": iqm_point, "ci95": list(percentile_interval(iqm_values))}
    if quantity.kind == "gap":
        assert quantity.controller is not None
        controller = store.arm(quantity.controller)
        c_means, c_iqms = indices.arm_statistics(controller)
        c_point = identity_grid(controller)
        result["pct"] = {"point": float(percentage(np.array([point]), grid_means(c_point))[0]),
                         "ci95": list(percentile_interval(percentage(values, c_means)))}
        result["iqm_pct"] = {"point": float(percentage(np.array([iqm_point]), grid_iqms(c_point))[0]),
                             "ci95": list(percentile_interval(percentage(iqm_values, c_iqms)))}
    result["reading"], guard = _reading(quantity.reading, low, high)
    if guard is not None:
        result["a6_guard"] = guard
    return result


def _interval_pairs(first: Mapping[str, Any], second: Mapping[str, Any]) -> Iterator[tuple[str, Sequence[float],
                                                                                                  Sequence[float]]]:
    if first.get("ci95") is not None and second.get("ci95") is not None:
        yield "ci95", first["ci95"], second["ci95"]
    for key in ("iqm", "pct", "iqm_pct"):
        if key in first and first[key].get("ci95") is not None and second[key].get("ci95") is not None:
            yield f"{key}.ci95", first[key]["ci95"], second[key]["ci95"]


#: The Monte Carlo check's families: one largest difference per unit and estimator, so seconds, percentages, rho and
#: the fraction are never compared with one another.
MONTE_CARLO_UNITS: dict[str, str] = {"gap": "seconds", "difference": "seconds", "contrast": "seconds", "rho": "rho",
                                     "fraction": "fraction"}


def monte_carlo_family(kind: str, path: str) -> str:
    """``<unit>/<estimator>`` of one interval: ``seconds/mean``, ``percent/iqm``, ``rho/mean``, ``fraction/iqm``..."""
    unit = "percent" if path.startswith(("pct", "iqm_pct")) else MONTE_CARLO_UNITS[kind]
    estimator = "iqm" if path.startswith("iqm") else "mean"
    return f"{unit}/{estimator}"


def field_of(ref: ArmRef) -> str:
    """The record field *ref* reads: the clock's, except the prompt sweep's entry clock (``att_horizon``)."""
    return P4_3_ENTRY_FIELD if ref.source == "p4_3" else CLOCK_FIELDS[ref.clock]


def _arm_entry(coefficient: int, ref: ArmRef, store: Any) -> dict[str, Any]:
    grid = store.arm(ref)
    return {"coefficient": coefficient, "label": ref.label, "source": ref.source, "key": ref.key, "clock": ref.clock,
            "field": field_of(ref), "held_seed": ref.seed, "files": list(store.source_files(ref)), "n_seeds": grid.n_seeds,
            "stored_seeds": list(grid.stored_seeds), "n_draws": len(DRAWS), "group": grid.group,
            "resampled": grid.group is not None}


def build_artifact(
    store: Any,
    *,
    seed: int = PRIMARY_SEED,
    check_seed: int = CHECK_SEED,
    n_replicates: int = N_REPLICATES,
    quantities: Sequence[Quantity] | None = None,
) -> dict[str, Any]:
    """The artifact: every quantity at *seed*, the Monte Carlo check at *check_seed*; *store* is a
    :class:`RecordStore` or anything with its ``arm``, ``source_files`` and ``inputs``.  Writes nothing."""
    chosen = tuple(quantities) if quantities is not None else declared_quantities()
    if int(seed) == int(check_seed):
        raise ValueError("the Monte Carlo check needs a second generator seed")
    primary = ReplicateIndices(seed, n_replicates)
    check = ReplicateIndices(check_seed, n_replicates)
    entries = []
    families: dict[str, dict[str, Any]] = {}
    for quantity in chosen:
        final = evaluate_quantity(quantity, store, primary)
        second = evaluate_quantity(quantity, store, check)
        for path, a, b in _interval_pairs(final, second):
            family = families.setdefault(monte_carlo_family(quantity.kind, path),
                                         {"largest_abs_difference_between_interval_ends": 0.0, "at": None,
                                          "n_intervals": 0})
            family["n_intervals"] += 1
            for end in (0, 1):
                gap = abs(float(a[end]) - float(b[end]))
                if gap > family["largest_abs_difference_between_interval_ends"]:
                    family["largest_abs_difference_between_interval_ends"] = gap
                    family["at"] = [quantity.qid, path, end]
        entries.append({
            "qid": quantity.qid, "part": quantity.part, "row": quantity.row, "kind": quantity.kind,
            "clock": quantity.clock, "reading_rule": quantity.reading, "note": quantity.note,
            "arms": [_arm_entry(c, ref, store) for c, ref in quantity.terms],
            "controller": None if quantity.controller is None else quantity.controller.label,
            "working": working_value(quantity, store),
            "final": final,
            "check_seed_intervals": {path: list(b) for path, _, b in _interval_pairs(final, second)},
        })
    groups: dict[str, list[str]] = {}
    for entry in entries:
        for arm in entry["arms"]:
            if arm["group"] is not None and arm["label"] not in groups.setdefault(arm["group"], []):
                groups[arm["group"]].append(arm["label"])
    registered = store.registered_verdicts() if hasattr(store, "registered_verdicts") else {}
    return {
        "format_version": FORMAT_VERSION,
        "label": LABEL,
        "plan": {"path": PLAN_PATH, "tag": PLAN_TAG},
        "method": {
            "n_replicates": primary.n_replicates, "seed": primary.seed, "check_seed": check.seed,
            "draws": [DRAWS[0], DRAWS[-1]], "seed_slots": N_SLOTS,
            "draw_indices": "default_rng(SeedSequence(seed, spawn_key=(0,))).integers(0, 100, size=(B, 100))",
            "seed_indices": "default_rng(SeedSequence(seed, spawn_key=(1, h(group)))).integers(0, 5, size=(B, 5)), "
                            "h = the first 8 bytes of sha256(group) as a big-endian integer",
            "interval": "the ceil(0.025 B)-th and ceil(0.975 B)-th of the sorted replicate values",
            "estimator": "the mean; the IQM beside it, deciding no reading",
            "reduction_order": REDUCTION_ORDER,
        },
        "groups": {name: sorted(members) for name, members in sorted(groups.items())},
        "inputs": store.inputs(),
        "quantities": entries,
        "monte_carlo": {"check_seed": check.seed, "by_unit_and_estimator": dict(sorted(families.items()))},
        "registered_verdicts": registered,
        "notes": [
            "Registered verdicts stay as their registered rules gave them (A27(a)); no new multiplicity correction.",
            "With five seeds the percentile bootstrap understates the spread between seeds.",
            "The point estimate of a difference equals the working point up to floating-point summation order; the "
            "interval is what changes.",
        ],
    }


# ======================================================================================================================
# Row 8's per-episode file
# ======================================================================================================================


def sha256_file(path: str | Path) -> str:
    """The sha256 of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _row8_reproduction(cells: Sequence[Mapping[str, Any]], artifact: Mapping[str, Any]) -> dict[str, Any]:
    """Refuse unless the cells reproduce the sweep artifact's per-draw means and per-seed contrasts under ``==``."""
    from offline import context_sweep as cs

    values = {(c["arm"], c["seed"], c["draw_id"]): c for c in cells}
    draws_equal, draws_compared = 0, 0
    for arm in ROW8_ARMS:
        for clock in ("att_engine", "att_ours"):
            means = cs.per_draw_means({(s, d): values[(arm, s, d)][clock] for s in SEEDS for d in DRAWS})
            stored = artifact["per_draw_means"][arm][clock]
            for draw in DRAWS:
                draws_compared += 1
                draws_equal += means[draw] == stored[str(draw)]
    if draws_equal != draws_compared:
        raise ValueError(f"the cells reproduce {draws_equal} of the sweep artifact's {draws_compared} per_draw_means "
                         "under ==; the file is not written")
    seeds_equal, seeds_compared = 0, 0
    for clock in ("att_engine", "att_ours"):
        block = artifact["per_seed"]["mappo1000"][clock]
        for seed in SEEDS:
            contrasts = [cs.rank_contrast({k: values[(f"mappo1000_k{k}_b64", seed, d)][clock]
                                           for k in ROW8_CONTEXT_LENGTHS}) for d in DRAWS]
            seeds_compared += 1
            seeds_equal += float(np.mean(np.asarray(contrasts, dtype=np.float64))) == block["seeds"][str(seed)]
    if seeds_equal != seeds_compared:
        raise ValueError(f"the cells reproduce {seeds_equal} of the sweep artifact's {seeds_compared} per_seed "
                         "contrasts under ==; the file is not written")
    return {"per_draw_means": {"n_compared": draws_compared, "n_equal": draws_equal},
            "per_seed": {"n_compared": seeds_compared, "n_equal": seeds_equal}}


def row8_cells_payload(
    cells_dir: str | Path,
    *,
    train_runs: Mapping[str, Mapping[str, Any]],
    sweep_artifact: Mapping[str, Any],
    inputs: Mapping[str, str],
) -> dict[str, Any]:
    """Row 8's per-episode payload from the 2,500 chunks of the five ``mappo1000_k*_b64`` arms; every refusal precedes
    the return, and the payload must reproduce *sweep_artifact*'s per-draw means and per-seed contrasts under ``==``.

    Each chunk is read by its declared name (``offline.context_sweep.declared_campaign_cells``), validated by
    ``offline.context_sweep.validate_chunk``, and must carry one of the artifact's chunk commits, one torch thread,
    the checkpoint the pinned training record names for its run, and the same demand as every other chunk on its
    draw.  Nothing is derived: each row is the chunk's ``episode`` values as stored.
    """
    from offline import context_sweep as cs

    directory = Path(cells_dir)
    if not directory.is_dir():
        raise ValueError(f"{directory} is not a directory")
    declared = [c for c in cs.declared_campaign_cells("sweep") if c.subject == "mappo1000" and c.batch == cs.BASE_BATCH]
    if len(declared) != len(ROW8_ARMS) * len(SEEDS) * len(DRAWS) or sorted({c.arm for c in declared}) != sorted(ROW8_ARMS):
        raise ValueError(f"the sweep declares {len(declared)} mappo1000 batch-64 cells, not the five arms' 2,500")
    missing = [c.name for c in declared if not (directory / c.name).is_file()]
    if missing:
        raise ValueError(f"{len(missing)} of the 2,500 chunks are absent from {directory} (first: {missing[:3]})")
    commits_allowed = [str(c) for c in sweep_artifact["provenance"]["chunk_code_commits"]]
    cells: list[dict[str, Any]] = []
    checkpoints: dict[str, dict[str, str]] = {}
    demand: dict[str, dict[str, str]] = {}
    commits: set[str] = set()
    for cell in declared:
        raw = (directory / cell.name).read_bytes()
        payload = json.loads(raw)
        cs.validate_chunk(payload, cell)
        if payload["code_commit"] not in commits_allowed:
            raise ValueError(f"{cell.name}: code_commit {payload['code_commit']} is not one of the sweep artifact's "
                             f"chunk_code_commits {commits_allowed}")
        if payload["torch_num_threads"] != 1:
            raise ValueError(f"{cell.name}: rolled on {payload['torch_num_threads']} torch threads, not one")
        assert cell.run is not None
        run = cell.run.name
        pinned = train_runs.get(run)
        found = {"path": payload["checkpoint"]["path"], "sha256": payload["checkpoint"]["sha256"]}
        if pinned is None or (found["path"], found["sha256"]) != (pinned["checkpoint"], pinned["checkpoint_sha256"]):
            raise ValueError(f"{cell.name}: its checkpoint {found} is not the one the pinned training record names for "
                             f"{run}")
        name = f"{cell.arm}_seed{cell.seed}"
        if checkpoints.setdefault(name, found) != found:
            raise ValueError(f"{cell.name}: its checkpoint differs from another chunk's of {name}")
        identity = {"config_sha256": payload["demand"]["config_sha256"], "flow_sha256": payload["demand"]["flow_sha256"]}
        if demand.setdefault(str(cell.draw_id), identity) != identity:
            raise ValueError(f"{cell.name}: its demand differs from another chunk's on draw {cell.draw_id}")
        commits.add(str(payload["code_commit"]))
        episode = payload["episode"]
        row: dict[str, Any] = {"arm": cell.arm, "k": cell.k, "batch": cell.batch, "seed": cell.seed,
                               "draw_id": cell.draw_id}
        for field in ROW8_FIELDS:
            if not _finite_number(episode.get(field)):
                raise ValueError(f"{cell.name}: episode.{field} is {episode.get(field)!r}, not a finite number")
            row[field] = episode[field]
        row["chunk_sha256"] = hashlib.sha256(raw).hexdigest()
        cells.append(row)
    reproduces = _row8_reproduction(cells, sweep_artifact)
    return {
        "format_version": ROW8_FORMAT_VERSION,
        "role": "Row 8's per-episode values (P8.1): the context sweep's five mappo1000 batch-64 arms, five seeds by "
                "the 100 held-out draws, copied from its raw chunks for the final statistic; "
                "docs/data/p5_3c_context_sweep.json keeps only per-draw means and per-seed contrasts",
        "alignment": "one row per (arm, seed, draw) episode: the chunk's episode values as stored, no value derived",
        "source": {"cells_dir": ROW8_CELLS_DIR, "chunk_format_version": cs.CELL_FORMAT_VERSION,
                   "chunk_code_commits": sorted(commits), "reader": "offline.context_sweep.validate_chunk on the "
                   "declared cell names", "artifact": f"docs/data/{SWEEP_ARTIFACT_NAME}",
                   "artifact_sha256": inputs["artifact_sha256"], "train_record": "docs/data/p5_3c_train.json",
                   "train_record_sha256": inputs["train_record_sha256"]},
        "arms": list(ROW8_ARMS),
        "seeds": list(SEEDS),
        "draws": [DRAWS[0], DRAWS[-1]],
        "fields": list(ROW8_FIELDS),
        "checkpoints": dict(sorted(checkpoints.items())),
        "demand": demand,
        "cells": cells,
        "reproduces": reproduces,
    }


def build_row8_cells(cells_dir: str | Path, data_dir: str | Path) -> dict[str, Any]:
    """Row 8's per-episode file from the context sweep's raw chunks; refuses before anything is written."""
    from offline import context_sweep as cs

    data = Path(data_dir)
    record = cs.load_train_record(data)
    artifact_path = data / SWEEP_ARTIFACT_NAME
    artifact = json.loads(artifact_path.read_bytes())
    pin = cs.TRAIN_RECORD_SHA256
    assert pin is not None
    return row8_cells_payload(cells_dir, train_runs=record["runs"], sweep_artifact=artifact,
                              inputs={"artifact_sha256": sha256_file(artifact_path), "train_record_sha256": pin})


# ======================================================================================================================
# Files and the command line
# ======================================================================================================================


def serialise(payload: Mapping[str, Any]) -> bytes:
    """The one serialisation of every file this module writes."""
    return (json.dumps(payload, indent=1, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def write_once(payload: Mapping[str, Any], destination: str | Path) -> Path:
    """Write *payload* as JSON once, atomically; the same bytes again is a no-op, other bytes are refused.

    Every check precedes the first byte written; no directory is created.
    """
    data = serialise(payload)
    path = Path(destination)
    if not path.parent.is_dir():
        raise FileNotFoundError(f"{path.parent} does not exist; nothing is created here")
    if path.exists():
        if path.read_bytes() == data:
            return path
        raise ValueError(f"{path} exists with different bytes; it is never overwritten")
    staged = path.parent / f".{path.name}.{os.getpid()}.partial"
    staged.write_bytes(data)
    os.replace(staged, path)
    return path


def _git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=repo_root, capture_output=True, text=True)


def require_plan_tag(repo_root: str | Path, tag: str = PLAN_TAG) -> str:
    """The commit of the plan's tag (:data:`PLAN_TAG`), refusing unless it exists and HEAD contains it."""
    root = Path(repo_root)
    found = _git(root, "rev-parse", "--verify", "--quiet", f"refs/tags/{tag}^{{commit}}")
    commit = found.stdout.strip()
    if found.returncode != 0 or not commit:
        raise ValueError(f"the tag {tag} does not exist in {root}: no replicate is computed before the plan is "
                         f"tagged ({PLAN_PATH})")
    if _git(root, "merge-base", "--is-ancestor", commit, "HEAD").returncode != 0:
        raise ValueError(f"HEAD in {root} does not contain the tagged plan {tag} at {commit}")
    return commit


def require_clean_tree(repo_root: str | Path) -> None:
    """Refuse a tree whose tracked files differ from HEAD: the artifact names one commit and must be that commit."""
    root = Path(repo_root)
    status = _git(root, "status", "--porcelain", "--untracked-files=no")
    if status.returncode != 0:
        raise ValueError(f"git status failed in {root}: {status.stderr.strip()}")
    if status.stdout.strip():
        raise ValueError(f"the tree in {root} has uncommitted changes to tracked files; the computation runs from a "
                         f"clean tree only:\n{status.stdout.strip()}")


def changed_since(repo_root: str | Path, commit: str, paths: Sequence[str]) -> dict[str, bool]:
    """For each path, whether it differs between *commit* and HEAD."""
    root = Path(repo_root)
    return {path: _git(root, "diff", "--quiet", commit, "HEAD", "--", path).returncode != 0 for path in paths}


def _format_number(value: float, decimals: int, *, sign: bool = True) -> str:
    text = f"{value:+.{decimals}f}" if sign else f"{value:.{decimals}f}"
    return text.replace("-", "−")


def _working_text(quantity: Quantity, working: Mapping[str, Any]) -> str:
    if quantity.kind == "fraction":
        low, high = working["at_ends_of_dt_minus_bc_interval"]
        return (f"{_format_number(working['point'], 4, sign=False)} ({_format_number(low, 2, sign=False)} to "
                f"{_format_number(high, 2, sign=False)} at the ends of DT − BC's interval)")
    decimals = 3 if quantity.kind == "rho" else 2
    text = (f"{_format_number(working['mean'], decimals, sign=quantity.kind != 'rho')} "
            f"[{_format_number(working['ci95_low'], decimals, sign=quantity.kind != 'rho')}, "
            f"{_format_number(working['ci95_high'], decimals, sign=quantity.kind != 'rho')}]")
    if quantity.kind == "gap":
        pct = working["pct"]
        text += (f"; {_format_number(pct['point'], 1)} % [{_format_number(pct['ci95_low'], 1)}, "
                 f"{_format_number(pct['ci95_high'], 1)}]")
    return text


def _terms_text(quantity: Quantity, store: Any) -> str:
    def name(ref: ArmRef) -> str:
        files = store.source_files(ref)
        extra = f" (+{len(files) - 1} identical)" if len(files) > 1 and ref.source == "p9_1" else ""
        held = "" if ref.seed is None else f", seed {ref.seed} only"
        return f"`{files[0]}` `{ref.key}`{held}{extra}"

    if quantity.kind == "fraction":
        reference, arm, dt = (ref for _, ref in quantity.terms)
        return f"({name(reference)} − {name(arm)}) / ({name(reference)} − {name(dt)})"
    if quantity.kind == "rho":
        return f"ρ per cell: {name(quantity.terms[0][1])}"
    if quantity.kind == "contrast":
        return " ".join(f"{_format_number(coefficient, 0)}·{name(ref)}" for coefficient, ref in quantity.terms)
    (_, left), (_, right) = quantity.terms
    return f"{name(left)} − {name(right)}"


def _shape_text(quantity: Quantity, store: Any) -> str:
    shapes = []
    for _, ref in quantity.terms:
        grid = store.arm(ref)
        group = grid.group or "fixed"
        shapes.append(f"{grid.n_seeds}×100 ({group})")
    return "; ".join(shapes)


def _reading_text(reading: Mapping[str, Any]) -> str:
    if not reading:
        return "—"
    if "rho" in reading:
        return "; ".join(f"ρ {name[4:]}: {'yes' if value else 'no'}" for name, value in reading["rho"].items())
    return "; ".join(f"{name}: {value}" for name, value in reading.items())


def plan_table(store: Any, quantities: Sequence[Quantity] | None = None) -> str:
    """The plan's section 4.6: one markdown row per quantity, with its working value and working reading."""
    chosen = tuple(quantities) if quantities is not None else declared_quantities()
    lines = ["| Id | Records (file, key) | Clock | Seeds × draws (seed group) | Working value [95 % CI] | "
             "Working reading |", "|---|---|---|---|---|---|"]
    for quantity in chosen:
        working = working_value(quantity, store)
        reading_text = _reading_text(working.get("reading") or {})
        lines.append(f"| `{quantity.qid}` | {_terms_text(quantity, store)} | {quantity.clock} | "
                     f"{_shape_text(quantity, store)} | {_working_text(quantity, working)} | {reading_text} |")
    return "\n".join(lines) + "\n"


def _head(repo_root: Path) -> dict[str, Any]:
    head = _git(repo_root, "rev-parse", "HEAD").stdout.strip()
    dirty = bool(_git(repo_root, "status", "--porcelain", "--untracked-files=no").stdout.strip())
    return {"code_commit": head, "code_dirty": dirty}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: ``row8-cells``, ``working``, ``plan``, ``compute``."""
    parser = argparse.ArgumentParser(prog="python -m offline.final_statistic",
                                     description="P8.1: the paper's final statistic (docs/plans/p8.1.md)")
    commands = parser.add_subparsers(dest="command", required=True)
    row8 = commands.add_parser("row8-cells", help="build row 8's per-episode file from the sweep's raw chunks")
    row8.add_argument("--cells-dir", required=True)
    row8.add_argument("--data-dir", default="docs/data")
    row8.add_argument("--out", required=True)
    working = commands.add_parser("working", help="every working value (the register's estimator; no replicate)")
    working.add_argument("--data-dir", default="docs/data")
    working.add_argument("--out")
    plan = commands.add_parser("plan", help="print the plan's table of quantities with their working values")
    plan.add_argument("--data-dir", default="docs/data")
    compute = commands.add_parser("compute", help=f"the final statistic, at the plan's seeds and replicates, from a "
                                                  f"clean tree that contains the tag {PLAN_TAG}")
    compute.add_argument("--data-dir", default="docs/data")
    compute.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    if args.command == "row8-cells":
        payload = build_row8_cells(args.cells_dir, args.data_dir)
        path = write_once(payload, args.out)
        print(f"wrote {path} ({len(payload['cells'])} cells; reproduces {payload['reproduces']})")
        return 0
    if args.command == "working":
        store = RecordStore(args.data_dir)
        entries = [{"qid": q.qid, "working": working_value(q, store)} for q in declared_quantities()]
        payload = {"format_version": FORMAT_VERSION,
                   "label": "working values: the register's estimator over the 100 draws; no bootstrap replicate",
                   "inputs": store.inputs(), "working": entries}
        if args.out:
            print(f"wrote {write_once(payload, args.out)}")
        else:
            sys.stdout.write(serialise(payload).decode("utf-8"))
        return 0
    if args.command == "plan":
        sys.stdout.write(plan_table(RecordStore(args.data_dir)))
        return 0
    if args.command == "compute":
        repo_root = Path(__file__).resolve().parents[1]
        plan_commit = require_plan_tag(repo_root)
        require_clean_tree(repo_root)
        provenance = _head(repo_root)
        artifact = build_artifact(RecordStore(args.data_dir), seed=PRIMARY_SEED, check_seed=CHECK_SEED,
                                  n_replicates=N_REPLICATES)
        artifact["provenance"] = {
            **provenance, "plan_tag": PLAN_TAG, "plan_tag_commit": plan_commit,
            "changed_since_the_plan_tag": changed_since(repo_root, plan_commit,
                                                        ["offline/final_statistic.py", PLAN_PATH, "docs/data"]),
            "declared_design_digest": declared_list_digest(),
        }
        print(f"wrote {write_once(artifact, args.out)}")
        return 0
    raise ValueError(f"no command {args.command!r}")


if __name__ == "__main__":
    sys.exit(main())
