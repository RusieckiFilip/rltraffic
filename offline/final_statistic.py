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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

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
    "build_row8_cells",
    "combine",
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
    "require_plan_tag",
    "row8_cells_payload",
    "serialise",
    "sha256_file",
    "working_combination",
    "rho_reading",
    "seed_group",
    "side_of_zero",
    "working_value",
    "write_once",
]

FORMAT_VERSION = "p8.1-final-statistic/1.0"
ROW8_FORMAT_VERSION = "p8.1-context-sweep-cells/1.0"
ARTIFACT_NAME = "p8_1_final_statistic.json"
ROW8_FILE_NAME = "p8_1_context_sweep_cells.json"
PLAN_PATH = "docs/plans/p8.1.md"
PLAN_TAG = "p8.1-plan"

#: The held-out pool (D4) and the training seeds (A27(a)).
DRAWS: tuple[int, ...] = tuple(range(1000, 1100))
SEEDS: tuple[int, ...] = (101, 202, 303, 404, 505)
N_SLOTS = 5
N_REPLICATES = 10_000
#: The generator seeds, written in the plan before any replicate exists (section 3.4).
PRIMARY_SEED = 20261128
CHECK_SEED = 20261129
CI_LOWER_QUANTILE = 0.025
CI_UPPER_QUANTILE = 0.975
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

#: Row 8: the five context lengths, the registered rank contrast (A26(d)) and the sweep's arms.
ROW8_CONTEXT_LENGTHS: tuple[int, ...] = (1, 2, 5, 10, 20)
ROW8_CONTRAST: tuple[int, ...] = (-2, -1, 0, 1, 2)
ROW8_ARMS: tuple[str, ...] = tuple(f"mappo1000_k{k}_b64" for k in ROW8_CONTEXT_LENGTHS)
ROW8_FIELDS: tuple[str, ...] = ("att_engine", "att_ours", "created", "entered", "never_entered")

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
    "grid4x4_best_tier_onehead_dt": frozenset({
        ("p9_1", "p5_1:dt_nomix@grid4x4_mappo1000"),
        ("p9_1", "p5_1:dt_spatial@grid4x4_mappo1000"),
    }),
}

READING_SIDE_OF_ZERO = "side_of_zero"
READING_A6 = "a6"
READING_A6_NEUTRAL = "a6_neutral"
READING_RHO = "rho"
READING_NONE = "none"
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


def seed_group(ref: ArmRef) -> str | None:
    """The seed group *ref* is resampled in, or ``None`` when it is not resampled."""
    raise NotImplementedError


def arm_grid(
    rows: Sequence[Mapping[str, Any]],
    *,
    field: str,
    label: str,
    group: str | None,
    deterministic: bool = False,
    hold_seed: int | None = None,
) -> ArmGrid:
    """Build an arm's grid from per-episode records, refusing any incomplete or inconsistent set."""
    raise NotImplementedError


def draw_indices(seed: int, n_replicates: int) -> np.ndarray:
    """The shared draw columns of every replicate: (n_replicates, 100) int64."""
    raise NotImplementedError


def group_seed_indices(seed: int, group: str, n_replicates: int) -> np.ndarray:
    """A seed group's slots in every replicate: (n_replicates, 5) int64, independent of every other group's."""
    raise NotImplementedError


class ReplicateIndices:
    """The analysis's replicate indices: the draws once, each group's seeds once (computed on first use)."""

    def __init__(self, seed: int, n_replicates: int) -> None:
        raise NotImplementedError

    @property
    def draws(self) -> np.ndarray:
        raise NotImplementedError

    def seeds(self, group: str | None) -> np.ndarray:
        raise NotImplementedError


def replicate_grids(arm: ArmGrid, indices: ReplicateIndices) -> np.ndarray:
    """(B, 5, 100): the arm's grid in every replicate."""
    raise NotImplementedError


def identity_grid(arm: ArmGrid) -> np.ndarray:
    """(1, 5, 100): the arm's grid at the identity indices, the point estimate's input."""
    raise NotImplementedError


def grid_means(grids: np.ndarray) -> np.ndarray:
    """The mean of each replicate grid, in the module's reduction order."""
    raise NotImplementedError


def grid_iqms(grids: np.ndarray) -> np.ndarray:
    """The IQM of each replicate grid: the mean of the middle 250 of its 500 sorted values."""
    raise NotImplementedError


def combine(terms: Sequence[tuple[int, np.ndarray]]) -> np.ndarray:
    """``total = 0.0; total = total + c * values`` over *terms* in order."""
    raise NotImplementedError


def percentage(gap: np.ndarray, level: np.ndarray) -> np.ndarray:
    """``(gap / level) * 100.0``, elementwise."""
    raise NotImplementedError


def fraction_values(reference: np.ndarray, arm: np.ndarray, dt: np.ndarray) -> tuple[np.ndarray, int, int]:
    """The recovered fraction per replicate, and the counts of denominators that are <= 0 and exactly 0."""
    raise NotImplementedError


def percentile_interval(values: np.ndarray) -> tuple[float, float]:
    """The 95 % percentile interval: the ceil(0.025 B)-th and ceil(0.975 B)-th of the sorted values."""
    raise NotImplementedError


def side_of_zero(low: float, high: float) -> str:
    """``faster`` below zero, ``slower`` above, ``level`` otherwise."""
    raise NotImplementedError


def a6_interval_verdict(low: float, high: float, *, neutral: bool = False, delta: float | None = None) -> str:
    """A6's rule with A7(ii)'s fourth outcome on an interval ``[low, high]``."""
    raise NotImplementedError


def rho_reading(low: float, high: float) -> dict[str, bool]:
    """H3's two inequalities on rho's interval."""
    raise NotImplementedError


class RecordStore:
    """The committed records of ``docs/plans/p8.1.md`` section 2.1, read once."""

    def __init__(self, data_dir: str | Path) -> None:
        raise NotImplementedError

    def arm(self, ref: ArmRef) -> ArmGrid:
        raise NotImplementedError

    def source_files(self, ref: ArmRef) -> tuple[str, ...]:
        raise NotImplementedError


def declared_quantities() -> tuple[Quantity, ...]:
    """The list's 129 values, in the order of ``docs/plans/p8.1.md`` section 4."""
    raise NotImplementedError


def working_combination(terms: Sequence[tuple[int, ArmGrid]]) -> dict[str, Any]:
    """The register's estimator for a combination of arms: per-draw seed means over the STORED seeds, the per-draw
    combination in the terms' order, then ``offline.dt_gate.mean_ci95``."""
    raise NotImplementedError


def working_value(quantity: Quantity, store: RecordStore) -> dict[str, Any]:
    """The register's estimator: per-draw seed means, the per-draw combination, ``dt_gate.mean_ci95``."""
    raise NotImplementedError


def evaluate_quantity(quantity: Quantity, store: RecordStore, indices: ReplicateIndices) -> dict[str, Any]:
    """The final statistic of one quantity: point, 95 % interval, IQM, percentage, reading."""
    raise NotImplementedError


def sha256_file(path: str | Path) -> str:
    """The sha256 of a file's bytes."""
    raise NotImplementedError


def row8_cells_payload(
    cells_dir: str | Path,
    *,
    train_runs: Mapping[str, Mapping[str, Any]],
    sweep_artifact: Mapping[str, Any],
    inputs: Mapping[str, str],
) -> dict[str, Any]:
    """Row 8's per-episode payload from the 2,500 chunks of the five ``mappo1000_k*_b64`` arms; every refusal precedes
    the return, and the payload must reproduce *sweep_artifact*'s per-draw means and per-seed contrasts under ``==``."""
    raise NotImplementedError


def build_row8_cells(cells_dir: str | Path, data_dir: str | Path) -> dict[str, Any]:
    """Row 8's per-episode file from the context sweep's raw chunks; refuses before anything is written."""
    raise NotImplementedError


def serialise(payload: Mapping[str, Any]) -> bytes:
    """The one serialisation of every file this module writes."""
    raise NotImplementedError


def write_once(payload: Mapping[str, Any], destination: str | Path) -> Path:
    """Write *payload* as JSON once, atomically; the same bytes again is a no-op, other bytes are refused."""
    raise NotImplementedError


def require_plan_tag(repo_root: str | Path) -> str:
    """The commit of the tag ``p8.1-plan``, refusing unless it exists and HEAD contains it."""
    raise NotImplementedError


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
    raise NotImplementedError


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: ``row8-cells``, ``working``, ``plan``, ``compute``."""
    raise NotImplementedError


if __name__ == "__main__":
    sys.exit(main())
