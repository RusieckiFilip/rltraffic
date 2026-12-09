"""P8.4b's campaign re-rolled on committed code: every cell that P9.1 did not re-roll (EVIDENCE INVENTORY, step 2).

The paper master's rulings of 2026-12-08 (R3, D9) and 2026-12-09 (decision 2: no sample; the rest of the campaign is
re-rolled), recorded in ``docs/returns/EVIDENCE_INVENTORY.md`` (section "Step 2, phase 1") and in section 15 of
``docs/plans/evidence_inventory.md``.  The campaign's 38,500 cells under ``output/p8_4b_rederivation/`` record no
code commit.  P9.1 re-rolled 18,200 of them on committed code (``output/p9_1_runs/old_cells/hz1x1``).  This module
declares the other 20,300, re-rolls them through ``att_rederivation.run_campaign``'s own per-cell code, and compares
every new record with its old cell.  The author runs the re-roll, from the author's own terminal, outside the
sandbox, in a fresh worktree; no test here rolls an episode or reads ``output/``.

Subcommands: ``declare`` (writes the declaration under ``docs/inventory/``), ``run`` (one process; ``--shard`` and
``--of`` as in the campaign; resumable), ``status``, ``compare`` and ``compare-audit`` (ruling D9's extra check).

Formats written by this module, each carrying its version:

* ``p8.4b-remeasure-declaration/1.0`` -- ``docs/inventory/p8_4b_remeasure_declaration.json``, built by ``declare``
  from ``output/`` (read only) and ``docs/data``; ``docs/inventory/p8_4b_remeasure_declaration.md`` beside it is
  rendered from it by :func:`render_markdown`.
* ``p8.4b-remeasure-list/1.0`` (named in the declaration, since the file holds only lines) --
  ``docs/inventory/p8_4b_remeasure_list.txt``: one line per listed cell, ``<cell file name> <sha256 of the old
  cell>``, sorted with ``sorted()``, each line ending in ``\\n``.  The list's digest is the sha256 of the file's bytes.
* ``p8.4b-rederivation/1.0`` (``att_rederivation.ARTIFACT_FORMAT_VERSION``) -- a re-rolled cell, ``cell_*.json`` in
  the work directory: the old cell's 24 keys, built as ``run_campaign`` builds them, except that
  ``committed_att_ours`` is the committed index's value (``null`` when the index has none) and
  ``reproduces_committed`` is COMPUTED (``att_ours == committed_att_ours``), never asserted.
* ``p8.4b-remeasure-failure/1.0`` -- ``failed_*.json``: a cell whose per-cell step raised.  Not a ``cell_*.json``, so
  the cell counts as not written and is retried on the next start.
* ``p8.4b-remeasure-run/1.0`` -- ``run_*.json``: one per process, written at its start and again at its end.
* ``p8.4b-remeasure-run-manifest/1.0`` -- ``remeasure_manifest.json``: the work directory's declaration of the run.
* ``p8.4b-remeasure-comparison/1.0`` and ``p9.2-audit-rerun-comparison/1.0`` -- the results of ``compare`` and
  ``compare-audit``.

⚠️ **SKELETON** (EVIDENCE INVENTORY step 2, phase 1, commit 2 of 5).  Every function below raises
:class:`NotImplementedError`; the constants are the ones the implementation uses.  The tests in
``tests/test_p8_4b_remeasure.py`` are committed against this skeleton, red, before the implementation.

**Alignment convention.**  A re-rolled record and an old cell are paired by FILE NAME
(``att_rederivation.cell_file_name`` of the cell's ``(scenario, arm, seed, draw)``), which is how both the campaign
and P9.1 name them.  They are compared field by field, recursively, under ``==``.  The only fields not compared are
the top-level ``seconds`` and ``seconds_rollout``: the episode's wall-clock times, which are not measurements of the
episode.  No other field is declared as one that may differ.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

import offline.att_rederivation as ar

DECLARATION_FORMAT_VERSION = "p8.4b-remeasure-declaration/1.0"
LIST_FORMAT_VERSION = "p8.4b-remeasure-list/1.0"
FAILURE_FORMAT_VERSION = "p8.4b-remeasure-failure/1.0"
RUN_RECORD_FORMAT_VERSION = "p8.4b-remeasure-run/1.0"
RUN_MANIFEST_FORMAT_VERSION = "p8.4b-remeasure-run-manifest/1.0"
COMPARISON_FORMAT_VERSION = "p8.4b-remeasure-comparison/1.0"
AUDIT_COMPARISON_FORMAT_VERSION = "p9.2-audit-rerun-comparison/1.0"

#: The tree this module's code is imported from.  The run refuses a tree that is not clean, or that differs outside
#: ``docs/`` from the code commit the declaration names.
CODE_ROOT = Path(__file__).resolve().parent.parent

#: The roots of ``docs/returns/P8.4b-campaign-handover.md``, "What to run": the main tree's output, corpus and draws,
#: so that every path string in a record -- ``policy_source.checkpoint`` among them -- comes out as the campaign's.
MAIN_TREE = Path("/home/filip/rltraffic")
OUTPUT_ROOT = MAIN_TREE / "output"
CORPUS_ROOT = MAIN_TREE / "datasets_v11"
DRAWS_ROOT = MAIN_TREE / "scenarios" / "draws"
INTERPRETER = MAIN_TREE / ".venv" / "bin" / "python"
#: The handover's exports.  The run refuses unless both thread variables are ``1``; it records the two corpus
#: variables, which no function on the per-cell path reads.
ENVIRONMENT: dict[str, str] = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "RLTRAFFIC_CORPUS_V11": "/home/filip/rltraffic/datasets_v11",
    "RLTRAFFIC_CORPUS": "/home/filip/rltraffic/datasets",
}
THREAD_VARIABLES: tuple[str, ...] = ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
TORCH_THREADS = 1
#: The campaign's ``--device`` default.
DEVICE: str | None = None
SHARDS = 5

CAMPAIGN_DIR = OUTPUT_ROOT / "p8_4b_rederivation"
#: P9.1's re-roll of 38 whole hz1x1 groups, through ``run_campaign`` with P8.4b's own builder, at ``c58afb8``.
P9_1_REROLLS_DIR = OUTPUT_ROOT / "p9_1_runs" / "old_cells" / "hz1x1"
#: The run's work directory.  It is an immediate child of ``output/``: ``admission_probe.default_protected_roots``
#: protects every other child of ``output/``, the campaign's directory among them, so the run can write nowhere else.
WORK_DIR = OUTPUT_ROOT / "p8_4b_remeasure"
#: The author's captures (``git status``, ``HEAD``, each command's output, the results of ``compare``): a sibling,
#: because the work directory may hold nothing but the run's own files.  The stop file lives here too.
CAPTURES_DIR = OUTPUT_ROOT / "p8_4b_remeasure_captures"
STOP_FILE = CAPTURES_DIR / "STOP"
RUN_TREE = Path("/home/filip/rltraffic-p84b-remeasure")

INVENTORY_DIR = Path("docs") / "inventory"
DECLARATION_NAME = "p8_4b_remeasure_declaration.json"
LIST_NAME = "p8_4b_remeasure_list.txt"
MARKDOWN_NAME = "p8_4b_remeasure_declaration.md"
RUN_MANIFEST_NAME = "remeasure_manifest.json"
FAILURE_PREFIX = "failed_"
RUN_RECORD_PREFIX = "run_"
#: ``dt_gate.write_json_atomic``'s temporary files, which a killed process can leave behind.
WRITER_TEMP_PATTERN = re.compile(r"^\.p4-.*\.json\.tmp$")

#: ``run_campaign``'s local ``scenario_keys`` (``offline/att_rederivation.py``), which is not importable.  The call
#: equivalence test pins it: the draw configuration a stub records must be the one ``run_campaign`` asks for.
SCENARIO_KEYS: dict[str, str] = {"hz1x1": "cityflow1x1", "grid4x4": "cityflow_grid4x4"}

#: The fields ``compare`` does not compare, top-level only: wall-clock times, not measurements.
NOT_MEASUREMENT_FIELDS: tuple[str, ...] = ("seconds", "seconds_rollout")
#: Fields that are not measurements and may differ, declared before the run.  None: with the roots above every path
#: string comes out as the campaign's.
DECLARED_EXCEPTIONS: tuple[str, ...] = ()

#: The repository's own packages: the run refuses when one of them is imported from outside the code root.
REPOSITORY_PACKAGES: tuple[str, ...] = (
    "agent", "algorithms", "envs", "experiments", "metrics", "offline", "states", "utils", "rewards",
)

#: The thesis number (register row 31): ``p8_1_final_statistic.json``'s quantity, its two arms' ``p9_1`` keys, and the
#: scenario and campaign arm each key's records belong to.
THESIS_QID = "p1.grid4x4.mappo1000.dt_nomix.creation"
THESIS_ROW = "31"
THESIS_ARMS: dict[str, tuple[str, str]] = {
    "p5_1:dt_nomix@grid4x4_mappo1000": ("grid4x4", "dt_nomix@grid4x4_mappo1000"),
    "p5_1:behaviour@grid4x4_mappo1000": ("grid4x4", "behaviour@grid4x4_mappo1000"),
}
THESIS_TREATMENT_KEY = "p5_1:dt_nomix@grid4x4_mappo1000"
THESIS_CONTROLLER_KEY = "p5_1:behaviour@grid4x4_mappo1000"

#: D9's extra check (ruling D9.3): the demand-shift audit re-run at ``bdf07ac5`` and compared with the committed file.
AUDIT_COMMIT = "bdf07ac5527670c74e127e89ce063a8e0138e934"
AUDIT_TREE = Path("/home/filip/rltraffic-p92-audit-rerun")
AUDIT_DIR = OUTPUT_ROOT / "p9_2_audit_rerun"
AUDIT_NAME = "p9_2_demand_shift_audit.json"
AUDIT_SCRATCH = Path("/tmp/p9_2_audit_rerun_scratch")
COMMITTED_AUDIT = Path("docs") / "data" / AUDIT_NAME
#: The two fields that may differ, as JSON paths; ``*`` is any one key.
AUDIT_ALLOWED_DIFFERENCES: tuple[str, ...] = ("/git_dirty", "/files/*/config")

#: The campaign's own wall time, quoted, with its source, for comparison with the expected time.
CAMPAIGN_WALL_TIME = {
    "quoted": "Clean 5-way is 1.973 cells/s; the campaign took ≈3.2 h; and the pre-flight's original 4.07 h "
              "estimate was roughly right.",
    "source": "docs/returns/P8.4b.md, section 4c, disclosure 3, and section 5",
    "cells_per_second": 1.973,
}

EXIT_DONE, EXIT_DIFFERENCES, EXIT_REFUSED, EXIT_STOPPED = 0, 1, 2, 3


class _Missing:
    """A key or list position present on one side only."""

    def __repr__(self) -> str:
        return "<missing>"


MISSING = _Missing()


# ----------------------------------------------------------------------
# Hashing, JSON and the comparison core
# ----------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    """The sha256 of *data*, as hex."""
    raise NotImplementedError("skeleton: sha256_bytes is implemented in the next commit")


def sha256_file(path: str | Path) -> str:
    """The sha256 of a file's bytes, as hex."""
    raise NotImplementedError("skeleton: sha256_file is implemented in the next commit")


def _load(path: str | Path) -> Any:
    raise NotImplementedError("skeleton: _load is implemented in the next commit")


def record_differences(old: Any, new: Any, *, ignore: Sequence[str] = ()) -> list[tuple[str, Any, Any]]:
    """Every difference between two JSON values, as ``(path, old, new)``, recursively and under ``==``.

    Paths are ``/``-joined keys and list positions (``/policy_source/checkpoint``).  A key or position present on one
    side only is a difference whose other side is :data:`MISSING`.  Top-level keys in *ignore* are not compared.
    """
    raise NotImplementedError("skeleton: record_differences is implemented in the next commit")


def _json_value(value: Any) -> dict[str, Any]:
    """A difference's side, for a JSON result: the value, or ``missing: true``."""
    raise NotImplementedError("skeleton: _json_value is implemented in the next commit")


# ----------------------------------------------------------------------
# The campaign, its cells and the list (check (a))
# ----------------------------------------------------------------------


def cell_from_key(key: str) -> ar.CellKey:
    """A campaign manifest's ``scenario|arm|seed|draw`` key, as a :class:`att_rederivation.CellKey`."""
    raise NotImplementedError("skeleton: cell_from_key is implemented in the next commit")


def manifest_cells(manifest: Mapping[str, Any]) -> dict[str, ar.CellKey]:
    """``cell file name -> CellKey`` for every cell a campaign manifest declares.  Refuses a name used twice."""
    raise NotImplementedError("skeleton: manifest_cells is implemented in the next commit")


def campaign_cells(campaign_dir: str | Path) -> tuple[dict[str, Any], dict[str, ar.CellKey]]:
    """The campaign's manifest and ``name -> CellKey``, refusing a directory whose cell files differ from it."""
    raise NotImplementedError("skeleton: campaign_cells is implemented in the next commit")


def build_list(campaign_dir: str | Path, rerolls_dir: str | Path) -> dict[str, Any]:
    """The rule of 2026-12-09: every campaign cell except those P9.1 re-rolled, with check (a).

    A cell is left out only when P9.1's manifest declares it AND P9.1's directory holds a file of the same name AND that
    file equals the campaign cell on every field except ``seconds`` and ``seconds_rollout``, under ``==``.  Any other
    declared cell -- its re-roll missing, or different -- stays on the list and goes into ``exceptions``.  A re-roll
    file P9.1's manifest does not declare leaves no cell out, and is reported too.
    """
    raise NotImplementedError("skeleton: build_list is implemented in the next commit")


def list_text(listed: Sequence[tuple[str, str]]) -> str:
    """The list file's text: ``<name> <sha256>\\n`` per cell, in ``sorted()`` order."""
    raise NotImplementedError("skeleton: list_text is implemented in the next commit")


def parse_list(text: str) -> list[tuple[str, str]]:
    """The list file's lines, refusing a malformed, unsorted or repeated line."""
    raise NotImplementedError("skeleton: parse_list is implemented in the next commit")


def group_counts(cells: Mapping[str, ar.CellKey]) -> list[dict[str, Any]]:
    """Listed cells per ``(scenario, arm)``, sorted."""
    raise NotImplementedError("skeleton: group_counts is implemented in the next commit")


def scenario_counts(cells: Mapping[str, ar.CellKey]) -> dict[str, int]:
    """Listed cells per scenario."""
    raise NotImplementedError("skeleton: scenario_counts is implemented in the next commit")


# ----------------------------------------------------------------------
# Check (b): the thesis number's records
# ----------------------------------------------------------------------


def check_thesis(data_dir: str | Path, campaign_dir: str | Path, listed_names: Sequence[str]) -> dict[str, Any]:
    """Map every record of the thesis number's two arms to its campaign cell, and find each cell on the list.

    The records are read by ``final_statistic.RecordStore``, the reader the final statistic itself uses, so they are
    exactly the records the thesis number is computed from.  A record maps to the cell of its
    ``(scenario, arm, seed, draw)``; it counts as equal when the cell's ``att_ours`` and ``att_engine`` equal the
    record's under ``==``.
    """
    raise NotImplementedError("skeleton: check_thesis is implemented in the next commit")


# ----------------------------------------------------------------------
# The committed index, checked against the old cells before the run
# ----------------------------------------------------------------------


def check_committed_index(committed: Mapping[tuple[str, str, int | None, int], float],
                          cells: Mapping[str, ar.CellKey], campaign_dir: str | Path) -> dict[str, Any]:
    """Whether the committed index the run will read gives every listed cell its old ``committed_att_ours``."""
    raise NotImplementedError("skeleton: check_committed_index is implemented in the next commit")


# ----------------------------------------------------------------------
# The expected time
# ----------------------------------------------------------------------


def expected_time(cells: Sequence[ar.CellKey], recorded_seconds: Mapping[ar.CellKey, float], *,
                  shards: int = SHARDS, campaign_cells_all: Sequence[ar.CellKey] = (),
                  campaign_seconds: Mapping[ar.CellKey, float] | None = None) -> dict[str, Any]:
    """The run's expected time, for one process and for *shards*, two ways, with the campaign's own beside it.

    By the campaign's measured rates (``att_rederivation.MEASURED_SECONDS_PER_EPISODE``, one process), and by the old
    cells' own recorded ``seconds`` (the whole per-episode cost, measured while the campaign ran five processes).  A
    shard is ``att_rederivation.shard_cells``'s slice.

    **Policy loads.**  Every learned arm's factory loads its checkpoint inside ``factory(env)``, which
    ``admission_probe.probe_episode`` calls once per episode (``att_rederivation.build_cell_factory``,
    ``method_tier_grid._dt_factory``, ``offline_baselines._baseline_factory``, ``dt_gate._mappo_factory``), so every
    load is inside an old cell's recorded ``seconds``.  What a factory build does outside them (resolving and
    describing the checkpoint) happens once per ``(scenario, arm, seed)`` per process: the builds are counted, and
    their time was not recorded anywhere.
    """
    raise NotImplementedError("skeleton: expected_time is implemented in the next commit")


# ----------------------------------------------------------------------
# The declaration
# ----------------------------------------------------------------------


def _git(root: str | Path, *args: str) -> subprocess.CompletedProcess[str]:
    raise NotImplementedError("skeleton: _git is implemented in the next commit")


def _audit_commands() -> list[str]:
    raise NotImplementedError("skeleton: _audit_commands is implemented in the next commit")


def build_declaration(*, code_root: str | Path, code_commit: str, output_root: str | Path = OUTPUT_ROOT,
                      committed: Mapping[tuple[str, str, int | None, int], float] | None = None,
                      ) -> tuple[dict[str, Any], str]:
    """The declaration and the list's text, from ``output/`` (read only) and the code root's ``docs/data``.

    *committed* is the committed index the run will read (``att_rederivation.committed_att_index``); ``None`` reads it.
    """
    raise NotImplementedError("skeleton: build_declaration is implemented in the next commit")


def _fmt_hours(value: float) -> str:
    raise NotImplementedError("skeleton: _fmt_hours is implemented in the next commit")


def render_markdown(declaration: Mapping[str, Any]) -> str:
    """The declaration's Markdown summary, rendered from the JSON alone."""
    raise NotImplementedError("skeleton: render_markdown is implemented in the next commit")


def check_declaration(declaration: Mapping[str, Any], text: str, markdown: str) -> list[str]:
    """The declaration's internal consistency: every problem found, or none."""
    raise NotImplementedError("skeleton: check_declaration is implemented in the next commit")


# ----------------------------------------------------------------------
# The run's refusals
# ----------------------------------------------------------------------


def refuse_dirty_tree(code_root: str | Path) -> str | None:
    """``git status --porcelain`` at the code root, which must print nothing (untracked files included)."""
    raise NotImplementedError("skeleton: refuse_dirty_tree is implemented in the next commit")


def refuse_tree_differs(code_root: str | Path, code_commit: str) -> str | None:
    """The tree at HEAD may differ from the declared code commit only under ``docs/``."""
    raise NotImplementedError("skeleton: refuse_tree_differs is implemented in the next commit")


def refuse_threads(environ: Mapping[str, str]) -> str | None:
    """OMP_NUM_THREADS and MKL_NUM_THREADS must both be ``1`` (DEFERRED 41)."""
    raise NotImplementedError("skeleton: refuse_threads is implemented in the next commit")


def _module_locations(module: Any) -> list[str]:
    raise NotImplementedError("skeleton: _module_locations is implemented in the next commit")


def refuse_foreign_modules(code_root: str | Path, modules: Mapping[str, Any]) -> str | None:
    """No module of the repository's own packages may be imported from outside the code root."""
    raise NotImplementedError("skeleton: refuse_foreign_modules is implemented in the next commit")


def repository_modules() -> dict[str, Any]:
    """Every imported module of the repository's packages, and each package's location even if not yet imported."""
    raise NotImplementedError("skeleton: repository_modules is implemented in the next commit")


def run_manifest(declaration: Mapping[str, Any], campaign_manifest_sha256: str) -> dict[str, Any]:
    """What the work directory declares: this run and nothing else."""
    raise NotImplementedError("skeleton: run_manifest is implemented in the next commit")


def failure_file_name(cell_name: str) -> str:
    """A failed cell's record name: never a ``cell_*.json``."""
    raise NotImplementedError("skeleton: failure_file_name is implemented in the next commit")


def refuse_work_dir(work_dir: str | Path, output_root: str | Path, listed_names: Sequence[str],
                    manifest: Mapping[str, Any]) -> str | None:
    """The work directory: an immediate child of the output root, holding nothing but this run's own files.

    A first start needs it absent or empty.  A resume finds this run's manifest, equal to *manifest*, and only this
    run's records: listed cells' records and failures, run records, and the writer's temporary files.
    """
    raise NotImplementedError("skeleton: refuse_work_dir is implemented in the next commit")


def refuse_engine_seed(campaign_manifest: Mapping[str, Any], declared: int) -> str | None:
    """The campaign manifest's engine seed must be the declared one."""
    raise NotImplementedError("skeleton: refuse_engine_seed is implemented in the next commit")


def refuse_list(text: str, declared_digest: str, campaign: Mapping[str, ar.CellKey]) -> str | None:
    """The list run must be the declared one: its digest, and every line a campaign cell."""
    raise NotImplementedError("skeleton: refuse_list is implemented in the next commit")


def refuse_stop_file(stop_file: str | Path) -> str | None:
    """A session never starts while the stop file exists; the author removes it by hand (as P9.1's and P9.3's do)."""
    raise NotImplementedError("skeleton: refuse_stop_file is implemented in the next commit")


def refuse_campaign_manifest(actual_sha256: str, declared_sha256: str) -> str | None:
    """The campaign manifest must be the one the declaration was built from."""
    raise NotImplementedError("skeleton: refuse_campaign_manifest is implemented in the next commit")


def preflight_refusals(*, code_root: str | Path, declaration: Mapping[str, Any], text: str,
                       campaign_manifest: Mapping[str, Any], campaign_manifest_sha256: str,
                       environ: Mapping[str, str], modules: Mapping[str, Any],
                       output_root: str | Path = OUTPUT_ROOT) -> list[str]:
    """Every reason the run refuses to start, checked before anything is written; it starts only on an empty list.

    *output_root* is the brief's ``/home/filip/rltraffic/output``, never the declaration's own value, so that a
    declaration cannot move the work directory elsewhere.
    """
    raise NotImplementedError("skeleton: preflight_refusals is implemented in the next commit")


# ----------------------------------------------------------------------
# The per-cell step and the loop
# ----------------------------------------------------------------------


@dataclass
class CellCaches:
    """``run_campaign``'s four caches, under its own keys."""

    settings: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    config: dict[tuple[str, int], Path] = field(default_factory=dict)
    created: dict[tuple[str, int, int], int] = field(default_factory=dict)
    factory: dict[tuple[str, str, int | None], Any] = field(default_factory=dict)


def remeasure_cell(cell: ar.CellKey, *, roots: Any, engine_seed: int, device: str | None,
                   committed: Mapping[tuple[str, str, int | None, int], float], caches: CellCaches) -> dict[str, Any]:
    """One cell, rolled as ``run_campaign``'s per-cell body rolls it; its record, with reproduction computed.

    Each function is looked up on its own module at call time -- ``normalise_arm``, ``rederivation_env_settings`` and
    ``build_cell_factory`` on ``offline.att_rederivation``, ``draw_config_path`` on ``offline.materialise_draws``,
    ``created_from_flow`` and ``probe_episode`` on ``offline.admission_probe`` -- exactly where ``run_campaign`` finds
    them, in its order, with its arguments and its caches.
    """
    raise NotImplementedError("skeleton: remeasure_cell is implemented in the next commit")


def _utc_now() -> str:
    raise NotImplementedError("skeleton: _utc_now is implemented in the next commit")


def failure_record(cell: ar.CellKey, exc: BaseException) -> dict[str, Any]:
    """A failed cell's record."""
    raise NotImplementedError("skeleton: failure_record is implemented in the next commit")


def run_cells(cells: Sequence[ar.CellKey], *, roots: Any, engine_seed: int, device: str | None,
              committed: Mapping[tuple[str, str, int | None, int], float], protected: Sequence[Path],
              should_stop: Callable[[], bool] | None = None,
              progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Roll every cell not yet written, in order; a failure or a non-reproduction is recorded and the run goes on.

    No refusal, no systemic stop, nothing skipped but a cell whose record already exists.  *should_stop* is asked
    before every cell, never inside one.
    """
    raise NotImplementedError("skeleton: run_cells is implemented in the next commit")


# ----------------------------------------------------------------------
# status, compare, compare-audit
# ----------------------------------------------------------------------


def run_status(work_dir: str | Path, listed_names: Sequence[str]) -> dict[str, Any]:
    """How many listed cells are written, reproduce, failed or are missing: computed from disk every time."""
    raise NotImplementedError("skeleton: run_status is implemented in the next commit")


def _iso(timestamp: float) -> str:
    raise NotImplementedError("skeleton: _iso is implemented in the next commit")


def compare(*, campaign_dir: str | Path, work_dir: str | Path, listed: Sequence[tuple[str, str]],
            not_compared: Sequence[str] = NOT_MEASUREMENT_FIELDS + DECLARED_EXCEPTIONS) -> dict[str, Any]:
    """Every listed cell: the old file's sha256 against the declared one, then every field, under ``==``."""
    raise NotImplementedError("skeleton: compare is implemented in the next commit")


def compare_lines(result: Mapping[str, Any]) -> list[str]:
    """``compare``'s printed lines: the count, then every difference."""
    raise NotImplementedError("skeleton: compare_lines is implemented in the next commit")


def audit_difference_allowed(path: str) -> bool:
    """Whether a difference at *path* is one of the two ruling D9.3 allows."""
    raise NotImplementedError("skeleton: audit_difference_allowed is implemented in the next commit")


def compare_audit(committed: Any, new: Any) -> dict[str, Any]:
    """A re-run audit against the committed one, field by field; only the two allowed fields may differ."""
    raise NotImplementedError("skeleton: compare_audit is implemented in the next commit")


def compare_audit_lines(result: Mapping[str, Any]) -> list[str]:
    """``compare-audit``'s printed lines: every difference with its verdict, then the verdict."""
    raise NotImplementedError("skeleton: compare_audit_lines is implemented in the next commit")


# ----------------------------------------------------------------------
# The CLI
# ----------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """The five subcommands."""
    raise NotImplementedError("skeleton: build_parser is implemented in the next commit")


def load_declaration(code_root: str | Path) -> tuple[dict[str, Any], str]:
    """The committed declaration and list, from the code root."""
    raise NotImplementedError("skeleton: load_declaration is implemented in the next commit")


def _write_new(payload: Mapping[str, Any], out: Path, forbidden: Sequence[Path]) -> None:
    """Write a result to a NEW file outside every *forbidden* directory."""
    raise NotImplementedError("skeleton: _write_new is implemented in the next commit")


def _versions() -> dict[str, Any]:
    raise NotImplementedError("skeleton: _versions is implemented in the next commit")


def _cmd_declare(args: argparse.Namespace, code_root: Path) -> int:
    raise NotImplementedError("skeleton: _cmd_declare is implemented in the next commit")


def _new_run_record_path(work: Path, stem: str) -> Path:
    """A run record's path that no earlier start used: a run record is evidence and is never overwritten."""
    raise NotImplementedError("skeleton: _new_run_record_path is implemented in the next commit")


def _cmd_run(args: argparse.Namespace, code_root: Path) -> int:
    raise NotImplementedError("skeleton: _cmd_run is implemented in the next commit")


def main(argv: Sequence[str] | None = None, *, code_root: str | Path | None = None) -> int:
    """Run one subcommand.  0 done; 1 differences, failures or non-reproductions; 2 refused; 3 stopped (resumable)."""
    raise NotImplementedError("skeleton: main is implemented in the next commit")


if __name__ == "__main__":
    raise SystemExit(main())
