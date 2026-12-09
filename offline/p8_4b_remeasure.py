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
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    """The sha256 of a file's bytes, as hex."""
    return sha256_bytes(Path(path).read_bytes())


def _load(path: str | Path) -> Any:
    return json.loads(Path(path).read_bytes())


def record_differences(old: Any, new: Any, *, ignore: Sequence[str] = ()) -> list[tuple[str, Any, Any]]:
    """Every difference between two JSON values, as ``(path, old, new)``, recursively and under ``==``.

    Paths are ``/``-joined keys and list positions (``/policy_source/checkpoint``).  A key or position present on one
    side only is a difference whose other side is :data:`MISSING`.  Top-level keys in *ignore* are not compared.
    """
    found: list[tuple[str, Any, Any]] = []
    skipped = set(ignore)

    def walk(a: Any, b: Any, path: str, top: bool) -> None:
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(set(a) | set(b), key=str):
                if top and key in skipped:
                    continue
                where = f"{path}/{key}"
                if key not in a:
                    found.append((where, MISSING, b[key]))
                elif key not in b:
                    found.append((where, a[key], MISSING))
                else:
                    walk(a[key], b[key], where, False)
        elif isinstance(a, list) and isinstance(b, list):
            for index in range(max(len(a), len(b))):
                where = f"{path}/{index}"
                if index >= len(a):
                    found.append((where, MISSING, b[index]))
                elif index >= len(b):
                    found.append((where, a[index], MISSING))
                else:
                    walk(a[index], b[index], where, False)
        elif not a == b:
            found.append((path or "/", a, b))

    walk(old, new, "", True)
    return found


def _json_value(value: Any) -> dict[str, Any]:
    """A difference's side, for a JSON result: the value, or ``missing: true``."""
    if value is MISSING:
        return {"missing": True, "value": None}
    return {"missing": False, "value": value}


# ----------------------------------------------------------------------
# The campaign, its cells and the list (check (a))
# ----------------------------------------------------------------------


def cell_from_key(key: str) -> ar.CellKey:
    """A campaign manifest's ``scenario|arm|seed|draw`` key, as a :class:`att_rederivation.CellKey`."""
    scenario, arm, seed, draw = key.split("|")
    return ar.CellKey(scenario=scenario, arm=arm, seed=None if seed == "None" else int(seed), draw_id=int(draw))


def manifest_cells(manifest: Mapping[str, Any]) -> dict[str, ar.CellKey]:
    """``cell file name -> CellKey`` for every cell a campaign manifest declares.  Refuses a name used twice."""
    cells: dict[str, ar.CellKey] = {}
    for key in manifest["cells"]:
        cell = cell_from_key(str(key))
        name = ar.cell_file_name(cell)
        if name in cells:
            raise ValueError(f"two declared cells share the file name {name}")
        cells[name] = cell
    return cells


def campaign_cells(campaign_dir: str | Path) -> tuple[dict[str, Any], dict[str, ar.CellKey]]:
    """The campaign's manifest and ``name -> CellKey``, refusing a directory whose cell files differ from it."""
    directory = Path(campaign_dir)
    manifest = _load(directory / ar.MANIFEST_NAME)
    cells = manifest_cells(manifest)
    on_disk = {path.name for path in directory.glob("cell_*.json")}
    if on_disk != set(cells):
        extra, absent = sorted(on_disk - set(cells)), sorted(set(cells) - on_disk)
        raise ValueError(
            f"{directory}: the cell files differ from the campaign manifest ({len(extra)} not declared, first "
            f"{extra[:3]}; {len(absent)} declared and absent, first {absent[:3]}), so 'every cell of the campaign' "
            "has no single meaning"
        )
    return manifest, cells


def build_list(campaign_dir: str | Path, rerolls_dir: str | Path) -> dict[str, Any]:
    """The rule of 2026-12-09: every campaign cell except those P9.1 re-rolled, with check (a).

    A cell is left out only when P9.1's manifest declares it AND P9.1's directory holds a file of the same name AND that
    file equals the campaign cell on every field except ``seconds`` and ``seconds_rollout``, under ``==``.  Any other
    declared cell -- its re-roll missing, or different -- stays on the list and goes into ``exceptions``.  A re-roll
    file P9.1's manifest does not declare leaves no cell out, and is reported too.
    """
    campaign_dir, rerolls_dir = Path(campaign_dir), Path(rerolls_dir)
    manifest, cells = campaign_cells(campaign_dir)
    reroll_manifest = _load(rerolls_dir / ar.MANIFEST_NAME)
    if int(reroll_manifest["engine_seed"]) != int(manifest["engine_seed"]):
        raise ValueError(
            f"P9.1's manifest declares engine_seed {reroll_manifest['engine_seed']}, the campaign's "
            f"{manifest['engine_seed']}: its files are not re-rolls of the campaign's cells"
        )
    declared = manifest_cells(reroll_manifest)
    exceptions: list[dict[str, Any]] = []
    left_out: list[str] = []
    for name in sorted(declared):
        if name not in cells:
            exceptions.append({"cell": name, "reason": "declared by P9.1's manifest, not a campaign cell"})
            continue
        reroll = rerolls_dir / name
        if not reroll.is_file():
            exceptions.append({"cell": name, "reason": "re-roll missing: the cell stays on the list"})
            continue
        differences = record_differences(_load(campaign_dir / name), _load(reroll), ignore=NOT_MEASUREMENT_FIELDS)
        if differences:
            exceptions.append({
                "cell": name,
                "reason": "re-roll differs: the cell stays on the list",
                "fields": [path for path, _, _ in differences],
            })
            continue
        left_out.append(name)
    for path in sorted(rerolls_dir.glob("cell_*.json")):
        if path.name not in declared:
            exceptions.append({"cell": path.name, "reason": "a re-roll file P9.1's manifest does not declare; it "
                                                            "leaves no cell out"})
    kept = sorted(set(cells) - set(left_out))
    listed = [(name, sha256_file(campaign_dir / name)) for name in kept]
    return {
        "campaign": {
            "dir": str(campaign_dir),
            "manifest_sha256": sha256_file(campaign_dir / ar.MANIFEST_NAME),
            "n_cells": len(cells),
            "declared_cells_sha256": manifest["declared_cells_sha256"],
            "engine_seed": int(manifest["engine_seed"]),
        },
        "p9_1_rerolls": {
            "dir": str(rerolls_dir),
            "manifest_sha256": sha256_file(rerolls_dir / ar.MANIFEST_NAME),
            "n_declared": len(declared),
            "engine_seed": int(reroll_manifest["engine_seed"]),
        },
        "n_left_out": len(left_out),
        "n_listed": len(listed),
        "exceptions": exceptions,
        "listed": listed,
        "cells": {name: cells[name] for name in kept},
    }


def list_text(listed: Sequence[tuple[str, str]]) -> str:
    """The list file's text: ``<name> <sha256>\\n`` per cell, in ``sorted()`` order."""
    return "".join(f"{name} {digest}\n" for name, digest in sorted(listed))


def parse_list(text: str) -> list[tuple[str, str]]:
    """The list file's lines, refusing a malformed, unsorted or repeated line."""
    if text and not text.endswith("\n"):
        raise ValueError("the list's last line has no newline")
    rows: list[tuple[str, str]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        match = re.fullmatch(r"(cell_\S+\.json) ([0-9a-f]{64})", line)
        if match is None:
            raise ValueError(f"list line {number} is not '<cell file name> <sha256>': {line!r}")
        rows.append((match.group(1), match.group(2)))
    names = [name for name, _ in rows]
    if names != sorted(names) or len(set(names)) != len(names):
        raise ValueError("the list's names are not sorted and unique")
    return rows


def group_counts(cells: Mapping[str, ar.CellKey]) -> list[dict[str, Any]]:
    """Listed cells per ``(scenario, arm)``, sorted."""
    counts: dict[tuple[str, str], int] = {}
    for cell in cells.values():
        counts[(cell.scenario, cell.arm)] = counts.get((cell.scenario, cell.arm), 0) + 1
    return [{"scenario": s, "arm": a, "n": n} for (s, a), n in sorted(counts.items())]


def scenario_counts(cells: Mapping[str, ar.CellKey]) -> dict[str, int]:
    """Listed cells per scenario."""
    counts: dict[str, int] = {}
    for cell in cells.values():
        counts[cell.scenario] = counts.get(cell.scenario, 0) + 1
    return dict(sorted(counts.items()))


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
    from offline.final_statistic import ArmRef, RecordStore

    data_dir, campaign_dir = Path(data_dir), Path(campaign_dir)
    quantities = [q for q in _load(data_dir / "p8_1_final_statistic.json")["quantities"] if q["qid"] == THESIS_QID]
    if len(quantities) != 1:
        raise ValueError(f"{len(quantities)} quantities named {THESIS_QID} in p8_1_final_statistic.json")
    quantity = quantities[0]
    arms_read = [(a["source"], a["key"], a["clock"], a["field"], a["coefficient"]) for a in quantity["arms"]]
    declared = [("p9_1", THESIS_TREATMENT_KEY, "creation", "att_engine", 1),
                ("p9_1", THESIS_CONTROLLER_KEY, "creation", "att_engine", -1)]
    controller = f"p9_1:{THESIS_CONTROLLER_KEY}|creation"
    if str(quantity["row"]) != THESIS_ROW or arms_read != declared or quantity["controller"] != controller:
        raise ValueError(
            f"{THESIS_QID}: row {quantity['row']!r}, arms {arms_read}, controller {quantity['controller']!r}; the "
            f"declared reading is row {THESIS_ROW}, the gap {THESIS_TREATMENT_KEY} (+1) minus {THESIS_CONTROLLER_KEY} "
            f"(-1) on att_engine at the creation clock, controller {controller}"
        )
    listed = set(listed_names)
    store = RecordStore(data_dir)
    arms: dict[str, Any] = {}
    without_cell: list[dict[str, Any]] = []
    unequal: list[dict[str, Any]] = []
    not_listed: list[str] = []
    mapped: list[str] = []
    for key, (scenario, arm) in THESIS_ARMS.items():
        rows, field_name = store._rows(ArmRef(source="p9_1", key=key, clock="creation"))
        if field_name != "att_engine":
            raise ValueError(f"{key}: the creation clock reads {field_name!r}, not att_engine")
        arms[key] = {"records": len(rows), "files": list(store.source_files(ArmRef(source="p9_1", key=key,
                                                                                    clock="creation")))}
        for row in rows:
            if row["arm"] != arm:
                raise ValueError(f"{key}: a record names arm {row['arm']!r}, not {arm!r}")
            seed = row["seed"]
            cell = ar.CellKey(scenario=scenario, arm=arm, seed=None if seed is None else int(seed),
                              draw_id=int(row["draw_id"]))
            name = ar.cell_file_name(cell)
            if not (campaign_dir / name).is_file():
                without_cell.append({"key": key, "seed": seed, "draw_id": row["draw_id"],
                                     "source": row.get("source")})
                continue
            old = _load(campaign_dir / name)
            mapped.append(name)
            if not (old["att_ours"] == row["att_ours"] and old["att_engine"] == row["att_engine"]):
                unequal.append({"cell": name, "record_att_ours": row["att_ours"], "cell_att_ours": old["att_ours"],
                                "record_att_engine": row["att_engine"], "cell_att_engine": old["att_engine"]})
            if name not in listed:
                not_listed.append(name)
    final = quantity["final"]
    return {
        "quantity": {
            "qid": THESIS_QID,
            "row": str(quantity["row"]),
            "kind": quantity.get("kind"),
            "arms": [{"source": a[0], "key": a[1], "clock": a[2], "field": a[3], "coefficient": a[4]}
                     for a in declared],
            "controller": quantity["controller"],
            "pct_point": final["pct"]["point"],
            "pct_ci95": final["pct"]["ci95"],
        },
        "arms": arms,
        "n_records": sum(a["records"] for a in arms.values()),
        "n_with_a_cell": len(mapped),
        "n_distinct_cells": len(set(mapped)),
        "n_equal": len(mapped) - len(unequal),
        "n_on_the_list": len(mapped) - len(not_listed),
        "records_without_a_cell": without_cell,
        "unequal": unequal,
        "not_on_the_list": sorted(set(not_listed)),
    }


# ----------------------------------------------------------------------
# The committed index, checked against the old cells before the run
# ----------------------------------------------------------------------


def check_committed_index(committed: Mapping[tuple[str, str, int | None, int], float],
                          cells: Mapping[str, ar.CellKey], campaign_dir: str | Path) -> dict[str, Any]:
    """Whether the committed index the run will read gives every listed cell its old ``committed_att_ours``."""
    campaign_dir = Path(campaign_dir)
    unequal: list[dict[str, Any]] = []
    for name, cell in sorted(cells.items()):
        old = _load(campaign_dir / name)["committed_att_ours"]
        now = committed.get((cell.scenario, cell.arm, cell.seed, cell.draw_id))
        if not (now is not None and now == old):
            unequal.append({"cell": name, "old_committed_att_ours": old, "index_now": now})
    return {"n_checked": len(cells), "n_equal": len(cells) - len(unequal), "unequal": unequal}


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
    rates = ar.MEASURED_SECONDS_PER_EPISODE
    parts = [ar.shard_cells(cells, shard=s, of=shards) for s in range(shards)]

    def hours(values: Sequence[float]) -> float:
        return float(sum(values)) / 3600.0

    by_rates = [hours([rates[c.scenario] for c in part]) for part in parts]
    by_recorded = [hours([recorded_seconds[c] for c in part]) for part in parts]
    result: dict[str, Any] = {
        "rates_seconds_per_episode": dict(rates),
        "rates_source": "att_rederivation.MEASURED_SECONDS_PER_EPISODE: P8.4a's campaign, one process, the same "
                        "probe_episode path",
        "recorded_seconds_source": "each old cell's own 'seconds': env construction, policy construction, rollout and "
                                   "the horizon reads (admission_probe.ProbeEpisode.as_record), measured while the "
                                   "campaign ran five processes",
        "one_process": {
            "cells": len(cells),
            "hours_by_rates": hours([rates[c.scenario] for c in cells]),
            "hours_by_recorded_seconds": hours([recorded_seconds[c] for c in cells]),
            "factory_builds": len({(c.scenario, c.arm, c.seed) for c in cells}),
        },
        "shards": {
            "of": shards,
            "cells": [len(part) for part in parts],
            "hours_by_rates": by_rates,
            "hours_by_rates_longest": max(by_rates) if parts else 0.0,
            "hours_by_recorded_seconds": by_recorded,
            "hours_by_recorded_seconds_longest": max(by_recorded) if parts else 0.0,
            "factory_builds": [len({(c.scenario, c.arm, c.seed) for c in part}) for part in parts],
        },
        "policy_loads_note": "every learned arm's factory loads its checkpoint inside factory(env), which "
                             "probe_episode calls once per episode, so every load is inside an old cell's recorded "
                             "seconds (att_rederivation.build_cell_factory, method_tier_grid._dt_factory, "
                             "offline_baselines._baseline_factory, dt_gate._mappo_factory); a factory build (one per "
                             "(scenario, arm, seed) per process, outside the recorded seconds) is counted, and its "
                             "time was not recorded anywhere",
        "campaign_wall_time": dict(CAMPAIGN_WALL_TIME),
    }
    if campaign_seconds is not None and campaign_cells_all:
        own = [ar.shard_cells(campaign_cells_all, shard=s, of=SHARDS) for s in range(SHARDS)]
        result["campaign_wall_time"].update({
            "cells": len(campaign_cells_all),
            "hours_at_the_quoted_rate": len(campaign_cells_all) / CAMPAIGN_WALL_TIME["cells_per_second"] / 3600.0,
            "hours_by_recorded_seconds_per_shard": [hours([campaign_seconds[c] for c in part]) for part in own],
        })
    return result


# ----------------------------------------------------------------------
# The declaration
# ----------------------------------------------------------------------


def _git(root: str | Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=False)


def _audit_commands() -> list[str]:
    capture = AUDIT_DIR
    return [
        f"test ! -e {AUDIT_TREE} && test ! -e {AUDIT_DIR} && test ! -e {AUDIT_SCRATCH} && echo 'all three absent'",
        f"git -C {MAIN_TREE} worktree add --detach {AUDIT_TREE} {AUDIT_COMMIT}",
        f"mkdir {AUDIT_DIR}",
        f"cd {AUDIT_TREE}",
        "export " + " ".join(f"{k}={v}" for k, v in ENVIRONMENT.items()),
        f"git status --porcelain | tee {capture}/git_status_porcelain.txt",
        f"git rev-parse HEAD | tee {capture}/git_rev_parse_head.txt",
        f"{{ {INTERPRETER} -m offline.demand_shift audit --out {AUDIT_DIR / AUDIT_NAME} --scratch {AUDIT_SCRATCH}; "
        f"echo \"exit=$?\"; }} 2>&1 | tee {capture}/audit_output.txt",
        f"cd {RUN_TREE}",
        f"{{ {INTERPRETER} -m offline.p8_4b_remeasure compare-audit --new {AUDIT_DIR / AUDIT_NAME} "
        f"--out {capture}/compare_audit.json; echo \"exit=$?\"; }} 2>&1 | tee {capture}/compare_audit_output.txt",
    ]


def build_declaration(*, code_root: str | Path, code_commit: str, output_root: str | Path = OUTPUT_ROOT,
                      committed: Mapping[tuple[str, str, int | None, int], float] | None = None,
                      ) -> tuple[dict[str, Any], str]:
    """The declaration and the list's text, from ``output/`` (read only) and the code root's ``docs/data``.

    *committed* is the committed index the run will read (``att_rederivation.committed_att_index``); ``None`` reads it.
    """
    code_root, output_root = Path(code_root), Path(output_root)
    campaign_dir = output_root / CAMPAIGN_DIR.name
    rerolls_dir = output_root / P9_1_REROLLS_DIR.relative_to(OUTPUT_ROOT)
    built = build_list(campaign_dir, rerolls_dir)
    cells: dict[str, ar.CellKey] = built["cells"]
    text = list_text(built["listed"])
    thesis = check_thesis(code_root / "docs" / "data", campaign_dir, [name for name, _ in built["listed"]])
    if committed is None:
        committed = ar.committed_att_index(repo_root=code_root, output_root=output_root)
    index_check = check_committed_index(committed, cells, campaign_dir)
    _, all_cells = campaign_cells(campaign_dir)
    seconds = {cell: float(_load(campaign_dir / name)["seconds"]) for name, cell in all_cells.items()}
    listed_cells = [cells[name] for name in sorted(cells)]
    timing = expected_time(listed_cells, seconds, campaign_cells_all=list(all_cells.values()),
                           campaign_seconds=seconds)
    head = _git(code_root, "rev-parse", "HEAD").stdout.strip()
    tracked = _git(code_root, "status", "--porcelain", "--untracked-files=no").stdout
    status = _git(code_root, "status", "--porcelain").stdout
    declaration: dict[str, Any] = {
        "format_version": DECLARATION_FORMAT_VERSION,
        "what": "P8.4b's campaign re-rolled on committed code: every cell of output/p8_4b_rederivation/ except those "
                "P9.1 re-rolled (the paper master's ruling of 2026-12-09, decision 2)",
        "rulings": "the paper master's rulings of 2026-12-08 (R3, D9) and 2026-12-09, in docs/returns/"
                   "EVIDENCE_INVENTORY.md (section 'Step 2, phase 1') and docs/plans/evidence_inventory.md section 15",
        "rule": "every cell_*.json of the campaign directory, except a cell that P9.1's manifest declares, whose file "
                "P9.1's directory holds under the same name, equal to the campaign cell on every field except seconds "
                "and seconds_rollout, under ==",
        "code_commit": code_commit,
        "built_by": {"head": head, "tracked_changes": tracked, "git_status_porcelain": status},
        "paths": {
            "output_root": str(output_root),
            "campaign_dir": str(campaign_dir),
            "p9_1_rerolls_dir": str(rerolls_dir),
            "work_dir": str(output_root / WORK_DIR.name),
            "captures_dir": str(output_root / CAPTURES_DIR.name),
            "stop_file": str(output_root / CAPTURES_DIR.name / STOP_FILE.name),
            "run_tree": str(RUN_TREE),
            "corpus_root": str(CORPUS_ROOT),
            "draws_root": str(DRAWS_ROOT),
            "interpreter": str(INTERPRETER),
        },
        "environment": dict(ENVIRONMENT),
        "run": {
            "engine_seed": built["campaign"]["engine_seed"],
            "torch_threads": TORCH_THREADS,
            "device": DEVICE,
            "shards": SHARDS,
            "record_format_version": ar.ARTIFACT_FORMAT_VERSION,
            "per_cell": "att_rederivation.run_campaign's per-cell body, its functions imported: normalise_arm, "
                        "rederivation_env_settings, materialise_draws.draw_config_path, admission_probe."
                        "created_from_flow, build_cell_factory, admission_probe.probe_episode; the campaign "
                        "manifest's engine_seed; reproduces_committed computed, never asserted",
        },
        "campaign": built["campaign"],
        "p9_1_rerolls": built["p9_1_rerolls"],
        "list": {
            "file": str(INVENTORY_DIR / LIST_NAME),
            "format_version": LIST_FORMAT_VERSION,
            "line": "<cell file name> <sha256 of the old cell>, sorted with sorted(), each line ending in a newline",
            "digest": sha256_bytes(text.encode("utf-8")),
            "digest_of": "the list file's bytes",
            "n_cells": built["n_listed"],
            "by_scenario": scenario_counts(cells),
            "by_group": group_counts(cells),
        },
        "check_a": {
            "rule": "for each cell P9.1's manifest declares: its file in P9.1's directory, equal to the campaign cell "
                    "on every field except seconds and seconds_rollout, under ==; otherwise the cell stays on the "
                    "list and is reported here",
            "n_campaign_cells": built["campaign"]["n_cells"],
            "n_p9_1_declared": built["p9_1_rerolls"]["n_declared"],
            "n_left_out": built["n_left_out"],
            "n_listed": built["n_listed"],
            "exceptions": built["exceptions"],
        },
        "check_b": thesis,
        "check_committed_index": {
            "what": "the session's addition: the committed index the run reads (att_rederivation.committed_att_index "
                    "at the code root) against each listed old cell's committed_att_ours, under ==",
            **index_check,
        },
        "comparison": {
            "rule": "for every listed cell, the old file's sha256 equals the declared one; then every field of the new "
                    "record against the old cell's, recursively, under ==; a missing or failed new record is a "
                    "difference",
            "not_compared": list(NOT_MEASUREMENT_FIELDS),
            "declared_exceptions": list(DECLARED_EXCEPTIONS),
            "declared_exceptions_note": "none: with the handover's roots every path string comes out as the "
                                        "campaign's",
        },
        "d9_audit": {
            "commit": AUDIT_COMMIT,
            "tree": str(AUDIT_TREE),
            "out": str(AUDIT_DIR / AUDIT_NAME),
            "scratch": str(AUDIT_SCRATCH),
            "committed_file": str(COMMITTED_AUDIT),
            "committed_sha256": sha256_file(code_root / COMMITTED_AUDIT),
            "allowed_differences": list(AUDIT_ALLOWED_DIFFERENCES),
            "commands": _audit_commands(),
        },
        "expected_time": timing,
    }
    return declaration, text


def _fmt_hours(value: float) -> str:
    return f"{value:.2f} h"


def render_markdown(declaration: Mapping[str, Any]) -> str:
    """The declaration's Markdown summary, rendered from the JSON alone."""
    d = declaration
    lst, a, b, idx, t = d["list"], d["check_a"], d["check_b"], d["check_committed_index"], d["expected_time"]
    lines = [
        "# P8.4b's campaign re-rolled on committed code: the declaration",
        "",
        f"Rendered from `{INVENTORY_DIR / DECLARATION_NAME}` (format `{d['format_version']}`) by",
        "`offline.p8_4b_remeasure.render_markdown`; the JSON is the record.",
        "",
        f"- **What:** {d['what']}.",
        f"- **Rulings:** {d['rulings']}.",
        f"- **Rule:** {d['rule']}.",
        f"- **Code commit of the run:** `{d['code_commit']}`. The run's tree may differ from it only under `docs/`.",
        f"- **Work directory:** `{d['paths']['work_dir']}`; captures and the stop file: "
        f"`{d['paths']['captures_dir']}`.",
        f"- **Engine seed:** {d['run']['engine_seed']}, the campaign manifest's.",
        "",
        "## The list",
        "",
        f"`{lst['file']}`: {lst['n_cells']} cells, one line each ({lst['line']}).",
        f"Digest (sha256 of the file's bytes): `{lst['digest']}`.",
        "",
        "| scenario | cells |",
        "|---|---|",
    ]
    lines += [f"| {s} | {n} |" for s, n in lst["by_scenario"].items()]
    lines += ["", "| scenario | arm | cells |", "|---|---|---|"]
    lines += [f"| {g['scenario']} | `{g['arm']}` | {g['n']} |" for g in lst["by_group"]]
    lines += [
        "",
        "## Check (a): the cells P9.1 re-rolled",
        "",
        f"{a['n_campaign_cells']} campaign cells; P9.1's manifest declares {a['n_p9_1_declared']}; {a['n_left_out']} "
        f"left out, each with an equal re-roll; {a['n_listed']} listed; {len(a['exceptions'])} exceptions.",
    ]
    lines += [f"- `{e['cell']}`: {e['reason']}" for e in a["exceptions"]]
    q = b["quantity"]
    lines += [
        "",
        "## Check (b): the thesis number",
        "",
        f"Quantity `{q['qid']}` (register row {q['row']}): {q['pct_point']:.2f} % "
        f"[{q['pct_ci95'][0]:.2f}, {q['pct_ci95'][1]:.2f}], the {q['kind']} "
        + " ".join(f"{'+' if arm['coefficient'] > 0 else '-'} `{arm['key']}`" for arm in q["arms"])
        + f" on {q['arms'][0]['field']} at the {q['arms'][0]['clock']} clock; controller `{q['controller']}`.",
        f"{b['n_records']} records; {b['n_with_a_cell']} map to a campaign cell ({b['n_distinct_cells']} distinct); "
        f"{b['n_equal']} equal on att_ours and att_engine under ==; {b['n_on_the_list']} on the list; "
        f"{len(b['records_without_a_cell'])} without a cell.",
        "",
        "## The committed index",
        "",
        f"{idx['n_checked']} listed cells checked; {idx['n_equal']} equal; {len(idx['unequal'])} unequal. "
        f"{idx['what']}.",
        "",
        "## The comparison",
        "",
        f"{d['comparison']['rule']}. Not compared: {', '.join(d['comparison']['not_compared'])}. Declared exceptions: "
        f"{', '.join(d['comparison']['declared_exceptions']) or 'none'}.",
        "",
        "## Expected time",
        "",
        f"- One process: {t['one_process']['cells']} cells, {_fmt_hours(t['one_process']['hours_by_rates'])} by the "
        f"rates, {_fmt_hours(t['one_process']['hours_by_recorded_seconds'])} by the old cells' recorded seconds; "
        f"{t['one_process']['factory_builds']} factory builds.",
        f"- {t['shards']['of']} processes: longest shard {_fmt_hours(t['shards']['hours_by_rates_longest'])} by the "
        f"rates, {_fmt_hours(t['shards']['hours_by_recorded_seconds_longest'])} by the recorded seconds; "
        f"{sum(t['shards']['factory_builds'])} factory builds in all.",
        f"- Policy loads: {t['policy_loads_note']}.",
        f"- The campaign's own wall time, quoted from {t['campaign_wall_time']['source']}: "
        f"\"{t['campaign_wall_time']['quoted']}\"",
    ]
    camp = t["campaign_wall_time"]
    if "hours_at_the_quoted_rate" in camp:
        lines.append(
            f"- The campaign's {camp['cells']} cells at the quoted rate take "
            f"{_fmt_hours(camp['hours_at_the_quoted_rate'])}; its own five shards' recorded seconds sum to "
            + ", ".join(_fmt_hours(h) for h in camp["hours_by_recorded_seconds_per_shard"]) + "."
        )
    audit = d["d9_audit"]
    lines += [
        "",
        "## D9: the demand-shift audit re-run",
        "",
        f"At `{audit['commit']}` in `{audit['tree']}`; compared with `{audit['committed_file']}` (sha256 "
        f"`{audit['committed_sha256']}`). Only {' and '.join(f'`{p}`' for p in audit['allowed_differences'])} may "
        "differ.",
        "",
        "```",
        *audit["commands"],
        "```",
        "",
    ]
    return "\n".join(lines)


def check_declaration(declaration: Mapping[str, Any], text: str, markdown: str) -> list[str]:
    """The declaration's internal consistency: every problem found, or none."""
    problems: list[str] = []
    try:
        rows = parse_list(text)
    except ValueError as exc:
        return [f"the list does not parse: {exc}"]
    lst = declaration["list"]
    if sha256_bytes(text.encode("utf-8")) != lst["digest"]:
        problems.append("the list's sha256 is not the declared digest")
    if len(rows) != lst["n_cells"]:
        problems.append(f"the list has {len(rows)} lines, the declaration {lst['n_cells']}")
    by_scenario: dict[str, int] = {}
    for name, _ in rows:
        scenario = next((s for s in SCENARIO_KEYS if name.startswith(f"cell_{s}_")), None)
        by_scenario[str(scenario)] = by_scenario.get(str(scenario), 0) + 1
    if dict(sorted(by_scenario.items())) != dict(lst["by_scenario"]):
        problems.append(f"the list's scenarios {by_scenario} are not the declared {lst['by_scenario']}")
    if sum(g["n"] for g in lst["by_group"]) != len(rows):
        problems.append("the groups do not sum to the list")
    a = declaration["check_a"]
    if a["n_left_out"] + a["n_listed"] != a["n_campaign_cells"] or a["n_listed"] != len(rows):
        problems.append("check (a)'s counts do not add up to the campaign")
    if markdown != render_markdown(declaration):
        problems.append("the Markdown is not the rendering of the declaration")
    return problems


# ----------------------------------------------------------------------
# The run's refusals
# ----------------------------------------------------------------------


def refuse_dirty_tree(code_root: str | Path) -> str | None:
    """``git status --porcelain`` at the code root, which must print nothing (untracked files included)."""
    done = _git(code_root, "status", "--porcelain")
    if done.returncode != 0:
        return f"git status failed at {code_root}: {done.stderr.strip()}"
    if done.stdout.strip():
        return f"git status --porcelain at {code_root} is not empty: {done.stdout.strip().splitlines()[:5]}"
    return None


def refuse_tree_differs(code_root: str | Path, code_commit: str) -> str | None:
    """The tree at HEAD may differ from the declared code commit only under ``docs/``."""
    if not re.fullmatch(r"[0-9a-f]{40}", str(code_commit)):
        return f"the declared code commit {code_commit!r} is not a full commit hash"
    done = _git(code_root, "diff", "--name-only", str(code_commit), "HEAD", "--", ".", ":(exclude)docs")
    if done.returncode != 0:
        return f"cannot compare HEAD with the code commit {code_commit}: {done.stderr.strip()}"
    if done.stdout.strip():
        return f"the tree differs outside docs/ from the code commit {code_commit}: {done.stdout.split()[:5]}"
    return None


def refuse_threads(environ: Mapping[str, str]) -> str | None:
    """OMP_NUM_THREADS and MKL_NUM_THREADS must both be ``1`` (DEFERRED 41)."""
    wrong = {name: environ.get(name) for name in THREAD_VARIABLES if environ.get(name) != "1"}
    if wrong:
        return f"the thread variables must be 1: {wrong}"
    return None


def _module_locations(module: Any) -> list[str]:
    location = getattr(module, "__file__", None)
    if location:
        return [str(location)]
    return [str(entry) for entry in (getattr(module, "__path__", None) or [])]


def refuse_foreign_modules(code_root: str | Path, modules: Mapping[str, Any]) -> str | None:
    """No module of the repository's own packages may be imported from outside the code root."""
    root = Path(code_root).resolve()
    foreign: list[str] = []
    for name in sorted(modules):
        if name.split(".")[0] not in REPOSITORY_PACKAGES:
            continue
        locations = _module_locations(modules[name])
        if not locations:
            foreign.append(f"{name} (no location)")
            continue
        for location in locations:
            resolved = Path(location).resolve()
            if resolved != root and root not in resolved.parents:
                foreign.append(f"{name} from {location}")
    if foreign:
        return f"repository modules imported from outside {root}: {foreign[:5]}"
    return None


def repository_modules() -> dict[str, Any]:
    """Every imported module of the repository's packages, and each package's location even if not yet imported."""
    import importlib.util

    found: dict[str, Any] = {name: module for name, module in list(sys.modules.items())
                             if module is not None and name.split(".")[0] in REPOSITORY_PACKAGES}
    for package in REPOSITORY_PACKAGES:
        if package in found:
            continue
        spec = importlib.util.find_spec(package)
        if spec is None:
            continue
        found[package] = SimpleNamespace(__file__=spec.origin if spec.has_location else None,
                                         __path__=list(spec.submodule_search_locations or []))
    return found


def run_manifest(declaration: Mapping[str, Any], campaign_manifest_sha256: str) -> dict[str, Any]:
    """What the work directory declares: this run and nothing else."""
    return {
        "format_version": RUN_MANIFEST_FORMAT_VERSION,
        "code_commit": declaration["code_commit"],
        "list_digest": declaration["list"]["digest"],
        "n_cells": declaration["list"]["n_cells"],
        "engine_seed": declaration["run"]["engine_seed"],
        "campaign_manifest_sha256": campaign_manifest_sha256,
    }


def failure_file_name(cell_name: str) -> str:
    """A failed cell's record name: never a ``cell_*.json``."""
    return FAILURE_PREFIX + cell_name[len("cell_"):]


def refuse_work_dir(work_dir: str | Path, output_root: str | Path, listed_names: Sequence[str],
                    manifest: Mapping[str, Any]) -> str | None:
    """The work directory: an immediate child of the output root, holding nothing but this run's own files.

    A first start needs it absent or empty.  A resume finds this run's manifest, equal to *manifest*, and only this
    run's records: listed cells' records and failures, run records, and the writer's temporary files.
    """
    work, output = Path(work_dir), Path(output_root)
    if work.resolve().parent != output.resolve():
        return f"the work directory {work} is not an immediate child of {output}"
    if not work.exists():
        return None
    if not work.is_dir():
        return f"{work} exists and is not a directory"
    entries = sorted(work.iterdir())
    if not entries:
        return None
    manifest_path = work / RUN_MANIFEST_NAME
    if not manifest_path.is_file():
        return f"{work} holds files but no {RUN_MANIFEST_NAME}: {[p.name for p in entries[:5]]}"
    try:
        recorded = _load(manifest_path)
    except ValueError:
        return f"{manifest_path} is not JSON"
    if recorded != dict(manifest):
        return f"{manifest_path} declares another run: {recorded}"
    listed = set(listed_names)
    failures = {failure_file_name(name) for name in listed}
    strangers = []
    for path in entries:
        name = path.name
        if path.is_dir() or not (
            name == RUN_MANIFEST_NAME
            or name in listed
            or name in failures
            or (name.startswith(RUN_RECORD_PREFIX) and name.endswith(".json"))
            or WRITER_TEMP_PATTERN.match(name)
        ):
            strangers.append(name)
    if strangers:
        return f"{work} holds files that are not this run's: {strangers[:5]}"
    return None


def refuse_engine_seed(campaign_manifest: Mapping[str, Any], declared: int) -> str | None:
    """The campaign manifest's engine seed must be the declared one."""
    if int(campaign_manifest["engine_seed"]) != int(declared):
        return f"the campaign manifest's engine_seed {campaign_manifest['engine_seed']} is not the declared {declared}"
    return None


def refuse_list(text: str, declared_digest: str, campaign: Mapping[str, ar.CellKey]) -> str | None:
    """The list run must be the declared one: its digest, and every line a campaign cell."""
    if sha256_bytes(text.encode("utf-8")) != declared_digest:
        return f"the list's sha256 is not the declaration's digest {declared_digest}"
    try:
        rows = parse_list(text)
    except ValueError as exc:
        return str(exc)
    unknown = [name for name, _ in rows if name not in campaign]
    if unknown:
        return f"{len(unknown)} listed cells are not campaign cells: {unknown[:3]}"
    return None


def refuse_stop_file(stop_file: str | Path) -> str | None:
    """A session never starts while the stop file exists; the author removes it by hand (as P9.1's and P9.3's do)."""
    if Path(stop_file).exists():
        return f"the stop file {stop_file} exists: a session never starts while it is there; remove it by hand"
    return None


def refuse_campaign_manifest(actual_sha256: str, declared_sha256: str) -> str | None:
    """The campaign manifest must be the one the declaration was built from."""
    if actual_sha256 != declared_sha256:
        return f"the campaign manifest's sha256 {actual_sha256} is not the declared {declared_sha256}"
    return None


def preflight_refusals(*, code_root: str | Path, declaration: Mapping[str, Any], text: str,
                       campaign_manifest: Mapping[str, Any], campaign_manifest_sha256: str,
                       environ: Mapping[str, str], modules: Mapping[str, Any],
                       output_root: str | Path = OUTPUT_ROOT) -> list[str]:
    """Every reason the run refuses to start, checked before anything is written; it starts only on an empty list.

    *output_root* is the brief's ``/home/filip/rltraffic/output``, never the declaration's own value, so that a
    declaration cannot move the work directory elsewhere.
    """
    list_reason = refuse_list(text, declaration["list"]["digest"], manifest_cells(campaign_manifest))
    listed = [name for name, _ in parse_list(text)] if list_reason is None else []
    manifest = run_manifest(declaration, declaration["campaign"]["manifest_sha256"])
    reasons = [
        refuse_dirty_tree(code_root),
        refuse_tree_differs(code_root, declaration["code_commit"]),
        refuse_threads(environ),
        refuse_foreign_modules(code_root, modules),
        refuse_work_dir(declaration["paths"]["work_dir"], output_root, listed, manifest),
        refuse_engine_seed(campaign_manifest, declaration["run"]["engine_seed"]),
        refuse_campaign_manifest(campaign_manifest_sha256, declaration["campaign"]["manifest_sha256"]),
        refuse_stop_file(declaration["paths"]["stop_file"]),
        list_reason,
    ]
    return [reason for reason in reasons if reason is not None]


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
    import offline.admission_probe as ap
    import offline.materialise_draws as md

    method, tier = ar.normalise_arm(cell.scenario, cell.arm)
    tier_key = (cell.scenario, tier)
    if tier_key not in caches.settings:
        caches.settings[tier_key] = ar.rederivation_env_settings(cell.scenario, tier, roots)
    settings = caches.settings[tier_key]
    horizon = int(settings["max_steps"]) * int(settings["delta_time"])

    config_key = (cell.scenario, int(cell.draw_id))
    if config_key not in caches.config:
        caches.config[config_key] = Path(
            md.draw_config_path(SCENARIO_KEYS[cell.scenario], int(cell.draw_id), out_root=roots.draws_root)
        )
    config = caches.config[config_key]
    created_key = (cell.scenario, int(cell.draw_id), horizon)
    if created_key not in caches.created:
        caches.created[created_key] = ap.created_from_flow(config.parent / "flow.json", horizon_seconds=horizon)

    factory_key = (cell.scenario, cell.arm, cell.seed)
    if factory_key not in caches.factory:
        caches.factory[factory_key] = ar.build_cell_factory(
            cell.scenario, cell.arm, cell.seed, roots, device=device, config_path=config
        )
    factory, source = caches.factory[factory_key]

    episode = ap.probe_episode(
        scenario=cell.scenario,
        tier=tier,
        method=method,
        arm=cell.arm,
        seed=cell.seed,
        draw_id=int(cell.draw_id),
        config_path=config,
        env_settings=settings,
        scenario_id=SCENARIO_KEYS[cell.scenario],
        choose_action_factory=factory,
        engine_seed=int(engine_seed),
        created=caches.created[created_key],
    )
    expected = committed.get((cell.scenario, cell.arm, cell.seed, cell.draw_id))
    return {
        "format_version": ar.ARTIFACT_FORMAT_VERSION,
        **episode.as_record(),
        "committed_att_ours": expected,
        "reproduces_committed": expected is not None and float(episode.att_ours) == expected,
        "policy_source": dict(source),
    }


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def failure_record(cell: ar.CellKey, exc: BaseException) -> dict[str, Any]:
    """A failed cell's record."""
    return {
        "format_version": FAILURE_FORMAT_VERSION,
        "cell": f"{cell.scenario}|{cell.arm}|{cell.seed}|{cell.draw_id}",
        "file": ar.cell_file_name(cell),
        "error_type": type(exc).__name__,
        "error": str(exc)[:4000],
        "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-8000:],
        "at": _utc_now(),
    }


def run_cells(cells: Sequence[ar.CellKey], *, roots: Any, engine_seed: int, device: str | None,
              committed: Mapping[tuple[str, str, int | None, int], float], protected: Sequence[Path],
              should_stop: Callable[[], bool] | None = None,
              progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Roll every cell not yet written, in order; a failure or a non-reproduction is recorded and the run goes on.

    No refusal, no systemic stop, nothing skipped but a cell whose record already exists.  *should_stop* is asked
    before every cell, never inside one.
    """
    from offline.tier_sweep import write_json_guarded

    work = Path(roots.work_dir)
    caches = CellCaches()
    written = skipped = failed = not_reproducing = 0
    stopped, not_reached = False, 0
    started = time.perf_counter()
    for index, cell in enumerate(cells, start=1):
        if should_stop is not None and should_stop():
            stopped, not_reached = True, len(cells) - index + 1
            break
        name = ar.cell_file_name(cell)
        destination = work / name
        if destination.is_file():
            skipped += 1
            continue
        try:
            record = remeasure_cell(cell, roots=roots, engine_seed=engine_seed, device=device, committed=committed,
                                    caches=caches)
        except Exception as exc:  # noqa: BLE001 - a cell's failure is data, recorded, and the run goes on
            write_json_guarded(failure_record(cell, exc), work / failure_file_name(name), protected)
            failed += 1
            continue
        write_json_guarded(record, destination, protected)
        written += 1
        not_reproducing += 0 if record["reproduces_committed"] else 1
        if progress is not None and (written % 25 == 0 or index == len(cells)):
            rate = (time.perf_counter() - started) / max(written, 1)
            progress(f"  {index}/{len(cells)} written={written} skipped={skipped} failed={failed} "
                     f"not_reproducing={not_reproducing} {rate:.2f} s/episode")
    return {
        "cells": len(cells),
        "written": written,
        "skipped_already_written": skipped,
        "failed": failed,
        "not_reproducing": not_reproducing,
        "stopped": stopped,
        "not_reached": not_reached,
        "seconds": time.perf_counter() - started,
    }


# ----------------------------------------------------------------------
# status, compare, compare-audit
# ----------------------------------------------------------------------


def run_status(work_dir: str | Path, listed_names: Sequence[str]) -> dict[str, Any]:
    """How many listed cells are written, reproduce, failed or are missing: computed from disk every time."""
    work = Path(work_dir)
    present = {p.name for p in work.glob("cell_*.json")} if work.is_dir() else set()
    written = [name for name in listed_names if name in present]
    reproducing = sum(1 for name in written if _load(work / name).get("reproduces_committed") is True)
    failed = [name for name in listed_names if name not in present and (work / failure_file_name(name)).is_file()]
    runs = sorted(p.name for p in work.glob(f"{RUN_RECORD_PREFIX}*.json")) if work.is_dir() else []
    return {
        "listed": len(listed_names),
        "written": len(written),
        "reproducing": reproducing,
        "not_reproducing": len(written) - reproducing,
        "failed_not_written": len(failed),
        "missing": len(listed_names) - len(written),
        "complete": len(written) == len(listed_names),
        "run_records": len(runs),
    }


def _iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compare(*, campaign_dir: str | Path, work_dir: str | Path, listed: Sequence[tuple[str, str]],
            not_compared: Sequence[str] = NOT_MEASUREMENT_FIELDS + DECLARED_EXCEPTIONS) -> dict[str, Any]:
    """Every listed cell: the old file's sha256 against the declared one, then every field, under ``==``."""
    campaign_dir, work = Path(campaign_dir), Path(work_dir)
    differences: list[dict[str, Any]] = []
    differing: set[str] = set()
    mtimes: list[float] = []

    def note(name: str, where: str, old: Any, new: Any) -> None:
        differing.add(name)
        differences.append({"cell": name, "field": where, "old": _json_value(old), "new": _json_value(new)})

    for name, declared in listed:
        old_path, new_path = campaign_dir / name, work / name
        if not old_path.is_file():
            note(name, "<old cell sha256>", declared, MISSING)
            continue
        mtimes.append(old_path.stat().st_mtime)
        actual = sha256_file(old_path)
        if actual != declared:
            note(name, "<old cell sha256>", declared, actual)
        if not new_path.is_file():
            failure = work / failure_file_name(name)
            if failure.is_file():
                error = _load(failure)
                note(name, "<record>", "present", f"failed: {error.get('error_type')}: {error.get('error')}")
            else:
                note(name, "<record>", "present", MISSING)
            continue
        for where, old, new in record_differences(_load(old_path), _load(new_path), ignore=not_compared):
            note(name, where, old, new)
    return {
        "format_version": COMPARISON_FORMAT_VERSION,
        "n_compared": len(listed),
        "n_differing": len(differing),
        "not_compared": list(not_compared),
        "differences": differences,
        "old_cells_written": {"first": _iso(min(mtimes)) if mtimes else None,
                              "last": _iso(max(mtimes)) if mtimes else None},
    }


def compare_lines(result: Mapping[str, Any]) -> list[str]:
    """``compare``'s printed lines: the count, then every difference."""
    lines = [f"{result['n_compared']} compared, {result['n_differing']} differing"]
    for row in result["differences"]:
        old = "<missing>" if row["old"]["missing"] else repr(row["old"]["value"])
        new = "<missing>" if row["new"]["missing"] else repr(row["new"]["value"])
        lines.append(f"{row['cell']} {row['field']} old={old} new={new}")
    return lines


def audit_difference_allowed(path: str) -> bool:
    """Whether a difference at *path* is one of the two ruling D9.3 allows."""
    for allowed in AUDIT_ALLOWED_DIFFERENCES:
        pattern = "^" + re.escape(allowed).replace(r"\*", "[^/]+") + "$"
        if re.match(pattern, path):
            return True
    return False


def compare_audit(committed: Any, new: Any) -> dict[str, Any]:
    """A re-run audit against the committed one, field by field; only the two allowed fields may differ."""
    rows = [
        {"field": where, "old": _json_value(old), "new": _json_value(value), "allowed": audit_difference_allowed(where)}
        for where, old, value in record_differences(committed, new)
    ]
    holds = all(row["allowed"] for row in rows)
    return {
        "format_version": AUDIT_COMPARISON_FORMAT_VERSION,
        "allowed_differences": list(AUDIT_ALLOWED_DIFFERENCES),
        "n_differences": len(rows),
        "n_not_allowed": sum(1 for row in rows if not row["allowed"]),
        "differences": rows,
        "verdict": "only the allowed fields differ" if holds
        else "a field outside the two allowed differs: D9 returns to the paper master",
    }


def compare_audit_lines(result: Mapping[str, Any]) -> list[str]:
    """``compare-audit``'s printed lines: every difference with its verdict, then the verdict."""
    lines = []
    for row in result["differences"]:
        old = "<missing>" if row["old"]["missing"] else repr(row["old"]["value"])
        new = "<missing>" if row["new"]["missing"] else repr(row["new"]["value"])
        lines.append(f"{row['field']} old={old} new={new} {'allowed' if row['allowed'] else 'NOT ALLOWED'}")
    lines.append(f"{result['n_differences']} differences, {result['n_not_allowed']} not allowed: {result['verdict']}")
    return lines


# ----------------------------------------------------------------------
# The CLI
# ----------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """The five subcommands."""
    parser = argparse.ArgumentParser(prog="python -m offline.p8_4b_remeasure", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    declare = commands.add_parser("declare", help="write the declaration under docs/inventory/ (read-only on output/)")
    declare.add_argument("--code-commit", required=True, help="the full hash of the run's code commit, = HEAD")
    run = commands.add_parser("run", help="re-roll this process's shard of the list")
    run.add_argument("--shard", type=int, required=True)
    run.add_argument("--of", type=int, required=True)
    run.add_argument("--hours", type=float, required=True, help="end between cells after this many hours")
    run.add_argument("--torch-threads", type=int, default=TORCH_THREADS)
    commands.add_parser("status", help="how many listed cells are written")
    comparing = commands.add_parser("compare", help="every listed cell's new record against its old cell")
    comparing.add_argument("--out", required=True, help="a new file for the result")
    audit = commands.add_parser("compare-audit", help="a re-run demand-shift audit against the committed one")
    audit.add_argument("--new", required=True)
    audit.add_argument("--out", required=True, help="a new file for the result")
    return parser


def load_declaration(code_root: str | Path) -> tuple[dict[str, Any], str]:
    """The committed declaration and list, from the code root."""
    root = Path(code_root)
    return _load(root / INVENTORY_DIR / DECLARATION_NAME), (root / INVENTORY_DIR / LIST_NAME).read_text(
        encoding="utf-8")


def _write_new(payload: Mapping[str, Any], out: Path, forbidden: Sequence[Path]) -> None:
    """Write a result to a NEW file outside every *forbidden* directory."""
    from offline.dt_gate import write_json_atomic

    resolved = out.resolve()
    for root in forbidden:
        root = Path(root).resolve()
        if resolved == root or root in resolved.parents:
            raise PermissionError(f"{out} lies under {root}, which this command never writes")
    if out.exists():
        raise FileExistsError(f"{out} exists; a result is written once, to a new file")
    write_json_atomic(dict(payload), out)


def _versions() -> dict[str, Any]:
    import importlib.metadata as metadata

    found: dict[str, Any] = {"python": sys.version}
    for package in ("numpy", "torch", "CityFlow"):
        try:
            found[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            found[package] = None
    return found


def _cmd_declare(args: argparse.Namespace, code_root: Path) -> int:
    from offline.dt_gate import write_json_atomic

    head = _git(code_root, "rev-parse", "HEAD").stdout.strip()
    tracked = _git(code_root, "status", "--porcelain", "--untracked-files=no").stdout.strip()
    if head != args.code_commit or tracked:
        print(f"REFUSED: declare runs at the code commit with a clean tracked tree; HEAD {head}, "
              f"--code-commit {args.code_commit}, tracked changes {tracked.splitlines()[:5]}", flush=True)
        return EXIT_REFUSED
    declaration, text = build_declaration(code_root=code_root, code_commit=args.code_commit)
    directory = code_root / INVENTORY_DIR
    directory.mkdir(parents=True, exist_ok=True)
    (directory / LIST_NAME).write_text(text, encoding="utf-8")
    write_json_atomic(declaration, directory / DECLARATION_NAME)
    (directory / MARKDOWN_NAME).write_text(render_markdown(declaration), encoding="utf-8")
    print(f"declared {declaration['list']['n_cells']} cells, digest {declaration['list']['digest']}; "
          f"check (a): {len(declaration['check_a']['exceptions'])} exceptions; check (b): "
          f"{declaration['check_b']['n_on_the_list']} of {declaration['check_b']['n_records']} records' cells on the "
          f"list; committed index: {len(declaration['check_committed_index']['unequal'])} unequal", flush=True)
    return EXIT_DONE


def _new_run_record_path(work: Path, stem: str) -> Path:
    """A run record's path that no earlier start used: a run record is evidence and is never overwritten."""
    index = 0
    while (work / f"{RUN_RECORD_PREFIX}{stem}_{index}.json").exists():
        index += 1
    return work / f"{RUN_RECORD_PREFIX}{stem}_{index}.json"


def _cmd_run(args: argparse.Namespace, code_root: Path) -> int:
    from offline import admission_probe as ap
    from offline import materialise_draws  # noqa: F401 - imported before the module check, as the cell path needs it
    from offline.offline_baselines import pin_torch_threads
    from offline.tier_sweep import assert_writable, write_json_guarded

    declaration, text = load_declaration(code_root)
    paths = declaration["paths"]
    campaign_dir, work = Path(paths["campaign_dir"]), Path(paths["work_dir"])
    manifest_bytes = (campaign_dir / ar.MANIFEST_NAME).read_bytes()
    campaign_manifest = json.loads(manifest_bytes)
    reasons = preflight_refusals(code_root=code_root, declaration=declaration, text=text,
                                 campaign_manifest=campaign_manifest,
                                 campaign_manifest_sha256=sha256_bytes(manifest_bytes), environ=os.environ,
                                 modules=repository_modules(), output_root=OUTPUT_ROOT)
    if reasons:
        for reason in reasons:
            print(f"REFUSED: {reason}", flush=True)
        return EXIT_REFUSED

    campaign = manifest_cells(campaign_manifest)
    listed = [campaign[name] for name, _ in parse_list(text)]
    cells = ar.shard_cells(listed, shard=int(args.shard), of=int(args.of))
    old_seconds = {cell: float(_load(campaign_dir / ar.cell_file_name(cell))["seconds"]) for cell in cells}
    pending = [cell for cell in cells if not (work / ar.cell_file_name(cell)).is_file()]
    rates = ar.MEASURED_SECONDS_PER_EPISODE
    print(f"PLAN: shard {args.shard} of {args.of}: {len(cells)} cells, {len(cells) - len(pending)} already written, "
          f"{len(pending)} to roll; expected {sum(rates[c.scenario] for c in pending) / 3600:.2f} h by the rates, "
          f"{sum(old_seconds[c] for c in pending) / 3600:.2f} h by the old cells' recorded seconds; this session ends "
          f"between cells after {args.hours} h, or when {paths['stop_file']} exists. Work dir {work}", flush=True)

    pin_torch_threads(int(args.torch_threads))
    import torch

    roots = ap.ProbeRoots(repo_root=code_root, corpus_root=Path(paths["corpus_root"]),
                          draws_root=Path(paths["draws_root"]), output_root=Path(paths["output_root"]),
                          work_dir=work)
    protected = ap.default_protected_roots(roots)
    assert_writable(work / RUN_MANIFEST_NAME, protected)
    work.mkdir(exist_ok=True)
    manifest = run_manifest(declaration, declaration["campaign"]["manifest_sha256"])
    if not (work / RUN_MANIFEST_NAME).is_file():
        write_json_guarded(manifest, work / RUN_MANIFEST_NAME, protected)
    start = _utc_now()
    record_path = _new_run_record_path(work, f"{start.replace(':', '')}_shard{args.shard}of{args.of}_{os.getpid()}")
    run_record: dict[str, Any] = {
        "format_version": RUN_RECORD_FORMAT_VERSION,
        "command_line": list(sys.argv),
        "code_root": str(code_root),
        "head": _git(code_root, "rev-parse", "HEAD").stdout.strip(),
        "declared_code_commit": declaration["code_commit"],
        "git_status_porcelain": _git(code_root, "status", "--porcelain").stdout,
        "utc_start": start,
        "utc_end": None,
        "environment": {name: os.environ.get(name) for name in ENVIRONMENT},
        "torch_get_num_threads": torch.get_num_threads(),
        "interpreter": sys.executable,
        "versions": _versions(),
        "shard": int(args.shard),
        "of": int(args.of),
        "hours": float(args.hours),
        "outcome": None,
    }
    write_json_guarded(run_record, record_path, protected)
    committed = ar.committed_att_index(repo_root=code_root, output_root=Path(paths["output_root"]))
    deadline = time.monotonic() + float(args.hours) * 3600.0
    stop_file = Path(paths["stop_file"])
    outcome: dict[str, Any] | None = None
    try:
        outcome = run_cells(cells, roots=roots, engine_seed=int(declaration["run"]["engine_seed"]),
                            device=declaration["run"]["device"], committed=committed, protected=protected,
                            should_stop=lambda: time.monotonic() >= deadline or stop_file.exists(),
                            progress=lambda line: print(line, flush=True))
    finally:
        run_record.update({"utc_end": _utc_now(), "outcome": outcome})
        write_json_guarded(run_record, record_path, protected)
    state = run_status(work, [name for name, _ in parse_list(text)])
    print(f"written={outcome['written']} skipped={outcome['skipped_already_written']} failed={outcome['failed']} "
          f"not_reproducing={outcome['not_reproducing']} stopped={outcome['stopped']} "
          f"not_reached={outcome['not_reached']}; the list: {state['written']} of {state['listed']} written",
          flush=True)
    if outcome["stopped"]:
        return EXIT_STOPPED
    return EXIT_DONE if outcome["failed"] == 0 and outcome["not_reproducing"] == 0 else EXIT_DIFFERENCES


def main(argv: Sequence[str] | None = None, *, code_root: str | Path | None = None) -> int:
    """Run one subcommand.  0 done; 1 differences, failures or non-reproductions; 2 refused; 3 stopped (resumable)."""
    args = build_parser().parse_args(argv)
    root = Path(code_root) if code_root is not None else CODE_ROOT
    if args.command == "declare":
        return _cmd_declare(args, root)
    if args.command == "run":
        return _cmd_run(args, root)
    declaration, text = load_declaration(root)
    paths = declaration["paths"]
    if args.command in ("status", "compare"):
        if sha256_bytes(text.encode("utf-8")) != declaration["list"]["digest"]:
            print(f"REFUSED: the list's sha256 is not the declaration's digest {declaration['list']['digest']}",
                  flush=True)
            return EXIT_REFUSED
        listed = parse_list(text)
    if args.command == "status":
        print(json.dumps(run_status(paths["work_dir"], [name for name, _ in listed]), indent=2, sort_keys=True),
              flush=True)
        return EXIT_DONE
    if args.command == "compare":
        manifest_path = Path(paths["work_dir"]) / RUN_MANIFEST_NAME
        if manifest_path.is_file() and _load(manifest_path) != run_manifest(
                declaration, declaration["campaign"]["manifest_sha256"]):
            print(f"REFUSED: {manifest_path} declares another run than the committed declaration", flush=True)
            return EXIT_REFUSED
        result = compare(campaign_dir=paths["campaign_dir"], work_dir=paths["work_dir"], listed=listed)
        result["list_digest"] = declaration["list"]["digest"]
        result["code_commit"] = declaration["code_commit"]
        _write_new(result, Path(args.out), [Path(paths["campaign_dir"]), Path(paths["work_dir"])])
        for line in compare_lines(result):
            print(line, flush=True)
        return EXIT_DONE if result["n_differing"] == 0 else EXIT_DIFFERENCES
    committed = _load(root / COMMITTED_AUDIT)
    result = compare_audit(committed, _load(args.new))
    result["committed_sha256"] = sha256_file(root / COMMITTED_AUDIT)
    result["new_sha256"] = sha256_file(args.new)
    _write_new(result, Path(args.out), [Path(paths["campaign_dir"]), Path(paths["work_dir"])])
    for line in compare_audit_lines(result):
        print(line, flush=True)
    return EXIT_DONE if result["n_not_allowed"] == 0 else EXIT_DIFFERENCES


if __name__ == "__main__":
    raise SystemExit(main())
