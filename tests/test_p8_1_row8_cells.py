"""P8.1 row 8: the context sweep's per-episode file (``docs/plans/p8.1.md`` section 7).

The committed file must reproduce ``docs/data/p5_3c_context_sweep.json`` under ``==``: the per-draw means over seeds by
the artifact's ``reduction_order`` and the per-seed trend contrasts by the committed code path, both through
``offline.context_sweep``'s own functions and through this test's own numpy calls.  The builder is tested on synthetic
chunks in the ``p5.3c-cell/1.0`` format (``tests/p5_3c_campaign_fixtures.py``); the rebuild from the real chunks needs
``RLTRAFFIC_OUTPUT_ROOT`` and is skipped without it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import offline.final_statistic as fs
from offline import context_sweep as cs
from tests.p5_3c_campaign_fixtures import fixture_att, fixture_chunk

DATA = Path(__file__).resolve().parents[1] / "docs" / "data"
ROW8 = DATA / fs.ROW8_FILE_NAME
ARMS = [f"mappo1000_k{k}_b64" for k in (1, 2, 5, 10, 20)]
CLOCKS = ("att_engine", "att_ours")


@pytest.fixture(scope="module")
def committed() -> dict[str, Any]:
    return json.loads(ROW8.read_bytes())


@pytest.fixture(scope="module")
def sweep() -> dict[str, Any]:
    return json.loads((DATA / "p5_3c_context_sweep.json").read_bytes())


def by_cell(payload: dict[str, Any]) -> dict[tuple[str, int, int], dict[str, Any]]:
    return {(c["arm"], c["seed"], c["draw_id"]): c for c in payload["cells"]}


def test_the_file_holds_each_of_the_2500_episodes_once_with_a11b_s_five_quantities(committed: dict[str, Any]) -> None:
    assert committed["format_version"] == fs.ROW8_FORMAT_VERSION == "p8.1-context-sweep-cells/1.0"
    assert committed["arms"] == ARMS and committed["seeds"] == list(fs.SEEDS)
    assert committed["fields"] == list(fs.ROW8_FIELDS)
    cells = by_cell(committed)
    assert len(committed["cells"]) == len(cells) == 2500
    assert set(cells) == {(a, s, d) for a in ARMS for s in fs.SEEDS for d in fs.DRAWS}
    for (arm, seed, draw), cell in cells.items():
        assert cell["k"] == int(arm.split("_k")[1].split("_")[0]) and cell["batch"] == 64
        for field in fs.ROW8_FIELDS:
            assert isinstance(cell[field], (int, float)) and not isinstance(cell[field], bool)
        assert np.isfinite(cell["att_engine"]) and np.isfinite(cell["att_ours"])


def test_the_file_reproduces_the_committed_per_draw_means_by_both_routes(committed: dict[str, Any],
                                                                          sweep: dict[str, Any]) -> None:
    cells = by_cell(committed)
    compared = 0
    for arm in ARMS:
        for clock in CLOCKS:
            stored = sweep["per_draw_means"][arm][clock]
            module = cs.per_draw_means({(s, d): cells[(arm, s, d)][clock] for s in fs.SEEDS for d in fs.DRAWS})
            for d in fs.DRAWS:
                own = float(np.mean(np.asarray([cells[(arm, s, d)][clock] for s in fs.SEEDS], dtype=np.float64)))
                assert module[d] == own == stored[str(d)]
                compared += 1
    assert compared == 1000


def test_the_file_reproduces_the_committed_per_seed_contrasts_by_both_routes(committed: dict[str, Any],
                                                                              sweep: dict[str, Any]) -> None:
    cells = by_cell(committed)
    for clock in CLOCKS:
        block = sweep["per_seed"]["mappo1000"][clock]
        seed_values = []
        for seed in fs.SEEDS:
            contrasts = [cs.rank_contrast({k: cells[(f"mappo1000_k{k}_b64", seed, d)][clock] for k in (1, 2, 5, 10, 20)})
                         for d in fs.DRAWS]
            own = []
            for d in fs.DRAWS:
                total = 0.0
                for c, k in zip((-2, -1, 0, 1, 2), (1, 2, 5, 10, 20)):
                    total = total + c * float(cells[(f"mappo1000_k{k}_b64", seed, d)][clock])
                own.append(total)
            assert contrasts == own
            value = float(np.mean(np.asarray(contrasts, dtype=np.float64)))
            assert value == block["seeds"][str(seed)]
            seed_values.append(value)
        values = np.asarray(seed_values, dtype=np.float64)
        assert float(values.mean()) == block["mean"] and float(values.std(ddof=1)) == block["sd_ddof1"]


def test_the_file_s_checkpoints_are_the_pinned_training_record_s(committed: dict[str, Any]) -> None:
    runs = cs.load_train_record(DATA)["runs"]
    assert len(committed["checkpoints"]) == 25
    for arm in ARMS:
        for seed in fs.SEEDS:
            entry = runs[f"{arm}_seed{seed}"]
            assert committed["checkpoints"][f"{arm}_seed{seed}"] == {"path": entry["checkpoint"],
                                                                      "sha256": entry["checkpoint_sha256"]}


def test_the_file_names_the_sweep_artifact_and_the_chunks_commit(committed: dict[str, Any],
                                                                 sweep: dict[str, Any]) -> None:
    source = committed["source"]
    assert source["chunk_code_commits"] == sweep["provenance"]["chunk_code_commits"]
    assert source["artifact_sha256"] == fs.sha256_file(DATA / "p5_3c_context_sweep.json")
    assert source["train_record_sha256"] == cs.TRAIN_RECORD_SHA256
    assert committed["reproduces"] == {"per_draw_means": {"n_compared": 1000, "n_equal": 1000},
                                       "per_seed": {"n_compared": 10, "n_equal": 10}}


# ----------------------------------------------------------------------------------------------------------------------
# The builder on synthetic chunks
# ----------------------------------------------------------------------------------------------------------------------

COMMIT = "d" * 40


def synthetic_tree(root: Path) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    cells_dir = root / "cells"
    cells_dir.mkdir()
    runs: dict[str, Any] = {}
    for arm in ARMS:
        k = int(arm.split("_k")[1].split("_")[0])
        for seed in fs.SEEDS:
            run = f"{arm}_seed{seed}"
            runs[run] = {"checkpoint": f"p5_3c_training/checkpoints/{run}.pt",
                         "checkpoint_sha256": f"{(k * 1000 + seed):064x}"}
            for draw in fs.DRAWS:
                demand = {"config_sha256": f"{draw:064x}", "flow_sha256": f"{draw + 7:064x}"}
                chunk = fixture_chunk("sweep", "mappo1000", k, 64, seed, draw,
                                      checkpoint={"path": runs[run]["checkpoint"], "sha256": runs[run]["checkpoint_sha256"],
                                                  "checked_against": ["fixture"]},
                                      demand=demand, commit=COMMIT)
                (cells_dir / chunk["name"]).write_text(json.dumps(chunk), encoding="utf-8")
    values = {(a, s, d): dict(zip(CLOCKS, fixture_att("sweep", "mappo1000", int(a.split("_k")[1].split("_")[0]), 64, s, d)))
              for a in ARMS for s in fs.SEEDS for d in fs.DRAWS}
    per_draw = {a: {c: {str(d): v for d, v in cs.per_draw_means(
        {(s, d): values[(a, s, d)][c] for s in fs.SEEDS for d in fs.DRAWS}).items()} for c in CLOCKS} for a in ARMS}
    per_seed: dict[str, Any] = {}
    for c in CLOCKS:
        seeds = {str(s): float(np.mean(np.asarray(
            [cs.rank_contrast({k: values[(f"mappo1000_k{k}_b64", s, d)][c] for k in (1, 2, 5, 10, 20)}) for d in fs.DRAWS],
            dtype=np.float64))) for s in fs.SEEDS}
        arr = np.asarray(list(seeds.values()), dtype=np.float64)
        per_seed[c] = {"seeds": seeds, "mean": float(arr.mean()), "sd_ddof1": float(arr.std(ddof=1))}
    artifact = {"per_draw_means": per_draw, "per_seed": {"mappo1000": per_seed},
                "provenance": {"chunk_code_commits": [COMMIT]}}
    return cells_dir, runs, artifact


@pytest.fixture(scope="module")
def tree(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    return synthetic_tree(tmp_path_factory.mktemp("row8"))


INPUTS = {"artifact_sha256": "a" * 64, "train_record_sha256": "b" * 64}


def test_the_builder_reproduces_its_inputs_and_reports_the_reproduction(
    tree: tuple[Path, dict[str, Any], dict[str, Any]],
) -> None:
    cells_dir, runs, artifact = tree
    payload = fs.row8_cells_payload(cells_dir, train_runs=runs, sweep_artifact=artifact, inputs=INPUTS)
    assert payload["reproduces"] == {"per_draw_means": {"n_compared": 1000, "n_equal": 1000},
                                     "per_seed": {"n_compared": 10, "n_equal": 10}}
    cells = by_cell(payload)
    engine, ours = fixture_att("sweep", "mappo1000", 5, 64, 303, 1042)
    assert (cells[("mappo1000_k5_b64", 303, 1042)]["att_engine"], cells[("mappo1000_k5_b64", 303, 1042)]["att_ours"]) == (
        engine, ours)
    chunk_path = cells_dir / "cell_mappo1000_k5_b64_seed303_draw1042.json"
    assert cells[("mappo1000_k5_b64", 303, 1042)]["chunk_sha256"] == fs.sha256_file(chunk_path)
    assert payload["source"]["chunk_code_commits"] == [COMMIT]
    assert payload["demand"]["1042"] == {"config_sha256": f"{1042:064x}", "flow_sha256": f"{1049:064x}"}


def _with_chunk(cells_dir: Path, tmp_path: Path, name: str, change: Any) -> Path:
    copy = tmp_path / "cells"
    copy.mkdir()
    for path in cells_dir.iterdir():
        (copy / path.name).write_bytes(path.read_bytes())
    if change is None:
        (copy / name).unlink()
    else:
        chunk = json.loads((copy / name).read_bytes())
        change(chunk)
        (copy / name).write_text(json.dumps(chunk), encoding="utf-8")
    return copy


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (None, "absent"),
        (lambda c: c.update(format_version="p5.3c-cell/0.9"), "format_version"),
        (lambda c: c["checkpoint"].update(sha256="e" * 64), "checkpoint"),
        (lambda c: c.update(code_commit="f" * 40), "code_commit"),
        (lambda c: c["demand"].update(flow_sha256="0" * 64), "demand"),
        (lambda c: c["episode"].update(att_engine=c["episode"]["att_engine"] + 1e-9), "per_draw_means"),
    ],
)
def test_the_builder_refuses_before_anything_is_returned(tree: tuple[Path, dict[str, Any], dict[str, Any]],
                                                         tmp_path: Path, change: Any, message: str) -> None:
    cells_dir, runs, artifact = tree
    broken = _with_chunk(cells_dir, tmp_path, "cell_mappo1000_k10_b64_seed202_draw1077.json", change)
    with pytest.raises(ValueError, match=message):
        fs.row8_cells_payload(broken, train_runs=runs, sweep_artifact=artifact, inputs=INPUTS)


def test_the_builder_refuses_a_run_whose_chunks_all_name_a_checkpoint_the_pinned_record_does_not(
    tree: tuple[Path, dict[str, Any], dict[str, Any]],
) -> None:
    cells_dir, runs, artifact = tree
    pinned = {name: dict(entry) for name, entry in runs.items()}
    pinned["mappo1000_k2_b64_seed404"]["checkpoint_sha256"] = "9" * 64
    with pytest.raises(ValueError, match="pinned training record"):
        fs.row8_cells_payload(cells_dir, train_runs=pinned, sweep_artifact=artifact, inputs=INPUTS)


def test_the_builder_refuses_cells_that_reproduce_the_per_draw_means_but_not_a_per_seed_contrast(
    tree: tuple[Path, dict[str, Any], dict[str, Any]],
) -> None:
    cells_dir, runs, artifact = tree
    changed = json.loads(json.dumps(artifact))
    changed["per_seed"]["mappo1000"]["att_ours"]["seeds"]["303"] += 1e-9
    with pytest.raises(ValueError, match="per_seed"):
        fs.row8_cells_payload(cells_dir, train_runs=runs, sweep_artifact=changed, inputs=INPUTS)


def test_the_builder_s_output_is_deterministic_bytes(tree: tuple[Path, dict[str, Any], dict[str, Any]]) -> None:
    cells_dir, runs, artifact = tree
    one = fs.serialise(fs.row8_cells_payload(cells_dir, train_runs=runs, sweep_artifact=artifact, inputs=INPUTS))
    two = fs.serialise(fs.row8_cells_payload(cells_dir, train_runs=runs, sweep_artifact=artifact, inputs=INPUTS))
    assert one == two and one.endswith(b"\n")


_OUTPUT = os.environ.get("RLTRAFFIC_OUTPUT_ROOT")


def _raw_chunks_absent() -> str | None:
    if not _OUTPUT:
        return "needs RLTRAFFIC_OUTPUT_ROOT: output/p5_3c/cells/, the context sweep's 7,000 raw chunks (gitignored)"
    probe = Path(_OUTPUT) / "p5_3c" / "cells" / "cell_mappo1000_k1_b64_seed101_draw1000.json"
    if not probe.is_file():
        return f"{probe} is absent: the context sweep's raw chunks are not on this machine"
    return None


@pytest.mark.skipif(_raw_chunks_absent() is not None, reason=str(_raw_chunks_absent()))
def test_the_committed_file_rebuilds_byte_for_byte_from_the_raw_chunks() -> None:
    payload = fs.build_row8_cells(Path(str(_OUTPUT)) / "p5_3c" / "cells", DATA)
    assert fs.serialise(payload) == ROW8.read_bytes()
