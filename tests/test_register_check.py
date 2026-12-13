"""Tests of ``offline/register_check.py``: the claims register's numbers, recomputed from ``docs/data`` (R5).

Format ``register-check/1.0``. Ruling D (R5) of 2026-12-08 moves the paper track's ``register_check.py`` (sha256
``e42e93d457ef3961dbf382657030fc32a7506a1381aaee7a54c14fe9a999a2b1``) into the repository as a module, with its output
under ``docs/inventory/register_check.json`` and an ungated byte-for-byte test, and adds the numbers of the register's
problems 22 and 24. The paper master's point of 2026-12-13 adds register row 15's gap closure (A24, the grid's
fine-tuned DT at k = 100) with its seeds and draws resampled as P8.1 resamples them: an analysis added after the
results, exploratory, beside A24(d)'s registered interval and verdict, which do not change.

Thirteen tests. Twelve are ungated: the module reads only tracked files under ``docs/data``. One is gated, its skip
reason starting with its CI category, as ``.github/ci/ci_baseline.json`` counts them:

- ``paper_register`` (1): the committed output equals the paper track's ``register_check.json`` (sha256
  ``4738222a96347194cc56135807489a6155d70b2130dda01154224654b822b6c5``) on each of its 37 keys, value for value. It
  needs ``RLTRAFFIC_PAPER_DIR``; the paper track's file is read in place, never copied.

The added numbers are checked by routes that call nothing of the module's: problem 22's two p-values against the values
P7.3d's artifact recorded for the same test and against the brief's literals; problem 24's two intervals by a numpy
recomputation from P7.3a's cells. Row 15's two intervals are checked twice: against ``offline/final_statistic.py``'s
own functions called directly (equal under ``==``), and by a second route that rebuilds P8.1's replicate indices from
their documented definition with numpy alone, with numpy's own means (equal within 1e-12). Its registered part is
checked against ``clause_3`` of P7.3c's artifact, and three negative controls (an unpaired seed group, G recomputed in
each replicate, a wrong seed) each move the interval. **Alignment:** every number is read by its key (a subject, an
arm, a seed, a draw id), never by its position.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from offline import final_statistic as fs
from offline import register_check as rc

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "docs" / "data"
OUT = REPO / "docs" / "inventory" / "register_check.json"
COMMITTED = json.loads(OUT.read_text(encoding="utf-8"))
ROW15 = "register_row_15_gap_closure_resampled"
ADDED = ("register_problem_22_signed_rank_p", "register_problem_24_prompt_contrast_seconds", ROW15)
OWN = ("format_version", "ported_from", "inputs")
#: The paper track's register_check.json: its sha256 and its number of keys.
PAPER_OUTPUT_SHA256 = "4738222a96347194cc56135807489a6155d70b2130dda01154224654b822b6c5"
PAPER_KEYS = 37


def test_the_committed_output_is_rebuilt_byte_for_byte_from_docs_data() -> None:
    assert rc.serialise(rc.build(DATA)) == OUT.read_bytes()
    assert COMMITTED["format_version"] == "register-check/1.0"


def test_every_input_is_a_tracked_file_under_docs_data_pinned_by_its_sha256() -> None:
    tracked = set(subprocess.run(["git", "ls-files", "docs/data"], cwd=REPO, check=True, capture_output=True,
                                 text=True).stdout.split())
    assert COMMITTED["inputs"]
    for name, digest in COMMITTED["inputs"].items():
        assert f"docs/data/{name}" in tracked, name
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest, name


def test_the_module_reads_only_its_declared_inputs_and_a_changed_input_changes_the_output(tmp_path: Path) -> None:
    changed_input = "p7_3a_zero_shot.json"
    for name in COMMITTED["inputs"]:
        if name == changed_input:  # a real copy: the control below writes it, and must never write through a link
            shutil.copyfile(DATA / name, tmp_path / name)
        else:
            os.symlink(DATA / name, tmp_path / name)
    assert rc.serialise(rc.build(tmp_path)) == OUT.read_bytes()
    # Positive control: one changed draw in P7.3a's cells moves problem 24 and the input's recorded digest.
    assert not (tmp_path / changed_input).is_symlink()
    cells = json.loads((tmp_path / changed_input).read_text(encoding="utf-8"))
    cell = next(c for c in cells["cells"] if c["arm"] == "naive" and c.get("subject") == "mix50")
    cell["e_sumo"] += 1000.0
    (tmp_path / changed_input).write_text(json.dumps(cells), encoding="utf-8")
    changed = rc.build(tmp_path)
    assert changed["inputs"]["p7_3a_zero_shot.json"] != COMMITTED["inputs"]["p7_3a_zero_shot.json"]
    assert (list(changed["register_problem_24_prompt_contrast_seconds"]["mix50"]["calibrated_minus_source_prompt_s"])
            != COMMITTED["register_problem_24_prompt_contrast_seconds"]["mix50"]["calibrated_minus_source_prompt_s"])


def test_the_ported_keys_and_the_three_added_keys() -> None:
    assert set(ADDED) <= set(COMMITTED)
    assert len(set(COMMITTED) - set(ADDED) - set(OWN)) == PAPER_KEYS
    assert list(COMMITTED)[:3] == list(OWN) and list(COMMITTED)[-3:] == list(ADDED)
    ported = COMMITTED["ported_from"]
    assert ported["script_sha256"] == "e42e93d457ef3961dbf382657030fc32a7506a1381aaee7a54c14fe9a999a2b1"
    assert ported["output_sha256"] == PAPER_OUTPUT_SHA256


def test_problem_22_both_p_values_side_by_side_against_the_artifact_and_the_brief() -> None:
    p22 = COMMITTED["register_problem_22_signed_rank_p"]
    grid = json.loads((DATA / "p7_3d_grid4x4.json").read_text(encoding="utf-8"))
    recorded = {
        "all_draws": grid["rho"]["registered_arm"]["paired_att"]["e_sumo"]["fixedtime"]["wilcoxon_p"],
        "without_draws_1020_1042": grid["robustness_without_draws_1020_1042"]["rho"]["registered_arm"]["paired_att"][
            "e_sumo"]["fixedtime"]["wilcoxon_p"],
    }
    assert recorded == {"all_draws": 3.9559116088995575e-18, "without_draws_1020_1042": 8.459913539251515e-18}
    for name, n, printed in (("all_draws", 100, "3.96e-18"), ("without_draws_1020_1042", 98, "8.46e-18")):
        assert p22[name]["p_value"] == recorded[name]
        assert p22[name]["n_draws"] == n and p22[name]["n_used"] == n and p22[name]["n_dt_faster"] == n
        assert p22[name]["p_value_3_significant_digits"] == printed


def _per_draw(cells: list[dict], arm: str, subject: str) -> dict[int, float]:
    values: dict[int, list[float]] = {}
    for c in cells:
        if c["arm"] == arm and c.get("subject") == subject:
            values.setdefault(c["draw_id"], []).append(c["e_sumo"])
    return {d: float(np.mean(v)) for d, v in values.items()}


def test_problem_24_both_intervals_by_a_numpy_recomputation_from_p7_3a_cells() -> None:
    p24 = COMMITTED["register_problem_24_prompt_contrast_seconds"]
    cells = json.loads((DATA / "p7_3a_zero_shot.json").read_text(encoding="utf-8"))["cells"]
    printed = {"mappo1000": (0.45, -0.88, 1.78), "mix50": (4.29, 0.29, 8.29)}
    for subject, expected in printed.items():
        cal, src = _per_draw(cells, "b_mean_k100", subject), _per_draw(cells, "naive", subject)
        draws = sorted(set(cal) & set(src))
        diff = np.array([cal[d] - src[d] for d in draws])
        half = 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))
        mine = tuple(round(float(v), 2) for v in (diff.mean(), diff.mean() - half, diff.mean() + half))
        assert len(draws) == 100 and mine == expected
        assert tuple(p24[subject]["calibrated_minus_source_prompt_s"]) == expected
        assert p24[subject]["n_draws"] == 100


# ---- Register row 15: A24's gap closure, its seeds and draws resampled (the paper master's point, 2026-12-13) -------

#: P8.1's seed group of the zero-shot arm, which both arms share: each seed's fine-tuned model starts from that seed's
#: zero-shot model, so a replicate draws the same seeds and the same draws for both.
ROW15_GROUP = "p7_3d:mappo1000_dt_nomix_h4/b_mean_k100"


def _rho_grid(cells: list[dict], subject: str, arm: str) -> np.ndarray:
    """An arm's (5 seeds, 100 draws) ``rho_e_sumo``, each value read by its (seed, draw) key."""
    by_key = {(c["seed"], c["draw_id"]): c["rho_e_sumo"] for c in cells
              if c.get("subject") == subject and c["arm"] == arm}
    assert len(by_key) == 500
    return np.array([[by_key[(seed, draw)] for draw in range(1000, 1100)] for seed in (101, 202, 303, 404, 505)],
                    dtype=np.float64)


def _row15_inputs() -> tuple[np.ndarray, np.ndarray, float]:
    """The fine-tuned arm, the zero-shot arm and A24's G, read from the two committed artifacts."""
    tuned = json.loads((DATA / "p7_3c_grid4x4.json").read_text(encoding="utf-8"))
    shot = json.loads((DATA / "p7_3d_grid4x4.json").read_text(encoding="utf-8"))
    return (_rho_grid(tuned["cells"], "ft_k100", "b_mean_k100"),
            _rho_grid(shot["cells"], "mappo1000_dt_nomix_h4", "b_mean_k100"), tuned["clause_3"]["G"])


def _direct(tuned: np.ndarray, shot: np.ndarray, gap: float, seed: int, *, tuned_group: str = ROW15_GROUP,
            recompute_gap: bool = False) -> tuple[float, float]:
    """The interval by final_statistic's own functions, called here: the shared draws, each arm's seed slots, P8.1's
    mean and P8.1's percentile interval."""
    draws = fs.draw_indices(seed, fs.N_REPLICATES)
    tuned_slots = fs.group_seed_indices(seed, tuned_group, fs.N_REPLICATES)
    shot_slots = fs.group_seed_indices(seed, ROW15_GROUP, fs.N_REPLICATES)
    a = fs.grid_means(tuned[tuned_slots[:, :, None], draws[:, None, :]])
    b = fs.grid_means(shot[shot_slots[:, :, None], draws[:, None, :]])
    return fs.percentile_interval((a - b) / ((1.0 - b) if recompute_gap else gap))


def test_row_15_both_intervals_equal_final_statistics_functions_called_directly() -> None:
    key = COMMITTED[ROW15]
    tuned, shot, gap = _row15_inputs()
    assert (key["method"]["n_replicates"], key["method"]["seed_group"]) == (10_000, ROW15_GROUP)
    for name, seed in (("primary", 20261128), ("check", 20261129)):
        assert key["resampled"][name]["seed"] == seed
        assert tuple(key["resampled"][name]["interval"]) == _direct(tuned, shot, gap, seed)
    # The paper master's expectation (2026-12-13), from an outside reimplementation of P8.1's method.
    primary, check = key["resampled"]["primary"]["interval"], key["resampled"]["check"]["interval"]
    assert [round(v, 2) for v in primary] == key["resampled"]["primary"]["interval_2_decimals"] == [0.31, 0.87]
    assert [round(v, 3) for v in primary] == [0.306, 0.867] and [round(v, 3) for v in check] == [0.301, 0.866]


def _second_route_indices(seed: int, group: str) -> tuple[np.ndarray, np.ndarray]:
    """P8.1's replicate indices rebuilt from their definition with numpy alone: the shared draws from
    ``SeedSequence(seed, spawn_key=(0,))``; a group's seed slots from ``SeedSequence(seed, spawn_key=(1, k))``, k the
    first eight bytes of sha256(group) read big-endian."""
    draws = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0,))).integers(0, 100, size=(10_000, 100))
    k = int.from_bytes(hashlib.sha256(group.encode("utf-8")).digest()[:8], "big")
    slots = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1, k))).integers(0, 5, size=(10_000, 5))
    return draws, slots


def test_row_15_both_intervals_by_a_second_route_with_numpy_alone() -> None:
    key = COMMITTED[ROW15]
    tuned, shot, gap = _row15_inputs()
    # At the identity indices the closure is the registered point estimate, which the artifact summed in another order.
    assert abs((tuned.mean() - shot.mean()) / gap - key["registered"]["point_estimate"]) < 1e-12
    for name, seed in (("primary", 20261128), ("check", 20261129)):
        draws, slots = _second_route_indices(seed, ROW15_GROUP)
        values = np.sort((tuned[slots[:, :, None], draws[:, None, :]].mean(axis=(1, 2))
                          - shot[slots[:, :, None], draws[:, None, :]].mean(axis=(1, 2))) / gap)
        # The 250th and the 9,750th of the 10,000 sorted values: ceil(0.025 B) and ceil(0.975 B).
        low, high = float(values[249]), float(values[9749])
        assert abs(low - key["resampled"][name]["interval"][0]) < 1e-12
        assert abs(high - key["resampled"][name]["interval"][1]) < 1e-12


def test_row_15_registered_part_equals_clause_3_and_its_label() -> None:
    key = COMMITTED[ROW15]
    clause = json.loads((DATA / "p7_3c_grid4x4.json").read_text(encoding="utf-8"))["clause_3"]
    fraction = clause["closure_fraction"]
    assert key["registered"] == {
        "point_estimate": fraction["value"], "interval": [fraction["ci95_low"], fraction["ci95_high"]],
        "verdict": clause["verdict"],
        "source": "p7_3c_grid4x4.json /clause_3/closure_fraction (value, ci95_low, ci95_high) and /clause_3/verdict"}
    assert key["registered"]["verdict"] == "(i)"
    assert key["method"]["G"] == clause["G"] == 0.11453573207299894  # A24(d)'s constant, fixed in every replicate
    assert key["register_row"] == 15
    assert key["fine_tuned_arm"] == {"file": "p7_3c_grid4x4.json", "subject": "ft_k100", "arm": "b_mean_k100",
                                     "field": "rho_e_sumo"}
    assert key["zero_shot_arm"] == {"file": "p7_3d_grid4x4.json", "subject": "mappo1000_dt_nomix_h4",
                                    "arm": "b_mean_k100", "field": "rho_e_sumo"}
    assert "added after the results (2026-12-13)" in key["label"] and "exploratory" in key["label"]
    assert "A24(d)'s registered interval and verdict do not change" in key["label"]
    assert {"p7_3c_grid4x4.json", "p7_3d_grid4x4.json"} <= set(COMMITTED["inputs"])


def test_row_15_negative_controls_each_change_the_interval() -> None:
    committed = tuple(COMMITTED[ROW15]["resampled"]["primary"]["interval"])
    tuned, shot, gap = _row15_inputs()
    assert _direct(tuned, shot, gap, 20261128) == committed
    controls = {
        "an unpaired seed group, the fine-tuned arm in a group of its own":
            _direct(tuned, shot, gap, 20261128, tuned_group="p7_3c:ft_k100/b_mean_k100"),
        "G recomputed in each replicate, as 1 minus that replicate's zero-shot mean":
            _direct(tuned, shot, gap, 20261128, recompute_gap=True),
        "a wrong seed": _direct(tuned, shot, gap, 20261127),
    }
    for name, interval in controls.items():
        assert interval != committed, name


def test_row_15_refuses_a_stored_rho_that_is_not_rho_of_its_draws_anchors(tmp_path: Path) -> None:
    changed = "p7_3c_grid4x4.json"
    for name in COMMITTED["inputs"]:
        if name != changed:
            os.symlink(DATA / name, tmp_path / name)
    record = json.loads((DATA / changed).read_text(encoding="utf-8"))
    cell = next(c for c in record["cells"] if c.get("subject") == "ft_k100" and c["arm"] == "b_mean_k100")
    cell["rho_e_sumo"] += 1e-9
    (tmp_path / changed).write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="rho_e_sumo"):
        rc.build(tmp_path)
    # Positive control: the unchanged file builds the committed output.
    (tmp_path / changed).write_bytes((DATA / changed).read_bytes())
    assert rc.serialise(rc.build(tmp_path)) == OUT.read_bytes()


def test_check_mode_reports_a_difference_and_writes_nothing(tmp_path: Path) -> None:
    out = tmp_path / "register_check.json"
    out.write_bytes(OUT.read_bytes().replace(b'"format_version"', b'"format_versioN"', 1))
    before = out.read_bytes()
    assert rc.main(["--check", "--out", str(out)]) == 1
    assert out.read_bytes() == before
    out.write_bytes(OUT.read_bytes())
    assert rc.main(["--check", "--out", str(out)]) == 0


def _paper_absent() -> str | None:
    paper = os.environ.get("RLTRAFFIC_PAPER_DIR")
    if not paper or not (Path(paper) / "register_check.json").is_file():
        return ("paper_register: needs RLTRAFFIC_PAPER_DIR: the paper track's register_check.json, read in place, "
                "never copied")
    return None


@pytest.mark.skipif(_paper_absent() is not None, reason=str(_paper_absent()))
def test_each_of_the_paper_tracks_37_keys_equals_the_committed_output_value_for_value() -> None:
    data = (Path(os.environ["RLTRAFFIC_PAPER_DIR"]) / "register_check.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == PAPER_OUTPUT_SHA256
    paper = json.loads(data)
    assert len(paper) == PAPER_KEYS

    def leaves(node: object, at: str = "") -> list[tuple[str, type, object]]:
        if isinstance(node, dict):
            return [("keys" + at, list, list(node))] + [x for k, v in node.items() for x in leaves(v, f"{at}/{k}")]
        if isinstance(node, list):
            return [("length" + at, int, len(node))] + [x for i, v in enumerate(node) for x in leaves(v, f"{at}/{i}")]
        return [(at, type(node), node)]

    for key, value in paper.items():
        assert leaves(COMMITTED[key], "/" + key) == leaves(value, "/" + key), key
    # Positive control: one changed leaf is seen.
    mutated = json.loads(OUT.read_text(encoding="utf-8"))
    mutated["fixed_time_replay"]["hz1x1"]["dt"][0] += 1
    assert leaves(mutated["fixed_time_replay"], "/x") != leaves(paper["fixed_time_replay"], "/x")
