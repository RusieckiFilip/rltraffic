"""Tests of ``offline/register_check.py``: the claims register's numbers, recomputed from ``docs/data`` (R5).

Format ``register-check/1.0``. Ruling D (R5) of 2026-12-08 moves the paper track's ``register_check.py`` (sha256
``e42e93d457ef3961dbf382657030fc32a7506a1381aaee7a54c14fe9a999a2b1``) into the repository as a module, with its output
under ``docs/inventory/register_check.json`` and an ungated byte-for-byte test, and adds the numbers of the register's
problems 22 and 24.

Eight tests. Seven are ungated: the module reads only tracked files under ``docs/data``. One is gated, its skip reason
starting with its CI category, as ``.github/ci/ci_baseline.json`` counts them:

- ``paper_register`` (1): the committed output equals the paper track's ``register_check.json`` (sha256
  ``4738222a96347194cc56135807489a6155d70b2130dda01154224654b822b6c5``) on each of its 37 keys, value for value. It
  needs ``RLTRAFFIC_PAPER_DIR``; the paper track's file is read in place, never copied.

The added numbers are checked by routes that call nothing of the module's: problem 22's two p-values against the values
P7.3d's artifact recorded for the same test and against the brief's literals; problem 24's two intervals by a numpy
recomputation from P7.3a's cells. **Alignment:** every number is read by its key (a subject, an arm, a draw id), never by
its position.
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

from offline import register_check as rc

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "docs" / "data"
OUT = REPO / "docs" / "inventory" / "register_check.json"
COMMITTED = json.loads(OUT.read_text(encoding="utf-8"))
ADDED = ("register_problem_22_signed_rank_p", "register_problem_24_prompt_contrast_seconds")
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


def test_the_ported_keys_and_the_two_added_keys() -> None:
    assert set(ADDED) <= set(COMMITTED)
    assert len(set(COMMITTED) - set(ADDED) - set(OWN)) == PAPER_KEYS
    assert list(COMMITTED)[:3] == list(OWN) and list(COMMITTED)[-2:] == list(ADDED)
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
