"""P8.1's committed final artifact, ``docs/data/p8_1_final_statistic.json``: its copies of registered verdicts.

``tests/test_erfc_determinism.py`` counts every ``(z, p_value)`` pair under ``docs/data``. The artifact copies row 8's
three registered one-sided tests from ``p5_3c_context_sweep.json``, with the other registered verdicts of parts 4
and 5 (A27(a): copied verbatim, never recomputed). A copy is exposure rather than protection unless a test ties it to
its source, so this one compares every copied field with the file it came from, under ``==``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DATA = Path(__file__).resolve().parents[1] / "docs" / "data"


def load(name: str, data: Path | None = None) -> Any:
    return json.loads(((DATA if data is None else data) / name).read_bytes())


def expected_copies(data: Path | None = None) -> dict[str, Any]:
    """The four registered blocks as their source files hold them, extracted here independently of the module."""
    sweep = load("p5_3c_context_sweep.json", data)["confirmatory"]
    p7_3a = load("p7_3a_zero_shot.json", data)
    best = [e for e in p7_3a["rho"]["by_subject_arm"] if e["subject"] == "mappo1000" and e["arm"] == "b_mean_k100"]
    assert len(best) == 1
    p9_4 = load("p9_4_zero_shot.json", data)
    p7_3d = load("p7_3d_grid4x4.json", data)
    return {
        "p4.row8": {"file": "p5_3c_context_sweep.json", "registered_in": sweep["registered_in"],
                    "outcome": sweep["outcome"], "holm": sweep["family"]["holm"], "tests": sweep["family"]["tests"]},
        "p4.row9.best_tier": {"file": "p7_3a_zero_shot.json", "h3": p7_3a["h3"],
                              "paired_att.e_sumo.fixedtime": best[0]["paired_att"]["e_sumo"]["fixedtime"]},
        "p4.row9.mix50_fresh": {"file": "p9_4_zero_shot.json", "label": p9_4["label"],
                                "r1.calibrated.fixedtime_k4.e_sumo": p9_4["r1"]["calibrated"]["fixedtime_k4"]["e_sumo"],
                                "r3.calibrated.registered.readings":
                                    p9_4["r3"]["calibrated"]["registered"]["readings"]},
        "p4.row10.grid4x4": {"file": "p7_3d_grid4x4.json", "h3": p7_3d["h3"],
                             "paired_att.e_sumo.fixedtime":
                                 p7_3d["rho"]["registered_arm"]["paired_att"]["e_sumo"]["fixedtime"],
                             "robustness_without_draws_1020_1042": p7_3d["robustness_without_draws_1020_1042"]},
    }


def test_the_registered_verdicts_are_checked_copies_of_their_sources() -> None:
    copied = load("p8_1_final_statistic.json")["registered_verdicts"]
    assert copied == expected_copies()


def test_the_three_counted_pairs_are_row_8_s_registered_one_sided_tests() -> None:
    tests = load("p8_1_final_statistic.json")["registered_verdicts"]["p4.row8"]["tests"]
    source = load("p5_3c_context_sweep.json")["confirmatory"]["family"]["tests"]
    assert sorted(tests) == ["T1", "T2", "T3"]
    assert [tests[name]["alternative"] for name in ("T1", "T2", "T3")] == ["less", "greater", "greater"]
    for name in ("T1", "T2", "T3"):
        assert (tests[name]["z"], tests[name]["p_value"]) == (source[name]["z"], source[name]["p_value"])
