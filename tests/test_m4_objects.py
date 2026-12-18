"""M4 figures and tables: the rules of each object, recomputed from the raw committed records (the CI layer).

Format: reads ``manuscript/generated/data/*.json`` and ``tables/*.tex`` (format ``m4-objects/1.0``) and the raw
records under ``docs/data``. Alignment convention: an average travel time of Tab. results is the behaviour policy's
level plus the final point of the method's difference (``working.controller_level + final.point`` of
``p8_1_final_statistic.json`` part 1), counted from the scheduled departure unless the row says entry. Nothing here
imports matplotlib or reads ``paper/`` or ``output/``.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "manuscript" / "generated"
DATA = ROOT / "docs" / "data"
MINUS = "−"

NETWORKS = {
    "hz1x1": ("random_fresh", "fixedtime", "maxpressure", "mappo500", "mappo1000"),
    "grid4x4": ("random_fresh", "fixedtime", "maxpressure", "mappo1000"),
    "hz4x4": ("random_fresh", "fixedtime", "maxpressure", "mappo1000"),
}
METHOD_KEYS = {
    "hz1x1": {"DT": "dt", "BC": "bc", "%BC": "bc_top10", "IQL": "iql"},
    "grid4x4": {"DT": "dt_nomix", "BC": "bc_m", "%BC": "bc_top10_perix_m", "IQL": "iql_m"},
    "hz4x4": {"DT": "dt_nomix", "BC": "bc_m", "%BC": "bc_top10_perix_m", "IQL": "iql_m"},
}
# The seven rows whose leader and runner-up had no final interval of their difference in p8_1 (plan 6.2); round 2
# computes it (exploratory, manuscript/generated/data/leader_separation_exploratory.json).
SEVEN_ROWS = {("hz1x1", "random_fresh"), ("hz1x1", "maxpressure"), ("hz1x1", "mappo500"), ("hz1x1", "mappo1000"),
              ("grid4x4", "random_fresh"), ("grid4x4", "fixedtime"), ("grid4x4", "maxpressure")}
EXPLORATORY_LABEL = "exploratory, added after the results, changing no registered verdict"


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


P81 = _load(DATA / "p8_1_final_statistic.json")
QUANTITIES = {q["qid"]: q for q in P81["quantities"]}


def _att(net: str, ds: str, method: str, clock: str = "creation") -> float:
    q = QUANTITIES[f"p1.{net}.{ds}.{METHOD_KEYS[net][method]}.{clock}"]
    return float(q["working"]["controller_level"]) + float(q["final"]["point"])


def _f1(x: float) -> str:
    return f"{x:.1f}".replace("-", MINUS)


def _excludes_zero(ci) -> bool:
    return ci[0] > 0 or ci[1] < 0


def _values() -> dict[str, str]:
    out: dict[str, str] = {}
    for path in (GEN / "data").glob("*.json"):
        for v in _load(path).get("values", []):
            out[v["id"]] = v["shown"]
    return out


def test_tab_results_has_13_rows_and_values_are_level_plus_final_point():
    tab = _load(GEN / "data" / "tab_results.json")
    shown = _values()
    rows = tab["rows"]
    assert [(r["network"], r["dataset"]) for r in rows] == [(n, d) for n, ds in NETWORKS.items() for d in ds]
    for row in rows:
        net, ds = row["network"], row["dataset"]
        assert set(row["cells"]) == {"DT", "BC", "%BC", "IQL"}
        levels = {float(QUANTITIES[f"p1.{net}.{ds}.{k}.creation"]["working"]["controller_level"])
                  for k in METHOD_KEYS[net].values()}
        assert len(levels) == 1
        assert shown[row["policy"]["creation"]] == _f1(levels.pop())
        for method, cell in row["cells"].items():
            assert shown[cell["creation"]] == _f1(_att(net, ds, method)), (net, ds, method)
            if net == "hz4x4":
                assert shown[cell["entry"]] == _f1(_att(net, ds, method, "entry")), (net, ds, method)
            else:
                assert "entry" not in cell


def test_tab_results_daggers_exactly_where_the_upper_end_is_below_zero():
    tab = _load(GEN / "data" / "tab_results.json")
    n_daggers = 0
    for row in tab["rows"]:
        net, ds = row["network"], row["dataset"]
        assert row["policy"]["dagger"] == {"creation": False} | ({"entry": False} if net == "hz4x4" else {})
        for method, cell in row["cells"].items():
            for clock in (("creation", "entry") if net == "hz4x4" else ("creation",)):
                q = QUANTITIES[f"p1.{net}.{ds}.{METHOD_KEYS[net][method]}.{clock}"]
                expected = float(q["final"]["ci95"][1]) < 0
                assert cell["dagger"][clock] is expected, (net, ds, method, clock)
                n_daggers += int(expected)
    tex = (GEN / "tables" / "tab_results.tex").read_text(encoding="utf-8")
    assert tex.count("$^\\dagger$") == n_daggers
    assert n_daggers > 0


def test_leader_runner_up_and_separation_follow_the_rule():
    sep = {(r["network"], r["dataset"]): r for r in _load(GEN / "data" / "leader_separation.json")["rows"]}
    exploratory = {(r["network"], r["dataset"]): r
                   for r in _load(GEN / "data" / "leader_separation_exploratory.json")["rows"]}
    assert set(exploratory) == SEVEN_ROWS
    assert len(sep) == 13
    for (net, ds), row in sep.items():
        order = sorted(METHOD_KEYS[net], key=lambda m: _att(net, ds, m))
        assert row["leader"] == order[0] and row["runner_up"] == order[1], (net, ds)
        if (net, ds) in SEVEN_ROWS:
            ex = exploratory[(net, ds)]
            assert (ex["leader"], ex["runner_up"]) == (order[0], order[1]), (net, ds)
            assert row["exploratory"] is True and row["label"] == EXPLORATORY_LABEL
            mean_ci, iqm_ci = ex["final"]["ci95"], ex["final"]["iqm"]["ci95"]
        else:
            assert row["exploratory"] is False
            q = QUANTITIES[row["final_mean"]["source"]]
            mean_ci, iqm_ci = q["final"]["ci95"], q["final"]["iqm"]["ci95"]
        assert row["final_mean"]["ci95"] == mean_ci
        assert row["final_iqm"]["ci95"] == iqm_ci
        separated = _excludes_zero(mean_ci) and _excludes_zero(iqm_ci)
        assert row["separation"] == ("separated" if separated else "not separated"), (net, ds)
        if net == "hz4x4":
            entry = QUANTITIES[row["final_mean"]["source"].replace(".creation", ".entry")]
            order_e = sorted(METHOD_KEYS[net], key=lambda m: _att(net, ds, m, "entry"))
            assert order_e[:2] == order[:2]
            sep_e = _excludes_zero(entry["final"]["ci95"]) and _excludes_zero(entry["final"]["iqm"]["ci95"])
            assert sep_e is separated
    assert not any(r["separation"] == "pending" for r in sep.values())
    grid_registered = {ds for (net, ds), r in sep.items() if r.get("registered_rule")}
    assert grid_registered == {"random_fresh", "fixedtime", "maxpressure"}
    check = _load(ROOT / "docs" / "inventory" / "register_check.json")
    for ds in grid_registered:
        stored = check["grid4x4"][ds]["dt_minus_best_matched"]
        assert sep[("grid4x4", ds)]["registered_rule"]["interval"] == stored[1:]
        assert "five trained models" in sep[("grid4x4", ds)]["registered_rule"]["label"]


def test_bold_set_is_leader_plus_runner_up_where_not_separated_and_never_the_policy():
    tab = _load(GEN / "data" / "tab_results.json")
    sep = {(r["network"], r["dataset"]): r for r in _load(GEN / "data" / "leader_separation.json")["rows"]}
    n_bold = 0
    for row in tab["rows"]:
        key = (row["network"], row["dataset"])
        s = sep[key]
        expected = {s["leader"]} | ({s["runner_up"]} if s["separation"] == "not separated" else set())
        assert set(row["bold"]) == expected, key
        assert row["policy"].get("bold", False) is False
        assert "draft_mark" not in row
        n_bold += len(expected) * (2 if row["network"] == "hz4x4" else 1)
    tex = (GEN / "tables" / "tab_results.tex").read_text(encoding="utf-8")
    assert tex.count("\\textbf{") - tex.count("\\textbf{DRAFT") == n_bold
    assert "$^{?}$" not in tex and "?" not in tex


def test_fig_context_rows_and_the_means_of_the_sweep():
    fig = _load(GEN / "data" / "fig_context.json")
    shown = _values()
    trend = QUANTITIES["p4.row8.trend.creation"]["final"]
    k1k20 = QUANTITIES["p4.row8.k1_minus_k20.creation"]["final"]
    rows = fig["rows"]
    assert [r["key"] for r in rows] == ["trend", "k20_minus_k1"]

    def s2(x: float) -> str:
        t = f"{x:.2f}"
        return ("+" + t) if x > 0 and float(t) != 0 else t.replace("-", MINUS)

    assert shown[rows[0]["point"]] == s2(trend["point"])
    assert [shown[rows[0]["low"]], shown[rows[0]["high"]]] == [s2(trend["ci95"][0]), s2(trend["ci95"][1])]
    assert shown[rows[1]["point"]] == s2(-k1k20["point"])
    assert [shown[rows[1]["low"]], shown[rows[1]["high"]]] == [s2(-k1k20["ci95"][1]), s2(-k1k20["ci95"][0])]
    sweep = _load(DATA / "p5_3c_context_sweep.json")["per_draw_means"]
    means = {k: float(np.mean(np.asarray(list(sweep[f"mappo1000_k{k}_b64"]["att_engine"].values())
                                         if isinstance(sweep[f"mappo1000_k{k}_b64"]["att_engine"], dict)
                                         else sweep[f"mappo1000_k{k}_b64"]["att_engine"], dtype=np.float64)))
             for k in (1, 2, 5, 10, 20)}
    weights = {1: -2, 2: -1, 5: 0, 10: 1, 20: 2}
    assert math.isclose(sum(weights[k] * means[k] for k in means), trend["point"], abs_tol=1e-9)
    assert math.isclose(means[20] - means[1], -k1k20["point"], abs_tol=1e-9)
    assert [e["K"] for e in fig["k_means"]] == [1, 2, 5, 10, 20]
    for e in fig["k_means"]:
        assert shown[e["id"]] == f"{means[e['K']]:.2f}"
    assert _f1(means[20]) == _f1(_att("hz1x1", "mappo1000", "DT"))


def test_tab_spatial_attention_differences_and_the_spread_rule():
    tab = _load(GEN / "data" / "tab_spatial_attention.json")
    shown = _values()
    assert [r["dataset"] for r in tab["rows"]] == ["fixedtime", "maxpressure", "mappo1000"]
    for row in tab["rows"]:
        q = QUANTITIES[f"p3.dt_spatial.grid4x4.{row['dataset']}.creation"]
        level = float(q["working"]["controller_level"])
        assert shown[row["dt"]] == _f1(_att("grid4x4", row["dataset"], "DT"))
        assert shown[row["dt_spatial"]] == _f1(level + float(q["final"]["point"]))
        point = f"{float(q['final']['point']):.2f}"
        assert shown[row["difference"]["point"]].lstrip("+").replace(MINUS, "-") == point.lstrip("+")
    statements = _load(DATA / "p5_2_statements.json")["cells"]

    def spread(cell: str, field: str) -> float:
        raw = statements[cell][field]["per_seed_means"]
        values = list(raw.values()) if isinstance(raw, dict) else raw
        return float(np.std(np.asarray(values, dtype=np.float64), ddof=1))

    assert f"{spread('p5_1:dt_spatial@grid4x4_mappo1000', 'att_ours'):.2f}" == "30.36"
    assert f"{spread('p5_1:dt_nomix@grid4x4_mappo1000', 'att_ours'):.3f}" == "0.104"
    assert shown[tab["spread"]["dt_spatial"]] == f"{spread('p5_1:dt_spatial@grid4x4_mappo1000', 'att_engine'):.2f}"
    assert shown[tab["spread"]["dt"]] == f"{spread('p5_1:dt_nomix@grid4x4_mappo1000', 'att_engine'):.2f}"


def test_fig_networks_facts_counted_from_the_scenario_files():
    fig = _load(GEN / "data" / "fig_networks.json")
    shown = _values()
    facts = {k: shown[v] for k, v in fig["facts"].items()}
    assert facts == {
        "single.signalised": "1", "single.roads": "8", "single.lanes": "16", "single.incoming_lanes": "8",
        "single.phases": "9", "single.clearance_s": "5", "single.greens": "8", "single.green_s": "30",
        "single.vehicles": "2,021",
        "hz4x4.signalised": "16", "hz4x4.roads": "80", "hz4x4.lanes": "240", "hz4x4.greens": "8",
        "hz4x4.vehicles": "2,983", "hz4x4.spacing_x_m": "800", "hz4x4.spacing_y_m": "600",
    }
    declaration = _load(DATA / "p9_3_declaration.json")
    assert fig["registered_sentence"]["text"] == declaration["paper_sentence"]
    assert fig["marker"]["hz4x4"] is True
    # Round 2 (D.7): the registered sentence stays in the data and leaves the caption, its key with it.
    caption = (GEN / "figures" / "fig_networks.tex").read_text(encoding="utf-8")
    assert declaration["paper_sentence"] not in caption
    assert "hangzhou_4x4" not in caption and "hangzhou\\_4x4" not in caption


def test_fig_overview_every_design_number_has_a_rule_and_a_committed_source():
    fig = _load(GEN / "data" / "fig_overview.json")
    sources = _load(GEN / "sources.json")["objects"]["fig_overview"]["elements"]
    numbers = fig["numbers"]
    assert set(numbers.values()) == set(sources)
    shown = _values()
    assert {k: shown[v] for k, v in numbers.items()} == {
        "behaviour_kinds": "4", "datasets": "14", "episodes_per_dataset": "200", "episode_hours": "one-hour",
        "mappo_short": "500", "mappo_long": "1,000", "mixed_each": "100", "unseen_flows": "100",
        "single_intersections": "1", "grid_intersections": "16", "hz4x4_intersections": "16",
    }
    for eid, element in sources.items():
        files = {t["file"] for t in element.get("terms", [])} | ({element["file"]} if "file" in element else set())
        assert files and all(f.startswith(("docs/data/", "scenarios/")) or f == "PREREGISTRATION.md"
                             for f in files), eid
    strings = " ".join(fig["strings"])
    assert "DRAFT mockup" not in strings
    for key in numbers:
        assert shown[numbers[key]] in strings, key


def test_tab_transfer_cells_name_their_anchor_pair_and_interval_rule():
    tab = _load(GEN / "data" / "tab_transfer.json")
    shown = _values()
    pairs = {"registered", "mp1to1_ftkcf"}
    assert set(tab["pairs"]) == pairs
    anchors = _load(DATA / "p9_2_sumo_anchors.json")["pairs"]
    assert anchors["registered"]["anchors"]["cityflow1x1"] == {"fixedtime": "fixedtime", "maxpressure": "maxpressure"}
    assert anchors["mp1to1_ftkcf"]["anchors"]["cityflow1x1"] == {"fixedtime": "fixedtime_kcf",
                                                                 "maxpressure": "maxpressure_1to1"}
    final_cells = 0
    for row in tab["rows"]:
        for pair, cell in row["cells"].items():
            assert pair in pairs
            assert cell["interval_rule"] in ("final", "over the draws")
            assert all(shown[cell[k]] for k in ("point", "low", "high"))
            final_cells += cell["interval_rule"] == "final"
    assert final_cells == 4
    p4 = {q: QUANTITIES[q]["final"] for q in ("p4.row9.best_tier.rho.sumo", "p4.row10.grid4x4.rho.sumo")}
    rhos = [r["cells"]["registered"] for r in tab["rows"] if r["comparison"] == "rho" and r["subject"] in (
        "hz1x1_transferred", "grid4x4_transferred")]
    assert sorted(shown[c["point"]] for c in rhos) == sorted(f"{v['point']:.2f}" for v in p4.values())
