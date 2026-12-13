"""The claims register's numbers, recomputed from committed records (format ``register-check/1.0``).

**What this is.** The paper track's ``register_check.py`` (sha256
``e42e93d457ef3961dbf382657030fc32a7506a1381aaee7a54c14fe9a999a2b1``, read through ``RLTRAFFIC_PAPER_DIR``), moved into
the repository under ruling D (R5) of 2026-12-08, with the paper master's consent: twenty-four rows of the claims
register (``LOGIC_M2.md``) cite that script or its output (twenty-one the script, three only the JSON), and a number the
paper prints must come from the repository (task 1.4). Every key the paper track's ``register_check.json`` holds (sha256
``4738222a96347194cc56135807489a6155d70b2130dda01154224654b822b6c5``) is computed here by the same arithmetic, in the
same order, and equals that file value for value. The paper track's script is a flat script; here it is one function,
:func:`build`, and its ``assert`` statements became explicit refusals, so they hold under ``python -O`` too.

**What is added**, under new keys, computed from ``docs/data`` only: the numbers of the register's problems 22 and 24
(ruling D, R5: "The numbers of the register's problems 22 and 24 are added to it") and register row 15's resampled
interval (the paper master's point of 2026-12-13):

- ``register_problem_22_signed_rank_p``: the smallest p of the paired signed-rank test, which the register's rows 9
  and 10 print as 4.0 × 10⁻¹⁸ at 100 draws and 8.5 × 10⁻¹⁸ at 98 (its problem 22: "recomputed in this module: 3.96 ×
  10⁻¹⁸ and 8.46 × 10⁻¹⁸"). They are recomputed from P7.3d's cells, the registered arm against fixed-time on
  ``e_sumo``, on all 100 draws and without draws 1020 and 1042, by the test the artifacts used,
  :func:`offline.dt_gate.wilcoxon_signed_rank`, whose special function is identical on every machine.
- ``register_problem_24_prompt_contrast_seconds``: row 11's calibrated minus source-domain prompt in seconds (its
  problem 24: "+4.29 [+0.29, +8.29] s for the original mixture's DT ... and +0.45 [−0.88, +1.78] s for the best tier's
  DT"), from P7.3a's cells with the estimator below.
- ``register_row_15_gap_closure_resampled``: register row 15's gap closure (A24, the grid's fine-tuned DT at k = 100)
  with its seeds and draws resampled. **An analysis added after the results (2026-12-13), exploratory; A24(d)'s
  registered interval and verdict do not change**, and the key carries them unchanged from ``clause_3`` of
  ``p7_3c_grid4x4.json``, with the point estimate. In each of P8.1's 10,000 replicates the closure is (the fine-tuned
  DT's mean ρ − the zero-shot DT's mean ρ) / G: ρ is ``rho_e_sumo`` per (seed, draw), 5 seeds × 100 draws; the
  fine-tuned arm is ``ft_k100`` / ``b_mean_k100`` of ``p7_3c_grid4x4.json``, the zero-shot arm
  ``mappo1000_dt_nomix_h4`` / ``b_mean_k100`` of ``p7_3d_grid4x4.json``; and G is fixed at ``clause_3``'s registered
  value (A24(d): G = 1 − ρ̄₀). The replicates and the interval come from ``offline/final_statistic.py``'s own
  functions (``draw_indices``, ``group_seed_indices``, ``grid_means``, ``percentile_interval``), with P8.1's seed
  20261128 and, as P8.1 does, its check seed 20261129, both recorded. Both arms share P8.1's seed group of the
  zero-shot arm, ``p7_3d:mappo1000_dt_nomix_h4/b_mean_k100``: the fine-tuned model of each seed starts from that seed's
  zero-shot model, so the replicates are paired by seed and by draw. As P8.1 does on this clock, a cell whose stored
  ``rho_e_sumo`` is not ρ of its draw's anchors (``offline.transfer_curve.rho``, compared under ``==``) is refused.

**Estimator**, everywhere but row 15's key (as ``dt_gate.mean_ci95``): per draw, the mean over the seeds present; the
paired per-draw difference;
mean ± 1.96 · sd(ddof=1) / sqrt(n_draws). Values are rounded as the paper track rounds them (two decimals, four for ρ
and for the recovered fractions); p-values are kept at full precision, with the register's printed form beside them.

**Alignment convention.** Every number sits under a named key (a tier, an arm, a metric), never at a position; each
record set is keyed ``<source>:<arm>@<tier>`` exactly as the paper track keys it, and a draw is matched to a draw by
its ``draw_id``, never by its order. Row 15's values are placed by their (``seed``, ``draw_id``) through
``final_statistic.arm_grid``, which refuses a missing, repeated or extra pair.

**Determinism.** The module reads only files under ``docs/data`` (their sha256 are recorded under ``inputs``). Its
arithmetic is Python's float arithmetic, ``math.sqrt`` (correctly rounded by IEEE 754) and ``dt_gate``'s deterministic
``erfc``, and it writes ``json.dumps(..., indent=1)`` plus a final newline. The same inputs give the same bytes on any
machine under Python 3.12, the version ``pyproject.toml`` requires and CI runs; 3.12's float ``sum`` is compensated, so
an older Python could differ in the last digit of a value that is not rounded. Row 15's numbers are numpy float64
arithmetic in ``final_statistic``'s fixed reduction order, on replicate indices from numpy's PCG64 seeded through
``SeedSequence``, and an interval end is an order statistic: the same values on every machine, as for P8.1's own
artifact, which CI rebuilds byte for byte. Importing ``offline.final_statistic`` loads torch (through
``offline.offline_baselines``); no number here uses it. The output records no commit and no time.

Usage: ``python -m offline.register_check`` writes ``docs/inventory/register_check.json``; ``--data-dir`` and
``--out`` change the two paths; ``--check`` compares instead of writing and exits 1 on any difference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from offline import final_statistic as fs
from offline.dt_gate import wilcoxon_signed_rank
from offline.transfer_curve import rho as transfer_rho

FORMAT_VERSION = "register-check/1.0"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "docs" / "data"
DEFAULT_OUT = ROOT / "docs" / "inventory" / "register_check.json"
#: Where this module comes from (ruling D, R5, 2026-12-08). The two paper-track files are read in place through
#: ``RLTRAFFIC_PAPER_DIR``, never copied; ``tests/test_register_check.py`` re-checks the comparison where they exist.
PORTED_FROM = {
    "ruling": "D, R5 (a) and (a'), 2026-12-08",
    "script": "$RLTRAFFIC_PAPER_DIR/register_check.py",
    "script_sha256": "e42e93d457ef3961dbf382657030fc32a7506a1381aaee7a54c14fe9a999a2b1",
    "output": "$RLTRAFFIC_PAPER_DIR/register_check.json",
    "output_sha256": "4738222a96347194cc56135807489a6155d70b2130dda01154224654b822b6c5",
    "comparison": "each of that output's 37 keys equals this module's value for value, key order included",
}

LEARNERS = ['dt', 'bc', 'bc_top10', 'iql']
DELTA = 0.6263  # the registered equivalence margin (s): the DT's own margin over its behaviour policy
T975 = {4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}  # two-sided 95 % t quantiles
CONTROLLERS = [101, 202, 303, 404, 505]  # the five MAPPO controllers that collected the best tier

#: Register row 15 (the paper master's point of 2026-12-13): the key; each arm as (file, subject, arm); the field; and
#: the one seed group both arms share, P8.1's group of the zero-shot arm (``final_statistic.seed_group``'s name for it).
ROW15_KEY = 'register_row_15_gap_closure_resampled'
ROW15_FINE_TUNED = ('p7_3c_grid4x4.json', 'ft_k100', 'b_mean_k100')
ROW15_ZERO_SHOT = ('p7_3d_grid4x4.json', 'mappo1000_dt_nomix_h4', 'b_mean_k100')
ROW15_FIELD = 'rho_e_sumo'
ROW15_SEED_GROUP = 'p7_3d:mappo1000_dt_nomix_h4/b_mean_k100'
ROW15_LABEL = ("An analysis added after the results (2026-12-13), exploratory: A24's closure fraction with the seeds "
               "and the draws resampled as P8.1 resamples them. A24(d)'s registered interval and verdict do not change.")


def _require(condition: bool, message: object) -> None:
    """The paper track's ``assert``, kept as a refusal that ``python -O`` cannot remove."""
    if not condition:
        raise ValueError(f"register_check refuses: {message!r}")


def mean_ci(xs: list[float]) -> tuple[float, float, float]:
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) if n > 1 else 0.0
    h = 1.96 * sd / math.sqrt(n)
    return m, m - h, m + h


def r(x: Any) -> Any:
    return [round(v, 2) for v in x] if isinstance(x, tuple) else round(x, 2)


def a6_verdict(lo_: float, hi_: float) -> str:
    """The registered three-way rule on an interval of DT minus a baseline, plus the fourth outcome."""
    if -DELTA <= lo_ and hi_ <= DELTA:
        return 'matches'
    if hi_ < -DELTA:
        return 'dt_better'
    if lo_ > DELTA:
        return 'baseline_better'
    return 'inconclusive'


class _Records:
    """Episode records keyed ``<source>:<arm>@<tier>``, with the paper track's estimators over them."""

    def __init__(self) -> None:
        self.rec: dict[str, list[dict[str, Any]]] = {}

    def __contains__(self, key: str) -> bool:
        return key in self.rec

    def per_draw(self, key: str, metric: str = 'att_engine') -> dict[Any, float]:
        acc: dict[Any, list[float]] = defaultdict(list)
        for e in self.rec[key]:
            acc[e['draw_id']].append(e[metric])
        return {d: sum(v) / len(v) for d, v in acc.items()}

    def level(self, key: str, metric: str = 'att_engine') -> float:
        pd = self.per_draw(key, metric)
        return sum(pd.values()) / len(pd)

    def diff(self, a: str, b: str, metric: str = 'att_engine') -> tuple[float, float, float]:
        pa, pb = self.per_draw(a, metric), self.per_draw(b, metric)
        ds = sorted(set(pa) & set(pb))
        _require(len(ds) == 100, (a, b, len(ds)))
        return mean_ci([pa[d] - pb[d] for d in ds])

    def replay_count(self, dt_key: str, ft_key: str, metric: str = 'att_engine') -> tuple[int, int]:
        ft: dict[Any, float] = {}
        for e in self.rec[ft_key]:
            ft.setdefault(e['draw_id'], e[metric])
        eps = self.rec[dt_key]
        return sum(1 for e in eps if e[metric] == ft[e['draw_id']]), len(eps)

    def per_seed(self, key: str, metric: str = 'att_engine') -> dict[Any, float]:
        acc: dict[Any, list[float]] = defaultdict(list)
        for e in self.rec[key]:
            acc[e['seed']].append(e[metric])
        return {s: round(sum(v) / len(v), 2) for s, v in sorted(acc.items())}

    def seed_means(self, key: str, metric: str) -> dict[Any, float]:
        acc: dict[Any, list[float]] = defaultdict(list)
        for e in self.rec[key]:
            acc[e['seed']].append(e[metric])
        return {s: sum(v) / len(v) for s, v in sorted(acc.items())}

    def welch(self, a: str, b: str, metric: str) -> tuple[float, float, float, float]:
        """Illustration of training variance only: Welch interval on the five seed means of each arm.
        Not the final statistic of the paper (hierarchical bootstrap over seeds and draws)."""
        sa, sb = list(self.seed_means(a, metric).values()), list(self.seed_means(b, metric).values())
        na, nb = len(sa), len(sb)
        ma, mb = sum(sa) / na, sum(sb) / nb
        va = sum((x - ma) ** 2 for x in sa) / (na - 1)
        vb = sum((x - mb) ** 2 for x in sb) / (nb - 1)
        se2 = va / na + vb / nb
        df = se2 ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
        h = T975[max(4, min(9, int(df)))] * math.sqrt(se2)  # degrees of freedom rounded down: conservative
        return ma - mb, ma - mb - h, ma - mb + h, df

    def gap(self, a: str, b: str, metric: str = 'att_engine') -> list[float]:
        d = self.diff(a, b, metric)
        return [round(d[0], 2), round(d[1], 2), round(d[2], 2), round(100 * d[0] / self.level(b, metric), 1)]

    def pct(self, a: str, b: str, metric: str = 'att_engine') -> list[float]:
        d = self.diff(a, b, metric)
        return r(d) + [round(100 * d[0] / self.level(b, metric), 1)]


def _last_reference_scores(o: Any) -> tuple[Any, Any]:
    """The paper track's ``find``: the last ``reference_min_score`` / ``reference_max_score`` pair, depth first."""
    lo: Any = None
    hi: Any = None

    def find(node: Any) -> None:
        nonlocal lo, hi
        if isinstance(node, dict):
            if 'reference_min_score' in node:
                lo, hi = node['reference_min_score'], node['reference_max_score']
            for v in node.values():
                find(v)

    find(o)
    return lo, hi


def _per_draw_sumo(cells: list[dict[str, Any]], arm: str, subject: str | None = None) -> dict[Any, float]:
    acc: dict[Any, list[float]] = defaultdict(list)
    for x in cells:
        if x['arm'] == arm and (subject is None or x.get('subject') == subject):
            acc[x['draw_id']].append(x['e_sumo'])
    return {d: sum(v) / len(v) for d, v in acc.items()}


def _extremes(rows: dict[str, dict[str, list[float]]], dt_name: str) -> dict[str, list[Any]]:
    dt_rows = {t: row[dt_name] for t, row in rows.items()}
    others = [(t, m, v) for t, row in rows.items() for m, v in row.items() if m != dt_name]
    w = max(others, key=lambda x: x[2][3])
    t_dt = max(dt_rows, key=lambda t: dt_rows[t][3])
    return {'dt_largest_gap': [t_dt] + dt_rows[t_dt], 'largest_gap_of_any_other_arm': [w[0], w[1]] + w[2]}


def build(data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    """Every number of the paper track's ``register_check.json``, then the added keys; reads only ``data_dir``."""
    data_dir = Path(data_dir)
    digests: dict[str, str] = {}

    def load(fn: str) -> Any:
        raw = (data_dir / fn).read_bytes()
        digests[fn] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    R = _Records()
    for fn in ['p9_1_iql_targets.json', 'p9_1_random_fresh.json', 'p9_1_mixture.json',
               'p9_1_exposure_parity.json', 'p9_1_budget.json']:
        for k, v in load(fn)['records'].items():
            R.rec.setdefault(k, v)
    h44_file = load('p9_3_hz4x4.json')
    for k, v in h44_file['episodes'].items():
        R.rec.setdefault(k, v)
    level, diff = R.level, R.diff

    out: dict[str, Any] = {}

    # ---- hz1x1 ladder: is the DT ever the best of the four learners? -------------------------
    HZ: dict[str, dict[str, str]] = {
        'random': {m: f'p4_6:{m}@random' for m in LEARNERS} | {'behaviour': 'p4_6:behaviour@random'},
        'random_fresh': {m: f'p9_1:hz1x1:{m}@random_fresh' for m in LEARNERS}
        | {'behaviour': 'p9_1:hz1x1:behaviour@random_fresh'},
        'fixedtime': {m: f'p4_6:{m}@fixedtime' for m in LEARNERS} | {'behaviour': 'p4_6:behaviour@fixedtime'},
        'maxpressure': {m: f'p4_6:{m}@maxpressure' for m in LEARNERS} | {'behaviour': 'p4_6:behaviour@maxpressure'},
        'mappo500': {m: f'p4_6:{m}@mappo500' for m in LEARNERS} | {'behaviour': 'p4_6:behaviour@mappo500'},
        'mappo1000': {'dt': 'p4_4:madt', 'bc': 'p4_4:bc', 'bc_top10': 'p4_4:bc_top10', 'iql': 'p4_4:iql',
                      'behaviour': 'p4_4:mappo1000'},
        'mix33': {m: f'p4_7:{m}@mix33' for m in LEARNERS} | {'behaviour': 'constructed:behaviour@mix33'},
        'mix50': {m: f'p4_7:{m}@mix50' for m in LEARNERS} | {'behaviour': 'constructed:behaviour@mix50'},
        'mix67': {m: f'p4_7:{m}@mix67' for m in LEARNERS} | {'behaviour': 'constructed:behaviour@mix67'},
        'mix_m1000_m500': {m: f'p9_1:hz1x1:{m}@mix_m1000_m500' for m in LEARNERS},
    }
    hz: dict[str, Any] = {}
    dt_best_count = 0
    leaders: dict[str, int] = defaultdict(int)
    for tier, arms in HZ.items():
        learners = {m: level(arms[m]) for m in LEARNERS}
        order = sorted(learners, key=learners.get)  # type: ignore[arg-type]
        best_other = min((m for m in learners if m != 'dt'), key=learners.get)  # type: ignore[arg-type]
        row: dict[str, Any] = {'levels': {m: r(v) for m, v in learners.items()},
                               'leader': order[0], 'dt_rank': order.index('dt') + 1,
                               'dt_minus_best_other': [best_other] + r(diff(arms['dt'], arms[best_other]))}
        if 'behaviour' in arms:
            row['behaviour'] = r(level(arms['behaviour']))
            row['dt_minus_behaviour'] = r(diff(arms['dt'], arms['behaviour']))
            row['dt_minus_behaviour_att_ours'] = r(diff(arms['dt'], arms['behaviour'], 'att_ours'))
        leaders[order[0]] += 1
        dt_best_count += order[0] == 'dt'
        hz[tier] = row
    out['hz1x1'] = hz
    out['hz1x1_summary'] = {'tiers': len(HZ), 'dt_leads': dt_best_count, 'leaders': dict(leaders)}
    out['hz1x1_iql_minus_dt_random_fresh'] = r(diff(HZ['random_fresh']['iql'], HZ['random_fresh']['dt']))
    out['hz1x1_iql_minus_dt_random'] = r(diff(HZ['random']['iql'], HZ['random']['dt']))
    out['hz1x1_dt_minus_bc_mappo1000'] = r(diff('p4_4:madt', 'p4_4:bc'))

    # ---- grid4x4: DT (no mixing) against its behaviour policy and the matched baselines ------
    G: dict[str, dict[str, str]] = {
        'mappo1000': {'dt': 'p5_1:dt_nomix@grid4x4_mappo1000', 'dt_spatial': 'p5_1:dt_spatial@grid4x4_mappo1000',
                      'bc': 'p5_1:bc@grid4x4_mappo1000', 'bc_top10': 'p5_1:bc_top10@grid4x4_mappo1000',
                      'bc_top10_perix': 'p5_2:bc_top10_perix@mappo1000', 'iql': 'p5_1:iql@grid4x4_mappo1000',
                      'behaviour': 'p5_1:behaviour@grid4x4_mappo1000'},
        'maxpressure': {'dt': 'p5_2:dt_nomix@maxpressure', 'dt_spatial': 'p5_2:dt_spatial@maxpressure',
                        'bc': 'p5_2:bc@maxpressure', 'bc_top10': 'p5_2:bc_top10@maxpressure',
                        'bc_top10_perix': 'p5_2:bc_top10_perix@maxpressure', 'iql': 'p5_2:iql@maxpressure',
                        'behaviour': 'p5_2:behaviour@maxpressure'},
        'fixedtime': {'dt': 'p5_2:dt_nomix@fixedtime', 'dt_spatial': 'p5_2:dt_spatial@fixedtime',
                      'bc': 'p5_2:bc@fixedtime', 'bc_top10': 'p5_2:bc_top10@fixedtime',
                      'bc_top10_perix': 'p5_2:bc_top10_perix@fixedtime', 'iql': 'p5_2:iql@fixedtime',
                      'behaviour': 'p5_2:behaviour@fixedtime'},
        'random': {'dt': 'p5_2:dt_nomix@random', 'dt_spatial': 'p5_2:dt_spatial@random',
                   'bc': 'p5_2:bc@random', 'bc_top10': 'p5_2:bc_top10@random',
                   'bc_top10_perix': 'p5_2:bc_top10_perix@random', 'iql': 'p5_2b:iql@random',
                   'behaviour': 'p5_1:random@grid4x4_mappo1000'},
        'random_fresh': {'dt': 'p9_1:grid4x4:dt_nomix@random_fresh', 'behaviour': 'p9_1:grid4x4:behaviour@random_fresh',
                         'bc_m': 'p9_1:grid4x4:bc_m@random_fresh', 'bc_top10_m': 'p9_1:grid4x4:bc_top10_m@random_fresh',
                         'bc_top10_perix_m': 'p9_1:grid4x4:bc_top10_perix_m@random_fresh',
                         'iql_m': 'p9_1:grid4x4:iql_m@random_fresh'},
    }
    for tier in ['mappo1000', 'maxpressure', 'fixedtime', 'random']:
        for m in ['bc_m', 'bc_top10_m', 'bc_top10_perix_m', 'iql_m']:
            G[tier][m] = f'p9_1:grid4x4:{m}@{tier}'
    grid: dict[str, Any] = {}
    for tier, arms in G.items():
        row = {'levels': {m: r(level(k)) for m, k in arms.items()}}
        row['dt_minus_behaviour'] = r(diff(arms['dt'], arms['behaviour']))
        if 'dt_spatial' in arms:
            row['dt_spatial_minus_dt'] = r(diff(arms['dt_spatial'], arms['dt']))
            row['dt_spatial_minus_behaviour'] = r(diff(arms['dt_spatial'], arms['behaviour']))
        worse_than_behaviour = []
        for m, k in arms.items():
            if m in ('dt', 'behaviour', 'dt_spatial'):
                continue
            d = diff(k, arms['behaviour'])
            if d[1] > 0:
                worse_than_behaviour.append([m] + r(d))
        row['learners_worse_than_behaviour'] = worse_than_behaviour
        matched = [m for m in ['bc_m', 'bc_top10_m', 'bc_top10_perix_m', 'iql_m'] if m in arms]
        best_m = min(matched, key=lambda m: level(arms[m]))
        row['dt_minus_best_matched'] = [best_m] + r(diff(arms['dt'], arms[best_m]))
        grid[tier] = row
    out['grid4x4'] = grid
    out['grid_dt_minus_bc_original'] = r(diff(G['mappo1000']['dt'], G['mappo1000']['bc']))
    out['grid_dt_minus_bc_matched'] = r(diff(G['mappo1000']['dt'], G['mappo1000']['bc_m']))
    out['grid_dt_minus_iql_original'] = r(diff(G['mappo1000']['dt'], G['mappo1000']['iql']))
    out['grid_dt_minus_iql_matched'] = r(diff(G['mappo1000']['dt'], G['mappo1000']['iql_m']))
    out['grid_dt_spatial_minus_bc_original'] = r(diff(G['mappo1000']['dt_spatial'], G['mappo1000']['bc']))
    out['grid_bc_top10_minus_behaviour_mappo1000'] = r(diff(G['mappo1000']['bc_top10'], G['mappo1000']['behaviour']))
    out['grid_bc_top10_perix_minus_behaviour_mappo1000'] = r(
        diff(G['mappo1000']['bc_top10_perix'], G['mappo1000']['behaviour']))

    # ---- hz4x4: leaders and DT against behaviour (both definitions; no primary) ----------------
    hz4: dict[str, Any] = {}
    for tier in ['mappo1000', 'maxpressure', 'fixedtime', 'random_fresh']:
        arms = {m: f'p9_3:{m}@{tier}' for m in ['dt_nomix', 'bc_m', 'bc_top10_m', 'bc_top10_perix_m', 'iql_m']}
        beh = f'p9_3:behaviour@{tier}'
        row = {}
        for metric in ['att_ours', 'att_engine']:
            lv = {m: level(k, metric) for m, k in arms.items() if k in R}
            order = sorted(lv, key=lv.get)  # type: ignore[arg-type]
            row[metric] = {'levels': {m: r(v) for m, v in lv.items()}, 'leader': order[0], 'runner_up': order[1],
                           'leader_minus_runner_up': r(diff(arms[order[0]], arms[order[1]], metric))}
            if beh in R:
                row[metric]['behaviour'] = r(level(beh, metric))
                row[metric]['dt_minus_behaviour'] = r(diff(arms['dt_nomix'], beh, metric))
        hz4[tier] = row
    out['hz4x4'] = hz4

    # ---- fixed-time replay: DT episodes identical (==) to the plan's episode on the same draw --
    replay = R.replay_count
    rp: dict[str, Any] = {}
    rp['hz1x1'] = {m: replay(HZ['fixedtime'][m], HZ['fixedtime']['behaviour']) for m in ['dt', 'bc', 'iql', 'bc_top10']}
    rp['grid4x4'] = {m: replay(G['fixedtime'][m], G['fixedtime']['behaviour'])
                     for m in ['dt', 'bc', 'iql', 'bc_m', 'iql_m']}
    ftk = 'p9_3:behaviour@fixedtime'
    if ftk in R:
        rp['hz4x4'] = {m: replay(f'p9_3:{m}@fixedtime', ftk) for m in ['dt_nomix', 'bc_m', 'iql_m', 'bc_top10_perix_m']}
    out['fixed_time_replay'] = rp

    # ---- appended checks: per-seed spread on the best single-intersection tier; replay under att_ours
    extra = {'seed_means_mappo1000_hz1x1': {'dt': R.per_seed('p4_4:madt'), 'mappo1000': R.per_seed('p4_4:mappo1000')},
             'fixed_time_replay_att_ours': {
                 'hz1x1': {m: replay(HZ['fixedtime'][m], HZ['fixedtime']['behaviour'], 'att_ours')
                           for m in ['dt', 'bc', 'iql']},
                 'grid4x4': {m: replay(G['fixedtime'][m], G['fixedtime']['behaviour'], 'att_ours')
                             for m in ['dt', 'bc', 'iql']},
                 'hz4x4': {m: replay(f'p9_3:{m}@fixedtime', ftk, 'att_ours') for m in ['dt_nomix', 'bc_m', 'iql_m']}}}
    out.update(extra)

    # ---- registered gate and equivalence test on the best single-intersection tier ----------
    out['gate_dt_minus_maxpressure_hz1x1'] = r(diff('p4_4:madt', 'p4_6:behaviour@maxpressure'))
    out['gate_dt_minus_mappo1000_hz1x1'] = r(diff('p4_4:madt', 'p4_4:mappo1000'))
    for metric in ['att_engine', 'att_ours']:
        mp, bc, dt = level('p4_4:mappo1000', metric), level('p4_4:bc', metric), level('p4_4:madt', metric)
        out[f'recovered_fraction_bc_{metric}'] = round((mp - bc) / (mp - dt), 4)
        out[f'dt_minus_bc_{metric}'] = r(diff('p4_4:madt', 'p4_4:bc', metric))
        out[f'dt_minus_bc_top10_{metric}'] = r(diff('p4_4:madt', 'p4_4:bc_top10', metric))
        out[f'dt_minus_iql_{metric}'] = r(diff('p4_4:madt', 'p4_4:iql', metric))
        out[f'dt_minus_iql_t_{metric}'] = r(diff('p4_4:madt', 'p9_1:hz1x1:iql_t@mappo1000', metric))

    # ---- the DT is never the fastest learner if IQL's dropout-free variant replaces IQL --------
    alt: dict[str, str] = {}
    for tier, arms in HZ.items():
        k = f'p9_1:hz1x1:iql_t@{tier}'
        if k not in R:
            continue
        lv = {m: level(arms[m]) for m in ['dt', 'bc', 'bc_top10']}
        lv['iql_t'] = level(k)
        alt[tier] = min(lv, key=lv.get)  # type: ignore[arg-type]
    out['hz1x1_leader_with_iql_t'] = alt

    # ---- transfer to SUMO: raw seconds against each anchor, and the prompt-calibration contrast --
    c1 = load('p7_3a_zero_shot.json')['cells']
    ft1, mp1 = _per_draw_sumo(c1, 'fixedtime'), _per_draw_sumo(c1, 'maxpressure')
    anch = load('p9_2_sumo_anchors.json')['anchors']['sumo']
    tr: dict[str, Any] = {}
    for subj in ['mappo1000', 'mix50']:
        dts = _per_draw_sumo(c1, 'b_mean_k100', subj)
        nv = _per_draw_sumo(c1, 'naive', subj)
        rho = {d: (ft1[d] - dts[d]) / (ft1[d] - mp1[d]) for d in dts}
        rho_n = {d: (ft1[d] - nv[d]) / (ft1[d] - mp1[d]) for d in nv}
        row = {'dt_minus_fixedtime': r(mean_ci([dts[d] - ft1[d] for d in dts])),
               'dt_minus_maxpressure': r(mean_ci([dts[d] - mp1[d] for d in dts])),
               'rho_calibrated_minus_source_prompt': [round(v, 4) for v in mean_ci([rho[d] - rho_n[d] for d in rho])]}
        for a in ['fixedtime_kcf', 'maxpressure_1to1']:
            bd = anch['cityflow1x1']['by_draw']
            vals = {int(d): bd[d][a]['e_sumo'] for d in bd}
            row[f'dt_minus_{a}'] = r(mean_ci([dts[d] - vals[d] for d in dts]))
        tr[f'hz1x1_{subj}'] = row
    grid_file = load('p7_3d_grid4x4.json')
    c3 = grid_file['cells']
    dtg = _per_draw_sumo(c3, 'b_mean_k100')
    bd = anch['cityflow_grid4x4']['by_draw']
    tr['grid4x4'] = {a: r(mean_ci([dtg[d] - bd[str(d)][a]['e_sumo'] for d in dtg]))
                     for a in ['fixedtime', 'fixedtime_kcf', 'maxpressure', 'maxpressure_1to1']}
    out['transfer_sumo_seconds'] = tr

    # ---- demand shift: learners against the untuned fixed-time plan and MaxPressure ----------
    ds = load('p9_2_demand_shift.json')
    faster: dict[str, int] = defaultdict(int)
    dsr: dict[str, Any] = {'faster_than_fixed_time': faster, 'per_file': {}, 'fastest_per_file_and_tier': {}}
    for fn, fv in ds['files'].items():
        arms_ds = {a: v for a, v in fv['arms'].items() if '@' in a and not a.startswith('behaviour')}
        for a, av in arms_ds.items():
            for d in ['att_engine', 'att_ours']:
                faster[d] += av['paired']['behaviour@fixedtime'][d]['ci95_high'] < 0
        mpm = fv['arms']['behaviour@maxpressure']['att']['att_engine']['mean']
        diffs = [av['att']['att_engine']['mean'] - mpm for av in arms_ds.values()]
        dsr['per_file'][fn] = {'n_learners': len(arms_ds),
                               'learner_minus_maxpressure_range': [round(min(diffs), 2), round(max(diffs), 2)],
                               'fixed_time': round(fv['arms']['behaviour@fixedtime']['att']['att_engine']['mean'], 2),
                               'maxpressure': round(mpm, 2)}
        for tier in ['mappo1000', 'mix50']:
            cand = {a: av['att']['att_engine']['mean'] for a, av in arms_ds.items()
                    if a.endswith('@' + tier) and a.split('@')[0] in ('dt', 'bc', 'bc_top10', 'iql')}
            dsr['fastest_per_file_and_tier'][f'{fn}/{tier}'] = min(cand, key=cand.get)  # type: ignore[arg-type]
    dsr['faster_than_fixed_time'] = dict(faster)
    out['demand_shift'] = dsr

    # ---- external calibration: mean return per arm and the normalised score -------------------
    lo, hi = _last_reference_scores(load('p8_3_gates.json'))
    cal: dict[str, Any] = {}
    for arm, v in load('p9_1_iql_targets.json')['d4rl']['comparison']['per_seed_return'].items():
        vals = list(v.values()) if isinstance(v, dict) else v
        m = sum(vals) / len(vals)
        cal[arm] = {'mean_return': round(m, 2), 'normalised': round(100 * (m - lo) / (hi - lo), 2)}
    out['external_calibration'] = cal

    # =========================================================================================
    # Added with version 2.4 of LOGIC.md: the checks behind register rows 2-4 (best single-
    # intersection tier) and the gap of every learner to the policy that collected its tier.
    # =========================================================================================
    BEST = {'dt': 'p4_4:madt', 'bc': 'p4_4:bc', 'bc_top10': 'p4_4:bc_top10', 'iql': 'p4_4:iql',
            'iql_t': 'p9_1:hz1x1:iql_t@mappo1000', 'behaviour': 'p4_4:mappo1000'}
    seed_means = R.seed_means
    b2: dict[str, Any] = {'margin': DELTA}
    for metric in ['att_engine', 'att_ours']:
        blk: dict[str, Any] = {'seed_means': {m: {s: round(v, 2) for s, v in seed_means(k, metric).items()}
                                              for m, k in BEST.items()}}
        dt_seeds = seed_means(BEST['dt'], metric)
        for m in ['bc', 'bc_top10', 'iql', 'iql_t']:
            d = diff(BEST['dt'], BEST[m], metric)
            w = R.welch(BEST['dt'], BEST[m], metric)
            xs = seed_means(BEST[m], metric)
            is_faster = max(xs.values()) < min(dt_seeds.values())
            is_slower = max(dt_seeds.values()) < min(xs.values())
            blk[f'dt_minus_{m}'] = {'draws_at_fixed_networks': r(d), 'verdict': a6_verdict(d[1], d[2]),
                                    'seed_level_welch': r(w[:3]), 'welch_df': round(w[3], 1),
                                    'seed_level_verdict': a6_verdict(w[1], w[2]),
                                    'every_seed_faster_than_every_dt_seed': is_faster,
                                    'seeds_interleave_with_dt': not (is_faster or is_slower)}
        dt_beh = diff(BEST['dt'], BEST['behaviour'], metric)[0]
        d = diff(BEST['dt'], BEST['bc'], metric)

        def frac(x: float, dt_beh: float = dt_beh) -> float:
            return (dt_beh - x) / dt_beh  # (behaviour - BC) / (behaviour - DT) when DT - BC = x

        blk['recovered_fraction_bc'] = {'point': round(frac(d[0]), 2),
                                        'at_ends_of_dt_minus_bc_interval': sorted([round(frac(d[1]), 2),
                                                                                   round(frac(d[2]), 2)]),
                                        'note': "the DT's margin over its behaviour policy is held at its point estimate"}
        # the two forecasts the experiment's plan wrote before the first baseline was trained (scored on the paired mean)
        blk['forecast_bc_within_margin_of_dt'] = {'paired_mean_dt_minus_bc': round(d[0], 2), 'held': abs(d[0]) <= DELTA}
        f2 = diff(BEST['bc'], BEST['bc_top10'], metric)
        blk['forecast_bc_top10_within_margin_of_bc'] = {'paired_mean_bc_minus_bc_top10': round(f2[0], 2),
                                                         'held': abs(f2[0]) <= DELTA}
        # the same comparisons at 100,000 gradient steps (the registered rule applied after the fact)
        blk['at_100k_steps'] = {}
        for m in ['bc', 'bc_top10', 'iql']:
            d = diff('p9_1:hz1x1:dt_100k@mappo1000', f'p9_1:hz1x1:{m}_100k@mappo1000', metric)
            blk['at_100k_steps'][f'dt_minus_{m}'] = {'ci': r(d), 'verdict': a6_verdict(d[1], d[2])}
        b2[metric] = blk

    # the DT under the nine return prompts declared for the prompt sweep (the sweep stores the entry clock only)
    rtg = load('p4_3_rtg.json')
    grid_pts = [p for p in rtg['points'] if p['point_key'] in rtg['declared_grid_keys']]
    for p in grid_pts:
        R.rec[f"p4_3:{p['point_key']}"] = [dict(e, att_ours=e['att_horizon']) for e in p['episodes']]
    reg_key = f"p4_3:{rtg['naive_point_key']}"
    best_pt = min(grid_pts, key=lambda p: level(f"p4_3:{p['point_key']}", 'att_ours'))
    bk = f"p4_3:{best_pt['point_key']}"
    pr: dict[str, Any] = {'best_prompt_chosen_after_the_fact_on_held_out_draws': True, 'n_declared_prompts': len(grid_pts),
                          'registered_prompt_target': rtg['naive_target'], 'best_prompt_target': best_pt['target_rtg'],
                          'registered_prompt_reproduces_the_registered_dt': diff(reg_key, BEST['dt'], 'att_ours')[0] == 0.0,
                          'best_minus_registered_prompt': r(diff(bk, reg_key, 'att_ours'))}
    for m in ['bc', 'bc_top10', 'iql']:
        d = diff(bk, BEST[m], 'att_ours')
        pr[f'dt_at_best_prompt_minus_{m}'] = {'ci': r(d), 'verdict': a6_verdict(d[1], d[2])}
    b2['prompt_sensitivity_att_ours'] = pr

    # what %BC's return filter kept, and the matched-size arms that vary which controllers the logs come from
    p44 = load('p4_4_baselines.json')
    kept = p44['training']['top_return_filter']['kept_streams']
    p45 = load('p4_5_baselines.json')
    for arm, spec in p45['selection']['arms'].items():  # the block of 40 training draws identifies the controller
        for v in spec['per_training_seed'].values():
            for st in v['streams']:
                _require(CONTROLLERS[(st['flow_draw'] - 1) // 40] == st['behaviour_seed'], (arm, st['flow_draw']))
    kept_by: dict[int, int] = defaultdict(int)
    for st in kept:
        kept_by[CONTROLLERS[(st['flow_draw'] - 1) // 40]] += 1
    beh_seed = seed_means(BEST['behaviour'], 'att_engine')
    ranked = sorted(beh_seed, key=beh_seed.get)  # type: ignore[arg-type]

    def used(arm: str) -> list[int]:
        return sorted({st['behaviour_seed'] for v in p45['selection']['arms'][arm]['per_training_seed'].values()
                       for st in v['streams']})

    for e in p45['episodes']:
        R.rec.setdefault(f"p4_5:{e['arm']}", []).append(dict(e, att_ours=e['att_horizon']))
    mech: dict[str, Any] = {
        'clock': 'att_ours only: the matched-size arms store only this definition',
        'n_kept_logs': len(kept), 'kept_logs_by_controller': {str(c): kept_by.get(c, 0) for c in CONTROLLERS},
        'controllers_by_held_out_travel_time_att_engine': {str(c): round(beh_seed[c], 2) for c in ranked},
        'two_best_controllers': ranked[:2], 'kept_from_two_best': sum(kept_by.get(c, 0) for c in ranked[:2]),
        'controllers_used': {a: used(a) for a in ['bc_best2_20', 'bc_best2_all', 'bc_worst2_20', 'bc_any_20']}}
    _require(mech['controllers_used']['bc_best2_20'] == sorted(ranked[:2]), mech['controllers_used']['bc_best2_20'])
    for a, b in [('bc_top10', 'bc_best2_all'), ('bc_best2_20', 'bc_any_20'), ('bc_top10', 'bc_best2_20'),
                 ('bc_top10', 'bc_any_20'), ('bc_best2_20', 'bc_worst2_20')]:
        d = diff(f'p4_5:{a}', f'p4_5:{b}', 'att_ours')
        mech[f'{a}_minus_{b}'] = {'ci': r(d), 'inside_margin': -DELTA <= d[1] and d[2] <= DELTA}
    mech['share_of_lead_over_bc_any_20_from_which_controllers'] = round(
        diff('p4_5:bc_best2_20', 'p4_5:bc_any_20', 'att_ours')[0]
        / diff('p4_5:bc_top10', 'p4_5:bc_any_20', 'att_ours')[0], 2)
    b2['bc_top10_mechanism'] = mech
    out['best_tier_hz1x1_checks'] = b2

    # ---- every learner against the policy that collected its tier: seconds [95 % CI] and % of that policy --
    for e in load('p5_3b_nortg.json')['episodes']:  # the DT without the return token (exploratory ablation)
        R.rec.setdefault(f"p5_3b:{e['arm']}", []).append(e)
    gap = R.gap
    gaps: dict[str, Any] = {'columns': ['learner - behaviour (s)', 'ci low', 'ci high', '% of behaviour'],
                            'hz1x1': {}, 'grid4x4': {}, 'hz4x4': {}}
    for tier, arms in HZ.items():
        if 'behaviour' not in arms:
            continue
        row = {m: gap(arms[m], arms['behaviour']) for m in LEARNERS}
        for k, m in [(f'p9_1:hz1x1:iql_t@{tier}', 'iql_t'), (f'p5_3b:dt_nortg@{tier}', 'dt_without_return_token')]:
            if k in R:
                row[m] = gap(k, arms['behaviour'])
        gaps['hz1x1'][tier] = row
    for tier, arms in G.items():
        row = {m: gap(k, arms['behaviour']) for m, k in arms.items() if m != 'behaviour'}
        if f'p9_1:grid4x4:iql_t@{tier}' in R:
            row['iql_t'] = gap(f'p9_1:grid4x4:iql_t@{tier}', arms['behaviour'])
        gaps['grid4x4'][tier] = row
    for tier in ['mappo1000', 'maxpressure', 'fixedtime', 'random_fresh']:
        gaps['hz4x4'][tier] = {metric: {m: gap(f'p9_3:{m}@{tier}', f'p9_3:behaviour@{tier}', metric)
                                        for m in ['dt_nomix', 'bc_m', 'bc_top10_m', 'bc_top10_perix_m', 'iql_m']}
                               for metric in ['att_ours', 'att_engine']}
    out['gap_to_behaviour_policy'] = gaps
    summ = {'hz1x1': _extremes(gaps['hz1x1'], 'dt'), 'grid4x4': _extremes(gaps['grid4x4'], 'dt')}
    for metric in ['att_ours', 'att_engine']:
        summ[f'hz4x4_{metric}'] = _extremes({t: v[metric] for t, v in gaps['hz4x4'].items()}, 'dt_nomix')
    out['gap_to_behaviour_policy_summary'] = summ

    # =========================================================================================
    # Added with version 2.8 of LOGIC_M2.md: the checks behind register rows 20-24 under the rule
    # for corrections and the author's answers of 2026-11-17 (questions 1-3, option (a)).
    # =========================================================================================
    v28: dict[str, Any] = {}
    MAIN44 = ['dt_nomix', 'bc_m', 'bc_top10_perix_m', 'iql_m']
    h44: dict[str, Any] = {}
    for tier in ['mappo1000', 'maxpressure', 'fixedtime', 'random_fresh']:
        h44[tier] = {}
        for metric in ['att_ours', 'att_engine']:
            arms = {m: f'p9_3:{m}@{tier}' for m in MAIN44}
            lv = {m: level(k, metric) for m, k in arms.items()}
            order = sorted(lv, key=lv.get)  # type: ignore[arg-type]
            h44[tier][metric] = {'order': order,
                                 'leader_minus_runner_up': [order[0], order[1]]
                                 + r(diff(arms[order[0]], arms[order[1]], metric)),
                                 'perix_minus_dt': r(diff(arms['bc_top10_perix_m'], arms['dt_nomix'], metric))}
    v28['hz4x4_main_table'] = h44

    SI_MAIN = ['random_fresh', 'fixedtime', 'maxpressure', 'mappo500', 'mappo1000', 'mix_m1000_m500']
    SI_SUPP = ['random', 'mix33', 'mix50', 'mix67']  # built on the original random collection: supplement
    pct = R.pct
    iv: dict[str, Any] = {'hz1x1': {t: pct(f'p9_1:hz1x1:iql_t@{t}', HZ[t]['iql']) for t in SI_MAIN + SI_SUPP},
                          'grid4x4_registered_exposure': {t: pct(f'p9_1:grid4x4:iql_t@{t}', G[t]['iql'])
                                                          for t in ['mappo1000', 'maxpressure', 'fixedtime', 'random']}}
    twelve = [iv['hz1x1'][t] for t in ['random', 'fixedtime', 'maxpressure', 'mappo500', 'mappo1000',
                                       'mix33', 'mix50', 'mix67']] + list(iv['grid4x4_registered_exposure'].values())
    main6 = [iv['hz1x1'][t] for t in SI_MAIN]

    def excl0(xs: Iterable[list[float]]) -> int:
        return sum(1 for x in xs if x[1] > 0 or x[2] < 0)

    iv['summary'] = {
        'twelve_tiers_of_the_artifact': {'min': min(x[0] for x in twelve), 'max': max(x[0] for x in twelve),
                                         'n_excluding_zero': excl0(twelve), 'n': len(twelve)},
        'six_single_intersection_tiers_of_the_main_text': {'min': min(x[0] for x in main6),
                                                           'max': max(x[0] for x in main6),
                                                           'min_pct': min(x[3] for x in main6),
                                                           'max_pct': max(x[3] for x in main6),
                                                           'n_excluding_zero': excl0(main6), 'n': len(main6)}}
    v28['iql_t_minus_iql'] = iv

    exp_eff: dict[str, Any] = {}
    for t in ['mappo1000', 'maxpressure', 'fixedtime', 'random']:
        exp_eff[t] = {'bc': r(diff(G[t]['bc_m'], G[t]['bc'])),
                      'bc_top10_perix': r(diff(G[t]['bc_top10_perix_m'], G[t]['bc_top10_perix'])),
                      'iql_t': r(diff(G[t]['iql_m'], f'p9_1:grid4x4:iql_t@{t}'))}
    v28['grid_exposure_effect_matched_minus_registered'] = exp_eff

    gr = G['random']
    v28['grid_random_original_iql'] = {
        'minus_behaviour': {'registered_iql_registered_exposure': gap(gr['iql'], gr['behaviour']),
                            'iql_t_registered_exposure': gap('p9_1:grid4x4:iql_t@random', gr['behaviour']),
                            'iql_t_matched_exposure': gap(gr['iql_m'], gr['behaviour'])},
        'dt_minus': {'registered_iql_registered_exposure': r(diff(gr['dt'], gr['iql'])),
                     'iql_t_registered_exposure': r(diff(gr['dt'], 'p9_1:grid4x4:iql_t@random')),
                     'iql_t_matched_exposure': r(diff(gr['dt'], gr['iql_m']))}}

    dsb: dict[str, Any] = {'files': {}}
    cnt: dict[str, int] = defaultdict(int)
    for fn, fv in ds['files'].items():
        A = fv['arms']
        dsb['files'][fn] = {}
        for metric in ['att_engine', 'att_ours']:
            mpd, ftd = A['behaviour@maxpressure']['per_draw'][metric], A['behaviour@fixedtime']['per_draw'][metric]
            lv, con = {}, {}
            for m in ['dt', 'bc', 'bc_top10', 'iql', 'iql_t']:
                pdm = A[f'{m}@mappo1000']['per_draw'][metric]
                dd = sorted(set(pdm) & set(mpd))
                _require(len(dd) == 100, (fn, m, len(dd)))
                lv[m] = sum(pdm[d] for d in dd) / len(dd)
                vs_mp = mean_ci([pdm[d] - mpd[d] for d in dd])
                vs_ft = mean_ci([pdm[d] - ftd[d] for d in dd])
                con[m] = {'minus_maxpressure': r(vs_mp), 'minus_fixed_time': r(vs_ft)}
                cnt[f'{metric}:faster_than_fixed_time'] += vs_ft[2] < 0
                cnt[f'{metric}:faster_than_maxpressure'] += vs_mp[2] < 0
                cnt[f'{metric}:slower_than_maxpressure'] += vs_mp[1] > 0
            order = sorted(lv, key=lv.get)  # type: ignore[arg-type]
            lead = order[0] if order[0] != 'dt' else order[1]
            pdd, pdl = A['dt@mappo1000']['per_draw'][metric], A[f'{lead}@mappo1000']['per_draw'][metric]
            dsb['files'][fn][metric] = {'levels': {m: r(v) for m, v in lv.items()},
                                        'maxpressure': r(sum(mpd.values()) / len(mpd)),
                                        'fixed_time': r(sum(ftd.values()) / len(ftd)),
                                        'order': order, 'contrasts': con,
                                        'dt_minus_fastest_other': [lead] + r(mean_ci([pdd[d] - pdl[d]
                                                                                      for d in sorted(pdd)]))}
    dsb['counts_of_15'] = dict(cnt)
    v28['demand_shift_best_tier'] = dsb

    REF = {'hz1x1': ('p4_6:behaviour@random', 'p9_1:hz1x1:behaviour@random_fresh',
                     {m: HZ['random_fresh'][m] for m in LEARNERS} | {'iql_t': 'p9_1:hz1x1:iql_t@random_fresh'}),
           'grid4x4': ('p5_1:random@grid4x4_mappo1000', 'p9_1:grid4x4:behaviour@random_fresh',
                       {m: k for m, k in G['random_fresh'].items() if m != 'behaviour'}),
           'hz4x4': ('p9_3:random@mappo1000', 'p9_3:behaviour@random_fresh',
                     {m: f'p9_3:{m}@random_fresh' for m in MAIN44 + ['bc_top10_m']})}
    refs: dict[str, Any] = {}
    for net, (reg, fresh, learners) in REF.items():
        refs[net] = {}
        for metric in ['att_engine', 'att_ours']:
            refs[net][metric] = {'registered_reference': r(level(reg, metric)),
                                 'fresh_reference': r(level(fresh, metric)),
                                 'minus_registered_reference': {m: gap(k, reg, metric) for m, k in learners.items()}}
    v28['random_references'] = refs
    out['v2_8'] = v28

    # =========================================================================================
    # Added in the repository (ruling D, R5, 2026-12-08): the register's problems 22 and 24.
    # Then the paper master's point of 2026-12-13: register row 15's interval, resampled.
    # =========================================================================================
    out['register_problem_22_signed_rank_p'] = _problem_22(grid_file)
    out['register_problem_24_prompt_contrast_seconds'] = _problem_24(c1)
    out[ROW15_KEY] = _row_15(load(ROW15_FINE_TUNED[0]), load(ROW15_ZERO_SHOT[0]))

    return {'format_version': FORMAT_VERSION, 'ported_from': PORTED_FROM,
            'inputs': {fn: digests[fn] for fn in sorted(digests)}} | out


def _problem_22(grid_file: dict[str, Any]) -> dict[str, Any]:
    """Register problem 22: the signed-rank test's smallest p at 100 and at 98 draws of one sign (rows 9 and 10)."""
    cells = grid_file['cells']
    removed = tuple(grid_file['robustness_without_draws_1020_1042']['draws_removed'])
    result: dict[str, Any] = {
        'register_rows': [9, 10],
        'what': "P7.3d's registered arm (b_mean_k100) minus fixed-time on e_sumo, per draw, by "
                "offline.dt_gate.wilcoxon_signed_rank (two-sided; normal approximation with the tie and continuity "
                "corrections); every difference has one sign, so p is the test's smallest at that number of pairs",
        'printed_in_the_register': {'all_draws': '4.0 × 10⁻¹⁸', 'without_draws_1020_1042': '8.5 × 10⁻¹⁸'},
    }
    for name, drop in (('all_draws', ()), ('without_draws_1020_1042', removed)):
        dt = _per_draw_cells(cells, 'b_mean_k100', drop)
        ft = _per_draw_cells(cells, 'fixedtime', drop)
        draws = sorted(set(dt) & set(ft))
        test = wilcoxon_signed_rank([dt[d] for d in draws], [ft[d] for d in draws])
        result[name] = {'n_draws': len(draws), 'n_used': test.n_used, 'n_zero': test.n_zero,
                        'n_dt_faster': sum(1 for d in draws if dt[d] < ft[d]),
                        'w_plus': test.w_plus, 'w_minus': test.w_minus, 'p_value': test.p_value,
                        'p_value_3_significant_digits': f'{test.p_value:.2e}'}
    return result


def _per_draw_cells(cells: list[dict[str, Any]], arm: str, drop: tuple[Any, ...]) -> dict[Any, float]:
    acc: dict[Any, list[float]] = defaultdict(list)
    for x in cells:
        if x['arm'] == arm and x['draw_id'] not in drop:
            acc[x['draw_id']].append(x['e_sumo'])
    return {d: sum(v) / len(v) for d, v in acc.items()}


def _problem_24(cells: list[dict[str, Any]]) -> dict[str, Any]:
    """Register problem 24: row 11's calibrated minus source-domain prompt, in seconds, from P7.3a's cells."""
    result: dict[str, Any] = {
        'register_row': 11,
        'what': "P7.3a's calibrated prompt (b_mean_k100) minus the source-domain prompt (naive) on e_sumo, per draw "
                "(the mean over the five seeds), paired over the 100 held-out draws; mean and 95 % CI by the "
                "estimator of this module",
        'printed_in_the_register': {'mappo1000': '+0.45 [−0.88, +1.78] s', 'mix50': '+4.29 [+0.29, +8.29] s'},
    }
    for subject in ('mappo1000', 'mix50'):
        cal = _per_draw_sumo(cells, 'b_mean_k100', subject)
        src = _per_draw_sumo(cells, 'naive', subject)
        draws = sorted(set(cal) & set(src))
        _require(len(draws) == 100, (subject, len(draws)))
        result[subject] = {'n_draws': len(draws),
                           'calibrated_minus_source_prompt_s': r(mean_ci([cal[d] - src[d] for d in draws])),
                           'n_calibrated_slower': sum(1 for d in draws if cal[d] > src[d])}
    return result


def row15_arm(cells: list[dict[str, Any]], subject: str, arm: str, *, label: str,
              group: str = ROW15_SEED_GROUP) -> fs.ArmGrid:
    """One arm's ρ grid, 5 seeds × 100 draws, built by ``final_statistic.arm_grid`` and resampled in *group*.

    Refused, as P8.1 refuses on this clock (``final_statistic.RecordStore``), when a cell's stored ``rho_e_sumo`` is not
    ``transfer_curve.rho`` of its own ``e_sumo`` and its draw's two anchors in the same file, compared under ``==``.
    """
    fixed = {c['draw_id']: float(c['e_sumo']) for c in cells if c['arm'] == 'fixedtime' and c.get('subject') is None}
    pressure = {c['draw_id']: float(c['e_sumo']) for c in cells
                if c['arm'] == 'maxpressure' and c.get('subject') is None}
    rows = [c for c in cells if c.get('subject') == subject and c['arm'] == arm]
    for c in rows:
        draw = c['draw_id']
        _require(draw in fixed and draw in pressure, f'{label}: draw {draw} has no anchors in its file')
        expected = transfer_rho(float(c['e_sumo']), fixed[draw], pressure[draw])
        _require(c[ROW15_FIELD] == expected, f"{label}: seed {c['seed']}, draw {draw}: the stored {ROW15_FIELD} "
                 f"{c[ROW15_FIELD]!r} is not rho of its draw's anchors ({expected!r})")
    return fs.arm_grid(rows, field=ROW15_FIELD, label=label, group=group)


def row15_interval(fine_tuned: fs.ArmGrid, zero_shot: fs.ArmGrid, gap: float, seed: int,
                   n_replicates: int = fs.N_REPLICATES) -> tuple[float, float]:
    """The 95 % percentile interval of (the fine-tuned mean ρ − the zero-shot mean ρ) / *gap* over P8.1's replicates.

    ``final_statistic.ReplicateIndices`` draws the shared draws once (``draw_indices``) and each seed group's slots once
    (``group_seed_indices``). Each arm is resampled in its own grid's group, so two arms in one group are paired by
    seed and by draw. A replicate's mean is ``final_statistic.grid_means``, in P8.1's reduction order; *gap* is held
    fixed in every replicate; the interval is ``final_statistic.percentile_interval``.
    """
    indices = fs.ReplicateIndices(seed, n_replicates)
    tuned = fs.grid_means(fs.replicate_grids(fine_tuned, indices))
    shot = fs.grid_means(fs.replicate_grids(zero_shot, indices))
    return fs.percentile_interval((tuned - shot) / gap)


def _row_15(fine_tuned_file: dict[str, Any], zero_shot_file: dict[str, Any]) -> dict[str, Any]:
    """Register row 15: A24's gap closure on grid4x4 at k = 100, its seeds and draws resampled as P8.1 resamples them
    (the paper master's point of 2026-12-13); A24(d)'s registered interval and verdict are copied, never recomputed."""
    clause = fine_tuned_file['clause_3']
    gap = clause['G']
    _require(isinstance(gap, float) and math.isfinite(gap) and gap > 0, ('row 15: G is not a positive number', gap))
    zero_shot_ref = fs.ArmRef('p7_3d', f'{ROW15_ZERO_SHOT[1]}/{ROW15_ZERO_SHOT[2]}', 'rho')
    _require(fs.seed_group(zero_shot_ref) == ROW15_SEED_GROUP,
             ("row 15: the shared group is not P8.1's group of the zero-shot arm", fs.seed_group(zero_shot_ref)))
    tuned = row15_arm(fine_tuned_file['cells'], ROW15_FINE_TUNED[1], ROW15_FINE_TUNED[2],
                      label=f'p7_3c:{ROW15_FINE_TUNED[1]}/{ROW15_FINE_TUNED[2]}|rho')
    shot = row15_arm(zero_shot_file['cells'], ROW15_ZERO_SHOT[1], ROW15_ZERO_SHOT[2], label=zero_shot_ref.label)
    resampled: dict[str, Any] = {}
    for name, seed in (('primary', fs.PRIMARY_SEED), ('check', fs.CHECK_SEED)):
        low, high = row15_interval(tuned, shot, gap, seed)
        resampled[name] = {'seed': seed, 'interval': [low, high],
                           'interval_2_decimals': [round(low, 2), round(high, 2)]}
    fraction = clause['closure_fraction']
    return {
        'register_row': 15,
        'label': ROW15_LABEL,
        'what': "A24's gap closure on grid4x4 at k = 100: in each replicate, (the fine-tuned DT's mean rho - the "
                "zero-shot DT's mean rho) / G, over the five seeds and the 100 held-out draws resampled together; rho "
                "is rho_e_sumo per (seed, draw)",
        'fine_tuned_arm': {'file': ROW15_FINE_TUNED[0], 'subject': ROW15_FINE_TUNED[1], 'arm': ROW15_FINE_TUNED[2],
                           'field': ROW15_FIELD},
        'zero_shot_arm': {'file': ROW15_ZERO_SHOT[0], 'subject': ROW15_ZERO_SHOT[1], 'arm': ROW15_ZERO_SHOT[2],
                          'field': ROW15_FIELD},
        'seeds': list(tuned.stored_seeds),
        'n_draws': int(tuned.values.shape[1]),
        'method': {
            'as': "P8.1's hierarchical bootstrap, through offline/final_statistic.py's own functions: draw_indices, "
                  "group_seed_indices, grid_means and percentile_interval",
            'n_replicates': fs.N_REPLICATES,
            'seed_group': ROW15_SEED_GROUP,
            'pairing': "both arms are resampled in P8.1's seed group of the zero-shot arm: the fine-tuned model of each "
                       "seed starts from that seed's zero-shot model, so a replicate draws the same seeds and the same "
                       "draws for both arms",
            'G': gap,
            'G_source': "p7_3c_grid4x4.json /clause_3/G: A24(d)'s constant, G = 1 - the zero-shot mean rho, held fixed "
                        "in every replicate",
            'interval': "the ceil(0.025 B)-th and the ceil(0.975 B)-th of the B sorted replicate values",
        },
        'resampled': resampled,
        'registered': {
            'point_estimate': fraction['value'],
            'interval': [fraction['ci95_low'], fraction['ci95_high']],
            'verdict': clause['verdict'],
            'source': 'p7_3c_grid4x4.json /clause_3/closure_fraction (value, ci95_low, ci95_high) and '
                      '/clause_3/verdict',
        },
    }


def serialise(result: dict[str, Any]) -> bytes:
    """``json.dumps(..., indent=1, ensure_ascii=False)``, as the paper track wrote it but in UTF-8, plus a final newline."""
    return (json.dumps(result, indent=1, ensure_ascii=False) + '\n').encode('utf-8')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog='python -m offline.register_check', description=__doc__.split('\n\n')[0])
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA_DIR, help='the committed records (docs/data)')
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT, help='where the JSON goes')
    parser.add_argument('--check', action='store_true', help='compare with --out instead of writing; exit 1 on a difference')
    args = parser.parse_args(argv)
    data = serialise(build(args.data_dir))
    if args.check:
        same = args.out.is_file() and args.out.read_bytes() == data
        print(f"{args.out}: {'identical' if same else 'DIFFERS'}")
        return 0 if same else 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + '.tmp')
    tmp.write_bytes(data)
    tmp.replace(args.out)
    print(f"wrote {args.out} ({len(data)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
