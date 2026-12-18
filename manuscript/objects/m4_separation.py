"""M4 round 2: the leader separation of the seven rows of Tab. results that p8_1 holds no final interval for.

Format: returns the payload of ``manuscript/generated/data/leader_separation_exploratory.json`` (format
``m4-leader-separation-exploratory/1.0``), labelled "exploratory, added after the results, changing no registered
verdict". It writes nothing itself; ``make_objects.py`` writes the payload.

Method: the p8_1 final statistic unchanged (``docs/plans/p8.1.md`` at tag ``p8.1-plan-a1``; the module
``offline/final_statistic.py`` as committed). This module imports that module and calls only its record store
(``RecordStore``), its quantity constructor (``_difference``), its evaluator (``evaluate_quantity``) and its replicate
indices (``ReplicateIndices``) with the module's own seeds (primary ``PRIMARY_SEED``, check ``CHECK_SEED``) and
replicate count (``N_REPLICATES``). It never calls the committed command line's compute, runs no subprocess, reads no
git history and writes nothing under ``docs/``.

Order: first the three committed quantities ``REPRODUCED`` are evaluated at both seeds and must equal the record's
``final`` and ``check_seed_intervals`` under ``==`` (anything else raises); only then are the seven new differences
evaluated.

Alignment convention: each difference is left minus right on the creation definition (``att_engine``, counted from the
scheduled departure), over draws 1000-1099 and seeds 101-505. A difference of two methods has no policy arm, so it
resamples seeds and flows only. The arms are the part-1 arms of ``declared_quantities()`` (no key is typed here); each
is resampled in the seed group ``seed_group`` gives it. Rule: separated only when both final intervals (mean and IQM)
exclude zero; the primary seed decides, the check seed's reading stands beside it.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # the repository's ``offline`` package is not installed; it is read from the tree
    sys.path.append(str(ROOT))

from offline import final_statistic as fs  # noqa: E402

FORMAT_VERSION = "m4-leader-separation-exploratory/1.0"
LABEL = "exploratory, added after the results, changing no registered verdict"
MODULE = "offline/final_statistic.py"
RECORD = "p8_1_final_statistic.json"
REPRODUCED = ("p5.row1.hz1x1.fixedtime.creation", "p4.row12.dt_minus_bc_m.creation",
              "p5.row23.hz4x4.mappo1000.creation")
METHOD_KEYS = {
    "hz1x1": {"DT": "dt", "BC": "bc", "%BC": "bc_top10", "IQL": "iql"},
    "grid4x4": {"DT": "dt_nomix", "BC": "bc_m", "%BC": "bc_top10_perix_m", "IQL": "iql_m"},
}
#: Plan 6.2: per row, the left and the right method of the difference (leader minus runner-up, or the DT minus the
#: other method where the DT is one of the two).
SEVEN = (
    ("hz1x1", "random_fresh", "IQL", "%BC"),
    ("hz1x1", "maxpressure", "IQL", "%BC"),
    ("hz1x1", "mappo500", "%BC", "IQL"),
    ("hz1x1", "mappo1000", "%BC", "IQL"),
    ("grid4x4", "random_fresh", "DT", "%BC"),
    ("grid4x4", "fixedtime", "DT", "IQL"),
    ("grid4x4", "maxpressure", "DT", "BC"),
)
SEPARATED, NOT_SEPARATED = "separated", "not separated"


def record_store(data_dir: Path) -> fs.RecordStore:
    """The p8_1 record store over the committed records."""
    return fs.RecordStore(data_dir)


def replicate_indices() -> tuple[fs.ReplicateIndices, fs.ReplicateIndices]:
    """The primary and the check seed's indices, at the module's replicate count."""
    return (fs.ReplicateIndices(fs.PRIMARY_SEED, fs.N_REPLICATES),
            fs.ReplicateIndices(fs.CHECK_SEED, fs.N_REPLICATES))


def declared() -> dict[str, fs.Quantity]:
    """The p8_1 list's quantities by qid."""
    return {q.qid: q for q in fs.declared_quantities()}


def evaluate_both(quantity: fs.Quantity, store: Any, primary: fs.ReplicateIndices,
                  check: fs.ReplicateIndices) -> tuple[dict[str, Any], dict[str, list[float]]]:
    """``final`` at the primary seed and ``check_seed_intervals`` at the check seed, built as p8_1's own builder
    builds them."""
    final = fs.evaluate_quantity(quantity, store, primary)
    second = fs.evaluate_quantity(quantity, store, check)
    return final, {path: list(b) for path, _, b in fs._interval_pairs(final, second)}


def _excludes_zero(interval: list[float]) -> bool:
    return interval[0] > 0 or interval[1] < 0


def _separation(mean_ci: list[float], iqm_ci: list[float]) -> str:
    return SEPARATED if _excludes_zero(mean_ci) and _excludes_zero(iqm_ci) else NOT_SEPARATED


def _arm(coefficient: int, ref: fs.ArmRef, store: fs.RecordStore) -> dict[str, Any]:
    grid = store.arm(ref)
    return {"coefficient": coefficient, "source": ref.source, "key": ref.key, "clock": ref.clock,
            "field": fs.field_of(ref), "files": list(store.source_files(ref)), "n_seeds": grid.n_seeds,
            "n_draws": len(fs.DRAWS), "group": grid.group, "resampled": grid.group is not None}


def _blob_sha1(raw: bytes) -> str:
    """The file's git blob id, from its bytes (what ``git hash-object`` prints; no git call)."""
    return hashlib.sha1(b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw).hexdigest()


def seven_quantities(quantities: dict[str, fs.Quantity]) -> list[tuple[str, str, str, str, fs.Quantity]]:
    """The seven differences, their arms taken from part 1's quantities of the two methods."""
    out = []
    for net, ds, left, right in SEVEN:
        refs = []
        for method in (left, right):
            gap = quantities[f"p1.{net}.{ds}.{METHOD_KEYS[net][method]}.creation"]
            (coefficient, ref), _ = gap.terms
            if coefficient != 1 or ref.clock != "creation":
                raise ValueError(f"{gap.qid}: the method's arm is not the first term on the creation definition")
            refs.append(ref)
        qid = (f"m4.sep.{net}.{ds}.{METHOD_KEYS[net][left]}_minus_{METHOD_KEYS[net][right]}.creation")
        quantity = fs._difference(qid, 5, "", "creation", refs[0], refs[1], fs.READING_SIDE_OF_ZERO,
                                  f"{LABEL}; {left} minus {right}")
        out.append((net, ds, left, right, quantity))
    return out


def build(data_dir: Path) -> dict[str, Any]:
    """The exploratory payload; raises unless the three committed quantities reproduce to the last digit."""
    store = record_store(data_dir)
    primary, check = replicate_indices()
    quantities = declared()
    raw_record = (data_dir / RECORD).read_bytes()
    stored = {q["qid"]: q for q in json.loads(raw_record)["quantities"]}
    reproduced = []
    for qid in REPRODUCED:
        final, intervals = evaluate_both(quantities[qid], store, primary, check)
        final_equal = final == stored[qid]["final"]
        intervals_equal = intervals == stored[qid]["check_seed_intervals"]
        if not (final_equal and intervals_equal):
            raise ValueError(f"{qid}: the driver does not reproduce the record (final {final_equal}, check seed "
                             f"{intervals_equal}); nothing new is computed")
        reproduced.append({"qid": qid, "final_equal": final_equal, "check_seed_intervals_equal": intervals_equal})
    rows = []
    for net, ds, left, right, quantity in seven_quantities(quantities):
        final, intervals = evaluate_both(quantity, store, primary, check)
        mean_ci, iqm_ci = final["ci95"], final["iqm"]["ci95"]
        reading = _separation(mean_ci, iqm_ci)
        reading_check = _separation(intervals["ci95"], intervals["iqm.ci95"])
        leader, runner_up = (left, right) if final["point"] < 0 else (right, left)
        rows.append({
            "network": net, "dataset": ds, "qid": quantity.qid, "part": quantity.part, "kind": quantity.kind,
            "clock": quantity.clock, "label": LABEL, "left": left, "right": right, "leader": leader,
            "runner_up": runner_up, "arms": [_arm(c, ref, store) for c, ref in quantity.terms],
            "final": final, "check_seed_intervals": intervals, "separation": reading,
            "separation_check_seed": reading_check, "check_seed_reads_the_same": reading == reading_check,
        })
    module_raw = (ROOT / MODULE).read_bytes()
    inputs = dict(store.inputs())
    inputs[RECORD] = hashlib.sha256(raw_record).hexdigest()
    return {
        "format_version": FORMAT_VERSION,
        "label": LABEL,
        "what": "the difference between the leader and the runner-up of the seven rows of Tab. results whose final "
                "interval p8_1 does not hold, by the p8_1 method unchanged; separated only when both final "
                "intervals (mean and IQM) exclude zero",
        "method": {
            "plan": fs.PLAN_PATH, "plan_tag": fs.PLAN_TAG, "module": MODULE,
            "module_sha256": hashlib.sha256(module_raw).hexdigest(), "module_git_blob": _blob_sha1(module_raw),
            "primary_seed": primary.seed, "check_seed": check.seed, "n_replicates": primary.n_replicates,
            "draws": [fs.DRAWS[0], fs.DRAWS[-1]], "seeds": list(fs.SEEDS),
            "interval": "the ceil(0.025 B)-th and ceil(0.975 B)-th of the sorted replicate values",
            "resampled": "seeds (per seed group) and traffic flows; a difference of two methods has no policy arm",
            "rule": "separated only when both final intervals (mean and IQM) exclude zero; the primary seed decides",
        },
        "inputs": dict(sorted(inputs.items())),
        "reproduced": reproduced,
        "rows": rows,
    }
