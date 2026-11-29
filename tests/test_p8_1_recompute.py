"""P8.1's committed final statistic, recomputed: the artifact's bytes are what the module computes from the records.

``docs/data/p8_1_final_statistic.json`` (format ``p8.1-final-statistic/1.0``) was written once, by
``python -m offline.final_statistic compute`` from a clean tree that contains the plan's tag (``docs/returns/P8.1.md``
section 15.3). This test calls the computation directly: ``build_artifact`` over the committed records, with the plan's
generator seeds and replicate count, serialised by the module's own ``serialise``. The bytes are compared with the
committed file's, so every value, interval, reading, Monte Carlo maximum, input digest and copied verdict is checked
at once.

The CLI's guards are not used. They read git (the plan's tag and a clean tree), and CI's checkout is shallow and carries
no tags. The ``provenance`` block is the one part ``build_artifact`` does not produce, because the CLI adds it from git;
it is taken unchanged from the committed file. The recomputed bytes are written under ``tmp_path``, never under
``docs/data``.
"""

from __future__ import annotations

import json
from pathlib import Path

import offline.final_statistic as fs

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "docs" / "data" / "p8_1_final_statistic.json"


def test_the_plan_s_generator_seeds_and_replicate_count() -> None:
    assert (fs.PRIMARY_SEED, fs.CHECK_SEED, fs.N_REPLICATES) == (20261128, 20261129, 10000)


def test_the_committed_final_statistic_is_recomputed_byte_for_byte(tmp_path: Path) -> None:
    committed = ARTIFACT.read_bytes()
    artifact = fs.build_artifact(fs.RecordStore(ROOT / "docs" / "data"), seed=fs.PRIMARY_SEED,
                                 check_seed=fs.CHECK_SEED, n_replicates=fs.N_REPLICATES)
    assert "provenance" not in artifact, "build_artifact now produces the provenance block; this test's premise changed"
    artifact["provenance"] = json.loads(committed)["provenance"]
    recomputed = tmp_path / ARTIFACT.name
    recomputed.write_bytes(fs.serialise(artifact))
    assert recomputed.read_bytes() == committed
