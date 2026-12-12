"""R1.1, reproduction: one command regenerates the summary result files from committed records, without training.

**The gate.** The paper plan's module 1, R1.1, as ruled (H, 2026-12-08; the author's decision (d)): "a reviewer in a
fresh clone runs one command that regenerates the summary result files from committed records, without training, and
``git diff --exit-code`` is then clean". The summary result files are the files the paper takes numbers from:
``docs/data/p8_1_final_statistic.json`` and ``docs/inventory/register_check.json``. The command also regenerates the
three files that regenerate today (``docs/data/p5_2_declaration.json``, ``p7_1_canonical_order.json`` and
``p7_1_paired_scenarios.json``), never rewrites ``docs/data/p7_1_conversion_audit.json``, and lists every other file
under ``docs/data`` with its regeneration class from the evidence inventory (``docs/inventory/evidence_inventory.json``,
plan section 13.2).

Usage, in a fresh clone::

    python -m offline.reproduce          # rewrites the five files in place
    git diff --exit-code                 # then clean: every byte came back as committed

``--out-root DIR`` writes the five files under ``DIR``, each at its repository path, and leaves the tree untouched.

**How each file is made.** Nothing trains, and nothing runs a simulator.

- ``p8_1_final_statistic.json``: :func:`offline.final_statistic.build_artifact` over the committed records, with the
  plan's generator seeds and replicate count, serialised by that module's ``serialise``. Its ``provenance`` block is the
  one part the computation does not produce: ``final_statistic compute`` adds it from git, and refuses anything but a
  clean tree that holds the plan's tag. It is re-injected unchanged from the committed file, as
  ``tests/test_p8_1_recompute.py`` does.
- ``register_check.json``: :func:`offline.register_check.build` over ``docs/data``.
- ``p5_2_declaration.json``: ``python -m offline.tier_sweep --out-dir DIR declare-campaign``, in a subprocess (the
  command configures torch's determinism for its own process), into a scratch directory.
- ``p7_1_canonical_order.json`` and ``p7_1_paired_scenarios.json``: ``python -m offline.backend_alignment --repo-root .
  --out-dir DIR tables``, in a subprocess, into a scratch directory. That command also writes
  ``p7_1_conversion_audit.json``; in a fresh clone the audit loses its grid4x4 pair, because the RESCO candidates are
  gitignored. Its scratch copy is discarded with the scratch directory, so the committed file is never rewritten.

The subprocesses inherit the environment, with ``OMP_NUM_THREADS`` and ``MKL_NUM_THREADS`` set to 1 where unset
(``DEFERRED`` 41, as ``tests/conftest.py`` sets them).

**Format.** This command writes no format of its own: each file keeps its writer's format and version. **Alignment:**
each file is keyed by its repository path, never by a position. **Determinism:** the bytes depend only on committed
files; all five are computed before any is written, and each is written atomically. Before computing anything, the
command refuses (exit 2, nothing written) when a tracked file under ``docs/data`` has no regeneration class in the
inventory, because the listing it owes would then be incomplete.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL_STATISTIC = "docs/data/p8_1_final_statistic.json"
REGISTER_CHECK = "docs/inventory/register_check.json"
CAMPAIGN_DECLARATION = "docs/data/p5_2_declaration.json"
CANONICAL_ORDER = "docs/data/p7_1_canonical_order.json"
PAIRED_SCENARIOS = "docs/data/p7_1_paired_scenarios.json"
#: The files this command regenerates, in the order it reports them.
REGENERATED: tuple[str, ...] = (FINAL_STATISTIC, REGISTER_CHECK, CAMPAIGN_DECLARATION, CANONICAL_ORDER,
                                PAIRED_SCENARIOS)
#: Written by ``backend_alignment tables`` beside the two above; never rewritten here (plan section 13.2).
NEVER_REWRITTEN = "docs/data/p7_1_conversion_audit.json"
INVENTORY = "docs/inventory/evidence_inventory.json"


def final_statistic(root: Path = ROOT) -> bytes:
    """``p8_1_final_statistic.json`` from the committed records, its recorded provenance re-injected."""
    import offline.final_statistic as fs

    artifact = fs.build_artifact(fs.RecordStore(root / "docs" / "data"), seed=fs.PRIMARY_SEED,
                                 check_seed=fs.CHECK_SEED, n_replicates=fs.N_REPLICATES)
    if "provenance" in artifact:
        raise RuntimeError("build_artifact now produces the provenance block; re-injecting the recorded one would "
                           "hide a change")
    artifact["provenance"] = json.loads((root / FINAL_STATISTIC).read_text(encoding="utf-8"))["provenance"]
    return fs.serialise(artifact)


def register_check(root: Path = ROOT) -> bytes:
    """``register_check.json`` from ``docs/data``."""
    from offline import register_check as rc

    return rc.serialise(rc.build(root / "docs" / "data"))


def _run_module(arguments: list[str], root: Path) -> None:
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    done = subprocess.run([sys.executable, "-m", *arguments], cwd=root, env=env, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"python -m {' '.join(arguments)} exited {done.returncode}:\n{done.stdout}{done.stderr}")


def campaign_declaration(scratch: Path, root: Path = ROOT) -> bytes:
    """``p5_2_declaration.json`` by ``tier_sweep declare-campaign``, written into *scratch*."""
    _run_module(["offline.tier_sweep", "--out-dir", str(scratch), "declare-campaign"], root)
    return (scratch / "p5_2_declaration.json").read_bytes()


def alignment_tables(scratch: Path, root: Path = ROOT) -> dict[str, bytes]:
    """The canonical order and the paired scenarios by ``backend_alignment tables``, written into *scratch*.

    The audit the same command writes stays in *scratch* and is never read.
    """
    _run_module(["offline.backend_alignment", "--repo-root", str(root), "--out-dir", str(scratch), "tables"], root)
    return {CANONICAL_ORDER: (scratch / "p7_1_canonical_order.json").read_bytes(),
            PAIRED_SCENARIOS: (scratch / "p7_1_paired_scenarios.json").read_bytes()}


def regenerate(root: Path = ROOT) -> dict[str, bytes]:
    """The five files' bytes, keyed by repository path; nothing is written outside a temporary directory."""
    with tempfile.TemporaryDirectory(prefix="reproduce-") as tmp:
        scratch = Path(tmp)
        for name in ("tier_sweep", "backend_alignment"):
            (scratch / name).mkdir()
        files = {FINAL_STATISTIC: final_statistic(root), REGISTER_CHECK: register_check(root),
                 CAMPAIGN_DECLARATION: campaign_declaration(scratch / "tier_sweep", root)}
        files |= alignment_tables(scratch / "backend_alignment", root)
    return {path: files[path] for path in REGENERATED}


def other_files(root: Path = ROOT) -> list[tuple[str, str | None]]:
    """Every tracked file under ``docs/data`` this command does not regenerate, with its class (None if unlisted)."""
    listed = subprocess.run(["git", "ls-files", "-z", "--", "docs/data"], cwd=root, check=True,
                            capture_output=True).stdout.decode("utf-8")
    inventory = json.loads((root / INVENTORY).read_text(encoding="utf-8"))
    classes = {f["path"]: f["regeneration"]["class"] for f in inventory["files"]}
    return [(path, classes.get(path)) for path in sorted(p for p in listed.split("\0") if p)
            if path not in REGENERATED]


def main(argv: Sequence[str] | None = None) -> int:
    """Regenerate the five files, then list every other file; returns a process exit code."""
    parser = argparse.ArgumentParser(prog="python -m offline.reproduce",
                                     description=__doc__.split("\n\n")[0], allow_abbrev=False)
    parser.add_argument("--out-root", type=Path, default=ROOT,
                        help="where the five files go, each at its repository path (default: this repository)")
    args = parser.parse_args(argv)
    others = other_files(ROOT)
    unlisted = [path for path, cls in others if cls is None]
    if unlisted:
        print(f"REFUSED: {len(unlisted)} tracked file(s) under docs/data have no regeneration class in {INVENTORY}, "
              "so the listing this command owes would be incomplete; nothing was written:", flush=True)
        for path in unlisted:
            print(f"  {path}", flush=True)
        return 2
    files = regenerate(ROOT)
    out_root = args.out_root.resolve()
    for path, data in files.items():
        target = out_root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        partial.write_bytes(data)
        os.replace(partial, target)
        print(f"regenerated {path} ({len(data)} bytes, sha256 {hashlib.sha256(data).hexdigest()})", flush=True)
    print(f"never rewritten: {NEVER_REWRITTEN} (the tables command's copy, made without the gitignored RESCO "
          "candidates, was discarded)", flush=True)
    print(f"not regenerated by this command: {len(others)} tracked files under docs/data, each with its regeneration "
          f"class from {INVENTORY}:", flush=True)
    for path, cls in others:
        print(f"  {cls:<9} {path}", flush=True)
    if out_root == ROOT:
        print("now run: git diff --exit-code", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
