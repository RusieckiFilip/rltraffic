"""DEFERRED 41's thread pin: the test suite pins its own OpenMP and MKL thread counts, through ``tests/conftest.py``.

DEFERRED 41 records that the whole suite can deadlock when OpenMP and MKL run with their default thread counts: on
2026-08-12 (P4.5) a run sat 8 minutes at about 0 % CPU with 35 threads in ``futex_do_wait``, and on 2026-11-28 (P8.1
step 1) a background run stopped at about 34 % and was found alive 25 hours later. Until ``tests/conftest.py``, the pin
lived only in the callers: CI's job environment (``.github/workflows/ci.yml``) and the interim rule that every run sets
``OMP_NUM_THREADS=1`` and ``MKL_NUM_THREADS=1``. The conftest sets both with ``os.environ.setdefault`` before pytest
imports any test module (the evidence-inventory plan, section 14; ruling I, D14, of 2026-12-08: ``setdefault``, so a
value set explicitly in the environment is kept).

Three tests:

1. the suite's own process is pinned: both variables are ``"1"`` and torch runs one intra-op thread;
2. a child pytest run started with neither variable in its environment passes test 1, so the conftest alone pins it;
3. the positive control: the same child run with ``--noconftest`` fails test 1, so test 2 passes because of the
   conftest and not because of the parent's environment.

In CI the job's environment sets both variables already, so test 1 alone cannot tell the conftest from CI. Tests 2 and
3 can, because their child's environment has neither variable. Each child gets its own ``--basetemp`` under this test's
``tmp_path``, so it never touches the parent run's numbered temporary directories, and ``PYTEST_ADDOPTS`` is dropped
from its environment, so options meant for the parent run (a junit path, for example) never reach it.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINNED = ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
NODE = "tests/test_thread_pin.py::test_the_suite_process_is_pinned"
CHILD_TIMEOUT_S = 600


def _child_run_without_the_pin(basetemp: Path, *options: str) -> subprocess.CompletedProcess[str]:
    """Run test 1 in a fresh interpreter whose environment has neither pin variable."""
    env = {name: value for name, value in os.environ.items() if name not in PINNED and name != "PYTEST_ADDOPTS"}
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--basetemp={basetemp}", *options, NODE]
    return subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=CHILD_TIMEOUT_S,
                          check=False)


def test_the_suite_process_is_pinned() -> None:
    import torch

    assert {name: os.environ.get(name) for name in PINNED} == {name: "1" for name in PINNED}
    assert torch.get_num_threads() == 1


def test_conftest_pins_a_run_started_without_the_pin(tmp_path: Path) -> None:
    child = _child_run_without_the_pin(tmp_path / "child")
    assert child.returncode == 0, child.stdout + child.stderr
    assert "1 passed" in child.stdout, child.stdout


def test_without_the_conftest_the_same_run_is_not_pinned(tmp_path: Path) -> None:
    child = _child_run_without_the_pin(tmp_path / "child", "--noconftest")
    assert child.returncode == 1, child.stdout + child.stderr
    assert "1 failed" in child.stdout, child.stdout
    assert "'OMP_NUM_THREADS': None" in child.stdout, child.stdout
