"""The test suite pins its own OpenMP and MKL thread counts (DEFERRED 41).

DEFERRED 41 (``docs/notes/DEFERRED.md``) records that the whole suite can deadlock when OpenMP and MKL run with their
default thread counts: 8 minutes at about 0 % CPU with 35 threads in ``futex_do_wait`` (P4.5, 2026-08-12), and a
background run stopped at about 34 % and found alive 25 hours later (P8.1 step 1, 2026-11-28). The same suite passed
with ``OMP_NUM_THREADS=1 MKL_NUM_THREADS=1``, with the same tests collected: the pin moves no outcome, only liveness.

The two ``setdefault`` lines below are this file's whole effect. pytest imports a directory's ``conftest.py`` before
the test modules under it, so both variables are set before any test module first imports numpy or torch, and every
child process a test starts inherits them. ``setdefault`` keeps a value set explicitly in the environment (ruling I,
D14, of 2026-12-08; the evidence-inventory plan, section 14): CI's job sets both to ``"1"`` already
(``.github/workflows/ci.yml``), so a CI run is unchanged. ``tests/test_thread_pin.py`` checks the pin in a child run
started with neither variable, and its positive control shows the same run unpinned under ``--noconftest``.

The pin covers runs that go through pytest. A long run started outside pytest (a campaign driver, a training script)
sets its own pin, as those drivers' ``export OMP_NUM_THREADS=1`` lines do.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
