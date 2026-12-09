"""Gated tests of the evidence inventory (plan ``docs/plans/evidence_inventory.md``, section 7, "What is gated").

Four tests, each skipping with its CI category named first in its reason, as ``.github/ci/ci_baseline.json`` counts them:

- ``shallow_checkout`` (2): ``history`` reproduces ``docs/inventory/evidence_inventory_history.json`` byte for byte, with
  every commit's resolution checked again by plain git; and every declared guard line is present at its recorded
  commit. Both need the full history, which CI's depth-1 checkout without tags does not have.
- ``paper_register`` (1): the register transcription equals ``LOGIC_M2.md`` at the pinned sha256, and every citation
  of its "Evidence" column maps to a file row or a listed other source. It needs ``RLTRAFFIC_PAPER_DIR``.
- ``campaign_output`` (1): the facts read from ``output/`` hold (CI #599's ``junit.xml`` for both legs, the P9.1
  capture lines, the 30 few-shot checkpoints' provenance). It needs the main tree's ``output/``, found at
  ``RLTRAFFIC_OUTPUT_ROOT`` or else at the declared root.

Each test also runs one positive control inside itself, so a check that always passes cannot hide here. Alignment: every
fact is keyed by a path under ``docs/data``, a register row id or a commit; nothing by position.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from offline import evidence_inventory as ei

REPO = Path(__file__).resolve().parents[1]
DECLARATION = json.loads((REPO / ei.DECLARATION_PATH).read_text(encoding="utf-8"))
HISTORY = json.loads((REPO / ei.HISTORY_PATH).read_text(encoding="utf-8"))


def _shallow() -> bool:
    out = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--is-shallow-repository"], check=True,
                         capture_output=True, text=True).stdout.strip()
    return out == "true"


SHALLOW_REASON = ("shallow_checkout: the repository is SHALLOW (git rev-parse --is-shallow-repository = true); the "
                  "inventory's history and the guards' commits need the full history. Runs on a full clone.")


def _paper_absent() -> str | None:
    paper = os.environ.get("RLTRAFFIC_PAPER_DIR")
    if not paper:
        return "paper_register: needs RLTRAFFIC_PAPER_DIR: the paper track's LOGIC_M2.md, read in place, never copied"
    if not (Path(paper) / "LOGIC_M2.md").is_file():
        return f"paper_register: {Path(paper) / 'LOGIC_M2.md'} is absent"
    return None


def _output_root() -> Path:
    facts = DECLARATION["output_facts"]
    return Path(os.environ.get(facts["output_root_variable"], facts["output_root"]))


def _output_absent() -> str | None:
    root = _output_root()
    needed = [root / j["path"] for record in DECLARATION["ci_records"] for j in record.get("junit", [])]
    needed += [root / "p9_1_runs", root / "p7_3c_training" / "checkpoints"]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        return (f"campaign_output: {missing[0]} is not present (the main tree's output/; set "
                f"{DECLARATION['output_facts']['output_root_variable']})")
    return None


@pytest.mark.skipif(_shallow(), reason=SHALLOW_REASON)
def test_history_reproduces_the_committed_history_file_byte_for_byte() -> None:
    history = ei.build_history(ei.Repo(REPO), DECLARATION)
    assert ei.dumps(history).encode("utf-8") == (REPO / ei.HISTORY_PATH).read_bytes()
    # A second route for the resolutions: plain git, value by value.
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], check=True, capture_output=True,
                          text=True).stdout.strip()
    for value, entry in HISTORY["commits"].items():
        resolved = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--verify", "--quiet", f"{value}^{{commit}}"],
                                  capture_output=True, text=True)
        if resolved.returncode != 0:
            assert entry["resolution"] == "absent" and entry["full"] is None, value
            continue
        full = resolved.stdout.strip()
        ancestor = subprocess.run(["git", "-C", str(REPO), "merge-base", "--is-ancestor", full, head]).returncode == 0
        assert entry["full"] == full and entry["resolution"] == ("ancestor" if ancestor else "elsewhere"), value
    assert HISTORY["commits"]["8b647a4023346f55cb4fb4ec19361b80552570ca"]["resolution"] == "absent"
    # Positive control: a declared commit that the history does not resolve is reported.
    mutated = copy.deepcopy(DECLARATION)
    mutated["files"]["docs/data/p4_gate.json"]["commits"].append("0" * 40)
    assert ei.dumps(ei.build_history(ei.Repo(REPO), mutated)) != ei.dumps(history)


@pytest.mark.skipif(_shallow(), reason=SHALLOW_REASON)
def test_every_declared_guard_line_is_present_at_its_recorded_commit() -> None:
    assert ei.check_guards(ei.Repo(REPO), DECLARATION) == []
    guards = {p: f["clean_tree"]["guard"] for p, f in DECLARATION["files"].items() if f["clean_tree"]["guard"]}
    assert sorted(guards) == ["docs/data/p5_3c_train.json", "docs/data/p8_1_context_sweep_cells.json"]
    for path, guard in guards.items():
        source = subprocess.run(["git", "-C", str(REPO), "show", f"{guard['commit']}:{guard['module']}"], check=True,
                                capture_output=True, text=True).stdout
        assert source.count(guard["line"]) == 1, path
        before = source[: source.index(guard["line"])]
        # The line sits in the message of a raise whose condition is the line above the raise.
        assert before.split("\n")[-2].strip() == "raise ValueError(", path
        assert before.split("\n")[-3].strip() == guard["condition"], path
        assert f"def {guard['function']}(" in before[before.rindex("\ndef "):], path
        assert HISTORY["guards"][path]["present"] is True
    # Positive control: a line the commit does not hold is reported.
    mutated = copy.deepcopy(DECLARATION)
    mutated["files"]["docs/data/p5_3c_train.json"]["clean_tree"]["guard"]["line"] = "a line that was never written"
    assert ei.check_guards(ei.Repo(REPO), mutated)
    # And a guard whose condition is not the one above its raise.
    mutated = copy.deepcopy(DECLARATION)
    mutated["files"]["docs/data/p8_1_context_sweep_cells.json"]["clean_tree"]["guard"]["condition"] = "if True:"
    assert ei.check_guards(ei.Repo(REPO), mutated)


@pytest.mark.skipif(_paper_absent() is not None, reason=str(_paper_absent()))
def test_the_register_transcription_equals_logic_m2_at_the_pinned_sha256() -> None:
    data = (Path(os.environ["RLTRAFFIC_PAPER_DIR"]) / "LOGIC_M2.md").read_bytes()
    problems = ei.check_register(ei.Repo(REPO), DECLARATION, data.decode("utf-8"))
    assert problems == [], "the register differs from the transcription; rows changed:\n" + "\n".join(problems)
    assert hashlib.sha256(data).hexdigest() == DECLARATION["register"]["sha256"]
    assert len(ei.parse_register(data.decode("utf-8"))) == 31
    # Positive control: one changed Evidence citation is reported, with its row.
    mutated = copy.deepcopy(DECLARATION)
    next(r for r in mutated["register"]["rows"] if r["id"] == "8")["files"].pop()
    assert any(p.startswith("row 8:") for p in ei.check_register(ei.Repo(REPO), mutated, data.decode("utf-8")))


@pytest.mark.skipif(_output_absent() is not None, reason=str(_output_absent()))
def test_the_facts_read_from_output_hold() -> None:
    import torch

    def load(path: Path) -> dict:
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            return torch.load(path, map_location="cpu", weights_only=True)

    root = _output_root()
    assert ei.check_output_facts(ei.Repo(REPO), DECLARATION, root, load) == []
    # A second route for the junit records: the bytes' sha256 and the test case's line, read here.
    for j in DECLARATION["ci_records"][0]["junit"]:
        data = (root / j["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == j["sha256"]
        assert (b'<testcase classname="tests.test_p8_1_recompute" '
                b'name="test_the_committed_final_statistic_is_recomputed_byte_for_byte"') in data
    # Positive control: a declared junit digest that the file does not have is reported.
    mutated = copy.deepcopy(DECLARATION)
    mutated["ci_records"][0]["junit"][0]["sha256"] = "0" * 64
    assert ei.check_output_facts(ei.Repo(REPO), mutated, root, load)
