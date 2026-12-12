"""R6: the small text from ``output/`` that eight ``docs/data`` files' code commits and clean flags rest on.

Format ``r6-output-records/1.0``, written to ``docs/inventory/r6_output_records.json``.

**Why it exists.** Ruling D (R6 (a), 2026-12-08): "the P9.1 commit-capture lines and the records' provenance blocks
(small text) go into docs/inventory/". Gap R6 of ``docs/inventory/evidence_inventory_declaration.json`` lists the
sources that existed only under the gitignored ``output/`` tree. This record copies three of them:

- **the P9.1 commit-capture lines.** The five ``p9_1_*`` artifacts name each P9.1 stage's code commit by a line of a
  capture file, ``output/p9_1_runs/<stage>_capture.txt``: "token consumed; stage <stage> <stamp> from <run tree> at
  <commit>; ..." (``BRIEF_46`` G.2). ``p9_2_stage2_iql_t_pins.json`` names its commit by the first line of one of them.
- **the run records' provenance blocks.** ``p7_3c_finetune.json``'s clean flag sits in the ``provenance`` block of
  each of its 30 checkpoints.
- **the context-sweep cells.** ``p8_1_context_sweep_cells.json`` pins each of its 2,500 cells by the cell file's
  sha256, but each cell's code commit and dirty flag sit only in the cell file, under ``output/p5_3c/cells``. They are
  recorded as a tally of ``(code_commit, code_dirty)``, with the sha256 of the sorted per-cell lines: 2,500 copied
  blocks would not be small text.

The rules come from the declaration's ``output_facts`` (part C), which the gated ``check_output_facts`` already applies
to ``output/``. The other two R6 sources are settled elsewhere: P8.4b's cells by their re-rolls (the declaration's
``p84b_measurement``), and register row 17 by ruling (c).

**Format** ``r6-output-records/1.0``: one JSON object.
- ``format_version``, ``what``, ``ruling``;
- ``output_root``: the output root as the artifacts record it. Every path below is relative to it.
- ``capture_files``: one entry per cited capture file, sorted by path, with ``path``, ``sha256``, ``bytes``, ``lines``
  and ``commit_lines``. ``commit_lines`` lists every line that starts "token consumed; stage ", as ``{"line", "text"}``.
- ``citations``: one entry per citation the six artifacts make, in artifact order, then pointer order, with
  ``artifact``, ``pointer``, ``path`` and ``line``.
- ``checkpoints``: one entry per run of ``p7_3c_finetune.json``, sorted by run name, with ``run``, ``path``, ``sha256``
  and ``provenance`` (the checkpoint's block, as JSON).
- ``context_sweep_cells``: ``artifact``, ``directory``, ``cells``, ``line_rule``, ``lines_sha256`` and
  ``by_provenance``, a list of ``{"code_commit", "code_dirty", "cells"}``.

**Alignment convention.** A capture line is keyed by its file and its 1-based line number; a provenance block by its
run's name in ``p7_3c_finetune.json``'s ``runs``; a context-sweep cell by its file name,
``cell_{arm}_seed{seed}_draw{draw_id}.json``, built from its row of ``p8_1_context_sweep_cells.json`` and checked
against that row's ``chunk_sha256``. Nothing is keyed by a position in a list.

**Determinism.** ``json.dumps(..., sort_keys=True, indent=1, ensure_ascii=False)`` plus a final newline. The same
``output/`` and ``docs/data`` give the same bytes, wherever ``output/`` is mounted. A provenance value of a ``str``
subclass (torch's version string) is written as a plain string.

**Usage.** ``python -m offline.r6_output_records`` rebuilds the record from ``$RLTRAFFIC_OUTPUT_ROOT`` (default: the
declared output root) and writes it. ``--check`` compares instead of writing and exits 1 on any difference. It reads
``output/`` and never writes there.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from offline.evidence_inventory import pointer_get

FORMAT_VERSION = "r6-output-records/1.0"
ROOT = Path(__file__).resolve().parents[1]
DECLARATION = "docs/inventory/evidence_inventory_declaration.json"
DEFAULT_OUT = ROOT / "docs" / "inventory" / "r6_output_records.json"
CONTEXT_SWEEP_ARTIFACT = "docs/data/p8_1_context_sweep_cells.json"
COMMIT_LINE_PREFIX = "token consumed; stage "
#: One line per cell; ``lines_sha256`` is the sha256 of the sorted lines, each ending in a newline.
CELL_LINE_RULE = "{file name}\\t{code_commit}\\t{code_dirty as JSON}"
RULING = ("D, R6 (a), 2026-12-08: the P9.1 commit-capture lines and the records' provenance blocks (small text) go "
          "into docs/inventory/")


def output_facts(repo_root: Path = ROOT) -> dict[str, Any]:
    """The declaration's ``output_facts``: the output root, its variable, the artifacts that cite captures, the pins,
    and the fine-tuning runs' declared commit and flag."""
    return json.loads((repo_root / DECLARATION).read_text(encoding="utf-8"))["output_facts"]


def _relative(path: str, output_root: str) -> str:
    """A cited path, relative to the output root: ``output/x`` and ``<output root>/x`` both give ``x``."""
    for prefix in (output_root.rstrip("/") + "/", "output/"):
        if path.startswith(prefix):
            return path[len(prefix):]
    raise ValueError(f"{path!r} is under neither {output_root!r} nor output/")


def _load(repo_root: Path, artifact: str) -> dict[str, Any]:
    return json.loads((repo_root / artifact).read_text(encoding="utf-8"))


def citations(repo_root: Path = ROOT) -> list[dict[str, Any]]:
    """Every capture line the six artifacts cite: each session, each token line, and each pinned first line."""
    facts = output_facts(repo_root)
    root = facts["output_root"]
    found: list[dict[str, Any]] = []
    for artifact in facts["capture_artifacts"]:
        doc = _load(repo_root, artifact)
        for i, session in enumerate(doc["sessions"]):
            found.append({"artifact": artifact, "pointer": f"/sessions/{i}",
                          "path": _relative(session["capture"], root), "line": int(session["line"])})
        for key in ("evaluation_code_commit", "d4rl_session"):
            for i, token_line in enumerate((doc.get(key) or {}).get("token_lines", [])):
                capture, _, number = token_line.rpartition(" line ")
                found.append({"artifact": artifact, "pointer": f"/{key}/token_lines/{i}",
                              "path": _relative(capture, root), "line": int(number)})
    for pin in facts["capture_first_lines"]:
        doc = _load(repo_root, pin["artifact"])
        found.append({"artifact": pin["artifact"], "pointer": pin["capture_pointer"],
                      "path": _relative(pointer_get(doc, pin["capture_pointer"]), root), "line": 1})
    return found


def capture_file(output_root: Path, path: str) -> dict[str, Any]:
    """One capture file: its digest, size and line count, and every commit-capture line in it."""
    data = (output_root / path).read_bytes()
    lines = data.decode("utf-8").splitlines()
    return {"path": path, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "lines": len(lines),
            "commit_lines": [{"line": n, "text": text} for n, text in enumerate(lines, 1)
                             if text.startswith(COMMIT_LINE_PREFIX)]}


def _plain(value: Any) -> Any:
    """A provenance value as plain JSON; anything else is refused, never coerced."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, str):
        return str(value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    raise TypeError(f"a provenance value of type {type(value).__name__} has no JSON form: {value!r}")


def torch_loader(path: Path) -> dict[str, Any]:
    """A checkpoint read as the inventory's gated test reads it: CPU, ``weights_only``, torch's version type allowed."""
    import torch

    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        return torch.load(path, map_location="cpu", weights_only=True)


def _cell_name(cell: dict[str, Any]) -> str:
    return f"cell_{cell['arm']}_seed{cell['seed']}_draw{cell['draw_id']}.json"


def context_sweep_cells(output_root: Path, repo_root: Path = ROOT) -> dict[str, Any]:
    """The code commit and dirty flag of the cells behind ``p8_1_context_sweep_cells.json``. Each cell file is found by
    its name and checked against its row's ``chunk_sha256``; a missing or different cell, or a row named twice, is
    refused, never skipped."""
    doc = _load(repo_root, CONTEXT_SWEEP_ARTIFACT)
    directory = _relative(doc["source"]["cells_dir"], output_facts(repo_root)["output_root"])
    lines: list[str] = []
    tally: dict[tuple[str, bool], int] = {}
    for cell in doc["cells"]:
        name = _cell_name(cell)
        data = (output_root / directory / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != cell["chunk_sha256"]:
            raise ValueError(f"{directory}/{name}: its sha256 is not the chunk_sha256 its row records")
        record = json.loads(data)
        key = (record["code_commit"], record["code_dirty"])
        tally[key] = tally.get(key, 0) + 1
        lines.append(f"{name}\t{key[0]}\t{json.dumps(key[1])}\n")
    if len(set(lines)) != len(lines):
        raise ValueError(f"{CONTEXT_SWEEP_ARTIFACT}: two rows name the same cell")
    return {"artifact": CONTEXT_SWEEP_ARTIFACT, "directory": directory, "cells": len(lines),
            "line_rule": CELL_LINE_RULE,
            "lines_sha256": hashlib.sha256("".join(sorted(lines)).encode("utf-8")).hexdigest(),
            "by_provenance": [{"code_commit": c, "code_dirty": d, "cells": n} for (c, d), n in sorted(tally.items())]}


def build(output_root: Path, repo_root: Path = ROOT,
          load: Callable[[Path], dict[str, Any]] = torch_loader) -> dict[str, Any]:
    """The record, read from ``output_root`` and from the committed files under ``repo_root``."""
    facts = output_facts(repo_root)
    cited = citations(repo_root)
    runs = _load(repo_root, facts["few_shot"]["artifact"])["runs"]
    checkpoints = []
    for name, run in sorted(runs.items()):
        path = output_root / run["checkpoint"]
        checkpoints.append({"run": name, "path": run["checkpoint"],
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                            "provenance": _plain(load(path)["provenance"])})
    return {
        "format_version": FORMAT_VERSION,
        "what": ("the small text from output/ that the code commits and clean flags of eight docs/data files rest on: "
                 "the commit-capture lines of the capture files that the five p9_1_* artifacts and "
                 "p9_2_stage2_iql_t_pins.json cite; the provenance block of each of p7_3c_finetune.json's 30 "
                 "checkpoints; and the code commit and dirty flag of the 2,500 cells behind "
                 "p8_1_context_sweep_cells.json, as a tally"),
        "ruling": RULING,
        "output_root": facts["output_root"],
        "capture_files": [capture_file(output_root, path) for path in sorted({c["path"] for c in cited})],
        "citations": cited,
        "checkpoints": checkpoints,
        "context_sweep_cells": context_sweep_cells(output_root, repo_root),
    }


def serialise(record: dict[str, Any]) -> bytes:
    """Sorted keys, a one-space indent, UTF-8 and a final newline."""
    return (json.dumps(record, sort_keys=True, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def check_record(record: dict[str, Any], repo_root: Path = ROOT) -> list[str]:
    """The committed record against the committed files alone, with no ``output/``.

    - The citations are the ones the six artifacts make today, and each resolves to a recorded line.
    - A session's line starts "token consumed; stage <stage> <stamp> from <run tree> at <commit>;", with the session's
      values. A token line names its block's stage, run tree and commit. A pinned line is the artifact's own copy.
    - Each checkpoint is its run's, by path and sha256, and its provenance names the declared commit and a clean flag.
    - The cells are the artifact's, each recording one of its ``chunk_code_commits`` and a clean flag.
    """
    facts = output_facts(repo_root)
    problems: list[str] = []
    if record.get("format_version") != FORMAT_VERSION or record.get("output_root") != facts["output_root"]:
        problems.append(f"the record is not {FORMAT_VERSION} at {facts['output_root']}")
    lines = {(f["path"], c["line"]): c["text"] for f in record["capture_files"] for c in f["commit_lines"]}
    expected = citations(repo_root)
    if record["citations"] != expected:
        problems.append("the citations differ from the ones the artifacts make today")
    pins = {(p["artifact"], p["capture_pointer"]): p["pointer"] for p in facts["capture_first_lines"]}
    for c in expected:
        text = lines.get((c["path"], c["line"]))
        doc = _load(repo_root, c["artifact"])
        where = f"{c['artifact']}#{c['pointer']} ({c['path']} line {c['line']})"
        if text is None:
            problems.append(f"{where}: not a recorded commit-capture line")
        elif c["pointer"].startswith("/sessions/"):
            s = pointer_get(doc, c["pointer"])
            want = f"{COMMIT_LINE_PREFIX}{s['stage']} {s['stamp']} from {s['run_tree']} at {s['code_commit']};"
            if not text.startswith(want):
                problems.append(f"{where}: does not start {want!r}")
        elif (c["artifact"], c["pointer"]) in pins:
            if text != pointer_get(doc, pins[(c["artifact"], c["pointer"])]):
                problems.append(f"{where}: is not the line the artifact pins")
        else:
            block = doc[c["pointer"].split("/")[1]]
            if not (text.startswith(f"{COMMIT_LINE_PREFIX}{block['stage']} ")
                    and f" from {block['run_tree']} at {block['code_commit']};" in text):
                problems.append(f"{where}: does not name {block['stage']}, {block['run_tree']} and "
                                f"{block['code_commit']}")
    few = facts["few_shot"]
    runs = _load(repo_root, few["artifact"])["runs"]
    recorded = {c["run"]: c for c in record["checkpoints"]}
    if sorted(recorded) != sorted(runs) or len(record["checkpoints"]) != len(runs):
        problems.append(f"{few['artifact']}: the recorded checkpoints are not its runs")
    for name, run in sorted(runs.items()):
        c = recorded.get(name)
        if c is None:
            continue
        if (c["path"], c["sha256"]) != (run["checkpoint"], run["checkpoint_sha256"]):
            problems.append(f"{few['artifact']} {name}: the checkpoint's path or sha256 is not the run's")
        p = c["provenance"]
        if p.get("git_commit") != few["git_commit"] or p.get("runtime", {}).get("git_dirty") is not few["git_dirty"]:
            problems.append(f"{few['artifact']} {name}: provenance {p.get('git_commit')!r}, git_dirty "
                            f"{p.get('runtime', {}).get('git_dirty')!r}")
    sweep = _load(repo_root, CONTEXT_SWEEP_ARTIFACT)
    cells = record["context_sweep_cells"]
    if (cells["artifact"], cells["directory"]) != (CONTEXT_SWEEP_ARTIFACT, _relative(sweep["source"]["cells_dir"],
                                                                                     facts["output_root"])):
        problems.append(f"{CONTEXT_SWEEP_ARTIFACT}: the record names another artifact or directory")
    if cells["cells"] != len(sweep["cells"]) or sum(b["cells"] for b in cells["by_provenance"]) != cells["cells"]:
        problems.append(f"{CONTEXT_SWEEP_ARTIFACT}: the record counts {cells['cells']} cells, the artifact "
                        f"{len(sweep['cells'])}")
    for b in cells["by_provenance"]:
        if b["code_commit"] not in sweep["source"]["chunk_code_commits"] or b["code_dirty"] is not False:
            problems.append(f"{CONTEXT_SWEEP_ARTIFACT}: {b['cells']} cells record {b['code_commit']}, code_dirty "
                            f"{b['code_dirty']!r}")
    return problems


def output_root_from_environment(repo_root: Path = ROOT) -> Path:
    """``$RLTRAFFIC_OUTPUT_ROOT`` if set, else the declared output root."""
    facts = output_facts(repo_root)
    return Path(os.environ.get(facts["output_root_variable"], facts["output_root"]))


def main(argv: Sequence[str] | None = None) -> int:
    """Rebuild the record from ``output/`` and write it, or compare it; returns a process exit code."""
    parser = argparse.ArgumentParser(prog="python -m offline.r6_output_records",
                                     description=__doc__.split("\n\n")[0], allow_abbrev=False)
    parser.add_argument("--output-root", type=Path, default=None,
                        help="the run outputs (default: $RLTRAFFIC_OUTPUT_ROOT, else the declared output root)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="where the record goes")
    parser.add_argument("--check", action="store_true",
                        help="compare with --out instead of writing; exit 1 on a difference")
    args = parser.parse_args(argv)
    data = serialise(build(args.output_root or output_root_from_environment()))
    if args.check:
        same = args.out.is_file() and args.out.read_bytes() == data
        print(f"{args.out}: {'identical' if same else 'DIFFERS'}", flush=True)
        return 0 if same else 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial = args.out.with_name(args.out.name + ".partial")
    partial.write_bytes(data)
    os.replace(partial, args.out)
    print(f"wrote {args.out} ({len(data)} bytes, sha256 {hashlib.sha256(data).hexdigest()})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
