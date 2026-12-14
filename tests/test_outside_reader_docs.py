"""REPRODUCIBILITY.md and ARCHITECTURE.md, kept in step with the repository (EVIDENCE INVENTORY round R1.2, E).

The round's brief (2026-12-14) asks for two documents at the repository root, for an outside reader, each kept in
step by an ungated test:

- ``REPRODUCIBILITY.md``, the exact procedure from a fresh clone. Its five sums and sizes are those of the committed
  files; its list of the files the command does not regenerate is the evidence inventory's, file for file and in its
  order, with each file's regeneration class and reason; its package pins are those of ``requirements-frozen.txt``;
  its procedure names the five files; and it names no path under a home directory.
- ``ARCHITECTURE.md``: every repository path it names exists, and every tracked file under ``docs/data`` sits, once,
  in the row of the module the inventory names as its writer (``writer.module``), or in the row of the files that
  have none.

Each check is a function of a document's text, so each has negative controls: a mutated copy of the real text that
the check must refuse, each for its own reason. The tests read only tracked files (the two documents,
``docs/inventory/evidence_inventory.json``, ``requirements-frozen.txt`` and the five regenerated files) and
``git ls-files``: no ``output/``, no ``paper/`` and no history, so CI runs them and none skips.

**Format.** Neither document carries a format version. The tables these checks read are Markdown pipe tables, found
by their header rows (``FIVE_HEADER``, ``OTHERS_HEADER``, ``WRITERS_HEADER``). **Alignment:** every row is keyed by a
repository path, never by a position.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from offline import reproduce

REPO = Path(__file__).resolve().parents[1]
INVENTORY = json.loads((REPO / "docs/inventory/evidence_inventory.json").read_text(encoding="utf-8"))
FIVE_HEADER = "| file | bytes | sha256 |"
OTHERS_HEADER = "| file | class | reason |"
WRITERS_HEADER = "| writer | what it does | result files under `docs/data/` |"
NO_WRITER = "no recorded writer"
PINNED = ("numpy", "torch", "gymnasium")
HOME = re.compile(r"/home/|/Users/|~/|\$HOME|%USERPROFILE%")
REQUIRED = ("Python 3.12", "OMP_NUM_THREADS=1", "MKL_NUM_THREADS=1", "python -m offline.reproduce --out-root",
            "python -m offline.evidence_inventory check", "0 problems", "git clone")
OTHERS_HEADING = re.compile(r"^## .*\bthe (\d+) files the command does not regenerate\b", re.MULTILINE | re.IGNORECASE)


def _text(name: str) -> str:
    return (REPO / name).read_text(encoding="utf-8")


def _tracked() -> set[str]:
    listed = subprocess.run(["git", "-C", str(REPO), "ls-files", "-z"], check=True, capture_output=True).stdout
    return {p for p in listed.decode("utf-8").split("\0") if p}


def _table(text: str, header: str) -> list[list[str]] | None:
    """The rows of the pipe table under the line *header* (its separator row skipped), as stripped cells."""
    lines = text.splitlines()
    if header not in lines:
        return None
    rows = []
    for line in lines[lines.index(header) + 2:]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    return rows


def _unquote(cell: str) -> str:
    return cell[1:-1] if len(cell) >= 2 and cell[0] == cell[-1] == "`" else cell


def _code_blocks(text: str) -> str:
    return "\n".join(re.findall(r"^```[a-z]*\n(.*?)^```", text, re.MULTILINE | re.DOTALL))


def _frozen_pins() -> dict[str, str]:
    pins = {}
    for line in (REPO / "requirements-frozen.txt").read_text(encoding="utf-8").splitlines():
        name, _, version = line.partition("==")
        if name.strip().lower() in PINNED and version:
            pins[name.strip().lower()] = version.strip().split("+")[0]
    return pins


def expected_others(inventory: dict) -> list[tuple[str, str, str]]:
    """Every inventory file the command does not regenerate: (path, regeneration class, reason), in its order."""
    rows = []
    for f in inventory["files"]:
        if f["path"] in reproduce.REGENERATED:
            continue
        cls, text = f["regeneration"]["class"], f["regeneration"]["text"]
        rows.append((f["path"], cls, text.removeprefix(f"{cls}: ")))
    return rows


def reproducibility_problems(text: str, inventory: dict, root: Path = REPO) -> list[str]:
    """Everything that keeps REPRODUCIBILITY.md out of step with the repository; [] when it is in step."""
    problems = []
    five = _table(text, FIVE_HEADER)
    if five is None:
        return [f"no table under {FIVE_HEADER!r}"]
    paths = [_unquote(row[0]) for row in five]
    if paths != list(reproduce.REGENERATED):
        problems.append(f"the five files are {paths}, not {list(reproduce.REGENERATED)}")
    for row in five:
        path = _unquote(row[0])
        if len(row) != 3:
            problems.append(f"{path}: {len(row)} cells, not 3")
            continue
        target = root / path
        if not target.is_file():
            problems.append(f"{path}: no such file")
            continue
        data = target.read_bytes()
        if row[1] != str(len(data)):
            problems.append(f"{path}: {row[1]} bytes, the committed file has {len(data)}")
        if _unquote(row[2]) != hashlib.sha256(data).hexdigest():
            problems.append(f"{path}: sha256 {_unquote(row[2])} is not the committed file's")
    procedure = _code_blocks(text)
    problems += [f"{path}: not named in the procedure's code" for path in reproduce.REGENERATED if path not in procedure]
    others = _table(text, OTHERS_HEADER)
    if others is None:
        return problems + [f"no table under {OTHERS_HEADER!r}"]
    listed = [(_unquote(r[0]), _unquote(r[1]), r[2]) if len(r) == 3 else (r[0], "", "") for r in others]
    expected = expected_others(inventory)
    by_path = {p: (c, r) for p, c, r in expected}
    listed_paths = [p for p, _, _ in listed]
    problems += [f"{p}: not listed" for p in by_path if p not in listed_paths]
    problems += [f"{p}: listed, but not a file the inventory says the command does not regenerate"
                 for p in listed_paths if p not in by_path]
    problems += [f"{p}: listed {n} times" for p, n in Counter(listed_paths).items() if n > 1]
    for path, cls, reason in listed:
        if path in by_path and (cls, reason) != by_path[path]:
            problems.append(f"{path}: class {cls!r} and reason {reason!r}, the inventory's are {by_path[path]!r}")
    if not problems and listed_paths != [p for p, _, _ in expected]:
        problems.append("the files are not in the inventory's order")
    heading = OTHERS_HEADING.search(text)
    if heading is None or int(heading.group(1)) != len(expected):
        problems.append(f"no heading that counts the {len(expected)} files the command does not regenerate")
    for name, version in _frozen_pins().items():
        if f"{name}=={version}" not in procedure:
            problems.append(f"the procedure does not install {name}=={version} (requirements-frozen.txt)")
    problems += [f"does not say {phrase!r}" for phrase in REQUIRED if phrase not in text]
    problems += [f"names a home directory: {m.group(0)!r}" for m in HOME.finditer(text)]
    return problems


def architecture_problems(text: str, inventory: dict, tracked: set[str]) -> list[str]:
    """Everything that keeps ARCHITECTURE.md out of step with the repository; [] when it is in step."""
    problems = []
    folders = {"/".join(p.split("/")[:i]) for p in tracked for i in range(1, p.count("/") + 1)}
    rows = _table(text, WRITERS_HEADER)
    if rows is None:
        return [f"no table under {WRITERS_HEADER!r}"]
    writer_of = {f["path"]: (f["writer"] or {}).get("module") for f in inventory["files"]}
    seen: Counter = Counter()
    for row in rows:
        if len(row) != 3:
            problems.append(f"{row[0]}: {len(row)} cells, not 3")
            continue
        module = None if row[0] == NO_WRITER else _unquote(row[0])
        if module is not None and module not in tracked:
            problems.append(f"writer {module}: not a tracked file")
        names = re.findall(r"`([^`]+)`", row[2])
        if not names:
            problems.append(f"{row[0]}: names no result file")
        for name in names:
            path = f"docs/data/{name}"
            seen[path] += 1
            if path not in writer_of:
                problems.append(f"{path}: not a file of the inventory")
            elif writer_of[path] != module:
                problems.append(f"{path}: in the row of {module}, while the inventory's writer is {writer_of[path]}")
    problems += [f"{path}: named {seen[path]} times in the table, not once" for path in writer_of if seen[path] != 1]
    top = {p.split("/")[0] for p in tracked}
    for token in re.findall(r"`([^`\s]+)`", text):
        if token.split("/")[0] in top and token.rstrip("/") not in tracked | folders:
            problems.append(f"`{token}`: no such tracked file or folder")
    if "docs/inventory/evidence_inventory.md" not in text:
        problems.append("no pointer to docs/inventory/evidence_inventory.md")
    return problems


def _replace_once(text: str, old: str, new: str) -> str:
    assert text.count(old) >= 1, old
    return text.replace(old, new, 1)


# ------------------------------------------------------------------------------------------------ REPRODUCIBILITY.md
def test_reproducibility_md_is_in_step_with_the_repository() -> None:
    text = _text("REPRODUCIBILITY.md")
    assert reproducibility_problems(text, INVENTORY) == []
    # By a second route: the five rows' sums are the committed files' sha256, and the other files number 94 - 4.
    five = _table(text, FIVE_HEADER)
    assert {_unquote(r[0]): _unquote(r[2]) for r in five} == {
        p: hashlib.sha256((REPO / p).read_bytes()).hexdigest() for p in reproduce.REGENERATED}
    tracked_data = sorted(p for p in _tracked() if p.startswith("docs/data/"))
    assert len(_table(text, OTHERS_HEADER)) == len(tracked_data) - sum(p in tracked_data for p in reproduce.REGENERATED)
    assert [_unquote(r[0]) for r in _table(text, OTHERS_HEADER)] == [p for p in tracked_data
                                                                      if p not in reproduce.REGENERATED]


def _first_sum(text: str) -> str:
    return _unquote(_table(text, FIVE_HEADER)[0][2])


@pytest.mark.parametrize("change", ["a sum", "a size", "a row dropped", "a class", "a reason", "a home path",
                                    "a pin", "the count", "a file left out of the procedure", "a row twice"])
def test_reproducibility_negative_controls(change: str) -> None:
    text = _text("REPRODUCIBILITY.md")
    others = _table(text, OTHERS_HEADER)
    first_other = "| " + " | ".join(others[0]) + " |"
    if change == "a sum":
        old = _first_sum(text)
        mutated, expect = _replace_once(text, old, old[:-1] + ("0" if old[-1] != "0" else "1")), "sha256"
    elif change == "a size":
        row = _table(text, FIVE_HEADER)[0]
        mutated = _replace_once(text, f"| {row[1]} |", f"| {int(row[1]) + 1} |")
        expect = "bytes, the committed file has"
    elif change == "a row dropped":
        mutated, expect = _replace_once(text, first_other + "\n", ""), "not listed"
    elif change == "a class":
        cls = others[0][1]
        mutated = _replace_once(text, first_other, first_other.replace(f"| {cls} |", "| Y-CI |", 1))
        expect = "the inventory's are"
    elif change == "a reason":
        mutated = _replace_once(text, first_other, first_other[:-2] + " (changed) |")
        expect = "the inventory's are"
    elif change == "a home path":
        mutated, expect = text + "\nRun it from /home/someone/rltraffic.\n", "names a home directory"
    elif change == "a pin":
        version = _frozen_pins()["numpy"]
        mutated, expect = text.replace(f"numpy=={version}", "numpy==1.0.0"), "does not install numpy"
    elif change == "the count":
        n = len(others)
        mutated = OTHERS_HEADING.sub(lambda m: m.group(0).replace(str(n), str(n + 1)), text, count=1)
        expect = "no heading that counts"
    elif change == "a file left out of the procedure":
        path = reproduce.REGENERATED[-1]
        mutated = re.sub(r"^```[a-z]*\n.*?^```", lambda m: m.group(0).replace(path, "docs/data/elsewhere.json"), text,
                         flags=re.MULTILINE | re.DOTALL)
        expect = f"{path}: not named in the procedure's code"
    else:
        mutated, expect = _replace_once(text, first_other, first_other + "\n" + first_other), "listed 2 times"
    assert mutated != text
    problems = reproducibility_problems(mutated, INVENTORY)
    assert any(expect in p for p in problems), problems


# ------------------------------------------------------------------------------------------------ ARCHITECTURE.md
def test_architecture_md_is_in_step_with_the_inventory() -> None:
    text = _text("ARCHITECTURE.md")
    assert architecture_problems(text, INVENTORY, _tracked()) == []
    # By a second route: the table's rows give each tracked docs/data file exactly one writer, the inventory's.
    rows = _table(text, WRITERS_HEADER)
    placed = {f"docs/data/{name}": (None if r[0] == NO_WRITER else _unquote(r[0]))
              for r in rows for name in re.findall(r"`([^`]+)`", r[2])}
    assert sorted(placed) == sorted(p for p in _tracked() if p.startswith("docs/data/"))
    assert placed == {f["path"]: (f["writer"] or {}).get("module") for f in INVENTORY["files"]}


@pytest.mark.parametrize("change", ["an unknown writer", "a file under another writer", "a file dropped",
                                    "a path that does not exist", "no pointer to the inventory"])
def test_architecture_negative_controls(change: str) -> None:
    text = _text("ARCHITECTURE.md")
    rows = _table(text, WRITERS_HEADER)
    module_row = next(r for r in rows if r[0] != NO_WRITER and len(re.findall(r"`([^`]+)`", r[2])) >= 2)
    module, names = _unquote(module_row[0]), re.findall(r"`([^`]+)`", module_row[2])
    line = "| " + " | ".join(module_row) + " |"
    if change == "an unknown writer":
        mutated = _replace_once(text, line, line.replace(f"`{module}`", "`offline/no_such_module.py`", 1))
        expect = "writer offline/no_such_module.py: not a tracked file"
    elif change == "a file under another writer":
        other_row = next(r for r in rows if r[0] not in (NO_WRITER, module_row[0]))
        other_line = "| " + " | ".join(other_row) + " |"
        mutated = _replace_once(text, line, line.replace(f"`{names[0]}`, ", "", 1))
        mutated = _replace_once(mutated, other_line, other_line[:-2] + f", `{names[0]}` |")
        expect = f"docs/data/{names[0]}: in the row of {_unquote(other_row[0])}"
    elif change == "a file dropped":
        mutated = _replace_once(text, line, line.replace(f"`{names[0]}`, ", "", 1))
        expect = f"docs/data/{names[0]}: named 0 times"
    elif change == "a path that does not exist":
        mutated, expect = text + "\nSee `offline/no_such_file.py`.\n", "`offline/no_such_file.py`: no such tracked"
    else:
        mutated = text.replace("docs/inventory/evidence_inventory.md", "the inventory")
        expect = "no pointer to docs/inventory/evidence_inventory.md"
    assert mutated != text
    problems = architecture_problems(mutated, INVENTORY, _tracked())
    assert any(expect in p for p in problems), problems
