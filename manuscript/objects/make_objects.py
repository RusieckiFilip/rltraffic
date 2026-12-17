"""M4: the one command that regenerates every object of paper module 4 from committed files.

Format version: ``m4-objects/1.0``. Usage (from any directory)::

    python manuscript/objects/make_objects.py --data-only [--out DIR]  # text outputs only: stdlib + numpy
    python manuscript/objects/make_objects.py [--out DIR]              # also the figures and the previews
    python manuscript/objects/make_objects.py --measure [--out DIR]    # also the measurement (TMLR_STYLE_DIR)

``--data-only`` writes ``numbers.tex``, ``sources.json``, ``tables/*.tex``, ``figures/*.tex`` (the figure floats) and
``data/*.json``; it is the layer the tests run in CI. Without the flag the figures (``figures/*.pdf``, ``*.png``,
matplotlib) and the previews (``previews/*.png``: tables through ``pdflatex`` and ``pdftoppm``) follow; ``--measure``
compiles ``manuscript/measure/main.tex`` against the TMLR style named by ``TMLR_STYLE_DIR`` and writes
``measure/heights.json`` and ``measure/main.pdf``. ``check_numbers.py`` is a separate step.

Alignment convention: every number comes from a committed file by the rule ``sources.json`` names; nothing is typed
by hand and nothing is computed beyond the reductions the brief allows (the means of Fig. context, the spread of Tab.
spatial attention). The output is deterministic: running twice gives the same bytes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from m4_appendix import build_appendix  # noqa: E402
from m4_data import (ROOT, Elements, Store, build_context, build_design, build_networks, build_overview,  # noqa: E402
                     build_results, build_spatial, build_status, build_transfer, figure_float, results_tex,
                     status_tex, style, transfer_tex)
from m4_numbers import build_numbers, numbers_tex  # noqa: E402

DEFAULT_OUT = ROOT / "manuscript" / "generated"
FIGURES = (("fig_overview", "fig:overview"), ("fig_networks", "fig:networks"), ("fig_context", "fig:context"))


def dump(obj: Any) -> str:
    return json.dumps(obj, indent=1, ensure_ascii=False) + "\n"


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def build_all(store: Store) -> tuple[dict[str, str], Elements]:
    """Every text output by its path relative to the output directory."""
    el = Elements(store)
    build_design(el)
    out: dict[str, str] = {}

    tab, sep = build_results(el)
    out["tables/tab_results.tex"] = results_tex(el, tab)
    out["data/tab_results.json"] = dump(tab)
    out["data/leader_separation.json"] = dump(sep)

    status = build_status(el, store)
    out["tables/tab_status.tex"] = status_tex(el, status)
    out["data/tab_status.json"] = dump(status)

    spatial = build_spatial(el)
    out["tables/tab_spatial_attention.tex"] = spatial.pop("tex")
    out["data/tab_spatial_attention.json"] = dump(spatial)

    transfer = build_transfer(el)
    out["tables/tab_transfer.tex"] = transfer_tex(el, transfer)
    out["data/tab_transfer.json"] = dump(transfer)

    figures = {"fig_context": build_context(el), "fig_overview": build_overview(el), "fig_networks": build_networks(el)}
    for name, label in FIGURES:
        out[f"figures/{name}.tex"] = figure_float(name, label, figures[name]["caption"], "\\linewidth")
        out[f"data/{name}.json"] = dump(figures[name])

    numbers = build_numbers(el)
    out["numbers.tex"] = numbers_tex(el)
    out["data/numbers.json"] = dump(numbers)

    appendix_tex, appendix_data = build_appendix(el)
    for name, text in appendix_tex.items():
        out[f"tables/{name}.tex"] = text
    for name, doc in appendix_data.items():
        out[f"data/{name}.json"] = dump(doc)

    out["data/style.json"] = dump(style())
    out["sources.json"] = dump(el.sources())
    return dict(sorted(out.items())), el


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-only", action="store_true", help="text outputs only (stdlib + numpy)")
    parser.add_argument("--measure", action="store_true", help="also compile the measurement document")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory")
    args = parser.parse_args(argv)
    if args.data_only and args.measure:
        parser.error("--measure needs the figures; it cannot run with --data-only")

    out_dir = args.out.resolve()
    texts, _ = build_all(Store(ROOT))
    for rel, text in texts.items():
        write(out_dir / rel, text)
    print(f"text outputs: {len(texts)} files in {out_dir}")
    if args.data_only:
        return 0

    import m4_figures  # noqa: E402 (matplotlib only here)

    m4_figures.draw_all(out_dir)
    m4_figures.previews(out_dir)
    if args.measure:
        m4_figures.measure(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
