"""M4: the one command that regenerates every object of paper module 4 from committed files.

Format version: ``m4-objects/1.0``. Usage (from any directory)::

    python manuscript/objects/make_objects.py --data-only [--out DIR]               # text outputs only
    python manuscript/objects/make_objects.py --figures-only [--measure] [--out DIR] # figures and previews only
    python manuscript/objects/make_objects.py [--measure] [--out DIR]                # both layers in one interpreter

``--data-only`` writes ``numbers.tex``, ``sources.json``, ``tables/*.tex``, ``figures/*.tex`` (the figure floats) and
``data/*.json``; it is the layer the tests run in CI. It imports numpy and, inside ``build_all`` only, the round-2
driver ``m4_separation.py``, which imports ``offline.final_statistic`` and through it torch (round 2, R2.9): it runs
with the project's interpreter. ``--figures-only`` draws the figures (``figures/*.pdf``, ``*.png``, matplotlib) and the
previews (``previews/*.png``: tables through ``pdflatex`` and ``pdftoppm``) from the text outputs already in the output
directory, after checking that every committed file ``sources.json`` names still has the sha256 recorded there (else
it stops); it imports no torch and runs with the interpreter that has matplotlib. Without either flag both layers run
in one interpreter that has both. ``--measure`` compiles ``manuscript/measure/main.tex`` against the TMLR style named
by ``TMLR_STYLE_DIR`` and writes ``measure/heights.json`` and ``measure/main.pdf``. ``check_numbers.py`` is a separate
step.

Alignment convention: every number comes from a committed file by the rule ``sources.json`` names; nothing is typed
by hand and nothing is computed beyond the reductions the briefs allow (the means of Fig. context, the spread of Tab.
spatial attention, and since round 2 the plain mean of an arm's rows after its self-check) and the seven exploratory
differences of the driver (the p8_1 method unchanged). Every element is printed by an object or marked
``printed: false`` with the reason, never both (``Elements.check_printed``). The output is deterministic: running
twice gives the same bytes. For the figures, previews and measurement this holds only with the font files
``inputs/fonts.json`` pins and with Liberation Sans installed, and the figure layer stops otherwise (round 5; before
it, Fig. networks' face came from matplotlib's font cache).

Round 3: the seven main captions open with the author's accepted sentences (``inputs/conclusions.json``);
``data/captions.json`` records each caption's opening, sentence and technical part, and ``data/conclusions.json`` each
printed sentence with the checks of its claims (A.4). The limit of a main caption's technical part is 50 words, 56 for
Tab. results. ``--measure`` also counts each caption's lines and records Fig. networks' note gap (``heights.json``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from m4_appendix import build_appendix  # noqa: E402
from m4_data import (FORMAT_VERSION, ROOT, Elements, Store, build_context, build_design,  # noqa: E402
                     build_networks, build_overview, build_results, build_spatial, build_status, build_transfer,
                     caption_parts, caption_words, figure_float, reader_text, results_tex, status_tex, style,
                     transfer_tex, PLACEHOLDER)
from m4_numbers import build_numbers, numbers_tex  # noqa: E402

DEFAULT_OUT = ROOT / "manuscript" / "generated"
FIGURES = (("fig_overview", "fig:overview"), ("fig_networks", "fig:networks"), ("fig_context", "fig:context"))
MAIN = ("tab_results", "tab_status", "tab_spatial_attention", "tab_transfer", "fig_overview", "fig_networks",
        "fig_context")
CAPTION_LIMIT = 50
# Round 3 (B.1): the author's one exception to the limit of the technical part.
CAPTION_LIMITS = {"tab_results": 56}


def dump(obj: Any) -> str:
    return json.dumps(obj, indent=1, ensure_ascii=False) + "\n"


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _caption_of(tex: str) -> str:
    """The argument of a float's one ``\\caption{...}``, by brace matching."""
    start = tex.index("\\caption{") + len("\\caption{")
    depth, i = 1, start
    while depth:
        depth += {"{": 1, "}": -1}.get(tex[i], 0) if tex[i - 1] != "\\" else 0
        i += 1
    return tex[start:i - 1]


def captions_doc(out: dict[str, str], el: Elements) -> dict:
    """Each caption's opening, technical part and word count (round 2, D.9; round 3, A.6: a main caption opens with
    its accepted sentence and its technical part is counted after it, an appendix caption keeps the placeholder). The
    limit binds the seven main captions: 50 words, Tab. results 56 (round 3, B.1)."""
    rendered = el.conclusions.rendered
    captions = {}
    for rel, text in sorted(out.items()):
        if not rel.endswith(".tex") or "\\caption{" not in text:
            continue
        name = rel.rsplit("/", 1)[1].removesuffix(".tex")
        caption = _caption_of(text)
        if name in MAIN:
            sentence, opening = rendered[name]["printed"], rendered[name]["tex"]
            technical = reader_text(caption_parts(caption, opening))
            if reader_text(caption) != f"{sentence} {technical}":
                raise ValueError(f"{name}: the caption does not read as its sentence, then its technical part")
            captions[name] = {"file": rel, "main": True, "opening": "sentence", "sentence": sentence,
                              "sentence_words": len(sentence.split(" ")),
                              "words": caption_words(caption, opening), "text": technical,
                              "reader_text": reader_text(caption)}
            limit = CAPTION_LIMITS.get(name, CAPTION_LIMIT)
            if captions[name]["words"] > limit:
                raise ValueError(f"{name}: {captions[name]['words']} words after the sentence (limit {limit})")
        else:
            captions[name] = {"file": rel, "main": False, "opening": "placeholder",
                              "words": caption_words(caption, PLACEHOLDER),
                              "text": reader_text(caption_parts(caption, PLACEHOLDER))}
    if set(MAIN) - set(captions):
        raise ValueError(f"main captions missing: {sorted(set(MAIN) - set(captions))}")
    return {"format_version": FORMAT_VERSION,
            "what": "each caption's opening (a main caption's accepted sentence, or the two-line placeholder of an "
                    "appendix caption), its technical part as a reader sees it, and the technical part's words: a "
                    "reference counts as one word, a label as none, spacing commands are spaces, every other command, "
                    "brace, dollar and superscript mark goes, then the text is split on spaces",
            "limit_main": CAPTION_LIMIT, "limit_tab_results": CAPTION_LIMITS["tab_results"], "captions": captions}


def build_all(store: Store) -> tuple[dict[str, str], Elements]:
    """Every text output by its path relative to the output directory."""
    import m4_separation  # noqa: E402 (imports offline.final_statistic, and through it torch: here only)

    el = Elements(store)
    build_design(el)
    out: dict[str, str] = {}

    exploratory = m4_separation.build(store.root / "docs" / "data")
    out["data/leader_separation_exploratory.json"] = dump(exploratory)
    tab, sep = build_results(el, exploratory)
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
    out["data/captions.json"] = dump(captions_doc(out, el))
    out["data/conclusions.json"] = dump(el.conclusions.doc())
    el.check_printed()
    out["sources.json"] = dump(el.sources())
    return dict(sorted(out.items())), el


def check_sources(out_dir: Path) -> None:
    """Before drawing from text outputs made earlier: every committed file they name still has its recorded sha256."""
    sources = json.loads((out_dir / "sources.json").read_text(encoding="utf-8"))
    changed = [rel for rel, digest in sources["files"].items()
               if hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() != digest]
    if changed:
        raise SystemExit(f"the text outputs in {out_dir} are older than these committed files: {changed}; "
                         "run --data-only first")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-only", action="store_true", help="text outputs only (the project's interpreter)")
    parser.add_argument("--figures-only", action="store_true",
                        help="figures and previews from the text outputs in --out (the interpreter with matplotlib)")
    parser.add_argument("--measure", action="store_true", help="also compile the measurement document")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory")
    args = parser.parse_args(argv)
    if args.data_only and args.measure:
        parser.error("--measure needs the figures; it cannot run with --data-only")
    if args.data_only and args.figures_only:
        parser.error("--data-only and --figures-only exclude each other")

    out_dir = args.out.resolve()
    if args.figures_only:
        check_sources(out_dir)
    else:
        texts, _ = build_all(Store(ROOT))
        for rel, text in texts.items():
            write(out_dir / rel, text)
        print(f"text outputs: {len(texts)} files in {out_dir}")
    if args.data_only:
        return 0

    import m4_figures  # noqa: E402 (matplotlib only here)

    layout = m4_figures.draw_all(out_dir)
    m4_figures.previews(out_dir)
    if args.measure:
        m4_figures.measure(out_dir, layout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
